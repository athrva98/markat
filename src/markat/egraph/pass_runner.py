# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Lift FX algebraic islands into an E-Graph, saturate, extract optimal DAG, and splice back."""

from __future__ import annotations

import copy
import fnmatch
import itertools
import math
import operator
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import os
import torch
import os
import torch.fx as fx
import os
import torch.nn as nn
import os
import torch.nn.functional as F

from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.config import AlgebraicConfig, HardwareProfile
from markat.diagnostics.provenance import next_rewrite_key
from markat.cost_model import (
    DimBindings,
    DimBounds,
    RooflineCostModel,
    _dtype_bytes,
    _numel_from_shape,
    _resolve_dim_value,
    bindings_from_bounds,
    extract_node_shape_dtype,
)
from markat.egraph._rs_bridge import (
    EGraphEngine,
    affine_fold_rule_names,
    idiom_structured_rule_names,
    make_egraph,
    multistream_zipper_rule_names,
    sdpa_head_rule_names,
    standard_rule_names,
    unified_ported_rule_names,
)
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator, is_symbolic_weight_op
from markat.egraph.slots import (
    PLAIN_SLICE,
    PRUNABLE_SLICE,
    Layout,
    SymDim,
    concrete_shape,
    symbolic_shape,
    symbolic_slice_bounds,
)
from markat.frontend.metadata import propagate_metadata, resolve_attr
from markat.ir.ops_registry import lookup_op
from markat.report import RewriteEvent

#: Keyword arguments each lifted call form may carry (MKT-205).
#:
#: Keyword-bearing calls were previously opaque without exception. These are
#: the kernel-default spellings torch.fx emits for the ops the tensor algebra
#: now lowers: cat/split/chunk route ``dim`` as a keyword, and F.conv2d routes
#: the four kernel parameters that way. Every value is validated during
#: lowering; an unexpected key keeps the call opaque. MKT-1342 adds add/sub
#: ``alpha`` (the ATen schemas carry it as a keyword): the gate itself
#: validates numeric 1, because any other value scales the second operand
#: and is not the plain add/subtract the e-node denotes. MKT-1348 adds
#: addmm ``beta``/``alpha`` under the same numeric-1 validation (see
#: ``_addmm_beta_alpha_is_one``). MKT-1349 adds clone ``memory_format``,
#: validated to preserve/contiguous by ``_clone_memory_format_kind``.
#: MKT-1379 adds the whole-block SDPA/LayerNorm keyword sets, validated by
#: ``_sdpa_spelling`` / ``_layer_norm_spelling`` (dropout must be numeric 0,
#: ``enable_gqa`` is accepted when ``MARKAT_SDPA_HEAD_RESTRUCTURE`` is enabled,
#: LayerNorm ``eps`` a finite numeric literal).
_ACCEPTED_KWARGS: dict[str, frozenset[str]] = {
    "cat": frozenset({"dim"}),
    "split": frozenset({"dim"}),
    "chunk": frozenset({"dim"}),
    "conv1d_functional": frozenset({"bias", "stride", "padding", "dilation", "groups"}),
    "conv2d_functional": frozenset({"bias", "stride", "padding", "dilation", "groups"}),
    "batch_norm_functional": frozenset(
        {"weight", "bias", "running_mean", "running_var", "training", "momentum", "eps", "cudnn_enabled"}
    ),
    "conv3d_functional": frozenset({"bias", "stride", "padding", "dilation", "groups"}),
    "conv_transpose2d_functional": frozenset(
        {"bias", "stride", "padding", "output_padding", "groups", "dilation"}
    ),
    "add": frozenset({"alpha"}),
    "sub": frozenset({"alpha"}),
    "addmm": frozenset({"beta", "alpha"}),
    "clone": frozenset({"memory_format"}),
    "scaled_dot_product_attention": frozenset(
        {"attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}
    ),
    "layer_norm_functional": frozenset({"weight", "bias", "eps", "cudnn_enable"}),
}


def _alpha_is_one(value: Any) -> bool:
    """True only for a non-bool int/float exactly equal to 1 (MKT-1342).

    Tensor, complex, bool, string, and node values are not the numeric 1
    this gate requires, so every such spelling stays opaque; the same
    predicate validates addmm's ``beta``/``alpha`` scales (MKT-1348).
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 1


def _addmm_beta_alpha_is_one(node: fx.Node) -> bool:
    """True only for the addmm spellings whose scales are both numeric 1.

    ``addmm(input, mat1, mat2, beta=1, alpha=1)`` denotes
    ``input + mat1 @ mat2`` -- the canonical ``add(matmul(...), input)``
    expansion the e-graph lifts to. Every other scale is a different
    computation (``beta == 0`` drops the input operand entirely, including
    its NaNs, which is not ``0 * input``), so those calls stay opaque.
    Accepted spellings mirror the MKT-1337 resynthesis census: three
    positional arguments (the exported decomposed form, scales omitted or
    by keyword), or the full five-positional form; beta/alpha carried both
    positionally and by keyword, any other argument count (including the
    four-argument dtype overload), and any other keyword decline.
    """
    if len(node.args) not in (3, 5):
        return False
    if set(node.kwargs) - {"beta", "alpha"}:
        return False
    if len(node.args) == 5 and {"beta", "alpha"} & set(node.kwargs):
        return False
    beta: Any = node.args[3] if len(node.args) == 5 else node.kwargs.get("beta", 1)
    alpha: Any = node.args[4] if len(node.args) == 5 else node.kwargs.get("alpha", 1)
    return _alpha_is_one(beta) and _alpha_is_one(alpha)


def _size_arg_value(dim: Any) -> int | None:
    """Literal extent of one ``size(i)`` node argument, or ``None``.

    Shared by the reshape/view resolver (MKT-1351) and the transpose
    resolver (MKT-1357) so the accepted spelling has exactly one owner:
    a ``call_method`` ``size`` node with no keywords, exactly two
    arguments, a node source, and a non-bool literal int index (negative
    indices normalized against the source rank). The source shape must
    be present and fully concrete (``extract_node_shape_dtype`` +
    ``concrete_shape``); the returned extent is then exactly the runtime
    ``size(i)`` under the static-shape contract ``propagate_metadata``
    recorded. Every other spelling -- a non-size node (``x.shape``, a
    getitem, an ``aten.sym_size`` export node), a keyword/no-index/
    computed/bool-index ``size``, an out-of-range index, or a
    missing/symbolic source shape -- returns ``None``.
    """
    if not (
        isinstance(dim, fx.Node)
        and dim.op == "call_method"
        and dim.target == "size"
        and not dim.kwargs
        and len(dim.args) == 2
        and isinstance(dim.args[0], fx.Node)
        and isinstance(dim.args[1], int)
        and not isinstance(dim.args[1], bool)
    ):
        return None
    source_shape = concrete_shape(extract_node_shape_dtype(dim.args[0])[0])
    if source_shape is None:
        return None
    index = int(dim.args[1])
    if index < 0:
        index += len(source_shape)
    if not 0 <= index < len(source_shape):
        return None
    return source_shape[index]


def _resolve_size_arg_reshape_dims(node: fx.Node) -> tuple[int, ...] | None:
    """Resolve ``size()``-arg reshape/view dims from propagated metadata.

    FX-traced transformer code spells reshapes as
    ``x.reshape(x.size(0), -1)``: the shape arguments are ``call_method``
    ``size`` nodes, not literal ints, so the literal-only lowering left
    every such node opaque (MKT-1351). This resolver substitutes a literal
    for each ``size(i)`` argument (``i`` a literal int, negative indices
    normalized against the source rank) only when *every* shape it needs
    is present, fully concrete, and mutually consistent:

    - the reshape node's own propagated output shape and its input shape
      (via ``extract_node_shape_dtype``: exact ``tensor_meta``/``val``, else
      ``markat_shape``) are concrete int tuples -- a symbolic dim (sympy
      ``Symbol`` from a declared dynamic axis, or a ``SymInt``) declines;
    - each size() source node's propagated shape is concrete, so the
      substituted extent is exactly the runtime ``size(i)`` value under
      the static-shape contract ``propagate_metadata`` recorded;
    - the resolved tuple matches the output shape positionally (every
      non-``-1`` dim equal), carries at most one ``-1`` (preserved as-is,
      never resolved), and its numel agrees with the input numel.

    Anything else -- a non-size node argument (``x.shape``, a getitem, an
    ``aten.sym_size`` export node), a keyword/no-index/computed ``size``
    spelling, an out-of-range index, or missing/symbolic/inconsistent
    metadata -- returns ``None`` and the node stays an opaque leaf.
    """
    if len(node.args) < 2 or not isinstance(node.args[0], fx.Node):
        return None
    raw_dims = node.args[1] if isinstance(node.args[1], (tuple, list)) else node.args[1:]
    node_shape = concrete_shape(extract_node_shape_dtype(node)[0])
    input_shape = concrete_shape(extract_node_shape_dtype(node.args[0])[0])
    if node_shape is None or input_shape is None or len(raw_dims) != len(node_shape):
        return None
    resolved: list[int] = []
    saw_size_arg = False
    infer_count = 0
    for dim in raw_dims:
        if isinstance(dim, int) and not isinstance(dim, bool):
            if dim == -1:
                infer_count += 1
            resolved.append(int(dim))
            continue
        value = _size_arg_value(dim)
        if value is None:
            return None
        saw_size_arg = True
        resolved.append(value)
    if not saw_size_arg or infer_count > 1:
        return None
    for dim, extent in zip(resolved, node_shape):
        if dim != -1 and dim != extent:
            return None
    input_numel = 1
    for extent in input_shape:
        input_numel *= extent
    node_numel = 1
    for extent in node_shape:
        node_numel *= extent
    # Numel equality plus the positional checks above also pin the ``-1``
    # extent: known dims already equal the output extents, so the inferred
    # extent (the output shape at the ``-1`` position) is forced.
    if input_numel != node_numel:
        return None
    return tuple(resolved)


def _resolve_size_arg_transpose_dims(node: fx.Node) -> tuple[int, int] | None:
    """Resolve ``size()``-arg transpose dims from propagated metadata.

    MKT-1357 extends the MKT-1351 size-arg contract from reshape/view to
    ``transpose``: FX-traced code spells transposes as
    ``x.transpose(0, x.size(0))``, and the literal-only lowering left
    every such node an opaque leaf even though the lifting gate already
    admitted it. A dim argument may be a ``size()`` node resolved by the
    shared ``_size_arg_value`` helper (literal int index, negative
    indices normalized against the source rank, the size source may
    differ from the transpose input) or a literal int (negative values
    normalized against the transpose input rank), in either position,
    but only when *every* shape the resolution needs is present, fully
    concrete, and mutually consistent:

    - the transpose node's own propagated output shape and its input
      shape (via ``extract_node_shape_dtype`` + ``concrete_shape``) are
      concrete int tuples of equal rank -- a symbolic dim declines;
    - each size() source node's propagated shape is concrete, so the
      substituted value is exactly the runtime ``size(i)``;
    - each resolved dim lies in ``[0, rank)`` and swapping the two dims
      in the input shape reproduces the output shape exactly.

    Returns the normalized absolute ``(dim0, dim1)`` pair, so splice
    re-emission carries literal dims (the MKT-1353 select precedent)
    instead of the source spelling. At least one dim must be a
    ``size()`` node: the literal-only lowering owns all-int spellings,
    so the resolver declines them and the call site keeps exactly one
    owner per spelling. Anything else -- a bool dim, a non-size node
    argument, a keyword spelling on the transpose or the ``size()``
    node, an out-of-range index or dim, or missing/symbolic/inconsistent
    metadata -- returns ``None`` and the node stays an opaque leaf
    verbatim.
    """
    if node.kwargs or len(node.args) != 3 or not isinstance(node.args[0], fx.Node):
        return None
    node_shape = concrete_shape(extract_node_shape_dtype(node)[0])
    input_shape = concrete_shape(extract_node_shape_dtype(node.args[0])[0])
    if node_shape is None or input_shape is None or len(node_shape) != len(input_shape):
        return None
    rank = len(input_shape)
    resolved: list[int] = []
    saw_size_arg = False
    for dim in node.args[1:]:
        if isinstance(dim, bool):
            return None
        if isinstance(dim, int):
            normalized = int(dim) + rank if dim < 0 else int(dim)
            if not 0 <= normalized < rank:
                return None
            resolved.append(normalized)
            continue
        value = _size_arg_value(dim)
        if value is None:
            return None
        saw_size_arg = True
        if not 0 <= value < rank:
            return None
        resolved.append(value)
    if not saw_size_arg:
        return None
    expected = list(input_shape)
    expected[resolved[0]], expected[resolved[1]] = (
        expected[resolved[1]],
        expected[resolved[0]],
    )
    if tuple(expected) != node_shape:
        return None
    return (resolved[0], resolved[1])


def _clone_memory_format_kind(node: fx.Node) -> int | None:
    """Clone memory-format kind: 0 preserve (the default), 1 contiguous.

    ``None`` declines every other spelling (MKT-1349): a positional second
    argument, an unknown keyword, or a ``memory_format`` that is not exactly
    ``torch.preserve_format`` / ``torch.contiguous_format`` (a node, string,
    or int spelling carries no provable format). The kind rides on the
    clone e-node so re-emission can preserve the spelling.
    """
    if len(node.args) != 1 or set(node.kwargs) - {"memory_format"}:
        return None
    memory_format: Any = node.kwargs.get("memory_format", torch.preserve_format)
    if memory_format is torch.preserve_format:
        return 0
    if memory_format is torch.contiguous_format:
        return 1
    return None


def _expand_sizes(node: fx.Node) -> tuple[int, ...] | None:
    """Concrete expand sizes for *node*, or ``None`` when not liftable.

    Accepted spellings (MKT-1349): the ATen ``(input, [sizes])`` form and
    the method ``(input, *sizes)`` / ``(input, sizes)`` forms, with no
    keywords and every size a non-bool int ``>= -1`` (``-1`` keeps the
    input extent). Symbolic/node sizes decline: the e-node attrs must be
    hashable concrete extents both engines can fold identity expands on.
    """
    if node.kwargs or len(node.args) < 2:
        return None
    if len(node.args) == 2 and isinstance(node.args[1], (tuple, list)):
        sizes: tuple[Any, ...] = tuple(node.args[1])
    else:
        sizes = tuple(node.args[1:])
    if not sizes:
        return None
    if any(
        isinstance(size, bool) or not isinstance(size, int) or size < -1
        for size in sizes
    ):
        return None
    return tuple(int(size) for size in sizes)


def _select_dim_index(node: fx.Node) -> tuple[int, int] | None:
    """Raw ``(dim, index)`` of a select node, or ``None`` when not liftable.

    Accepted spellings (MKT-1353): exactly three positional arguments
    ``(input, dim, index)`` with no keywords and non-bool int ``dim`` /
    ``index`` (the ATen ``select.int`` schema carries a ``SymInt`` index,
    so a node, symbolic, float, or bool spelling carries no provable
    literal coordinate and declines here, in the gate). Range and
    concreteness validation against the input shape is the lowering
    pass's job (``_normalize_select_dim_index``), mirroring how the gate
    accepts expand sizes syntactically and the fold re-checks them.
    """
    if node.kwargs or len(node.args) != 3:
        return None
    dim, index = node.args[1], node.args[2]
    if (
        isinstance(dim, bool)
        or not isinstance(dim, int)
        or isinstance(index, bool)
        or not isinstance(index, int)
    ):
        return None
    return (int(dim), int(index))


def _numeric_literal(value: Any) -> float | None:
    """Finite float value of a non-bool int/float literal, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


#: Real floating dtypes the whole-block lowering guards accept (MKT-1379):
#: the four measured dtypes of the MKT-1350 silu precedent. Integral,
#: complex, and reduced-precision inputs stay opaque.
_MEASURED_FLOAT_DTYPES = frozenset(
    {torch.float16, torch.bfloat16, torch.float32, torch.float64}
)


def _sdpa_head_restructure_enabled() -> bool:
    """Whether head-split/merge-aware SDPA restructuring is active.

    Default on (MKT-1405); set ``MARKAT_SDPA_HEAD_RESTRUCTURE=0`` (or
    ``false``/``no``/``off``) to opt out.
    """
    value = os.environ.get("MARKAT_SDPA_HEAD_RESTRUCTURE", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _sdpa_needs_enable_gqa(q_shape: Any, k_shape: Any) -> bool:
    """Whether SDPA ``(..., H, S, D)`` shapes require ``enable_gqa=True``."""
    if not q_shape or not k_shape or len(q_shape) < 3 or len(k_shape) < 3:
        return False
    q_h, k_h = q_shape[-3], k_shape[-3]
    return (
        isinstance(q_h, int)
        and isinstance(k_h, int)
        and not isinstance(q_h, bool)
        and not isinstance(k_h, bool)
        and k_h > 1
        and q_h != k_h
        and q_h % k_h == 0
    )


def _sdpa_spelling(
    node: fx.Node,
) -> tuple[fx.Node | None, tuple[int, int, float]] | None:
    """Accepted SDPA spelling plus canonical attrs, or ``None`` (MKT-1379).

    Returns ``(mask_node_or_None, (is_causal, has_scale, scale))`` with the
    flag attrs as ints (0/1) so both engines hashcons identical spellings
    identically (the Rust attr bridge maps Python bools onto ints
    non-injectively, so bools never ride in attrs). Accepted spellings:
    three to six positional arguments ``(query, key, value[, attn_mask[
    , dropout_p[, is_causal]]])`` -- the exported ATen form carries the mask
    positionally and ``scale`` as a keyword -- plus any of the keyword-only
    parameters ``attn_mask``/``dropout_p``/``is_causal``/``scale``/
    ``enable_gqa``, never both spellings of one parameter. ``dropout_p``
    must be the numeric literal 0 (a stochastic call is not the pure
    function the e-node denotes, and re-emission would re-roll it),
    ``is_causal``/``enable_gqa`` must be bool literals (``enable_gqa=True``
    declines when ``MARKAT_SDPA_HEAD_RESTRUCTURE`` is disabled),
    and ``scale`` must be ``None`` or a finite numeric literal. Shape and
    dtype *provability* is the lowering pass's job, mirroring ``select``:
    the gate decides only the syntactic contract above, which is also what
    the load-bearing contiguous/clone consumer checks consult.
    """
    if not 3 <= len(node.args) <= 6:
        return None
    if any(not isinstance(arg, fx.Node) for arg in node.args[:3]):
        return None
    if set(node.kwargs) - {
        "attn_mask",
        "dropout_p",
        "is_causal",
        "scale",
        "enable_gqa",
    }:
        return None
    positional_names = ("attn_mask", "dropout_p", "is_causal")
    for offset, name in enumerate(positional_names):
        if len(node.args) > 3 + offset and name in node.kwargs:
            return None

    def _resolved(name: str, position: int, default: Any) -> Any:
        if len(node.args) > position:
            return node.args[position]
        return node.kwargs.get(name, default)

    mask = _resolved("attn_mask", 3, None)
    if mask is not None and not isinstance(mask, fx.Node):
        return None
    dropout = _numeric_literal(_resolved("dropout_p", 4, 0))
    if dropout is None or dropout != 0.0:
        return None
    is_causal = _resolved("is_causal", 5, False)
    if not isinstance(is_causal, bool):
        return None
    enable_gqa = node.kwargs.get("enable_gqa", False)
    allow_gqa = _sdpa_head_restructure_enabled()
    if not isinstance(enable_gqa, bool) or (enable_gqa and not allow_gqa):
        return None
    scale_value = node.kwargs.get("scale", None)
    if scale_value is None:
        scale_attrs: tuple[int, int, float] = (int(is_causal), 0, 0.0)
    else:
        scale = _numeric_literal(scale_value)
        if scale is None:
            return None
        scale_attrs = (int(is_causal), 1, scale)
    return mask, scale_attrs


def _layer_norm_spelling(
    node: fx.Node,
) -> tuple[fx.Node, fx.Node | None, fx.Node | None, tuple[tuple[int, ...], float, int]] | None:
    """Accepted LayerNorm spelling plus canonical attrs, or ``None`` (MKT-1379).

    Returns ``(input, weight_or_None, bias_or_None, (normalized_shape, eps,
    cudnn_enable))`` with ``cudnn_enable`` as an int (see ``_sdpa_spelling``
    for why bools never ride in attrs). Accepted spellings: the functional
    ``F.layer_norm(input, normalized_shape[, weight[, bias[, eps]]]])`` and
    the ATen ``layer_norm(input, normalized_shape, weight, bias, eps,
    cudnn_enable)`` forms, with ``weight``/``bias``/``eps``/``cudnn_enable``
    alternatively by keyword and never both spellings of one parameter.
    ``normalized_shape`` must be a non-empty tuple/list of positive non-bool
    int literals (a symbolic or node extent carries no provable suffix),
    ``eps`` a finite non-negative numeric literal, and ``cudnn_enable`` a
    bool literal (default True, the ATen schema default the functional form
    forwards). Weight/bias must be ``None`` or FX nodes. Shape/dtype
    suffix provability against the concrete input is the lowering pass's job.
    """
    if not 2 <= len(node.args) <= 6:
        return None
    if not isinstance(node.args[0], fx.Node):
        return None
    if set(node.kwargs) - {"weight", "bias", "eps", "cudnn_enable"}:
        return None
    positional_names = ("weight", "bias", "eps", "cudnn_enable")
    for offset, name in enumerate(positional_names):
        if len(node.args) > 2 + offset and name in node.kwargs:
            return None
    raw_shape = node.args[1]
    if not isinstance(raw_shape, (tuple, list)) or not raw_shape:
        return None
    if any(
        isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
        for dim in raw_shape
    ):
        return None
    normalized_shape = tuple(int(dim) for dim in raw_shape)

    def _resolved_node(name: str, position: int) -> fx.Node | None | object:
        value = node.args[position] if len(node.args) > position else node.kwargs.get(name)
        if value is None or isinstance(value, fx.Node):
            return value
        return object()

    weight = _resolved_node("weight", 2)
    bias = _resolved_node("bias", 3)
    if not (weight is None or isinstance(weight, fx.Node)):
        return None
    if not (bias is None or isinstance(bias, fx.Node)):
        return None
    eps_value = node.args[4] if len(node.args) > 4 else node.kwargs.get("eps", 1e-5)
    eps = _numeric_literal(eps_value)
    if eps is None or eps < 0.0:
        return None
    cudnn_value = (
        node.args[5] if len(node.args) > 5 else node.kwargs.get("cudnn_enable", True)
    )
    if not isinstance(cudnn_value, bool):
        return None
    return (
        node.args[0],
        weight,
        bias,
        (normalized_shape, eps, int(cudnn_value)),
    )


def _conv_spelling(
    node: fx.Node,
    dims: int,
) -> tuple[fx.Node, fx.Node, fx.Node | None, tuple[int, ...]] | None:
    """Accepted Conv1d/Conv2d/Conv3d spelling plus canonical attrs, or ``None`` (MKT-1702/1704)."""
    if not 2 <= len(node.args) <= 7:
        return None
    x_node, w_node = node.args[0], node.args[1]
    if not (isinstance(x_node, fx.Node) and isinstance(w_node, fx.Node)):
        return None
    kw_names = ("bias", "stride", "padding", "dilation", "groups")
    if set(node.kwargs) - set(kw_names):
        return None
    for offset, name in enumerate(kw_names):
        if len(node.args) > 2 + offset and name in node.kwargs:
            return None
    bias = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
    if not (bias is None or isinstance(bias, fx.Node)):
        return None
    stride = _int_pairs(
        node.args[3] if len(node.args) > 3 else node.kwargs.get("stride", 1),
        dims,
    )
    padding = _int_pairs(
        node.args[4] if len(node.args) > 4 else node.kwargs.get("padding", 0),
        dims,
    )
    dilation = _int_pairs(
        node.args[5] if len(node.args) > 5 else node.kwargs.get("dilation", 1),
        dims,
    )
    groups = node.args[6] if len(node.args) > 6 else node.kwargs.get("groups", 1)
    if (
        stride is None
        or padding is None
        or dilation is None
        or any(v <= 0 for v in stride)
        or any(v < 0 for v in padding)
        or any(v <= 0 for v in dilation)
        or isinstance(groups, bool)
        or not isinstance(groups, int)
        or groups <= 0
    ):
        return None
    return (x_node, w_node, bias, (*stride, *padding, *dilation, int(groups)))


def _conv3d_spelling(
    node: fx.Node,
) -> tuple[fx.Node, fx.Node, fx.Node | None, tuple[int, ...]] | None:
    """Accepted Conv3d spelling plus canonical attrs, or ``None`` (MKT-1704)."""
    return _conv_spelling(node, 3)


def _batch_norm_spelling(
    node: fx.Node,
) -> tuple[
    fx.Node,
    fx.Node | None,
    fx.Node | None,
    fx.Node | None,
    fx.Node | None,
    tuple[Any, ...],
] | None:
    """Accepted inference BatchNorm spelling plus canonical attrs, or ``None`` (MKT-1702)."""
    aten_bn = getattr(getattr(torch.ops.aten, "batch_norm", None), "default", None)
    is_aten = aten_bn is not None and node.target is aten_bn
    max_args = 9 if is_aten else 8
    if not 3 <= len(node.args) <= max_args:
        return None
    x_node = node.args[0]
    if not isinstance(x_node, fx.Node):
        return None
    if is_aten:
        param_names = (
            "weight",
            "bias",
            "running_mean",
            "running_var",
            "training",
            "momentum",
            "eps",
            "cudnn_enabled",
        )
    else:
        param_names = (
            "running_mean",
            "running_var",
            "weight",
            "bias",
            "training",
            "momentum",
            "eps",
        )
    if set(node.kwargs) - set(param_names):
        return None
    for offset, name in enumerate(param_names):
        if len(node.args) > 1 + offset and name in node.kwargs:
            return None

    def _get(name: str, default: Any = None) -> Any:
        pos = 1 + param_names.index(name)
        return node.args[pos] if len(node.args) > pos else node.kwargs.get(name, default)

    weight = _get("weight")
    bias = _get("bias")
    running_mean = _get("running_mean")
    running_var = _get("running_var")
    for opt in (weight, bias, running_mean, running_var):
        if not (opt is None or isinstance(opt, fx.Node)):
            return None
    training = _get("training", False)
    if not isinstance(training, bool) or training:
        return None
    momentum = _numeric_literal(_get("momentum", 0.1))
    eps = _numeric_literal(_get("eps", 1e-5))
    cudnn_enabled = _get("cudnn_enabled", True) if is_aten else True
    if momentum is None or eps is None or eps < 0.0 or not isinstance(cudnn_enabled, bool):
        return None
    attrs = (
        float(momentum),
        float(eps),
        int(cudnn_enabled),
        int(weight is not None),
        int(bias is not None),
        int(running_mean is not None),
        int(running_var is not None),
    )
    return (x_node, weight, bias, running_mean, running_var, attrs)


def _conv_transpose2d_spelling(
    node: fx.Node,
) -> tuple[fx.Node, fx.Node, fx.Node | None, tuple[int, ...]] | None:
    """Accepted ConvTranspose2d spelling plus canonical attrs, or ``None`` (MKT-1704)."""
    if not 2 <= len(node.args) <= 8:
        return None
    x_node, w_node = node.args[0], node.args[1]
    if not (isinstance(x_node, fx.Node) and isinstance(w_node, fx.Node)):
        return None
    kw_names = ("bias", "stride", "padding", "output_padding", "groups", "dilation")
    if set(node.kwargs) - set(kw_names):
        return None
    for offset, name in enumerate(kw_names):
        if len(node.args) > 2 + offset and name in node.kwargs:
            return None
    bias = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
    if not (bias is None or isinstance(bias, fx.Node)):
        return None
    stride = _int_pairs(node.args[3] if len(node.args) > 3 else node.kwargs.get("stride", 1), 2)
    padding = _int_pairs(node.args[4] if len(node.args) > 4 else node.kwargs.get("padding", 0), 2)
    out_pad = _int_pairs(
        node.args[5] if len(node.args) > 5 else node.kwargs.get("output_padding", 0), 2
    )
    groups = node.args[6] if len(node.args) > 6 else node.kwargs.get("groups", 1)
    dilation = _int_pairs(node.args[7] if len(node.args) > 7 else node.kwargs.get("dilation", 1), 2)
    if (
        stride is None
        or padding is None
        or out_pad is None
        or dilation is None
        or any(v <= 0 for v in stride)
        or any(v < 0 for v in padding)
        or any(v < 0 for v in out_pad)
        or any(v <= 0 for v in dilation)
        or any(op >= s and op >= d for op, s, d in zip(out_pad, stride, dilation))
        or isinstance(groups, bool)
        or not isinstance(groups, int)
        or groups <= 0
    ):
        return None
    return (x_node, w_node, bias, (*stride, *padding, *out_pad, int(groups), *dilation))


def _broadcast_batch_extents(
    shapes: list[tuple[int, ...]],
) -> tuple[int, ...] | None:
    """Right-aligned broadcast of batch *shapes*, or ``None`` when illegal."""
    rank = max((len(shape) for shape in shapes), default=0)
    padded = [(1,) * (rank - len(shape)) + shape for shape in shapes]
    result: list[int] = []
    for dims in zip(*padded):
        extent = max(dims)
        if any(dim not in (1, extent) for dim in dims):
            return None
        result.append(extent)
    return tuple(result)


def _sdpa_expected_shape(
    q_shape: tuple[int, ...],
    k_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    mask_shape: tuple[int, ...] | None,
    is_causal: bool,
) -> tuple[int, ...] | None:
    """Provable SDPA output shape from concrete operand shapes, or ``None``.

    The contract checked here is exactly the one the e-node's class metadata
    must satisfy for downstream rules to trust it: ranks at least 2 (the
    trailing ``(seq, head_dim)`` axes), a shared head dimension
    (``q[-1] == k[-1]``), a shared key sequence (``k[-2] == v[-2]``),
    broadcast-compatible batch axes, a mask right-aligned-broadcastable
    against ``(batch, seq_q, seq_k)``, and square inputs for the causal
    form. Anything symbolic or inconsistent declines to the opaque leaf.
    """
    if len(q_shape) < 2 or len(k_shape) < 2 or len(v_shape) < 2:
        return None
    if q_shape[-1] != k_shape[-1] or k_shape[-2] != v_shape[-2]:
        return None
    if is_causal and q_shape[-2] != k_shape[-2]:
        return None
    batch = _broadcast_batch_extents([q_shape[:-2], k_shape[:-2], v_shape[:-2]])
    if batch is None:
        if (
            len(q_shape) >= 3
            and len(k_shape) == len(q_shape)
            and len(v_shape) == len(q_shape)
            and k_shape[-3] == v_shape[-3]
            and k_shape[-3] > 0
            and q_shape[-3] % k_shape[-3] == 0
        ):
            prefix = _broadcast_batch_extents([q_shape[:-3], k_shape[:-3], v_shape[:-3]])
            if prefix is not None:
                batch = prefix + (q_shape[-3],)
    if batch is None:
        return None
    output = batch + (q_shape[-2], v_shape[-1])
    if mask_shape is not None:
        full = batch + (q_shape[-2], k_shape[-2])
        if len(mask_shape) > len(full):
            return None
        padded = (1,) * (len(full) - len(mask_shape)) + mask_shape
        if any(dim not in (1, extent) for dim, extent in zip(padded, full)):
            return None
    return output


def _normalize_select_dim_index(
    shape: tuple[Any, ...] | None, dim: Any, index: Any
) -> tuple[int, int] | None:
    """Absolute ``(dim, index)`` for a select when the selected axis is concrete.

    Both spellings normalize against the propagated input shape (negative
    ``dim`` against the rank, negative ``index`` against the selected extent)
    -- the same absolute-attr canonicalization the static ``slice`` e-node
    applies to its ``(axis, start, end)`` bounds, so ``select(x, -1, -1)``
    and ``select(x, rank - 1, extent - 1)`` hashcons onto one e-node.
    Non-selected axes may carry symbolic monomial extents; ``None`` declines
    on a missing/non-monomial shape, a symbolic selected axis (bounds
    unprovable), a rank-0 input, a non-int/bool coordinate, an out-of-range
    ``dim``, or an ``index`` outside the selected extent.
    """
    sym = symbolic_shape(shape)
    if sym is None or not sym:
        return None
    if (
        isinstance(dim, bool)
        or not isinstance(dim, int)
        or isinstance(index, bool)
        or not isinstance(index, int)
    ):
        return None
    rank = len(sym)
    dim_norm = int(dim) + rank if int(dim) < 0 else int(dim)
    if not 0 <= dim_norm < rank:
        return None
    extent = sym[dim_norm]
    if isinstance(extent, bool) or not isinstance(extent, int):
        return None
    index_norm = int(index) + extent if int(index) < 0 else int(index)
    if not 0 <= index_norm < extent:
        return None
    return (dim_norm, index_norm)


def _tensor_const_bounds(value: Any) -> tuple[float, float, bool] | None:
    """Per-element magnitude bounds of a lifted tensor constant (MKT-1331).

    Returns ``(max_abs, min_nonzero_abs, has_zero)`` in float64, with
    ``min_nonzero_abs == inf`` for an all-zero tensor and ``max_abs == inf``
    when any element is NaN or infinite (conservative: downstream guards
    refuse on an infinite bound). ``None`` when the value has no readable
    elements (meta tensor, complex dtype, non-tensor): the tensor-constant
    fold guards decline on unknown bounds. Non-floating dtypes are widened
    to float64 first (exact below 2**53, nearest float64 above; integer
    magnitudes are never subnormal and reach the overflow comparisons only
    at float64 scale, so the rounding cannot hide a boundary crossing).
    """
    if not isinstance(value, torch.Tensor) or value.is_meta or value.is_complex():
        return None
    try:
        flat = value.detach().reshape(-1)
        if flat.numel() == 0:
            return (0.0, math.inf, False)
        if flat.dtype.is_floating_point:
            magnitudes = flat.abs()
            if bool(torch.isnan(flat).any()) or bool(torch.isinf(flat).any()):
                finite_nonzero = magnitudes[(flat != 0) & torch.isfinite(flat)]
                min_nonzero = (
                    float(finite_nonzero.min()) if finite_nonzero.numel() else math.inf
                )
                return (math.inf, min_nonzero, bool((flat == 0).any()))
            max_abs = float(magnitudes.max())
        else:
            widened = flat.to(torch.float64).abs()
            max_abs = float(widened.max())
            magnitudes = widened
        nonzero = magnitudes[magnitudes > 0]
        min_nonzero = float(nonzero.min()) if nonzero.numel() else math.inf
        return (max_abs, min_nonzero, bool((flat == 0).any()))
    except (RuntimeError, ValueError, TypeError):
        return None


def _tensor_const_interval(value: Any) -> tuple[float, float] | None:
    """Return ``(1.0, 1.0)`` when a lifted constant tensor is provably all ones.

    Only exact all-ones tensors are tagged so general weights do not alter
    unrelated interval-driven rules.
    """
    if not isinstance(value, torch.Tensor) or value.is_meta or value.is_complex():
        return None
    try:
        flat = value.detach().reshape(-1)
        if flat.numel() == 0:
            return None
        if flat.dtype.is_floating_point and bool(torch.isnan(flat).any()):
            return (math.nan, math.nan)
        if bool((flat == 1.0).all()):
            return (1.0, 1.0)
        return None
    except (RuntimeError, ValueError, TypeError):
        return None


#: View-module types whose output shares storage with their tensor input
#: (MKT-1365 round 1). The snapshot guard follows these ``call_module``
#: terminals backward locally; every other module terminal stops the
#: component, since its output has fresh storage.
_SNAPSHOT_VIEW_MODULE_TYPES = (
    nn.Flatten,
    nn.Unflatten,
    nn.ChannelShuffle,
    nn.PixelShuffle,
    nn.PixelUnshuffle,
    nn.Identity,
)


def _snapshot_input_tainted(node: fx.Node, modules: dict[str, nn.Module]) -> bool:
    """True when ``node``'s input alias-component reaches a non-algebraic consumer.

    The component is every node sharing storage with the materializer's
    input: its alias ancestors (the shared backward walk
    ``_alias_source_nodes`` in ``markat.robotics.loop_hoister``) plus every
    view reachable forward from any of those ancestors through
    alias-preserving ops -- the shared ``_ALIAS_PRESERVING_NODE_NAMES`` set
    and short-name resolver from the same module (imported lazily: it
    imports this one transitively, so a module-level import would cycle).
    ``call_module`` terminals are followed backward locally through the
    known view-module types only (``_SNAPSHOT_VIEW_MODULE_TYPES``; the
    loop hoister's walk semantics for its other callers are unchanged), so
    a materializer over e.g. an ``nn.Flatten`` output aliases the module's
    input storage, while a non-view terminal such as ``nn.Linear`` stops
    the component at its fresh output storage. Any non-algebraic consumer
    of any component member -- an in-place op on a view, an opaque
    observer, or the graph output -- taints the input (MKT-1365): folding
    the materializer to its input would re-read storage that consumer may
    have mutated after the snapshot point, whether the consumer sits on
    the input itself, on a descendant view, or on a sibling view of a
    shared ancestor.
    """
    if not node.args or not isinstance(node.args[0], fx.Node):
        return False
    from markat.robotics.loop_hoister import (
        _ALIAS_PRESERVING_NODE_NAMES,
        _alias_source_nodes,
        _node_target_name,
    )

    component = _alias_source_nodes(node.args[0], modules)
    stack = list(component)
    while stack:
        current = stack.pop()
        if (
            current.op == "call_module"
            and isinstance(
                modules.get(str(current.target)), _SNAPSHOT_VIEW_MODULE_TYPES
            )
            and current.args
            and isinstance(current.args[0], fx.Node)
        ):
            for ancestor in _alias_source_nodes(current.args[0], modules):
                if ancestor not in component:
                    component.add(ancestor)
                    stack.append(ancestor)
        for user in current.users:
            if user in component:
                continue
            if user.op in ("call_function", "call_method") and (
                _node_target_name(user.target) in _ALIAS_PRESERVING_NODE_NAMES
            ):
                component.add(user)
                stack.append(user)
    for member in component:
        for user in member.users:
            if user is not node and not _is_algebraic_node(user, modules):
                return True
    return False


def _is_load_bearing_contiguous(node: fx.Node, modules: dict[str, nn.Module]) -> bool:
    """True when ``node`` is a ``contiguous`` call an opaque consumer observes.

    ``contiguous`` is the only lifted op whose output materializes a fresh
    memory layout: the algebraic rule set folds ``contiguous(x) == x`` and
    cost-based extraction then drops the copy. That folding is
    value-preserving only when every consumer is registry-known
    (layout-transparent). An opaque consumer -- a call_function/call_module
    target outside the ops registry, such as a custom autograd/TRT plugin op
    reading raw pointers or calling ``.view`` -- observes the input's memory
    layout, so the materialization is load-bearing and the node must never be
    lifted into the e-graph, where it would be folded away (MKT-210).

    The input edge is guarded transitively too (MKT-1365, the same helper
    as clone's snapshot guard): when the input is non-contiguous,
    ``contiguous`` materializes a snapshot copy, and a non-algebraic
    consumer of any tensor sharing the input's storage may mutate that
    storage after the snapshot point. The gate carries no stride metadata,
    so it cannot tell the copy case from the identity
    (already-contiguous) case and declines conservatively in both.
    """
    descriptor = lookup_op(node, modules if node.op == "call_module" else None)
    if descriptor is None or descriptor.name != "contiguous":
        return False
    if _snapshot_input_tainted(node, modules):
        return True
    # MKT-1379: a contiguous feeding a lifted whole-block kernel stays
    # load-bearing -- SDPA/LayerNorm kernels have their own layout fast
    # paths (contiguous head dims, cudnn norms), so folding the copy under
    # the lifted op could swap the kernel the graph compiled against. The
    # node stays an opaque leaf exactly as it did while SDPA was cost-only.
    for user in node.users:
        if _is_whole_block_node(user):
            return True
    return any(not _is_algebraic_node(user, modules) for user in node.users)


#: Whole-block descriptors lifted as transparent e-nodes (MKT-1379): the
#: functional SDPA and LayerNorm spellings. Slice 1 lifting only merged
#: islands (congruence); MKT-1391 adds the cross-wall layout rules that
#: match these e-node names, and the block-template recipe probe maps
#: emitted whole-block steps back to their originals (see
#: ``run_egraph_simplification`` and ``passes.block_templates``).
_WHOLE_BLOCK_DESCRIPTOR_NAMES = frozenset(
    {
        "scaled_dot_product_attention",
        "layer_norm_functional",
        "conv1d_functional",
        "batch_norm_functional",
        "conv3d_functional",
        "conv_transpose2d_functional",
    }
)


def _is_whole_block_node(node: fx.Node) -> bool:
    """True when *node* resolves to a whole-block (SDPA/LayerNorm) descriptor."""
    if node.op not in ("call_function", "call_method"):
        return False
    descriptor = lookup_op(node)
    return (
        descriptor is not None and descriptor.name in _WHOLE_BLOCK_DESCRIPTOR_NAMES
    )


#: Contraction/kernel descriptors a clone directly feeding one is
#: load-bearing for (MKT-1349): the copy is the kernel operand's layout
#: preparation at that direct edge. MKT-1379 adds the whole-block kernels:
#: a clone feeding SDPA/LayerNorm stays opaque exactly as it did while those
#: ops were cost-only separators, so lifting them cannot fold away a copy a
#: fused kernel's layout contract observes.
_CLONE_CONTRACTION_USERS = frozenset(
    {
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "linear",
        "conv1d_functional",
        "conv2d_functional",
        "conv3d_functional",
        "conv_transpose2d_functional",
        "einsum",
        "scaled_dot_product_attention",
        "layer_norm_functional",
        "batch_norm_functional",
    }
)


def _is_load_bearing_clone(node: fx.Node, modules: dict[str, nn.Module]) -> bool:
    """True when ``node`` is a ``clone`` whose materialization must survive.

    ``clone`` is the second guarded materializer (MKT-1349): the rule set
    folds ``clone(x) == x`` and extraction then drops the copy, exactly as
    for ``contiguous``. That fold is value-preserving only at edges the
    gate can see through, so a clone stays opaque when any direct consumer
    is non-algebraic (an opaque plugin op, a cost-only op, or
    the graph output -- the MKT-210 direct-consumer rule) or is a
    contraction/kernel op (matmul/mm/bmm/addmm/linear/conv/einsum and, since
    MKT-1379, the lifted SDPA/LayerNorm kernels): at that
    direct edge the clone's contiguous/preserved copy is the operand
    preparation the kernel layout contract observes. A clone under a
    layout or elementwise consumer is neither observably load-bearing nor
    kernel-bound, and folds: preserve-format clones keep the input strides
    outright, and contiguous-format clones under layout ops are re-emitted
    by the canonical reshape/permute chain extraction chooses.

    The input edge is guarded too, transitively (MKT-1365): a clone is a
    snapshot, so when any tensor sharing storage with the cloned tensor --
    the input itself, a view of it, or a sibling view of a shared ancestor
    -- also feeds a non-algebraic consumer, that consumer may mutate (or
    simply observe) the storage the clone copied, and folding the clone to
    the input would re-read whatever storage state the spliced consumer
    lands on. Such clones decline; the direct-sibling cases decline exactly
    as before.
    """
    descriptor = lookup_op(node, modules if node.op == "call_module" else None)
    if descriptor is None or descriptor.name != "clone":
        return False
    if _snapshot_input_tainted(node, modules):
        return True
    for user in node.users:
        if not _is_algebraic_node(user, modules):
            return True
        user_descriptor = lookup_op(
            user, modules if user.op == "call_module" else None
        )
        if (
            user_descriptor is not None
            and user_descriptor.name in _CLONE_CONTRACTION_USERS
        ):
            return True
    return False


def _is_unified_liftable_module(mod: Any) -> bool:
    """Return True when ``mod`` is an eval-mode float module liftable in unified mode."""
    if getattr(mod, "training", False):
        return False
    conv_types: tuple[type[nn.Module], ...] = (
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose2d,
    )
    if type(mod) in conv_types:
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor) or w.device.type == "meta" or not w.is_floating_point():
            return False
        b = getattr(mod, "bias", None)
        if b is not None and (not isinstance(b, torch.Tensor) or b.device.type == "meta" or b.dtype != w.dtype):
            return False
        return True
    if type(mod) in (nn.BatchNorm1d, nn.BatchNorm2d):
        rm = getattr(mod, "running_mean", None)
        rv = getattr(mod, "running_var", None)
        if not isinstance(rm, torch.Tensor) or not isinstance(rv, torch.Tensor):
            return False
        if rm.device.type == "meta" or rv.device.type == "meta" or not rm.is_floating_point():
            return False
        return True
    if type(mod) is nn.LayerNorm:
        w = getattr(mod, "weight", None)
        if w is not None and (not isinstance(w, torch.Tensor) or w.device.type == "meta" or not w.is_floating_point()):
            return False
        return True
    rms_cls = getattr(nn, "RMSNorm", None)
    if rms_cls is not None and type(mod) is rms_cls:
        w = getattr(mod, "weight", None)
        if w is not None and (not isinstance(w, torch.Tensor) or w.device.type == "meta" or not w.is_floating_point()):
            return False
        return True
    return False


def _is_detach_node(node: fx.Node) -> bool:
    if node.kwargs:
        return False
    if node.op == "call_method" and node.target == "detach" and len(node.args) == 1:
        return True
    if node.op == "call_function" and len(node.args) == 1:
        aten_detach = getattr(getattr(torch.ops.aten, "detach", None), "default", None)
        if node.target is torch.detach or (aten_detach is not None and node.target is aten_detach):
            return True
    return False


def _is_algebraic_node(
    node: fx.Node,
    modules: dict[str, nn.Module],
    *,
    unified_mode: bool = False,
    allow_module_lifting: bool = False,
) -> bool:
    """Return True when `node` lifts into a canonical algebraic e-graph op.

    Function/method targets are resolved through the canonical operator
    registry (``markat.ir.ops_registry``); keyword-bearing calls, non-
    Linear modules, and cost-only descriptors (``liftable=False``) stay
    opaque, exactly as before the registry existed. The one extension is the
    documented keyword whitelist in ``_ACCEPTED_KWARGS``: a call may carry
    only the listed argument names, and the lowering pass still validates
    every value before lifting it.
    """
    if node.op == "call_module":
        # Registry-driven exact-type matching mirrors the previous
        # ``type(mod) is nn.Linear`` check: only the linear descriptor lists
        # a module target (exact nn.Linear) and only it is liftable, so the
        # accepted module set is unchanged.
        descriptor = lookup_op(node, modules)
        if descriptor is not None and descriptor.liftable:
            return True
        if unified_mode and allow_module_lifting:
            mod = modules.get(str(node.target))
            return _is_unified_liftable_module(mod)
        return False
    if node.op not in ("call_function", "call_method"):
        return False
    if unified_mode and _is_detach_node(node):
        return True
    descriptor = lookup_op(node)
    if descriptor is not None and descriptor.name in ("relu", "silu"):
        # Kernel-level defaults are interchangeable with their omission for the
        # pointwise activations: ``F.relu``/``F.silu`` traced by torch.fx carry
        # ``inplace=False``. An in-place spelling is rejected because reordering
        # it across a layout op could mutate a shared buffer.
        if not node.kwargs:
            return descriptor.liftable
        return (
            descriptor.liftable
            and set(node.kwargs) == {"inplace"}
            and node.kwargs["inplace"] is False
        )
    if node.kwargs:
        if descriptor is None or not descriptor.liftable:
            return False
        allowed = _ACCEPTED_KWARGS.get(descriptor.name)
        if allowed is None or not set(node.kwargs) <= allowed:
            return False
        # ``alpha`` is validated here, not only at lowering: the gate also
        # decides load-bearing-contiguous consumers, and a scaled add must
        # stay opaque in both roles (MKT-1342). MKT-1348: addmm beta/alpha
        # get the same in-gate validation (the expansion denotes the plain
        # ``input + mat1 @ mat2``); the helper also resolves any positional
        # scales and rejects duplicate positional+keyword spellings.
        if descriptor.name in ("add", "sub"):
            return _alpha_is_one(node.kwargs.get("alpha", 1))
        if descriptor.name == "addmm":
            return _addmm_beta_alpha_is_one(node)
        if descriptor.name == "clone":
            # MKT-1349: only preserve/contiguous memory formats lift; the
            # kind validation also decides load-bearing-contiguous
            # consumers (a declined clone is an opaque consumer there).
            return _clone_memory_format_kind(node) is not None
        if descriptor.name == "select":
            # MKT-1353: no keyword spelling lifts (the helper requires the
            # three-positional literal form), so a keyword-carrying select
            # stays opaque in both gate roles.
            return _select_dim_index(node) is not None
        if descriptor.name == "scaled_dot_product_attention":
            # MKT-1379: keyword-bearing SDPA spellings (the exported
            # ``scale=`` form) lift only under the validated spelling
            # contract; shape/dtype provability is re-checked at lowering.
            return _sdpa_spelling(node) is not None
        if descriptor.name == "layer_norm_functional":
            # MKT-1379: keyword weight/bias/eps spellings under the same
            # validated contract as positional ones.
            return _layer_norm_spelling(node) is not None
        if descriptor.name == "conv1d_functional":
            return _conv_spelling(node, 1) is not None
        if descriptor.name == "conv2d_functional":
            return _conv_spelling(node, 2) is not None
        if descriptor.name == "batch_norm_functional":
            return _batch_norm_spelling(node) is not None
        if descriptor.name == "conv3d_functional":
            return _conv3d_spelling(node) is not None
        if descriptor.name == "conv_transpose2d_functional":
            return _conv_transpose2d_spelling(node) is not None
        return True
    if descriptor is not None and descriptor.name == "addmm":
        # No keywords: positional scales (five-argument form) or the omitted
        # numeric-1 defaults decide, under the same validation.
        return descriptor.liftable and _addmm_beta_alpha_is_one(node)
    if descriptor is not None and descriptor.name == "clone":
        # No keywords: the omitted format is preserve (kind 0); a positional
        # second argument declines.
        return descriptor.liftable and _clone_memory_format_kind(node) is not None
    if descriptor is not None and descriptor.name == "expand":
        return descriptor.liftable and _expand_sizes(node) is not None
    if descriptor is not None and descriptor.name == "select":
        # MKT-1353: literal positional dim/index only; range/concreteness
        # against the concrete input shape is re-validated at lowering.
        return descriptor.liftable and _select_dim_index(node) is not None
    if descriptor is not None and descriptor.name == "scaled_dot_product_attention":
        # MKT-1379: the positional spelling contract (numeric-0 dropout,
        # bool causal/GQA flags, numeric-or-None scale); concrete shape and
        # dtype provability is re-validated at lowering, mirroring select.
        return descriptor.liftable and _sdpa_spelling(node) is not None
    if descriptor is not None and descriptor.name == "layer_norm_functional":
        return descriptor.liftable and _layer_norm_spelling(node) is not None
    if descriptor is not None and descriptor.name == "conv1d_functional":
        return descriptor.liftable and _conv_spelling(node, 1) is not None
    if descriptor is not None and descriptor.name == "conv2d_functional":
        return descriptor.liftable and _conv_spelling(node, 2) is not None
    if descriptor is not None and descriptor.name == "batch_norm_functional":
        return descriptor.liftable and _batch_norm_spelling(node) is not None
    if descriptor is not None and descriptor.name == "conv3d_functional":
        return descriptor.liftable and _conv3d_spelling(node) is not None
    if descriptor is not None and descriptor.name == "conv_transpose2d_functional":
        return descriptor.liftable and _conv_transpose2d_spelling(node) is not None
    # Cost-only descriptors exist so the cost model can classify their
    # targets; the gate keeps them opaque so its accepted set is unchanged.
    return descriptor is not None and descriptor.liftable


BindingKey = tuple[tuple[str, int], ...]


def _binding_key(bindings: dict[str, int]) -> BindingKey:
    return tuple(sorted((str(name), int(value)) for name, value in bindings.items()))


def _collect_dim_bounds(gm: fx.GraphModule) -> dict[str, tuple[int | None, int, int | None]]:
    """Merge symbol intervals from graph-level and node-level metadata."""
    merged: dict[str, tuple[int | None, int, int | None]] = {}

    def _absorb(source: Any) -> None:
        if not isinstance(source, dict):
            return
        bounds = source.get("markat_dim_bounds")
        if not bounds:
            return
        for name, (lo, typical, hi) in bounds.items():
            previous = merged.get(name)
            if previous is None:
                merged[name] = (lo, typical, hi)
                continue
            merged[name] = (
                None if previous[0] is None or lo is None else min(previous[0], lo),
                previous[1],
                None if previous[2] is None or hi is None else max(previous[2], hi),
            )

    _absorb(getattr(gm, "meta", None))
    for node in gm.graph.nodes:
        _absorb(node.meta)
    return merged


def _sample_bindings(
    bounds: DimBounds, cap: int = 64
) -> list[tuple[BindingKey, dict[str, int]]]:
    """Enumerate evaluation points: typical plus min/max corners within a cap.

    Unbounded endpoints are not sampled. When the full Cartesian product exceeds
    ``cap`` (for example with more than three bounded symbols), the fallback is
    the all-typical baseline plus one-symbol-at-a-time endpoint deviations.
    """
    names = list(bounds)
    if not names:
        return [((), {})]

    values: dict[str, list[int]] = {}
    for name, (lo, typical, hi) in bounds.items():
        options = [max(int(typical), 1)]
        for edge in (lo, hi):
            if edge is None:
                continue
            candidate = max(int(edge), 1)
            if candidate not in options:
                options.append(candidate)
        values[name] = options

    product = 1
    for options in values.values():
        product *= len(options)

    samples: list[tuple[BindingKey, dict[str, int]]] = []
    if product <= cap:
        for combo in itertools.product(*(values[name] for name in names)):
            sample = dict(zip(names, combo))
            samples.append((_binding_key(sample), sample))
    else:
        typical = {name: values[name][0] for name in names}
        samples.append((_binding_key(typical), dict(typical)))
        for name in names:
            for value in values[name][1:]:
                sample = dict(typical)
                sample[name] = value
                samples.append((_binding_key(sample), sample))

    seen: set[BindingKey] = set()
    unique: list[tuple[BindingKey, dict[str, int]]] = []
    for key, sample in samples:
        if key not in seen:
            seen.add(key)
            unique.append((key, sample))
    return unique


def _sample_binding_keys(bounds: DimBounds, cap: int = 64) -> list[BindingKey]:
    return [key for key, _ in _sample_bindings(bounds, cap)]


def _fixed_selection_cost(
    selection: dict[int, tuple[float, ENode]],
    sink_classes: Iterable[int],
    cost_fn: Callable[[ENode, EGraphEngine], float],
    eg: EGraphEngine,
    *,
    scope_owners: bool = False,
) -> float:
    """Price a fixed `extract_best` selection under an arbitrary binding.

    The selection is never re-extracted: each selected e-node is evaluated with
    ``cost_fn`` and every reachable e-class is counted once. This is the cost of
    the artifact that would actually be spliced, not the endpoint-optimal
    alternative that happens to be equivalent.

    Each materialised e-class is paid exactly once even when several parents
    reference it, because the splicer emits one FX node per e-class (MKT-203).
    The previous implementation summed the memoised subtree cost once per parent
    edge, which priced a shared sub-expression several times and could reject a
    rewrite whose emitted artifact was actually cheaper.
    """
    visited: set[int] = set()
    reachable: list[tuple[int, ENode]] = []
    stack = [eg.find(cid) for cid in sink_classes]
    while stack:
        root = stack.pop()
        if root in visited:
            continue
        visited.add(root)
        entry = selection.get(root)
        if entry is None:
            continue
        _, enode = entry
        reachable.append((root, enode))
        stack.extend(eg.find(arg) for arg in enode.args)

    set_summaries = getattr(cost_fn, "_set_selection_summaries", None) if scope_owners else None
    if set_summaries is not None:
        sel_owner_sets: dict[int, set[int]] = {}
        for root, enode in reachable:
            for arg in enode.args:
                sel_owner_sets.setdefault(eg.find(arg), set()).add(root)
        sel_owners: dict[int, int] = {cid: len(s) for cid, s in sel_owner_sets.items()}
        set_summaries(sel_owners)
    try:
        return sum(float(cost_fn(enode, eg)) for _, enode in reachable)
    finally:
        if set_summaries is not None:
            set_summaries(None)


def _rewrite_is_cost_monotone(
    pre_cost: dict[BindingKey, float],
    post_cost: dict[BindingKey, float],
    bounds: DimBounds,
    pre_size: tuple[int, ...] | None = None,
    post_size: tuple[int, ...] | None = None,
) -> bool:
    """Accept a strict typical improvement, or a size-tie improvement.

    The legacy predicate is unchanged when no sizes are supplied: a strict
    typical work-cost improvement (by more than ``1e-9``) with no sampled
    endpoint regression. When both sizes are supplied (MKT-1376), a work
    cost that ties at the typical binding (within ``1e-9``) and regresses
    at no sampled endpoint also accepts iff the deterministic size tuple
    ``(materialised e-node count, FX call-node count,
    parameter/activation bytes)`` strictly improves lexicographically.
    Equal cost AND equal size stays declined, so a tie can never churn
    the graph; a worse work cost never accepts on size alone.
    """
    typical_key = _binding_key(bindings_from_bounds(bounds, "typical"))
    if typical_key not in pre_cost or typical_key not in post_cost:
        return False
    for key in _sample_binding_keys(bounds):
        if (
            key in pre_cost
            and key in post_cost
            and post_cost[key] > pre_cost[key] + 1e-9
        ):
            return False
    if post_cost[typical_key] < pre_cost[typical_key] - 1e-9:
        return True
    if pre_size is None or post_size is None:
        return False
    # The endpoint loop above already bounds the typical gap to 1e-9 (the
    # typical sample is always sampled), and the strict check failed, so
    # the typical work costs tie here.
    return tuple(post_size) < tuple(pre_size)


def _selection_size(
    selection: dict[int, tuple[float, ENode]],
    root_classes: Iterable[int],
    eg: EGraphEngine,
    bindings: DimBindings | None,
) -> tuple[int, int]:
    """Deterministic size of one extracted selection (MKT-1376).

    Returns ``(node_count, bytes)`` over the single-payment closure of the
    roots: ``node_count`` is the number of materialised e-classes whose
    selected e-node is not a ``leaf``/``scalar`` (a ``layout`` e-node counts
    once, however many realised steps it emits), and ``bytes`` sums
    ``numel(shape) * dtype_bytes`` from class metadata over every
    materialised class -- parameters (constant leaves) and activations --
    resolving symbolic extents at *bindings* and counting a class with an
    unknown shape as zero bytes. Both engines read the same class metadata,
    so the tuple is engine-identical.
    """
    resolved = {str(name): int(value) for name, value in (bindings or {}).items()}
    visited: set[int] = set()
    stack = [eg.find(cid) for cid in root_classes]
    node_count = 0
    total_bytes = 0
    while stack:
        cid = stack.pop()
        if cid in visited:
            continue
        visited.add(cid)
        entry = selection.get(cid)
        if entry is None:
            continue
        _, enode = entry
        if enode.op not in ("leaf", "scalar"):
            node_count += 1
        meta = eg.classes[cid].meta
        if meta.shape is not None:
            total_bytes += _numel_from_shape(
                meta.shape, bindings=resolved
            ) * _dtype_bytes(meta.dtype)
        stack.extend(eg.find(arg) for arg in enode.args)
    return (node_count, total_bytes)


def _nested_input_nodes(value: Any) -> list[fx.Node]:
    """Every FX node nested in *value* (args/kwargs shapes), in walk order."""
    found: list[fx.Node] = []
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, fx.Node):
            found.append(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (tuple, list)):
            stack.extend(item)
    return found


def _algebraic_islands(
    eg: Any,
    fx_to_cid: dict[fx.Node, int],
    algebraic_nodes: set[fx.Node],
    sink_nodes: list[fx.Node],
    ordered_nodes: list[fx.Node],
) -> list[tuple[list[fx.Node], list[fx.Node]]]:
    """Decompose lifted algebraic nodes into connected islands (MKT-1376).

    Two lifted nodes share an island when they meet through algebraic ops:
    a direct FX data edge between them, the same lifted e-class, or e-class
    connectivity through internal (non-leaf/scalar) e-nodes. Non-lifted ops
    -- including constants and placeholders, which are leaves -- are
    separators, so islands sharing a weight or an input stay separate.
    Returns ``(members, sinks)`` per island, members and islands in graph
    order (never set/hash order), so the decomposition is deterministic on
    both engines.
    """
    topo = {node: index for index, node in enumerate(ordered_nodes)}
    members = sorted(algebraic_nodes, key=lambda node: topo[node])
    member_set = set(members)
    parent: dict[fx.Node, fx.Node] = {node: node for node in members}

    def find(node: fx.Node) -> fx.Node:
        root = node
        while parent[root] is not root:
            root = parent[root]
        current = node
        while parent[current] is not root:
            parent[current], current = root, parent[current]
        return root

    def union(left: fx.Node, right: fx.Node) -> None:
        left_root, right_root = find(left), find(right)
        if left_root is right_root:
            return
        if topo[right_root] < topo[left_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root

    # Same lifted e-class (hashconsed duplicates, single-operand lowerings
    # that return their operand's class).
    by_root: dict[int, fx.Node] = {}
    for node in members:
        root = eg.find(fx_to_cid[node])
        if root in by_root:
            union(node, by_root[root])
        else:
            by_root[root] = node

    # E-class connectivity through internal e-nodes only: leaf/scalar
    # classes are terminals and never join two islands.
    closure: set[int] = set()
    stack = [eg.find(fx_to_cid[node]) for node in members]
    while stack:
        cid = stack.pop()
        if cid in closure:
            continue
        closure.add(cid)
        for enode in eg.classes[cid].nodes:
            stack.extend(eg.find(arg) for arg in enode.args)
    internal = {
        cid
        for cid in closure
        if any(enode.op not in ("leaf", "scalar") for enode in eg.classes[cid].nodes)
    }
    class_parent: dict[int, int] = {cid: cid for cid in internal}

    def class_find(cid: int) -> int:
        root = cid
        while class_parent[root] != root:
            root = class_parent[root]
        current = cid
        while class_parent[current] != root:
            class_parent[current], current = root, class_parent[current]
        return root

    # Ascending class-id order (MKT-1393): the union rule below keeps the
    # minimum root regardless of visit order, and iterating the set sorted
    # makes that independence explicit instead of incidental.
    for cid in sorted(internal):
        for enode in eg.classes[cid].nodes:
            for arg in enode.args:
                arg_root = eg.find(arg)
                if arg_root in internal:
                    left_root, right_root = class_find(cid), class_find(arg_root)
                    if left_root != right_root:
                        class_parent[max(left_root, right_root)] = min(
                            left_root, right_root
                        )
    by_component: dict[int, fx.Node] = {}
    for node in members:
        root = eg.find(fx_to_cid[node])
        if root not in internal:
            continue
        component = class_find(root)
        if component in by_component:
            union(node, by_component[component])
        else:
            by_component[component] = node

    # Direct FX data edges between lifted nodes (covers leaf-rooted lifts
    # whose class carries no internal connectivity).
    for node in members:
        for dependency in _nested_input_nodes((node.args, node.kwargs)):
            if dependency in member_set:
                union(node, dependency)

    groups: dict[fx.Node, list[fx.Node]] = {}
    for node in members:
        groups.setdefault(find(node), []).append(node)
    sink_set = set(sink_nodes)
    islands: list[tuple[list[fx.Node], list[fx.Node]]] = []
    for group in groups.values():
        group_sorted = sorted(group, key=lambda node: topo[node])
        islands.append(
            (group_sorted, [node for node in group_sorted if node in sink_set])
        )
    islands.sort(key=lambda island: topo[island[0][0]])
    return islands


def _adjacent_island_clusters(
    islands: list[tuple[list[fx.Node], list[fx.Node]]],
    algebraic_nodes: set[fx.Node],
) -> list[list[int]]:
    """Group island indices into separator-adjacent clusters (MKT-1388).

    Two islands are adjacent when a sink of one reaches a member of the
    other through a path whose intermediate nodes are all non-algebraic
    separators (the FX producer/consumer chain across a non-lifted op,
    e.g. a LayerNorm module between two algebraic fragments). The
    clusters are the transitive closure of that adjacency, so a chain of
    alternating islands and separators forms one cluster regardless of
    how many islands the chain contains.

    The walk is forward-only from each sink through ``users`` with a
    per-sink seen set, so a shared separator (two sinks feeding one
    consumer that feeds a third island) unions all three without
    revisiting nodes, and any accidental cycle in a hand-built graph
    terminates instead of looping. Algebraic nodes block the walk:
    reaching a member of the same island is a no-op and reaching a
    member of another island by a direct algebraic edge cannot happen
    (``_algebraic_islands`` would have unioned them), so the blocker
    only stops paths through sink-free algebraic fragments.

    Returns clusters as ascending island-index lists ordered by their
    first index, so the grouping is deterministic in graph order.
    Islands are never mutated and their member lists stay disjoint
    (the partition ``_algebraic_islands`` produced), so clustering
    cannot alias or double-count a member.
    """
    member_owner: dict[fx.Node, int] = {}
    for index, (members, _sinks) in enumerate(islands):
        for node in members:
            member_owner[node] = index
    parent = list(range(len(islands)))

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        current = index
        while parent[current] != root:
            parent[current], current = root, parent[current]
        return root

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        if right_root < left_root:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root

    for index, (_members, sinks) in enumerate(islands):
        for sink in sinks:
            seen: set[fx.Node] = set()
            stack = list(sink.users)
            while stack:
                user = stack.pop()
                if user in seen:
                    continue
                seen.add(user)
                owner = member_owner.get(user)
                if owner is not None:
                    if owner != index:
                        union(index, owner)
                    continue
                if user in algebraic_nodes:
                    continue
                stack.extend(user.users)
    groups: dict[int, list[int]] = {}
    for index in range(len(islands)):
        groups.setdefault(find(index), []).append(index)
    return [groups[root] for root in sorted(groups, key=lambda root: groups[root][0])]


def _copy_island_egraph(eg: Any, root_classes: list[int]) -> tuple[Any, dict[int, int]]:
    """Copy the sink closure of *root_classes* into a fresh e-graph.

    Pre-saturation classes hold exactly one e-node (``add`` hashconses
    duplicates onto the existing class and classes only gain nodes through
    merges, which have not run yet), so the copy re-adds that one node per
    class in dependency (post-)order with a copy of its metadata. Returns
    the new graph and a map from whole-graph root class to island class.
    The same engine backs both graphs, so saturation and extraction keep
    engine parity.
    """
    order: list[int] = []
    visited: set[int] = set()
    for root in root_classes:
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            cid, expanded = stack.pop()
            if expanded:
                order.append(cid)
                continue
            if cid in visited:
                continue
            visited.add(cid)
            stack.append((cid, True))
            enode = next(iter(eg.classes[cid].nodes))
            for arg in reversed(enode.args):
                arg_root = eg.find(arg)
                if arg_root not in visited:
                    stack.append((arg_root, False))
    island_eg = make_egraph()
    mapping: dict[int, int] = {}
    for cid in order:
        enode = next(iter(eg.classes[cid].nodes))
        new_args = tuple(mapping[eg.find(arg)] for arg in enode.args)
        mapping[cid] = island_eg.add(
            ENode(enode.op, new_args, enode.attrs),
            copy.copy(eg.classes[cid].meta),
        )
    return island_eg, mapping


def _island_pre_fx_count(gm: fx.GraphModule, members: list[fx.Node]) -> int:
    """FX call nodes attributable to an island's pre-lift form (MKT-1376).

    The island members plus every call node outside the island whose users
    are exclusively island members or other exclusive producers (the
    ``size()`` producer feeding only a lifted transpose is the canonical
    case): splicing the island away kills exactly those producers, so they
    count toward the pre size a tie acceptance has to beat.
    """
    member_set = set(members)
    ancestors: set[fx.Node] = set()
    stack: list[fx.Node] = []
    for member in members:
        stack.extend(_nested_input_nodes((member.args, member.kwargs)))
    while stack:
        node = stack.pop()
        if node in member_set or node in ancestors:
            continue
        ancestors.add(node)
        stack.extend(_nested_input_nodes((node.args, node.kwargs)))
    topo = {node: index for index, node in enumerate(gm.graph.nodes)}
    exclusive: set[fx.Node] = set()
    for node in sorted(ancestors, key=lambda ancestor: -topo[ancestor]):
        users = set(node.users)
        if users and users <= (member_set | exclusive):
            exclusive.add(node)
    call_ops = ("call_function", "call_method", "call_module")
    return sum(1 for node in members if node.op in call_ops) + sum(
        1 for node in exclusive if node.op in call_ops
    )


def _emitted_node_count(
    selection: dict[int, tuple[float, ENode]],
    root_classes: Iterable[int],
    eg: EGraphEngine,
) -> int:
    """FX call nodes a selection emits, mirroring the splicer (MKT-1376).

    One per materialised non-leaf/scalar class, except a ``layout`` class
    emits one node per realised step and a single-use ``cat`` class whose
    sole parent is a same-dim ``cat`` is coalesced into that parent's
    single emitted node (the splicer's flattening).
    """
    uses: dict[int, int] = {}
    parents: dict[int, list[int]] = {}
    visited: set[int] = set()
    stack: list[int] = []
    for root in root_classes:
        root_id = eg.find(root)
        uses[root_id] = uses.get(root_id, 0) + 1
        stack.append(root_id)
    closure: list[int] = []
    while stack:
        cid = stack.pop()
        if cid in visited:
            continue
        visited.add(cid)
        entry = selection.get(cid)
        if entry is None:
            continue
        closure.append(cid)
        _, enode = entry
        for arg in enode.args:
            arg_id = eg.find(arg)
            uses[arg_id] = uses.get(arg_id, 0) + 1
            parents.setdefault(arg_id, []).append(cid)
            stack.append(arg_id)
    count = 0
    for cid in closure:
        _, enode = selection[cid]
        if enode.op in ("leaf", "scalar"):
            continue
        if enode.op == "layout":
            layout = Layout.from_attrs(enode.attrs)
            count += len(_layout_steps(layout)) if layout is not None else 1
            continue
        if enode.op == "cat":
            parent_classes = parents.get(cid, [])
            if uses.get(cid, 0) == 1 and len(parent_classes) == 1:
                _, parent_enode = selection[parent_classes[0]]
                if (
                    parent_enode.op == "cat"
                    and parent_enode.attrs
                    and enode.attrs
                    and parent_enode.attrs[0] == enode.attrs[0]
                ):
                    continue
        count += 1
    return count


def _sink_conflict_reason(
    eg: EGraphEngine,
    selection: dict[int, tuple[float, ENode]],
    root: int,
) -> str | None:
    """First dtype lattice conflict reason in an extracted subtree (MKT-1381).

    Walks *selection* (a class-to-chosen-e-node extraction) from *root*
    with a seen set, so a shared class reached through two parents is
    visited once and the first reason encountered in stack order is
    returned -- the splicer's decline walk, shared with the island
    driver so both paths name the same conflict. Shape-only conflicts
    return ``None`` (``dtype_conflict`` gates the decline; see
    ``ClassMeta.conflict``), and a class absent from *selection*
    contributes nothing, mirroring ``_selection_size``: the walk stays
    silent rather than guessing past the extracted form.
    """
    stack = [root]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        meta = eg.classes[cur].meta
        if meta.dtype_conflict:
            return meta.conflict
        entry = selection.get(cur)
        if entry is None:
            continue
        _, node_ = entry
        stack.extend(eg.find(arg) for arg in node_.args)
    return None


def _reachable_call_count(gm: fx.GraphModule) -> int:
    """Call-op count reachable from the graph output (dead nodes excluded)."""
    output = next(node for node in gm.graph.nodes if node.op == "output")
    seen: set[fx.Node] = set()
    stack = [output]
    count = 0
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op in ("call_function", "call_method", "call_module"):
            count += 1
        stack.extend(_nested_input_nodes((node.args, node.kwargs)))
    return count


def _erase_dead_impure_whole_block_nodes(gm: fx.GraphModule) -> None:
    """Erase spliced-away whole-block originals FX DCE cannot remove (MKT-1379).

    ``torch.fx`` marks the ATen SDPA overload impure (its schema carries
    ``dropout_p``), so ``eliminate_dead_code`` never erases an original aten
    SDPA node a splice replaced, and the node's producer chain (reshape /
    transpose / getitem feeding q/k/v) stays alive through it as dead graph
    weight: on the real SmolVLA scene each orphaned SDPA stranded ~19
    producer nodes (12 blocks in the residual island alone). The F.* and
    LayerNorm spellings are pure and DCE handles them. Erase every
    unreachable, userless, impure whole-block node explicitly, then let DCE
    cascade the producers it was rooting.
    """
    output = next(node for node in gm.graph.nodes if node.op == "output")
    reachable: set[fx.Node] = set()
    stack = [output]
    while stack:
        current = stack.pop()
        if current in reachable:
            continue
        reachable.add(current)
        stack.extend(_nested_input_nodes((current.args, current.kwargs)))
    # Reverse-topological sweep: downstream dead nodes erase first, so an
    # impure SDPA original is userless by the time the sweep reaches it and
    # its producer chain erases behind it in the same pass. Impure nodes
    # that are not whole-block originals (the export ``_assert_*`` checks)
    # keep the baseline semantics and are never erased here; a whole-block
    # node still having such a user is skipped conservatively.
    erased = False
    for node in reversed(list(gm.graph.nodes)):
        if node in reachable or node.users:
            continue
        if node.is_impure() and not _is_whole_block_node(node):
            continue
        gm.graph.erase_node(node)
        erased = True
    if erased:
        gm.graph.eliminate_dead_code()


def _layout_steps(layout: Layout) -> list[tuple[Any, ...]]:
    """Concrete ``reshape``/``permute`` steps that materialise a slot layout.

    The canonical value stores a permuted mixed-radix block sequence; the FX
    form is at most ``reshape`` to the block extents in root-axis order,
    ``permute`` the blocks into iteration order, and ``reshape`` to the target
    extents. Unit root axes participate as size-one axes so a batch of one does
    not force a redundant leading reshape, and steps that would be no-ops are
    omitted.
    """
    blocks = list(layout.blocks)
    base_entries: list[int | None] = []
    for base in range(len(layout.base_shape)):
        indices = [index for index, block in enumerate(blocks) if block.base == base]
        if indices:
            base_entries.extend(indices)
        else:
            base_entries.append(None)
    base_sizes = tuple(
        1 if index is None else blocks[index].extent for index in base_entries
    )

    iteration_entries: list[int | None] = []
    position = 0
    for count in layout.groups:
        if count == 0:
            iteration_entries.append(None)
        else:
            for _ in range(count):
                iteration_entries.append(position)
                position += 1
    iteration_sizes = tuple(
        1 if index is None else blocks[index].extent for index in iteration_entries
    )

    steps: list[tuple[Any, ...]] = []
    if len(iteration_entries) == len(base_entries):
        current = tuple(layout.base_shape)
        if base_sizes != tuple(layout.base_shape):
            steps.append(("reshape", base_sizes))
            current = base_sizes
        units = [index for index, entry in enumerate(base_entries) if entry is None]
        filled: list[int] = []
        unit_cursor = 0
        for entry in iteration_entries:
            if entry is None:
                filled.append(units[unit_cursor])
                unit_cursor += 1
            else:
                filled.append(base_entries.index(entry))
        permutation = tuple(filled)
        if permutation != tuple(range(len(permutation))):
            steps.append(("permute", permutation))
            current = iteration_sizes
        if tuple(layout.shape) != current:
            steps.append(("reshape", tuple(layout.shape)))
    else:
        # A unit axis exists on only one side (an unsqueeze or squeeze). The
        # block-only decomposition drops the root's unit axes and the final
        # reshape re-inserts the output's.
        base_order = sorted(
            (index for index, block in enumerate(blocks)),
            key=lambda index: (blocks[index].base, index),
        )
        block_base_sizes = tuple(blocks[index].extent for index in base_order)
        position = {index: rank for rank, index in enumerate(base_order)}
        permutation = tuple(position[index] for index in range(len(blocks)))
        current = tuple(layout.base_shape)
        if block_base_sizes != current:
            steps.append(("reshape", block_base_sizes))
            current = block_base_sizes
        if permutation != tuple(range(len(permutation))):
            steps.append(("permute", permutation))
            current = tuple(block.extent for block in blocks)
        if tuple(layout.shape) != current:
            steps.append(("reshape", tuple(layout.shape)))
    return steps


def _layout_has_symbolic_steps(layout: Layout) -> bool:
    """Whether any materialisation step of ``layout`` carries a symbolic extent."""
    return any(
        isinstance(dim, SymDim)
        for step in _layout_steps(layout)
        if step[0] == "reshape"
        for dim in step[1]
    )


def _symbolic_dim_sources(layout: Layout) -> dict[str, tuple[int, int]]:
    """Map each isolable symbol in ``layout.base_shape`` to ``(axis, coeff)``.

    A base axis whose canonical extent is ``coeff * symbol`` (exponent 1)
    determines ``symbol == root.size(axis) // coeff`` at runtime. Entangled
    multi-symbol base axes (e.g. ``B*S``) cannot isolate individual symbols.
    """
    sources: dict[str, tuple[int, int]] = {}
    for axis, dim in enumerate(layout.base_shape):
        if isinstance(dim, SymDim) and len(dim.factors) == 1 and dim.factors[0][1] == 1:
            name = dim.factors[0][0]
            if name not in sources:
                sources[name] = (axis, dim.coeff)
    return sources


def _can_materialize_layout(layout: Layout) -> bool:
    """Whether every symbolic reshape extent in ``layout`` resolves from ``base_shape``."""
    if not _layout_has_symbolic_steps(layout):
        return True
    sources = _symbolic_dim_sources(layout)
    for step in _layout_steps(layout):
        if step[0] != "reshape":
            continue
        for dim in step[1]:
            if isinstance(dim, SymDim) and any(
                name not in sources for name, _exp in dim.factors
            ):
                return False
    return True


def _emit_symbolic_reshape_dims(
    gm: fx.GraphModule,
    root_val: fx.Node,
    layout: Layout,
    target_shape: tuple[Any, ...],
    size_cache: dict[int, fx.Node],
    cursor: fx.Node,
) -> tuple[tuple[Any, ...], fx.Node]:
    """Resolve ``target_shape`` extents to FX ints/nodes relative to ``root_val``."""
    if not any(isinstance(dim, SymDim) for dim in target_shape):
        return target_shape, cursor
    sources = _symbolic_dim_sources(layout)
    resolved: list[Any] = []
    for dim in target_shape:
        if not isinstance(dim, SymDim):
            resolved.append(dim)
            continue
        term_node: fx.Node | None = None
        for name, exp in dim.factors:
            axis, base_coeff = sources[name]
            base_size = size_cache.get(axis)
            if base_size is None:
                with gm.graph.inserting_after(cursor):
                    base_size = gm.graph.call_method("size", (root_val, axis))
                cursor = base_size
                size_cache[axis] = base_size
            if base_coeff != 1:
                with gm.graph.inserting_after(cursor):
                    sym_val = gm.graph.call_function(
                        operator.floordiv, (base_size, base_coeff)
                    )
                cursor = sym_val
            else:
                sym_val = base_size
            for _ in range(exp):
                if term_node is None:
                    term_node = sym_val
                else:
                    with gm.graph.inserting_after(cursor):
                        term_node = gm.graph.call_function(
                            operator.mul, (term_node, sym_val)
                        )
                    cursor = term_node
        if dim.coeff != 1:
            with gm.graph.inserting_after(cursor):
                term_node = gm.graph.call_function(operator.mul, (dim.coeff, term_node))
            cursor = term_node
        resolved.append(term_node)
    return tuple(resolved), cursor


#: Emitted-dtype markers for literal scalar classes (MKT-1368): an int
#: literal operand is a *weak int* and a float literal a *weak float* in
#: torch's promotion rules, so neither carries a tensor dtype of its own.
_WEAK_INT = "weak_int"
_WEAK_FLOAT = "weak_float"

#: Operand shapes above this numel probe as 0-dim instead (the probe only
#: reads result dtypes; an oversized dummy would waste allocation).
_PROBE_MAX_NUMEL = 1_000_000

_BINARY_EMITTED_OPS: dict[str, Callable[..., Any]] = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}
_UNARY_EMITTED_OPS: dict[str, Callable[..., Any]] = {
    "neg": operator.neg,
    "relu": torch.relu,
    "gelu": F.gelu,
    "silu": F.silu,
    "sigmoid": torch.sigmoid,
}


def _probe_dummy(dtype: Any, shape: Any) -> torch.Tensor:
    """Tiny CPU tensor of *dtype* at the operand's concrete shape (or 0-dim)."""
    concrete = concrete_shape(shape)
    if concrete is not None:
        numel = 1
        for extent in concrete:
            numel *= extent
            if numel > _PROBE_MAX_NUMEL:
                concrete = ()
                break
    return torch.empty(concrete or (), dtype=dtype)


def _emitted_dtype(
    enode: ENode, child_dtypes: list[Any], child_shapes: list[Any]
) -> Any | None:
    """Runtime dtype of the FX form *enode* would emit (MKT-1368).

    The dtype is *probed*: tiny dummy tensors (and Python literals for
    weak scalar operands, selected by the ``_WEAK_INT``/``_WEAK_FLOAT``
    markers) are run through the same torch call splice would emit, so
    the running torch version's own promotion rules decide -- including
    the weak-float-promotes-integral rule behind #316. Returns a
    ``torch.dtype``, a weak marker, or ``None`` when the dtype is
    unknowable (unknown operand dtype, unknown op, or the probe call
    itself refuses, e.g. ``gelu`` over an integral tensor); ``None``
    never declines.
    """
    if enode.op in ("layout", "detach", "rms_norm") or is_symbolic_weight_op(enode.op):
        return child_dtypes[0] if child_dtypes else None
    if enode.op in ("scalar", "const"):
        if not enode.attrs:
            return None
        value = enode.attrs[0]
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return _WEAK_INT
        if isinstance(value, float):
            return _WEAK_FLOAT
        return None
    if any(dtype is None for dtype in child_dtypes):
        return None
    args: list[Any] = []
    for dtype, shape in zip(child_dtypes, child_shapes):
        if dtype == _WEAK_INT:
            args.append(1)
        elif dtype == _WEAK_FLOAT:
            args.append(1.0)
        else:
            args.append(_probe_dummy(dtype, shape))
    attrs = enode.attrs
    try:
        with torch.no_grad():
            if enode.op in _BINARY_EMITTED_OPS:
                result = _BINARY_EMITTED_OPS[enode.op](args[0], args[1])
            elif enode.op in _UNARY_EMITTED_OPS:
                result = _UNARY_EMITTED_OPS[enode.op](args[0])
            elif enode.op == "matmul":
                result = torch.matmul(args[0], args[1])
            elif enode.op == "linear":
                result = F.linear(*args)
            elif enode.op == "cat":
                result = torch.cat(args, attrs[0])
            elif enode.op == "slice":
                result = torch.narrow(args[0], attrs[0], attrs[1], attrs[2] - attrs[1])
            elif enode.op == "conv1d":
                result = F.conv1d(
                    *args,
                    stride=(attrs[0],),
                    padding=(attrs[1],),
                    dilation=(attrs[2],),
                    groups=attrs[3],
                )
            elif enode.op == "conv2d":
                result = F.conv2d(
                    *args,
                    stride=(attrs[0], attrs[1]),
                    padding=(attrs[2], attrs[3]),
                    dilation=(attrs[4], attrs[5]),
                    groups=attrs[6],
                )
            elif enode.op == "conv3d":
                result = F.conv3d(
                    *args,
                    stride=tuple(attrs[0:3]),
                    padding=tuple(attrs[3:6]),
                    dilation=tuple(attrs[6:9]),
                    groups=attrs[9],
                )
            elif enode.op == "conv_transpose2d":
                result = F.conv_transpose2d(
                    *args,
                    stride=tuple(attrs[0:2]),
                    padding=tuple(attrs[2:4]),
                    output_padding=tuple(attrs[4:6]),
                    groups=attrs[6],
                    dilation=tuple(attrs[7:9]),
                )
            elif enode.op == "transpose":
                result = torch.transpose(args[0], attrs[0], attrs[1])
            elif enode.op == "permute":
                result = torch.permute(args[0], attrs[0])
            elif enode.op == "reshape":
                result = torch.reshape(args[0], attrs[0])
            elif enode.op == "flatten":
                result = torch.flatten(args[0], attrs[0], attrs[1])
            elif enode.op == "unsqueeze":
                result = torch.unsqueeze(args[0], attrs[0])
            elif enode.op == "squeeze":
                result = torch.squeeze(args[0], *attrs)
            elif enode.op == "unflatten":
                result = torch.unflatten(args[0], attrs[0], attrs[1])
            elif enode.op == "contiguous":
                result = args[0].contiguous()
            elif enode.op == "clone":
                fmt = torch.contiguous_format if attrs and attrs[0] == 1 else torch.preserve_format
                result = torch.clone(args[0], memory_format=fmt)
            elif enode.op == "expand":
                sizes = (
                    tuple(attrs[0])
                    if attrs and isinstance(attrs[0], (tuple, list))
                    else tuple(attrs)
                )
                result = args[0].expand(*sizes)
            elif enode.op == "select":
                result = torch.select(args[0], attrs[0], attrs[1])
            elif enode.op == "sdpa":
                # MKT-1379: probe the exact call splice emits (dropout is
                # the declined-zero spelling, so it never probes stochastic).
                sdpa_kwargs: dict[str, Any] = {
                    "dropout_p": 0.0,
                    "is_causal": bool(attrs[0]) if attrs else False,
                }
                if attrs and attrs[1]:
                    sdpa_kwargs["scale"] = attrs[2]
                if len(args) >= 2 and _sdpa_needs_enable_gqa(args[0].shape, args[1].shape):
                    sdpa_kwargs["enable_gqa"] = True
                result = F.scaled_dot_product_attention(*args, **sdpa_kwargs)
            elif enode.op == "sdpa_bshd":
                sdpa_kwargs = {
                    "dropout_p": 0.0,
                    "is_causal": bool(attrs[0]) if attrs else False,
                }
                if attrs and attrs[1]:
                    sdpa_kwargs["scale"] = attrs[2]
                q_bh = args[0].transpose(1, 2)
                k_bh = args[1].transpose(1, 2)
                v_bh = args[2].transpose(1, 2)
                if q_bh.shape[1] != k_bh.shape[1]:
                    sdpa_kwargs["enable_gqa"] = True
                rest = (args[3],) if len(args) > 3 else ()
                result = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, *rest, **sdpa_kwargs).transpose(1, 2)
            elif enode.op == "layer_norm":
                result = torch.ops.aten.layer_norm.default(
                    args[0],
                    list(attrs[0]),
                    args[1] if len(args) > 1 else None,
                    args[2] if len(args) > 2 else None,
                    float(attrs[1]),
                    bool(attrs[2]),
                )
            elif enode.op == "batch_norm":
                opt_iter = iter(args[1:])
                bn_opts = [
                    next(opt_iter) if flag else None
                    for flag in attrs[3:7]
                ]
                result = torch.ops.aten.batch_norm.default(
                    args[0],
                    bn_opts[0],
                    bn_opts[1],
                    bn_opts[2],
                    bn_opts[3],
                    False,
                    float(attrs[0]),
                    float(attrs[1]),
                    bool(attrs[2]),
                )
            else:
                return None
    except Exception:
        return None
    if isinstance(result, torch.Tensor):
        return result.dtype
    if isinstance(result, bool):
        return None
    if isinstance(result, int):
        return _WEAK_INT
    if isinstance(result, float):
        return _WEAK_FLOAT
    return None


def _normalize_emitted_dtype(dtype: Any) -> torch.dtype | None:
    """Map an emitted/class dtype to a comparable ``torch.dtype`` (MKT-1368).

    Weak markers normalize to the dtypes a literal-only splice
    materialises (int64 / float32); Rust-mirror dtype strings
    (``"torch.int64"``) resolve through ``torch``. Anything else is
    unknowable and returns ``None`` (the guard stays silent).
    """
    if dtype == _WEAK_INT:
        return torch.int64
    if dtype == _WEAK_FLOAT:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        candidate = getattr(torch, dtype.removeprefix("torch."), None)
        return candidate if isinstance(candidate, torch.dtype) else None
    return None


class CostVec(NamedTuple):
    """5-axis deterministic structural cost vector (MKT-1807)."""

    flops: float
    mem_bytes: float
    op_launches: float
    layout_copies: float
    peak_live_bytes: float

    def dominates(self, other: CostVec) -> bool:
        """Return True iff every axis is <= and at least one is < (False on NaN)."""
        if any(math.isnan(v) for v in self) or any(math.isnan(v) for v in other):
            return False
        return all(a <= b for a, b in zip(self, other)) and any(
            a < b for a, b in zip(self, other)
        )

    def combine_dag(self, node: CostVec) -> CostVec:
        """Accumulate a node's cost into a DAG-level cost vector."""
        return CostVec(
            flops=self.flops + node.flops,
            mem_bytes=self.mem_bytes + node.mem_bytes,
            op_launches=self.op_launches + node.op_launches,
            layout_copies=self.layout_copies + node.layout_copies,
            peak_live_bytes=max(self.peak_live_bytes, node.peak_live_bytes),
        )

    def to_scalar(self, work_scale: float, op_tiebreak: float) -> float:
        """Project to the legacy scalar work-unit cost."""
        return (self.flops + self.mem_bytes) * work_scale + op_tiebreak


def _make_enode_cost_inner(
    cost_model: RooflineCostModel,
    bindings: DimBindings | None = None,
    target_profile: TargetBackendProfile | None = None,
) -> tuple[
    Callable[[ENode, EGraphEngine], tuple[CostVec, float | None]],
    dict[str, Any] | None,
]:
    """Shared deterministic e-node pricing kernel for scalar and 5-axis CostVec.

    The returned value is in *work units*: ``flops * 1e-9 + bytes * 1e-9``
    plus a small fixed per-op term. It contains no peak-FLOPs, bandwidth, or
    kernel-launch constant, so equality-saturation extraction depends only on
    the graph's deterministic FLOP and byte counts, never on a hardware speed
    assumption.

    ``target_profile`` (MKT-1382) optionally declares epilogue-fusion and
    layout-reformat edge terms on the profile. ``None`` (the default for
    direct callers) prices exactly the legacy additive model. When a
    profile is supplied, a consumer e-node whose child class has only
    declared-producer candidates and exactly one consumer owner class is
    rebated the profile's intermediate-traffic copies for that edge (the
    runtime fuses the pair, so the intermediate is never materialised),
    and a contraction e-node whose child class has only
    declared-materialiser candidates is charged the profile's reformat
    copies for that edge. Eligibility is a class-edge property, so folding
    the pairwise term into the consumer cost is exact for every selection
    the extractor can make: selecting the consumer materialises the child,
    and every candidate for the child is a fusible producer. The native
    twin in ``cost.rs`` mirrors this branch for branch.
    """
    resolved = {str(name): int(value) for name, value in (bindings or {}).items()}
    # Deterministic scale for FLOPs and bytes. The absolute scale is arbitrary;
    # only the flop/byte ratio affects extraction ordering.
    work_scale = 1e-9
    op_tiebreak = 1e-5
    const_op_cost = 1e-7

    fusion_active = target_profile is not None and (
        target_profile.epilogue_rebate_copies != 0.0
        or target_profile.reformat_edge_copies != 0.0
    )
    # One-pass class summaries (candidate ops per class, consumer owner
    # classes per class), cached per e-graph fingerprint: pricing never
    # mutates the graph, and every mutation path (add/merge/saturate)
    # changes ``num_nodes`` or the class count, invalidating the entry.
    _summary_state: dict[str, Any] = {}

    _selection_owners: list[dict[int, int] | None] = [None]

    def _class_summaries(eg: EGraphEngine) -> tuple[dict[int, frozenset[str]], dict[int, int]]:
        fingerprint = (id(eg), len(eg.classes), getattr(eg, "num_nodes", None))
        if _summary_state.get("fp") != fingerprint:
            cand_ops: dict[int, set[str]] = {}
            owners: dict[int, set[int]] = {}
            for owner_id, view in eg.classes.items():
                ops = cand_ops.setdefault(owner_id, set())
                for node in view.nodes:
                    ops.add(node.op)
                    for arg in node.args:
                        owners.setdefault(eg.find(arg), set()).add(owner_id)
            _summary_state.clear()
            _summary_state.update(
                fp=fingerprint,
                cand={cid: frozenset(ops) for cid, ops in cand_ops.items()},
                owners={cid: len(seen) for cid, seen in owners.items()},
            )
        if _selection_owners[0] is not None:
            return _summary_state["cand"], _selection_owners[0]
        return _summary_state["cand"], _summary_state["owners"]

    _UNMATERIALIZABLE_OPS = frozenset(
        {
            "decomposed_rms",
            "decomposed_attn",
            "decomposed_rope",
            "sinusoidal_pe_loop",
            "block_sparse_attn",
            "block_diag_linear",
            "whole_block",
            "unbind",
        }
    )

    def cost_inner(enode: ENode, eg: EGraphEngine) -> tuple[CostVec, float | None]:
        if enode.op in _UNMATERIALIZABLE_OPS:
            return CostVec(math.inf, math.inf, math.inf, math.inf, math.inf), math.inf
        if enode.op in ("leaf", "scalar", "const") or is_symbolic_weight_op(enode.op):
            return CostVec(0.0, 0.0, 0.0, 0.0, 0.0), 0.0

        # If all arguments belong to compile-time constant e-classes, this op will be
        # constant-folded away before inference, so its runtime inference cost is ~0!
        if enode.args and all(eg.classes[eg.find(a)].meta.is_const for a in enode.args):
            return CostVec(0.0, 0.0, 0.0, 0.0, 0.0), const_op_cost

        arg_metas = [eg.classes[eg.find(a)].meta for a in enode.args]
        arg_shapes = [
            tuple(_resolve_dim_value(d, resolved) for d in m.shape)
            if m.shape is not None
            else (64, 64)
            for m in arg_metas
        ]
        dt_bytes = _dtype_bytes(arg_metas[0].dtype if arg_metas else torch.float32)

        flops = 0.0
        mem_bytes = 0.0

        if enode.op == "matmul":
            s0, s1 = arg_shapes[0], arg_shapes[1]
            flops = cost_model.matmul_flops(s0, s1)
            out_s = s0[:-1] + (s1[-1],)
            mem_bytes = (
                float(
                    _numel_from_shape(s0, bindings=resolved)
                    + _numel_from_shape(s1, bindings=resolved)
                    + _numel_from_shape(out_s, bindings=resolved)
                )
                * dt_bytes
            )
        elif enode.op == "linear":
            s0, s1 = arg_shapes[0], arg_shapes[1]
            if not s0 or len(s1) != 2:
                flops = 0.0
                mem_bytes = 0.0
            else:
                batch_n = _numel_from_shape(tuple(s0[:-1]), bindings=resolved)
                flops = float(2 * batch_n * s1[1] * s1[0])
                out_s = tuple(s0[:-1]) + (s1[0],)
                mem_bytes = (
                    float(
                        sum(_numel_from_shape(shape, bindings=resolved) for shape in arg_shapes)
                        + _numel_from_shape(out_s, bindings=resolved)
                    )
                    * dt_bytes
                )
        elif enode.op == "cat":
            axis = int(enode.attrs[0])
            base = list(arg_shapes[0])
            base[axis] = sum(int(shape[axis]) for shape in arg_shapes)
            out_n = _numel_from_shape(tuple(base), bindings=resolved)
            flops = float(out_n)
            mem_bytes = (
                float(
                    sum(_numel_from_shape(shape, bindings=resolved) for shape in arg_shapes)
                    + out_n
                )
                * dt_bytes
            )
        elif enode.op == "slice":
            # A slice is realised as ``torch.narrow`` -- a metadata-only view
            # the report prices at 15% of the output bytes with zero FLOPs,
            # exactly like the ``split``/``getitem`` chain it was lifted from
            # (MKT-236). Pricing a full input read + output write here let
            # the guard approve splices whose printed traffic rose.
            axis, start, end = (int(value) for value in enode.attrs[:3])
            source = list(arg_shapes[0])
            if -len(source) <= axis < len(source):
                source[axis] = end - start
            out_n = _numel_from_shape(tuple(source), bindings=resolved)
            flops = 0.0
            mem_bytes = float(out_n) * dt_bytes * 0.15
        elif enode.op == "select":
            # An axis-dropping view (MKT-1353): priced like ``slice`` at the
            # 15% view rate on the dropped-axis output extent, zero FLOPs.
            # A malformed axis (only reachable from a hand-built e-node)
            # falls back to the input extent instead of raising.
            in_shape = arg_shapes[0]
            dim = int(enode.attrs[0]) if enode.attrs else -1
            out_shape = (
                in_shape[:dim] + in_shape[dim + 1 :]
                if 0 <= dim < len(in_shape)
                else in_shape
            )
            out_n = _numel_from_shape(out_shape, bindings=resolved)
            flops = 0.0
            mem_bytes = float(out_n) * dt_bytes * 0.15
        elif enode.op == "conv1d":
            in_s, weight_s = arg_shapes[0], arg_shapes[1]
            stride_l, pad_l, dil_l, groups = (int(value) for value in enode.attrs[:4])
            if len(in_s) != 3 or len(weight_s) != 3:
                flops = 0.0
                mem_bytes = 0.0
            else:
                batch, channels = in_s[0], in_s[1]
                out_channels, _, kernel_l = weight_s
                out_l = max(
                    (in_s[2] + 2 * pad_l - dil_l * (kernel_l - 1) - 1) // stride_l + 1,
                    0,
                )
                flops = float(
                    2 * batch * out_channels * out_l * (channels // max(groups, 1)) * kernel_l
                )
                out_s = (batch, out_channels, out_l)
                mem_bytes = (
                    float(
                        sum(
                            _numel_from_shape(s, bindings=resolved)
                            for s in arg_shapes
                        )
                        + _numel_from_shape(out_s, bindings=resolved)
                    )
                    * dt_bytes
                )
        elif enode.op == "conv2d":
            in_s, weight_s = arg_shapes[0], arg_shapes[1]
            stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups = (
                int(value) for value in enode.attrs[:7]
            )
            if len(in_s) != 4 or len(weight_s) != 4:
                # Unknown-shape operands (e.g. simplify() with no
                # example_inputs): the other ops' unknown-shape estimate —
                # the exact conv arithmetic below needs concrete ranks.
                flops = 0.0
                mem_bytes = 0.0
                out_s = in_s if in_s else ()
            else:
                batch, channels = in_s[0], in_s[1]
                out_channels, _, kernel_h, kernel_w = weight_s
                out_h = (in_s[2] + 2 * pad_h - dil_h * (kernel_h - 1) - 1) // stride_h + 1
                out_w = (in_s[3] + 2 * pad_w - dil_w * (kernel_w - 1) - 1) // stride_w + 1
                flops = float(
                    2
                    * batch
                    * out_channels
                    * max(out_h, 0)
                    * max(out_w, 0)
                    * (channels // max(groups, 1))
                    * kernel_h
                    * kernel_w
                )
                out_s = (batch, out_channels, max(out_h, 0), max(out_w, 0))
                # Traffic is every operand (bias included) plus the output:
                # the same in + out basis the report charges (MKT-240).
                mem_bytes = (
                    float(
                        sum(
                            _numel_from_shape(shape, bindings=resolved)
                            for shape in arg_shapes
                        )
                        + _numel_from_shape(out_s, bindings=resolved)
                    )
                    * dt_bytes
                )
        elif enode.op == "conv3d":
            in_s, weight_s = arg_shapes[0], arg_shapes[1]
            sd, sh, sw, pd, ph, pw, dd, dh, dw, groups = (
                int(v) for v in enode.attrs[:10]
            )
            if len(in_s) != 5 or len(weight_s) != 5:
                flops = 0.0
                mem_bytes = 0.0
            else:
                batch, channels = in_s[0], in_s[1]
                out_c, _, kd, kh, kw = weight_s
                od = max((in_s[2] + 2 * pd - dd * (kd - 1) - 1) // sd + 1, 0)
                oh = max((in_s[3] + 2 * ph - dh * (kh - 1) - 1) // sh + 1, 0)
                ow = max((in_s[4] + 2 * pw - dw * (kw - 1) - 1) // sw + 1, 0)
                flops = float(
                    2 * batch * out_c * od * oh * ow * (channels // max(groups, 1)) * kd * kh * kw
                )
                out_s = (batch, out_c, od, oh, ow)
                mem_bytes = (
                    float(
                        sum(_numel_from_shape(s, bindings=resolved) for s in arg_shapes)
                        + _numel_from_shape(out_s, bindings=resolved)
                    )
                    * dt_bytes
                )
        elif enode.op == "conv_transpose2d":
            in_s, weight_s = arg_shapes[0], arg_shapes[1]
            sh, sw, ph, pw, oph, opw, groups, dh, dw = (
                int(v) for v in enode.attrs[:9]
            )
            if len(in_s) != 4 or len(weight_s) != 4:
                flops = 0.0
                mem_bytes = 0.0
            else:
                batch, channels = in_s[0], in_s[1]
                out_c = weight_s[1] * max(groups, 1)
                kh, kw = weight_s[2], weight_s[3]
                oh = max((in_s[2] - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1, 0)
                ow = max((in_s[3] - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1, 0)
                flops = float(
                    2 * batch * out_c * oh * ow * (channels // max(groups, 1)) * kh * kw
                )
                out_s = (batch, out_c, oh, ow)
                mem_bytes = (
                    float(
                        sum(_numel_from_shape(s, bindings=resolved) for s in arg_shapes)
                        + _numel_from_shape(out_s, bindings=resolved)
                    )
                    * dt_bytes
                )
        elif enode.op in ("add", "sub", "mul", "div", "neg"):
            out_n = max((_numel_from_shape(s, bindings=resolved) for s in arg_shapes), default=64)
            flops = float(out_n)
            mem_bytes = (
                float(
                    sum(_numel_from_shape(s, bindings=resolved) for s in arg_shapes)
                    + out_n
                )
                * dt_bytes
            )
        elif enode.op == "sdpa":
            # MKT-1379: QK^T (2*B*Lq*Lk*E) + softmax (~5*B*Lq*Lk) + AV
            # (2*B*Lq*Lk*Ev) FLOPs over the broadcast batch; traffic is every
            # operand (mask included) plus the output. Ranks below 2 or
            # non-int extents (hand-built enodes) keep the conv-style
            # zero-work fallback instead of raising.
            q_shape, k_shape, v_shape = arg_shapes[0], arg_shapes[1], arg_shapes[2]
            if (
                len(q_shape) >= 2
                and len(k_shape) >= 2
                and len(v_shape) >= 2
                and all(
                    isinstance(dim, int) and not isinstance(dim, bool)
                    for shape in (q_shape, k_shape, v_shape)
                    for dim in shape
                )
            ):
                batch = _broadcast_batch_extents(
                    [tuple(q_shape[:-2]), tuple(k_shape[:-2]), tuple(v_shape[:-2])]
                )
                batch_n = 1
                for extent in batch or ():
                    batch_n *= extent
                scores = float(batch_n * q_shape[-2] * k_shape[-2])
                flops = scores * (2.0 * q_shape[-1] + 5.0 + 2.0 * v_shape[-1])
                out_shape = (batch or ()) + (q_shape[-2], v_shape[-1])
                mem_bytes = (
                    float(
                        sum(
                            _numel_from_shape(shape, bindings=resolved)
                            for shape in arg_shapes
                        )
                        + _numel_from_shape(out_shape, bindings=resolved)
                    )
                    * dt_bytes
                )
            else:
                flops = 0.0
                mem_bytes = 0.0
        elif enode.op == "sdpa_bshd":
            q_shape, k_shape, v_shape = arg_shapes[0], arg_shapes[1], arg_shapes[2]
            if (
                len(q_shape) == 4
                and len(k_shape) == 4
                and len(v_shape) == 4
                and all(
                    isinstance(dim, int) and not isinstance(dim, bool)
                    for shape in (q_shape, k_shape, v_shape)
                    for dim in shape
                )
            ):
                scores = float(q_shape[0] * q_shape[2] * q_shape[1] * k_shape[1])
                flops = scores * (2.0 * q_shape[3] + 5.0 + 2.0 * v_shape[3])
                out_shape = (q_shape[0], q_shape[1], q_shape[2], v_shape[3])
                mem_bytes = (
                    float(
                        sum(
                            _numel_from_shape(shape, bindings=resolved)
                            for shape in arg_shapes
                        )
                        + _numel_from_shape(out_shape, bindings=resolved)
                    )
                    * dt_bytes
                )
            else:
                flops = 0.0
                mem_bytes = 0.0
        elif enode.op in ("layer_norm", "batch_norm", "rms_norm"):
            # MKT-1379: ~5 FLOPs per element (mean, variance, normalise,
            # affine) -- the norm rate the cost model charges module norms;
            # traffic is every operand (weight/bias included) plus output.
            out_n = _numel_from_shape(arg_shapes[0], bindings=resolved)
            flops = 5.0 * float(out_n)
            mem_bytes = (
                float(
                    sum(
                        _numel_from_shape(shape, bindings=resolved)
                        for shape in arg_shapes
                    )
                    + out_n
                )
                * dt_bytes
            )
        elif enode.op in ("relu", "gelu", "gelu_tanh", "silu", "sigmoid"):
            out_n = _numel_from_shape(arg_shapes[0], bindings=resolved)
            flops = float(out_n)
            mem_bytes = 2.0 * float(out_n) * dt_bytes
        elif enode.op == "layout":
            layout = Layout.from_attrs(enode.attrs)
            if layout is None:  # pragma: no cover - canonical nodes are well formed
                return CostVec(0.0, 0.0, 0.0, 0.0, 0.0), op_tiebreak
            if not _can_materialize_layout(layout):
                # Symbolic layout nodes whose symbols cannot be isolated from
                # base_shape stay unmaterializable (priced inf); raw ops in the
                # same class remain the selectable, correctly-shaped spelling.
                return CostVec(math.inf, math.inf, math.inf, math.inf, math.inf), math.inf
            # A layout e-node is *realised* as its reshape/permute steps, so
            # price exactly those steps at the same rate as the raw op e-nodes
            # they replace. Pricing only the step count let the monotonicity
            # gate approve a splice whose emitted chain was more expensive.
            steps = _layout_steps(layout)
            out_n = _numel_from_shape(arg_shapes[0], bindings=resolved)
            mem_bytes = len(steps) * float(out_n) * dt_bytes * 0.15
            has_copy = any(kind == "permute" for kind, _ in steps)
            vec = CostVec(
                flops=0.0,
                mem_bytes=mem_bytes,
                op_launches=1.0 if steps else 0.0,
                layout_copies=1.0 if has_copy else 0.0,
                peak_live_bytes=float(out_n) * dt_bytes if has_copy else 0.0,
            )
            return vec, mem_bytes * work_scale + float(len(steps)) * op_tiebreak
        elif enode.op == "expand":
            # A broadcast view moves no data, priced at the view rate on
            # the *output* (broadcast) extent, not the input's (MKT-1349):
            # the report charges expand as a layout view.
            in_shape = arg_shapes[0]
            sizes = (
                tuple(enode.attrs[0])
                if enode.attrs and isinstance(enode.attrs[0], (tuple, list))
                else ()
            )
            out_shape: tuple[Any, ...] = in_shape
            if (
                sizes
                and all(isinstance(s, int) and not isinstance(s, bool) and s >= -1 for s in sizes)
                and all(isinstance(s, int) and not isinstance(s, bool) for s in in_shape)
            ):
                if len(sizes) < len(in_shape):
                    lead = in_shape[: len(in_shape) - len(sizes)]
                    aligned = in_shape[len(in_shape) - len(sizes) :]
                else:
                    lead = ()
                    aligned = (1,) * (len(sizes) - len(in_shape)) + in_shape
                target_shape = tuple(
                    int(size) if int(size) != -1 else int(aligned[i])
                    for i, size in enumerate(sizes)
                )
                if all(dim >= 0 for dim in target_shape):
                    out_shape = lead + target_shape
            out_n = _numel_from_shape(out_shape, bindings=resolved)
            flops = 0.0
            mem_bytes = float(out_n) * dt_bytes * 0.15
        elif enode.op in (
            "flatten",
            "unsqueeze",
            "squeeze",
            "unflatten",
            "transpose",
            "permute",
            "reshape",
        ):
            # Views move no data (MKT-240): the report prices every
            # layout-only view at 15% of the output bytes with zero FLOPs
            # -- its relative-work proxy for the emitted view node -- so
            # the guard prices the same basis. The previous tiebreak-only
            # (flatten family) and 0.2 rates let the guard approve views
            # the report then charged proportionally to tensor size.
            out_n = _numel_from_shape(arg_shapes[0], bindings=resolved)
            flops = 0.0
            mem_bytes = float(out_n) * dt_bytes * 0.15
        elif enode.op in ("contiguous", "clone"):
            # Materializing layout copies (MKT-240, MKT-1349): a dense read
            # + write of every element, i.e. the report's in + out copy
            # basis -- not the 0.5*out view-ish rate priced before.
            out_n = _numel_from_shape(arg_shapes[0], bindings=resolved)
            flops = 0.0
            mem_bytes = (
                float(_numel_from_shape(arg_shapes[0], bindings=resolved) + out_n)
                * dt_bytes
            )

        if fusion_active:
            # MKT-1382 pairwise epilogue terms, folded into this consumer's
            # cost per distinct child class (see the docstring). Rebate:
            # the intermediate write + read the unfused producer/consumer
            # pair pays is never materialised when the runtime fuses them.
            # Reformat: a contraction reading a layout-materialised child
            # pays the profile's reformat copies for that edge. Arithmetic
            # order (copies * numel * dt, distinct args in order) mirrors
            # the native twin in cost.rs exactly.
            assert target_profile is not None
            want_rebate = (
                target_profile.epilogue_rebate_copies != 0.0
                and enode.op in target_profile.epilogue_consumers
            )
            want_reformat = (
                target_profile.reformat_edge_copies != 0.0
                and enode.op in target_profile.reformat_consumers
            )
            if want_rebate or want_reformat:
                cand_ops, consumer_owners = _class_summaries(eg)
                seen_children: set[int] = set()
                for arg in enode.args:
                    child_root = eg.find(arg)
                    if child_root in seen_children:
                        continue
                    seen_children.add(child_root)
                    child_ops = cand_ops.get(child_root, frozenset())
                    if not child_ops:
                        continue
                    child_index = enode.args.index(arg)
                    child_numel = float(
                        _numel_from_shape(arg_shapes[child_index], bindings=resolved)
                    )
                    if (
                        want_rebate
                        and child_ops <= target_profile.epilogue_producers
                        and consumer_owners.get(child_root, 0) == 1
                    ):
                        mem_bytes -= (
                            target_profile.epilogue_rebate_copies
                            * child_numel
                            * dt_bytes
                        )
                    if want_reformat and child_ops <= target_profile.reformat_producers:
                        mem_bytes += (
                            target_profile.reformat_edge_copies * child_numel * dt_bytes
                        )

        if enode.op in (
            "flatten",
            "unsqueeze",
            "squeeze",
            "unflatten",
            "transpose",
            "permute",
            "reshape",
            "slice",
            "select",
        ):
            op_launches = 0.0
            layout_copies = 0.0
            peak_live_bytes = 0.0
        elif enode.op in ("contiguous", "clone"):
            op_launches = 1.0
            layout_copies = 1.0
            peak_live_bytes = float(_numel_from_shape(arg_shapes[0], bindings=resolved)) * dt_bytes
        else:
            op_launches = 1.0
            layout_copies = 0.0
            peak_live_bytes = (
                float(_numel_from_shape(arg_shapes[0], bindings=resolved)) * dt_bytes
                if arg_shapes
                else 0.0
            )
        return CostVec(flops, mem_bytes, op_launches, layout_copies, peak_live_bytes), None

    cost_params: dict[str, Any] | None = None
    if type(cost_model).matmul_flops is RooflineCostModel.matmul_flops and (
        "matmul_flops" not in getattr(cost_model, "__dict__", {})
    ):
        cost_params = {
            "bindings": resolved,
            "work_scale": work_scale,
            "op_tiebreak": op_tiebreak,
            "const_op_cost": const_op_cost,
        }
        if fusion_active:
            assert target_profile is not None
            cost_params["fusion"] = {
                "epilogue_producers": sorted(target_profile.epilogue_producers),
                "epilogue_consumers": sorted(target_profile.epilogue_consumers),
                "epilogue_rebate_copies": float(target_profile.epilogue_rebate_copies),
                "reformat_producers": sorted(target_profile.reformat_producers),
                "reformat_consumers": sorted(target_profile.reformat_consumers),
                "reformat_edge_copies": float(target_profile.reformat_edge_copies),
            }
    cost_inner._set_selection_summaries = lambda owners: _selection_owners.__setitem__(  # type: ignore[attr-defined]
        0, owners
    )
    return cost_inner, cost_params


def _make_enode_cost_fn(
    cost_model: RooflineCostModel,
    bindings: DimBindings | None = None,
    target_profile: TargetBackendProfile | None = None,
    cost_surrogate: Any | None = None,
):
    """Build a deterministic per-e-node work cost (legacy scalar wrapper)."""
    cost_inner, cost_params = _make_enode_cost_inner(
        cost_model, bindings=bindings, target_profile=target_profile
    )
    use_surrogate = (
        cost_surrogate is not None and getattr(cost_surrogate, "sample_count", 0) > 0
    )
    if use_surrogate:
        from markat.benchmark.profiler_attribution import CostVec as SurrogateCostVec

    def cost_fn(enode: ENode, eg: EGraphEngine) -> float:
        vec, override = cost_inner(enode, eg)
        if override is not None:
            return override
        work_scale = cost_params["work_scale"] if cost_params is not None else 1e-9
        op_tiebreak = cost_params["op_tiebreak"] if cost_params is not None else 1e-5
        base = vec.to_scalar(work_scale, op_tiebreak)
        if use_surrogate:
            s_vec = SurrogateCostVec(
                float(vec.flops),
                float(vec.mem_bytes),
                float(vec.op_launches),
                float(vec.layout_copies),
                float(vec.peak_live_bytes),
            )
            delta = float(cost_surrogate.predict_delta(s_vec))
            return max(0.0, base + delta)
        return base

    if cost_params is not None and not use_surrogate:
        cost_fn._markat_cost_params = cost_params

    cost_fn._set_selection_summaries = cost_inner._set_selection_summaries  # type: ignore[attr-defined]
    return cost_fn


def _make_enode_cost_vec_fn(
    cost_model: RooflineCostModel,
    bindings: DimBindings | None = None,
    target_profile: TargetBackendProfile | None = None,
) -> Callable[[ENode, EGraphEngine], CostVec]:
    """Build a deterministic 5-axis CostVec pricing function (MKT-1807)."""
    cost_inner, _ = _make_enode_cost_inner(
        cost_model, bindings=bindings, target_profile=target_profile
    )

    def cost_vec_fn(enode: ENode, eg: EGraphEngine) -> CostVec:
        vec, _ = cost_inner(enode, eg)
        return vec

    return cost_vec_fn


def resynthesize_linear_modules(
    gm: fx.GraphModule, declines: list[RewriteEvent] | None = None
) -> int:
    """Convert static-weight `matmul` and `F.linear`/`aten.linear` calls into `nn.Linear` leaf modules.

    MKT-1330 extends the class to the decomposed spellings
    ``torch.export``/``torch.fx`` make_fx emit for a linear:
    ``addmm(bias, x, t(w))`` / ``addmm(bias, x, permute(w, (1, 0)))`` and
    ``mm(x, t(w))`` (bias-free, or followed by a sole-user add), across the
    aten, torch-function, and FX method spellings. The weight is
    materialized into the new module's ``nn.Linear`` Parameter (reachable
    from ``state_dict``), transposing a direct ``[in, out]`` ``get_attr``
    operand and undoing the ``t``/``permute`` otherwise. Legacy forms are
    converted first (in graph order), then the new class, so generated
    names for previously supported forms are unchanged. New-class nodes
    that decline are appended to ``declines`` when the caller supplies the
    list, with the reason; legacy declines stay silent as before.

    MKT-1337 extends the new class to the remaining graph forms a census
    of the real frontends (``torch.export`` raw/decomposed, ``make_fx``,
    the ``auto``/``export`` ingests) proved reachable: ``beta``/``alpha``
    carried positionally (three or five arguments exactly; the ATen
    schema makes them keyword-only, so five-positional graphs come from
    other FX builders and cannot execute until resynthesized), a
    ``contiguous``/``clone`` node with ``memory_format`` contiguous
    wrapping the weight transform (decomposition lowers ``contiguous``
    to ``clone``), the method ``permute`` spelling, and literal tensor
    beta/alpha scalars equal to 1 (``make_fx`` folds tensor scalars to
    floats; a tensor beta node declines). A weight or bias carried as
    a direct tensor initializer -- no markat frontend emits one; they
    come from hand-built FX -- materializes the same way, under
    different identity rules. A direct tensor *bias* with a ``get_attr``
    weight needs no extra identity: naming and protection derive from
    the weight's module path as before. A direct tensor *weight*
    converts only when the node still carries owning-module identity
    (``orig_module_name``/``nn_module_stack`` meta, or a ``*.bias``
    ``get_attr`` path -- the identity the rebuilt module is named
    from): name-based precision protection cannot match a nameless
    tensor, so an identity-less direct weight declines with a recorded
    reason instead of silently becoming fusable under a generated
    name.
    """
    count = 0
    existing_names = {name for name, _ in gm.named_modules()}
    linear_targets = (F.linear, torch.ops.aten.linear.default)
    legacy_mm_targets = (torch.matmul, operator.matmul, torch.mm)
    aten_mm_targets = (torch.ops.aten.mm.default, torch.ops.aten.matmul.default)
    addmm_targets = (torch.addmm, torch.ops.aten.addmm.default)
    transpose_targets = (torch.ops.aten.t.default, torch.t)
    permute_targets = (torch.ops.aten.permute.default, torch.permute)
    contiguous_targets = (torch.ops.aten.contiguous.default,)
    clone_targets = (torch.ops.aten.clone.default,) + (
        (torch.clone,) if hasattr(torch, "clone") else ()
    )
    add_targets = (operator.add, torch.add, torch.ops.aten.add.Tensor)

    def _fresh_name(base: str) -> str:
        idx = 0
        while f"{base}_{idx}" in existing_names or hasattr(gm, f"{base}_{idx}"):
            idx += 1
        name = f"{base}_{idx}"
        existing_names.add(name)
        return name

    def _references_prefix(prefix: str, targets: set[str]) -> bool:
        return any(
            target == prefix or target.startswith(f"{prefix}.") for target in targets
        )

    def _stack_owner_name(node_: fx.Node) -> str | None:
        """Deepest non-root module path in a ``nn_module_stack`` meta value.

        Both census spellings carry the path as the first element of each
        tuple value (FX tracing and ``torch.export``); plain-string
        values/items (hand-built graphs) are taken as-is.
        """
        stack = node_.meta.get("nn_module_stack")
        owner: str | None = None

        def _consider(value: Any) -> None:
            nonlocal owner
            if isinstance(value, (tuple, list)) and value:
                cand: Any = value[0]
            elif isinstance(value, str):
                cand = value
            else:
                return
            if isinstance(cand, str) and cand:
                owner = cand

        if isinstance(stack, dict):
            for value in stack.values():
                _consider(value)
        elif isinstance(stack, (tuple, list)):
            for item in stack:
                _consider(item)
        elif isinstance(stack, str):
            _consider(stack)
        return owner

    def _owner_identity(node_: fx.Node, bias_arg: Any) -> str | None:
        """Owning-module path a direct-tensor operand can be named/protected by."""
        orig = node_.meta.get("orig_module_name")
        if orig:
            return str(orig)
        stack_owner = _stack_owner_name(node_)
        if stack_owner:
            return stack_owner
        if isinstance(bias_arg, fx.Node) and bias_arg.op == "get_attr":
            bias_target = str(bias_arg.target)
            if bias_target.endswith(".bias") and len(bias_target) > len(".bias"):
                return bias_target[: -len(".bias")]
        return None

    def _default_prefix(
        target_node: fx.Node,
        w_node: fx.Node | None,
        bias_node: fx.Node | None = None,
        owner_node: fx.Node | None = None,
    ) -> str:
        if w_node is None:
            # Direct-tensor weight: name from the owning-module identity
            # the conversion gate required, read from the conversion node
            # itself (``owner_node`` -- the mm node behind a consumed
            # bias-add, whose meta the gate read) before falling back to
            # the replaced target node. Naming from the target alone
            # would hide a gated module under a generated name when the
            # add user carries no identity (MKT-1337 fix round 1).
            owner = (
                _owner_identity(owner_node, bias_node)
                if owner_node is not None
                else None
            ) or _owner_identity(target_node, bias_node)
            return owner.replace(".", "_") if owner else "simplified_linear"
        orig = target_node.meta.get("orig_module_name")
        if orig:
            return str(orig).replace(".", "_")
        w_target = str(w_node.target)
        if w_target.endswith(".weight"):
            return w_target[: -len(".weight")].replace(".", "_")
        # MKT-1342: an e-graph splice plus constant folding can replace the
        # weight path with a folded buffer (``_folded_const_N``), losing the
        # owning module's name and with it name-based precision protection
        # (the default protected patterns include ``action_head``). Fall
        # back to the owning-module identity the direct-tensor path above
        # already trusts: orig/stack meta, then a ``*.bias`` get_attr path.
        owner = (
            _owner_identity(owner_node, bias_node) if owner_node is not None else None
        ) or _owner_identity(target_node, bias_node)
        return owner.replace(".", "_") if owner else "simplified_linear"

    def _record_decline(node_: fx.Node, reason: str) -> None:
        if declines is not None:
            declines.append(
                RewriteEvent(
                    phase="linear_resynthesis",
                    rule_name="linear_resynthesis_declined",
                    description=(
                        f"Declined linear resynthesis of node {node_.name!r}: "
                        f"{reason}; graph unchanged"
                    ),
                    target_nodes=(node_.name,),
                )
            )

    def _is_addmm_node(node_: fx.Node) -> bool:
        return (node_.op == "call_function" and node_.target in addmm_targets) or (
            node_.op == "call_method" and node_.target == "addmm"
        )

    def _transform_kind(node_: Any) -> str | None:
        """``"t"``/``"permute"`` when *node_* uses a weight-transform spelling."""
        if not isinstance(node_, fx.Node):
            return None
        if node_.op == "call_function" and node_.target in transpose_targets:
            return "t"
        if node_.op == "call_method" and node_.target == "t":
            return "t"
        if node_.op == "call_function" and node_.target in permute_targets:
            return "permute"
        if node_.op == "call_method" and node_.target == "permute":
            return "permute"
        return None

    def _wrapper_kind(node_: Any) -> str | None:
        """``"contiguous"``/``"clone"`` when *node_* is a layout-copy spelling."""
        if not isinstance(node_, fx.Node):
            return None
        if node_.op == "call_function" and node_.target in contiguous_targets:
            return "contiguous"
        if node_.op == "call_function" and node_.target in clone_targets:
            return "clone"
        if node_.op == "call_method" and node_.target == "contiguous":
            return "contiguous"
        if node_.op == "call_method" and node_.target == "clone":
            return "clone"
        return None

    def _wrapper_error(node_: fx.Node, kind: str) -> str | None:
        """Decline reason unless *node_* copies with contiguous format only."""
        extra = set(node_.kwargs) - {"memory_format"}
        memory_format: Any = node_.kwargs.get("memory_format", torch.contiguous_format)
        if len(node_.args) == 2:
            memory_format = node_.args[1]
        if (
            len(node_.args) not in (1, 2)
            or extra
            or (len(node_.args) == 2 and "memory_format" in node_.kwargs)
            or memory_format is not torch.contiguous_format
        ):
            return (
                f"unsupported weight form: {kind} node {node_.name!r} "
                "(expected a single operand with at most "
                "memory_format=torch.contiguous_format)"
            )
        return None

    def _static_weight_base(mat2: Any) -> Any:
        """Base operand under at most one layout wrapper and one transform."""
        base: Any = mat2
        if _wrapper_kind(base) is not None:
            if len(base.args) < 1:
                return None
            base = base.args[0]
        if _transform_kind(base) is not None:
            if len(base.args) < 1:
                return None
            base = base.args[0]
        return base

    def _is_static_weight_form(mat2: Any) -> bool:
        """True when the weight's base is a ``get_attr`` node or a tensor.

        A transform/wrapper of a computed or placeholder tensor (the
        attention ``mm(q, t(computed_k))`` spelling) is not a
        static-weight linear candidate at all, matching the
        computed-operand silence of the legacy mm branch.
        """
        base = _static_weight_base(mat2)
        return (isinstance(base, fx.Node) and base.op == "get_attr") or isinstance(
            base, torch.Tensor
        )

    def _is_new_class_node(node_: fx.Node) -> bool:
        if _is_addmm_node(node_):
            return True
        if node_.op == "call_function" and node_.target in (
            legacy_mm_targets + aten_mm_targets
        ):
            if node_.target in aten_mm_targets:
                return True
            if len(node_.args) != 2:
                return False
            mat2 = node_.args[1]
            return isinstance(mat2, torch.Tensor) or (
                (
                    _transform_kind(mat2) is not None
                    or _wrapper_kind(mat2) is not None
                )
                and _is_static_weight_form(mat2)
            )
        return False

    def _scale_is_one(value: Any) -> bool:
        """True only for a non-bool numeric (or literal tensor) exactly 1."""
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return value == 1
        if isinstance(value, torch.Tensor):
            if (
                value.is_meta
                or value.is_sparse
                or value.is_complex()
                or value.numel() != 1
                or value.dtype == torch.bool
            ):
                return False
            return float(value.detach().item()) == 1.0
        return False

    def _resolve_mat2_weight(
        mat2: Any,
    ) -> tuple[
        torch.Tensor | None,
        fx.Node | None,
        tuple[fx.Node, ...],
        int,
        int,
        str | None,
        bool,
    ]:
        """Resolve an addmm/mm weight operand to a materializable Linear weight.

        Returns ``(weight, base_get_attr_node, transform_nodes,
        in_features, out_features, decline_reason, is_direct_tensor)``.
        A direct ``get_attr``/tensor operand is ``[in, out]`` (the
        addmm/mm layout), so the Linear weight is its transpose; a
        ``t``/``permute(..., (1, 0))`` of the base is already
        ``[in, out]``, so the Linear weight is the base tensor. One
        ``contiguous``/``clone`` layout-copy node may wrap either form
        (value-identical); its node joins ``transform_nodes`` so the
        sole-user closure treats a shared copy as still live.
        ``base_get_attr_node`` is ``None`` for a direct tensor base.
        """
        transforms: tuple[fx.Node, ...] = ()
        transposed = True
        direct = False
        raw: Any = mat2
        if isinstance(mat2, torch.Tensor):
            direct = True
            raw = mat2
        elif not isinstance(mat2, fx.Node):
            return (
                None,
                None,
                (),
                0,
                0,
                f"unsupported weight form: {type(mat2).__name__} "
                "(expected a get_attr node, a tensor, or a transpose of either)",
                False,
            )
        else:
            node_: Any = mat2
            wrapper = _wrapper_kind(node_)
            if wrapper is not None:
                wrapper_err = _wrapper_error(node_, wrapper)
                if wrapper_err is not None:
                    return (None, None, (), 0, 0, wrapper_err, False)
                transforms = (node_,)
                node_ = node_.args[0]
            if isinstance(node_, torch.Tensor):
                direct = True
                raw = node_
            else:
                kind = _transform_kind(node_)
                if kind == "t":
                    if len(node_.args) != 1 or node_.kwargs:
                        return (
                            None,
                            None,
                            (),
                            0,
                            0,
                            f"unsupported weight form: transpose node {node_.name!r} "
                            "(expected a single get_attr or tensor operand)",
                            False,
                        )
                    raw = node_.args[0]
                    transforms = (*transforms, node_)
                    transposed = False
                elif kind == "permute":
                    if set(node_.kwargs) - {"dims"}:
                        return (
                            None,
                            None,
                            (),
                            0,
                            0,
                            f"unsupported permute kwargs {sorted(node_.kwargs)} "
                            f"on node {node_.name!r} (expected at most 'dims')",
                            False,
                        )
                    dims: Any = None
                    if len(node_.args) == 2:
                        dims = node_.args[1]
                    elif len(node_.args) > 2:
                        dims = tuple(node_.args[1:])
                    if dims is None:
                        dims = node_.kwargs.get("dims")
                    if (
                        len(node_.args) < 1
                        or not isinstance(dims, (tuple, list))
                        or tuple(dims) != (1, 0)
                        or any(type(dim) is not int for dim in dims)
                    ):
                        return (
                            None,
                            None,
                            (),
                            0,
                            0,
                            f"unsupported permute dims {dims!r} on node "
                            f"{node_.name!r} (expected (1, 0))",
                            False,
                        )
                    raw = node_.args[0]
                    transforms = (*transforms, node_)
                    transposed = False
                elif isinstance(node_, fx.Node) and node_.op == "get_attr":
                    raw = node_
                else:
                    node_desc = (
                        f"{node_.op} node {node_.name!r}"
                        if isinstance(node_, fx.Node)
                        else type(node_).__name__
                    )
                    return (
                        None,
                        None,
                        (),
                        0,
                        0,
                        f"unsupported weight form: {node_desc} "
                        "(expected a get_attr node, a tensor, or a transpose of either)",
                        False,
                    )
        base_node: fx.Node | None = None
        if isinstance(raw, torch.Tensor):
            direct = True
            base: Any = raw
        elif isinstance(raw, fx.Node) and raw.op == "get_attr":
            base_node = raw
            try:
                base = resolve_attr(gm, str(base_node.target))
            except (AttributeError, TypeError) as exc:
                return (
                    None,
                    None,
                    (),
                    0,
                    0,
                    f"unresolvable weight get_attr {str(base_node.target)!r} "
                    f"({type(exc).__name__}: {exc})",
                    False,
                )
        else:
            base_desc = (
                f"{raw.op} node {raw.name!r}"
                if isinstance(raw, fx.Node)
                else type(raw).__name__
            )
            return (
                None,
                None,
                (),
                0,
                0,
                f"unsupported weight form: transform of {base_desc} "
                "(expected a get_attr node or a tensor)",
                False,
            )
        if not isinstance(base, torch.Tensor):
            return (
                None,
                None,
                (),
                0,
                0,
                f"unsupported weight form: get_attr {str(base_node.target)!r} "
                f"resolves to {type(base).__name__}, not a tensor",
                False,
            )
        if base.is_meta:
            return (None, None, (), 0, 0, "weight tensor is a meta tensor with no concrete storage", False)
        if base.is_sparse:
            return (None, None, (), 0, 0, "weight tensor is sparse (expected a dense 2D weight)", False)
        if base.ndim != 2:
            return (
                None,
                None,
                (),
                0,
                0,
                f"weight is not 2D (shape {tuple(base.shape)})",
                False,
            )
        if base.shape[0] == 0 or base.shape[1] == 0:
            return (
                None,
                None,
                (),
                0,
                0,
                f"weight has a degenerate shape {tuple(base.shape)}",
                False,
            )
        if transposed:
            in_features, out_features = int(base.shape[0]), int(base.shape[1])
            weight = base.t().contiguous()
        else:
            out_features, in_features = int(base.shape[0]), int(base.shape[1])
            weight = base.contiguous()
        return weight, base_node, transforms, in_features, out_features, None, direct

    _graph_nodes = list(gm.graph.nodes)
    _ordered_nodes = [n for n in _graph_nodes if not _is_new_class_node(n)] + [
        n for n in _graph_nodes if _is_new_class_node(n)
    ]
    for node in _ordered_nodes:
        if node.op not in ("call_function", "call_method"):
            continue

        x_node: fx.Node
        w_node: fx.Node
        b_node: fx.Node | None = None
        w_weight: torch.Tensor
        bias_tensor: torch.Tensor | None = None
        target_replace_node = node
        transform_nodes: tuple[fx.Node, ...] = ()
        weight_direct = False

        if (
            node.op == "call_function"
            and node.target in legacy_mm_targets
            and not _is_new_class_node(node)
        ):
            if len(node.args) != 2:
                continue
            cand_x, cand_w = node.args[0], node.args[1]
            if not isinstance(cand_x, fx.Node) or not isinstance(cand_w, fx.Node):
                continue
            if cand_x.meta.get("is_static_const", False) or cand_w.op != "get_attr":
                continue

            w_tensor = resolve_attr(gm, str(cand_w.target))
            if not isinstance(w_tensor, torch.Tensor) or w_tensor.ndim != 2 or w_tensor.is_meta:
                continue

            x_node, w_node = cand_x, cand_w
            in_features, out_features = w_tensor.shape
            w_weight = w_tensor.t().contiguous()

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
                        if (
                            isinstance(b_cand, torch.Tensor)
                            and not b_cand.is_meta
                            and b_cand.shape == (out_features,)
                        ):
                            bias_tensor = b_cand
                            b_node = other
                            target_replace_node = user
        elif node.op == "call_function" and node.target in linear_targets:
            if len(node.args) not in (2, 3) or set(node.kwargs) - {"bias"}:
                continue
            cand_x, cand_w = node.args[0], node.args[1]
            b_arg = node.args[2] if len(node.args) == 3 else node.kwargs.get("bias")
            if not isinstance(cand_x, fx.Node) or not isinstance(cand_w, fx.Node):
                continue
            if cand_x.meta.get("is_static_const", False) or cand_w.op != "get_attr":
                continue

            w_tensor = resolve_attr(gm, str(cand_w.target))
            if not isinstance(w_tensor, torch.Tensor) or w_tensor.ndim != 2 or w_tensor.is_meta:
                continue

            out_features, in_features = w_tensor.shape
            if b_arg is not None:
                if not isinstance(b_arg, fx.Node) or b_arg.op != "get_attr":
                    continue
                b_cand = resolve_attr(gm, str(b_arg.target))
                if (
                    not isinstance(b_cand, torch.Tensor)
                    or b_cand.is_meta
                    or b_cand.shape != (out_features,)
                ):
                    continue
                bias_tensor = b_cand
                b_node = b_arg

            x_node, w_node = cand_x, cand_w
            w_weight = w_tensor.contiguous()
        elif _is_addmm_node(node):
            # addmm(input=bias, mat1=x, mat2=w) is beta*bias + alpha*(x @ w).
            # Only beta == alpha == 1 (explicit or the implicit defaults)
            # is a Linear: beta == 0 drops the input (including its NaNs),
            # a different computation, and bias-free decompositions use mm.
            # The census spellings carry beta/alpha as kwargs (export,
            # make_fx, tracer) or omit them; full-schema positional forms
            # (input, mat1, mat2, beta, alpha) from other FX builders are
            # accepted with the identical == 1 checks -- positional
            # beta == 0 declines for the same NaN-dropping reason. Any
            # other count (incl. the dtype-overload 4-arg form) declines.
            if len(node.args) not in (3, 5):
                _record_decline(
                    node,
                    f"unsupported argument count {len(node.args)} "
                    "(expected input, mat1, mat2[, beta, alpha])",
                )
                continue
            if set(node.kwargs) - {"beta", "alpha"}:
                _record_decline(
                    node,
                    f"unsupported kwargs {sorted(set(node.kwargs) - {'beta', 'alpha'})} "
                    f"(expected at most 'beta'/'alpha')",
                )
                continue
            if len(node.args) == 5 and {"beta", "alpha"} & set(node.kwargs):
                _record_decline(
                    node,
                    "beta/alpha supplied both positionally and by keyword "
                    "(expected one spelling)",
                )
                continue
            beta_value: Any = (
                node.args[3] if len(node.args) == 5 else node.kwargs.get("beta", 1)
            )
            alpha_value: Any = (
                node.args[4] if len(node.args) == 5 else node.kwargs.get("alpha", 1)
            )
            scale_reason: str | None = None
            for scale_name, scale_value in (
                ("beta", beta_value),
                ("alpha", alpha_value),
            ):
                if not _scale_is_one(scale_value):
                    scale_reason = (
                        f"unsupported {scale_name} value {scale_value!r} (expected 1)"
                    )
                    break
            if scale_reason is not None:
                _record_decline(node, scale_reason)
                continue
            bias_arg_new, cand_x_new, cand_w_new = node.args[:3]
            if not isinstance(cand_x_new, fx.Node):
                _record_decline(
                    node,
                    f"unsupported input form: {type(cand_x_new).__name__} (expected a node)",
                )
                continue
            if cand_x_new.meta.get("is_static_const", False):
                _record_decline(
                    node, "input is a static constant, not a data-dependent activation"
                )
                continue
            (
                resolved_w,
                resolved_base,
                resolved_transforms,
                in_features,
                out_features,
                weight_err,
                weight_direct,
            ) = _resolve_mat2_weight(cand_w_new)
            if weight_err is not None or resolved_w is None:
                _record_decline(node, weight_err or "unsupported weight form")
                continue
            if weight_direct and _owner_identity(node, bias_arg_new) is None:
                _record_decline(
                    node,
                    "direct tensor weight with no owning-module identity "
                    "(orig_module_name/nn_module_stack meta or a *.bias "
                    "get_attr); name-based precision protection cannot "
                    "match it",
                )
                continue
            bias_node_new: fx.Node | None = None
            if isinstance(bias_arg_new, torch.Tensor):
                b_cand_new = bias_arg_new
            elif isinstance(bias_arg_new, fx.Node) and bias_arg_new.op == "get_attr":
                try:
                    b_cand_new = resolve_attr(gm, str(bias_arg_new.target))
                except (AttributeError, TypeError) as exc:
                    _record_decline(
                        node,
                        f"unresolvable bias get_attr {str(bias_arg_new.target)!r} "
                        f"({type(exc).__name__}: {exc})",
                    )
                    continue
                bias_node_new = bias_arg_new
            else:
                bias_desc = (
                    f"{bias_arg_new.op} node {bias_arg_new.name!r}"
                    if isinstance(bias_arg_new, fx.Node)
                    else type(bias_arg_new).__name__
                )
                _record_decline(
                    node,
                    f"unsupported bias form: {bias_desc} "
                    "(expected a get_attr node or a tensor)",
                )
                continue
            if not isinstance(b_cand_new, torch.Tensor):
                _record_decline(
                    node,
                    f"unsupported bias form: get_attr {str(bias_arg_new.target)!r} "
                    f"resolves to {type(b_cand_new).__name__}, not a tensor",
                )
                continue
            if b_cand_new.is_meta:
                _record_decline(
                    node, "bias tensor is a meta tensor with no concrete storage"
                )
                continue
            if b_cand_new.is_sparse:
                _record_decline(
                    node, "bias tensor is sparse (expected a dense 1D bias)"
                )
                continue
            if b_cand_new.ndim != 1 or b_cand_new.shape != (out_features,):
                _record_decline(
                    node,
                    f"bias shape mismatch: bias shape {tuple(b_cand_new.shape)} "
                    f"vs weight out_features {out_features}",
                )
                continue
            if b_cand_new.dtype != resolved_w.dtype or b_cand_new.device != resolved_w.device:
                _record_decline(node, "bias dtype/device mismatch with the weight")
                continue
            x_node, w_node = cand_x_new, resolved_base
            transform_nodes = resolved_transforms
            w_weight = resolved_w
            bias_tensor = b_cand_new
            b_node = bias_node_new
        elif node.op == "call_function" and node.target in (
            legacy_mm_targets + aten_mm_targets
        ):
            # New-class mm/matmul: aten targets, or a t/permute-of-get_attr
            # weight on a legacy target. Other mm nodes stay silent:
            # computed/placeholder weight operands, and transforms of
            # computed tensors (the attention mm(q, t(computed_k))
            # spelling), are not linear candidates and record no decline.
            if len(node.args) != 2:
                if len(node.args) >= 2 and _is_static_weight_form(node.args[1]):
                    _record_decline(
                        node,
                        f"unsupported argument count {len(node.args)} (expected input, weight)",
                    )
                continue
            cand_x_new, cand_w_new = node.args
            is_candidate = _is_static_weight_form(cand_w_new)
            if not is_candidate:
                continue
            if node.kwargs:
                _record_decline(
                    node, f"unsupported kwargs {sorted(node.kwargs)} (expected none)"
                )
                continue
            if not isinstance(cand_x_new, fx.Node):
                _record_decline(
                    node,
                    f"unsupported input form: {type(cand_x_new).__name__} (expected a node)",
                )
                continue
            if cand_x_new.meta.get("is_static_const", False):
                _record_decline(
                    node, "input is a static constant, not a data-dependent activation"
                )
                continue
            (
                resolved_w,
                resolved_base,
                resolved_transforms,
                in_features,
                out_features,
                weight_err,
                weight_direct,
            ) = _resolve_mat2_weight(cand_w_new)
            if weight_err is not None or resolved_w is None:
                _record_decline(node, weight_err or "unsupported weight form")
                continue
            if weight_direct and _owner_identity(node, None) is None:
                _record_decline(
                    node,
                    "direct tensor weight with no owning-module identity "
                    "(orig_module_name/nn_module_stack meta); name-based "
                    "precision protection cannot match it",
                )
                continue
            x_node, w_node = cand_x_new, resolved_base
            transform_nodes = resolved_transforms
            w_weight = resolved_w
            # Consume a sole-user add(matmul_out, 1-D get_attr bias) only
            # when it is exactly an alpha=1 bias add in the weight dtype;
            # otherwise the mm converts bias-free and the add stays.
            bias_unresolvable: str | None = None
            if len(node.users) == 1:
                user = next(iter(node.users))
                if (
                    user.op == "call_function"
                    and user.target in add_targets
                    and len(user.args) == 2
                    and not (set(user.kwargs) - {"alpha"})
                    and user.kwargs.get("alpha", 1) == 1
                    and not isinstance(user.kwargs.get("alpha", 1), bool)
                ):
                    other = user.args[1] if user.args[0] is node else user.args[0]
                    if isinstance(other, fx.Node) and other.op == "get_attr":
                        try:
                            b_cand_new = resolve_attr(gm, str(other.target))
                        except (AttributeError, TypeError) as exc:
                            bias_unresolvable = (
                                f"unresolvable bias get_attr {str(other.target)!r} "
                                f"({type(exc).__name__}: {exc})"
                            )
                            b_cand_new = None
                        if (
                            isinstance(b_cand_new, torch.Tensor)
                            and not b_cand_new.is_meta
                            and not b_cand_new.is_sparse
                            and b_cand_new.shape == (out_features,)
                            and b_cand_new.dtype == resolved_w.dtype
                            and b_cand_new.device == resolved_w.device
                        ):
                            bias_tensor = b_cand_new
                            b_node = other
                            target_replace_node = user
            if bias_unresolvable is not None:
                _record_decline(node, bias_unresolvable)
                continue
        else:
            continue

        lin = nn.Linear(
            in_features,
            out_features,
            bias=bias_tensor is not None,
            dtype=w_weight.dtype,
            device=w_weight.device,
        )
        with torch.no_grad():
            lin.weight.copy_(w_weight)
            if bias_tensor is not None and lin.bias is not None:
                lin.bias.copy_(bias_tensor.contiguous())
        lin.eval()
        for p in lin.parameters():
            p.requires_grad_(False)

        mod_prefix = _default_prefix(target_replace_node, w_node, b_node, owner_node=node)
        # A lifted ``nn.Linear`` may leave its original module attribute behind
        # after the splice. Reuse that name when the graph no longer references
        # the module or anything inside it: a safety-critical module pattern
        # (``action_head``) must keep the name the protection policy matches on.
        # The reference set must include ``get_attr`` targets under the prefix
        # (``a.weight``), otherwise overwriting ``gm.a`` would silently rebind a
        # live attribute to the rebuilt Linear's parameters. Exclude the
        # weight/bias ``get_attr`` nodes solely consumed by this call since
        # replacing ``target_replace_node`` makes them dead immediately.
        # A transform node counts as consumed only when this call is its
        # sole remaining user (through the node / bias-add being replaced);
        # a shared transform keeps the base get_attr live, so the owned
        # module name must not be rebound below (MKT-1330 fix round 1).
        consumed_nodes = {node, target_replace_node} | {
            transform
            for transform in transform_nodes
            if set(transform.users.keys()) <= {node, target_replace_node}
        }
        solely_consumed_attrs = {
            attr
            for attr in (w_node, b_node)
            if attr is not None and set(attr.users.keys()) <= consumed_nodes
        }
        used_modules = {str(n.target) for n in gm.graph.nodes if n.op == "call_module"}
        used_attrs = {
            str(n.target)
            for n in gm.graph.nodes
            if n.op == "get_attr" and n not in solely_consumed_attrs
        }

        if mod_prefix not in existing_names and not hasattr(gm, mod_prefix):
            mod_name = mod_prefix
            existing_names.add(mod_name)
        elif (
            not _references_prefix(mod_prefix, used_modules)
            and not _references_prefix(mod_prefix, used_attrs)
            and hasattr(gm, mod_prefix)
        ):
            mod_name = mod_prefix
        else:
            mod_name = _fresh_name(mod_prefix)
        gm.add_submodule(mod_name, lin)
        with gm.graph.inserting_before(target_replace_node):
            call_lin = gm.graph.call_module(mod_name, (x_node,))
            if weight_direct and target_replace_node is not node:
                # The identity the gate/naming read lives on the
                # conversion node (the mm behind a consumed bias-add);
                # merge it under the target meta so protection lookups
                # on the new call see the same identity the name came
                # from. Target keys win on conflict.
                call_lin.meta.update(node.meta)
            call_lin.meta.update(target_replace_node.meta)
        target_replace_node.replace_all_uses_with(call_lin)
        count += 1

    if count > 0:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return count


def _normalize_conv2d_pair(val: Any, default: int) -> tuple[int, int] | None:
    if val is None:
        return (default, default)
    if type(val) is int:
        return (val, val)
    if (
        isinstance(val, (tuple, list))
        and len(val) == 2
        and all(type(v) is int for v in val)
    ):
        return (val[0], val[1])
    return None


def resynthesize_conv2d_modules(gm: fx.GraphModule) -> int:
    """Convert static-weight ``F.conv2d`` / ``aten.conv2d`` calls into ``nn.Conv2d`` modules."""
    conv_targets = (
        F.conv2d,
        torch.conv2d,
        torch.ops.aten.conv2d.default,
    )
    existing_names = {name for name, _ in gm.named_modules()}
    count = 0

    def _fresh_name(base: str) -> str:
        idx = 0
        while f"{base}_{idx}" in existing_names or hasattr(gm, f"{base}_{idx}"):
            idx += 1
        name = f"{base}_{idx}"
        existing_names.add(name)
        return name

    def _references_prefix(prefix: str, targets: set[str]) -> bool:
        return any(
            target == prefix or target.startswith(f"{prefix}.") for target in targets
        )

    def _resolve_tensor_operand(arg: Any) -> tuple[torch.Tensor | None, fx.Node | None]:
        if isinstance(arg, torch.Tensor):
            return arg, None
        if isinstance(arg, fx.Node) and arg.op == "get_attr":
            try:
                t = resolve_attr(gm, str(arg.target))
            except AttributeError:
                return None, None
            return (t, arg) if isinstance(t, torch.Tensor) else (None, None)
        return None, None

    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target not in conv_targets:
            continue
        if set(node.kwargs) - {"bias", "stride", "padding", "dilation", "groups"}:
            continue
        if len(node.args) < 2 or len(node.args) > 7:
            continue
        x_node = node.args[0]
        if not isinstance(x_node, fx.Node):
            continue
        w_tensor, w_node = _resolve_tensor_operand(node.args[1])
        if w_tensor is None or w_tensor.ndim != 4:
            continue

        bias_arg = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias", None)
        b_tensor: torch.Tensor | None = None
        b_node: fx.Node | None = None
        if bias_arg is not None:
            b_tensor, b_node = _resolve_tensor_operand(bias_arg)
            if b_tensor is None or b_tensor.ndim != 1 or b_tensor.shape[0] != w_tensor.shape[0]:
                continue

        stride_raw = node.args[3] if len(node.args) > 3 else node.kwargs.get("stride", 1)
        padding_raw = node.args[4] if len(node.args) > 4 else node.kwargs.get("padding", 0)
        dilation_raw = node.args[5] if len(node.args) > 5 else node.kwargs.get("dilation", 1)
        groups_raw = node.args[6] if len(node.args) > 6 else node.kwargs.get("groups", 1)

        stride_pair = _normalize_conv2d_pair(stride_raw, 1)
        dilation_pair = _normalize_conv2d_pair(dilation_raw, 1)
        if stride_pair is None or dilation_pair is None or type(groups_raw) is not int or groups_raw < 1:
            continue
        if isinstance(padding_raw, str):
            if padding_raw not in ("valid", "same"):
                continue
            padding_val: tuple[int, int] | str = padding_raw
        else:
            pad_pair = _normalize_conv2d_pair(padding_raw, 0)
            if pad_pair is None:
                continue
            padding_val = pad_pair

        out_channels = int(w_tensor.shape[0])
        if out_channels % groups_raw != 0:
            continue
        in_channels = int(w_tensor.shape[1]) * groups_raw
        kernel_size = (int(w_tensor.shape[2]), int(w_tensor.shape[3]))

        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride_pair,
            padding=padding_val,
            dilation=dilation_pair,
            groups=groups_raw,
            bias=(b_tensor is not None),
            dtype=w_tensor.dtype,
            device=w_tensor.device,
        ).eval()
        with torch.no_grad():
            conv.weight.copy_(w_tensor)
            if b_tensor is not None and conv.bias is not None:
                conv.bias.copy_(b_tensor)
        for p in conv.parameters():
            p.requires_grad_(False)

        orig = node.meta.get("orig_module_name")
        if orig:
            mod_prefix = str(orig).replace(".", "_")
        elif w_node is not None and str(w_node.target).endswith(".weight"):
            mod_prefix = str(w_node.target)[: -len(".weight")].replace(".", "_")
        elif b_node is not None and str(b_node.target).endswith(".bias"):
            mod_prefix = str(b_node.target)[: -len(".bias")].replace(".", "_")
        else:
            mod_prefix = "simplified_conv2d"

        solely_consumed_attrs = {
            attr
            for attr in (w_node, b_node)
            if attr is not None and set(attr.users.keys()) <= {node}
        }
        used_modules = {str(n.target) for n in gm.graph.nodes if n.op == "call_module"}
        used_attrs = {
            str(n.target)
            for n in gm.graph.nodes
            if n.op == "get_attr" and n not in solely_consumed_attrs
        }
        if mod_prefix not in existing_names and not hasattr(gm, mod_prefix):
            mod_name = mod_prefix
            existing_names.add(mod_name)
        elif (
            not _references_prefix(mod_prefix, used_modules)
            and not _references_prefix(mod_prefix, used_attrs)
            and hasattr(gm, mod_prefix)
        ):
            mod_name = mod_prefix
        else:
            mod_name = _fresh_name(mod_prefix)

        gm.add_submodule(mod_name, conv)
        with gm.graph.inserting_before(node):
            call_conv = gm.graph.call_module(mod_name, (x_node,))
            call_conv.meta.update(node.meta)
        node.replace_all_uses_with(call_conv)
        count += 1

    if count > 0:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return count


def resynthesize_modules(
    gm: fx.GraphModule,
    declines: list[RewriteEvent] | None = None,
    *,
    include_conv2d: bool = True,
) -> int:
    """Convert static-weight functional Linear (and optionally Conv2d) calls into leaf modules."""
    count = resynthesize_linear_modules(gm, declines=declines)
    if include_conv2d:
        count += resynthesize_conv2d_modules(gm)
    return count


def _lifted_node_dtype(node: fx.Node) -> Any:
    """Dtype trustworthy enough to stamp on a lifted e-class (MKT-1302).

    Exact export metadata (``tensor_meta``/``val``) wins; otherwise the
    propagated ``markat_dtype`` is used only when actually present.
    ``extract_node_shape_dtype`` defaults a missing ``markat_dtype`` to
    float32 for costing, and that fabricated tag must never reach the
    e-graph, where the identity rules treat tag equality as proof that
    no promotion would be dropped. Missing stays ``None`` (unknown),
    which the rules refuse.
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
    return node.meta.get("markat_dtype")


def _silu_recombination_operand(
    mul_node: fx.Node, algebraic_nodes: set[fx.Node]
) -> fx.Node | None:
    """The ``x`` node when ``mul_node`` is exactly ``mul(x, sigmoid(x))``.

    MKT-1350 lift-time silu recombination (the decomposed-export spelling
    of silu). Guards, all required: one mul operand is a sigmoid node that
    itself lifted algebraically (keyword/opaque or restricted-out sigmoids
    decline), the sigmoid's sole argument is the mul's other operand node
    (identity, so ``mul(sig(x), sig(x))`` and ``mul(x, sig(y))`` decline),
    the sigmoid is single-use with this mul as its only user, and ``x``,
    the sigmoid result, and the mul result all carry the same known dtype
    among the four measured real floating dtypes (fp16/bf16/fp32/fp64).
    Integral inputs promote under sigmoid but fused silu rejects them,
    complex and reduced-precision floats were not measured, and unknown
    dtypes must not license the rewrite -- all decline and keep the
    decomposed form.
    Operand order does not matter: IEEE multiplication is commutative
    under rounding, so ``mul(sig(x), x)`` is the same decomposition.
    Returns ``None`` for every non-matching shape.
    """
    if len(mul_node.args) != 2:
        return None
    left, right = mul_node.args
    if not isinstance(left, fx.Node) or not isinstance(right, fx.Node):
        return None
    mul_dtype = _lifted_node_dtype(mul_node)
    for sig_node, x_node in ((left, right), (right, left)):
        if sig_node not in algebraic_nodes:
            continue
        descriptor = lookup_op(sig_node)
        if descriptor is None or descriptor.name != "sigmoid":
            continue
        if len(sig_node.args) != 1 or sig_node.args[0] is not x_node:
            continue
        if set(sig_node.users) != {mul_node}:
            continue
        x_dtype = _lifted_node_dtype(x_node)
        if x_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            continue
        if _lifted_node_dtype(sig_node) != x_dtype or mul_dtype != x_dtype:
            continue
        return x_node
    return None


def emit_gelu_tanh_fx(fx_graph: fx.Graph, x_val: Any) -> Any:
    """Emit pure FP16-safe tanh-GELU without ``Pow`` (avoids TRT 10 PWN failures)."""
    x2 = fx_graph.call_function(operator.mul, (x_val, x_val))
    with fx_graph.inserting_after(x2):
        x3 = fx_graph.call_function(operator.mul, (x2, x_val))
    with fx_graph.inserting_after(x3):
        cx3 = fx_graph.call_function(operator.mul, (x3, 0.044715))
    with fx_graph.inserting_after(cx3):
        inner = fx_graph.call_function(operator.add, (x_val, cx3))
    with fx_graph.inserting_after(inner):
        scaled = fx_graph.call_function(operator.mul, (inner, 0.7978845608028654))
    with fx_graph.inserting_after(scaled):
        th = fx_graph.call_function(torch.tanh, (scaled,))
    with fx_graph.inserting_after(th):
        one_p = fx_graph.call_function(operator.add, (th, 1.0))
    with fx_graph.inserting_after(one_p):
        half_x = fx_graph.call_function(operator.mul, (x_val, 0.5))
    with fx_graph.inserting_after(half_x):
        return fx_graph.call_function(operator.mul, (half_x, one_p))


def _saturate_egraph_island(eg_obj: Any, rules: list[Any], config: AlgebraicConfig) -> list[str]:
    """Run stratified (Tier 1 -> Tier 2) or standard saturation on one island."""
    if getattr(config, "unified_egraph_mode", False) and hasattr(eg_obj, "saturate_stratified"):
        total_limit = max(1, int(config.egraph_node_limit))
        num_nodes_val = getattr(eg_obj, "num_nodes", 0)
        base_nodes = (
            int(num_nodes_val)
            if isinstance(num_nodes_val, int) and not isinstance(num_nodes_val, bool)
            else 0
        )
        if total_limit <= base_nodes:
            tier1_limit = total_limit
        else:
            tier1_limit = base_nodes + max(1, (total_limit - base_nodes) // 2)
        return eg_obj.saturate_stratified(
            rules,
            tier1_max_iterations=config.egraph_max_iterations,
            tier1_node_limit=tier1_limit,
            tier2_max_iterations=config.egraph_max_iterations,
            tier2_node_limit=total_limit,
        )
    return eg_obj.saturate(
        rules,
        max_iterations=config.egraph_max_iterations,
        node_limit=config.egraph_node_limit,
    )


_STATIC_BINARY_OPS: dict[Any, Any] = {
    operator.sub: operator.sub,
    operator.add: operator.add,
    operator.mul: operator.mul,
    operator.truediv: operator.truediv,
    torch.matmul: torch.matmul,
}

_STATIC_PURE_TENSOR_OPS: frozenset[Any] = frozenset(
    {
        torch.narrow,
        torch.cat,
        torch.transpose,
        torch.permute,
        torch.reshape,
        torch.flatten,
        torch.unsqueeze,
        torch.squeeze,
        torch.t,
        torch.clone,
        torch.ops.aten.t.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.narrow.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.view.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.select.int,
        torch.ops.aten.cat.default,
        torch.ops.aten.clone.default,
    }
)

_UNRESOLVED = object()


def _resolve_static_arg(gm: fx.GraphModule, arg: Any) -> Any:
    if isinstance(arg, fx.Node):
        res = _resolve_static_fx(gm, arg)
        return _UNRESOLVED if res is None else res
    if isinstance(arg, tuple):
        items = [_resolve_static_arg(gm, item) for item in arg]
        return _UNRESOLVED if any(item is _UNRESOLVED for item in items) else tuple(items)
    if isinstance(arg, list):
        items = [_resolve_static_arg(gm, item) for item in arg]
        return _UNRESOLVED if any(item is _UNRESOLVED for item in items) else items
    return arg


def _resolve_static_fx(gm: fx.GraphModule, val: Any) -> torch.Tensor | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return torch.tensor(val)
    if not isinstance(val, fx.Node):
        return None
    if val.op == "get_attr":
        t = resolve_attr(gm, str(val.target))
        return t if isinstance(t, torch.Tensor) else None
    if val.op == "call_function":
        resolved_args = [_resolve_static_arg(gm, a) for a in val.args]
        if any(a is _UNRESOLVED for a in resolved_args):
            return None
        resolved_kwargs = {
            k: _resolve_static_arg(gm, v) for k, v in val.kwargs.items()
        }
        if any(v is _UNRESOLVED for v in resolved_kwargs.values()):
            return None
        with torch.no_grad():
            if val.target is operator.neg and not resolved_kwargs:
                out = -resolved_args[0]
                return out if isinstance(out, torch.Tensor) else torch.tensor(out)
            fn = _STATIC_BINARY_OPS.get(val.target)
            if fn is not None and not resolved_kwargs:
                out = fn(resolved_args[0], resolved_args[1])
                return out if isinstance(out, torch.Tensor) else torch.tensor(out)
            if val.target in _STATIC_PURE_TENSOR_OPS:
                out = val.target(*resolved_args, **resolved_kwargs)
                return out if isinstance(out, torch.Tensor) else None
    return None


def run_egraph_simplification(
    gm: fx.GraphModule,
    config: AlgebraicConfig,
    hardware: HardwareProfile,
    example_inputs: tuple[Any, ...] | None = None,
    dynamic_shapes: Any | None = None,
    skip_rewrites: set[str] | None = None,
    restrict_nodes: set[fx.Node] | None = None,
    resynthesize: bool = True,
    cost_stats: dict[str, int] | None = None,
    target_backend: TargetBackendProfile | None = None,
    skip_entry_metadata: bool = False,
    cost_surrogate: Any | None = None,
    protected_module_patterns: Sequence[str] = (),
) -> list[RewriteEvent]:
    """Run local equality saturation over algebraic tensor subgraphs in `gm`.

    ``restrict_nodes`` limits lifting to the given FX nodes; every other node is
    lifted as an opaque leaf, so the island is exactly the requested subgraph.
    This is what :mod:`markat.passes.block_templates` uses to saturate one block
    instance per call and to fall back to per-block saturation.

    The restriction is on *lifting and splicing only*. These steps still operate
    on the whole graph: ``propagate_metadata``, graph-wide
    ``eliminate_dead_code``, ``fold_constants``, ``resynthesize_linear_modules``,
    ``_cleanup_unused_submodules_and_buffers``, ``lint`` and ``recompile``. Dead
    code removal after a splice can therefore delete nodes outside
    ``restrict_nodes`` when the splice made them unreachable (observed: a branch
    whose only consumer was inside the restricted island). Callers that need a
    strictly local effect must keep every out-of-island node reachable from the
    graph output.

    ``resynthesize`` controls the final ``matmul + bias -> nn.Linear`` rewrite.
    The hierarchical template pass disables it on the representative clone so
    the emitted rewrite is a pure call graph that can be remapped onto every
    isomorphic instance; it is enabled again on the real graph afterwards.
    Since MKT-1391 the probe (``resynthesize=False``) lifts whole-block
    SDPA/LayerNorm nodes too, so saturation and congruence see across
    them; the recipe builder in ``markat.passes.block_templates`` maps an
    emitted whole-block step back to its original node only when the
    canonical operands are unchanged, and rejects the recipe (deterministic
    per-instance fallback) when they changed -- the probe opacity now
    applies exactly where extraction would duplicate an instance's aten
    original as dead graph weight.

    ``cost_stats`` (MKT-1341) optionally collects exact integer counters for
    this invocation: ``egraph_calls``, ``egraph_nodes_scanned`` (graph size
    at entry), ``egraph_lifted_nodes``, and -- only when saturation ran --
    ``egraph_iterations``, ``egraph_eclasses`` and ``egraph_enodes`` at
    saturation, plus ``egraph_triggered_rules``.

    Saturation runs per connected island of lifted nodes (MKT-1376): the
    lifted graph is decomposed at non-lifted separators and each island's
    closure is copied into its own e-graph, saturated under
    ``egraph_node_limit``, priced, and spliced independently, in graph
    order. An island at or over the limit declines with a diagnostic while
    sibling islands still land; the counters above sum over the landed
    saturations (a landed joint merge replaces its members' counters, and
    a declined joint attempt contributes nothing). Acceptance is per
    island too: besides the legacy strict
    work-cost improvement, an island whose work cost ties at the typical
    binding (with no sampled endpoint regression) accepts when its
    deterministic size (materialised e-node count, FX call count, then
    parameter/activation bytes) strictly improves, and the size delta is
    recorded on the island's event. The size-tie path is off when
    ``resynthesize`` is false (representative clones; see the acceptance
    site).

    MKT-1388: islands are evaluated standalone first, then landed per
    separator-adjacent cluster (``_adjacent_island_clusters``). A cluster
    with any declined island (all-accepted clusters keep their standalone
    events) gets one joint saturation/extraction attempt over the merged
    sink closure, spliced only when the joint form is cost-monotone
    against the joint pre-lift form, emits strictly fewer FX nodes than
    the standalone baseline (accepted post counts plus declined pre
    counts), and no sink dtype-declines under the joint selection; every
    other outcome -- the joint copy at/over the node limit included --
    lands the standalone islands unchanged. Merging is off when
    ``resynthesize`` is false, so representative-clone recipes keep
    standalone semantics.
    """
    if not config.enable_egraph:
        return []

    # The reported rule list is data-dependent, so the bisect key uses a stable
    # synthetic rule name instead of the joined triggered-rule names.
    egraph_key = next_rewrite_key(gm, "algebraic_egraph", "egraph_saturation")
    if skip_rewrites and egraph_key in skip_rewrites:
        return []

    # Missing-extension decline (dual-engine collapse S2): the Rust engine
    # is the only engine, so without ``markat._egraph_rs`` this pass cannot
    # run. Decline the whole pass with a diagnostic — mirroring the
    # per-island node-limit decline — instead of letting the construction
    # ``RuntimeError`` bubble out of ``simplify()``. The graph has not been
    # touched yet (no lift, no metadata propagation), so it is returned
    # exactly as entered. Every later ``make_egraph()`` in this pass
    # (``_copy_island_egraph``) is unreachable on this path.
    try:
        eg = make_egraph()
    except RuntimeError as err:
        if "markat._egraph_rs is not installed" not in str(err):
            raise
        return [
            RewriteEvent(
                phase="algebraic_egraph",
                rule_name="egraph_declined_missing_extension",
                description=(
                    f"Declined e-graph saturation: {err}; "
                    f"graph left unchanged"
                ),
                rewrite_id=egraph_key,
            )
        ]

    if cost_stats is not None:
        cost_stats["egraph_calls"] = cost_stats.get("egraph_calls", 0) + 1
        cost_stats["egraph_nodes_scanned"] = (
            cost_stats.get("egraph_nodes_scanned", 0) + len(gm.graph.nodes)
        )

    if not skip_entry_metadata:
        propagate_metadata(gm, example_inputs, dynamic_shapes=dynamic_shapes)
    modules = dict(gm.named_modules())
    fx_to_cid: dict[fx.Node, int] = {}
    sdpa_gqa_cids: set[int] = set()
    cid_to_leaf_fx: dict[int, fx.Node] = {}
    algebraic_nodes: set[fx.Node] = set()

    def _lift_arg(arg: Any) -> int | None:
        if isinstance(arg, fx.Node):
            return fx_to_cid.get(arg)
        if isinstance(arg, bool):
            return None
        if isinstance(arg, int):
            # MKT-1368: an int literal stays an int scalar e-node. Stamping
            # it float (the old behaviour) made splice re-emit ``32.0`` for
            # an original ``32``, and torch promotes an integral tensor by a
            # weak float literal to Float32 -- flipping the result dtype
            # under an Int64 class meta (#316).
            ival = int(arg)
            return eg.add(
                ENode("scalar", (), (ival,)),
                ClassMeta(shape=(), dtype=torch.int64, is_const=True, scalar_val=ival),
            )
        if isinstance(arg, float):
            fval = float(arg)
            return eg.add(
                ENode("scalar", (), (fval,)),
                ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=fval),
            )
        return None

    # 1. Lift FX graph into E-Graph
    unified_mode = bool(getattr(config, "unified_egraph_mode", False))
    linear_weight_buf_idx = 0

    def _lift_static_tensor_leaf(
        tensor: torch.Tensor, before_node: fx.Node, prefix: str
    ) -> int:
        nonlocal linear_weight_buf_idx
        buf_name = f"{prefix}_{linear_weight_buf_idx}"
        linear_weight_buf_idx += 1
        t_val = tensor.detach().contiguous()
        gm.register_buffer(buf_name, t_val)
        with gm.graph.inserting_before(before_node):
            fx_attr = gm.graph.get_attr(buf_name)
            fx_attr.meta["markat_shape"] = tuple(t_val.shape)
            fx_attr.meta["markat_dtype"] = t_val.dtype
            fx_attr.meta["is_static_const"] = True
        s_val = float(t_val.item()) if t_val.numel() == 1 else None
        c_bounds = None if t_val.numel() == 1 else _tensor_const_bounds(t_val)
        c_id = eg.add(
            ENode("leaf", (), (fx_attr.name,)),
            ClassMeta(
                shape=tuple(t_val.shape),
                dtype=t_val.dtype,
                is_const=True,
                scalar_val=s_val,
                const_bounds=c_bounds,
            ),
        )
        cid_to_leaf_fx[c_id] = fx_attr
        return c_id

    for node in gm.graph.nodes:
        if node.op == "output":
            continue

        shape, dtype = extract_node_shape_dtype(node)
        dtype = _lifted_node_dtype(node)
        is_const = bool(node.meta.get("is_static_const", node.op == "get_attr"))

        if (
            not _is_algebraic_node(
                node,
                modules,
                unified_mode=unified_mode,
                allow_module_lifting=resynthesize,
            )
            # A contiguous call feeding an opaque consumer is load-bearing:
            # lifting it would let ``contiguous(x) == x`` fold away the
            # materialization the consumer's layout contract depends on.
            # MKT-1349: the same direct-edge gate for clone (opaque/output/
            # direct-contraction consumers keep the copy opaque).
            or _is_load_bearing_contiguous(node, modules)
            or _is_load_bearing_clone(node, modules)
            or (restrict_nodes is not None and node not in restrict_nodes)
            or (
                protected_module_patterns
                and node.op == "call_module"
                and any(
                    fnmatch.fnmatchcase(str(node.target), pat)
                    for pat in protected_module_patterns
                )
            )
            # MKT-1391: the block-template recipe probe (``resynthesize``
            # is False) lifts whole-block ops like unrestricted runs. The
            # slice-1 blanket opacity existed because a lifted
            # SDPA/LayerNorm spliced as a *new* emitted step on the
            # representative, and recipe instantiation inserted that step
            # into every instance while the instance's own aten node
            # survived as a dead leaf (measured on the real SmolVLA scene:
            # +225 dead call nodes). The recipe builder now maps an
            # emitted whole-block step back to the representative's own
            # original node when its canonical operands are unchanged
            # (instantiation reuses each instance's own node), and rejects
            # the recipe -- deterministic per-instance fallback on the
            # real graph -- when the operands changed, which is exactly
            # where extraction would duplicate/erase wrongly.
        ):
            scalar_val: float | None = None
            const_bounds: tuple[float, float, bool] | None = None
            interval: tuple[float, float] | None = None
            if node.op == "get_attr":
                val = resolve_attr(gm, str(node.target))
                if isinstance(val, torch.Tensor) and val.numel() == 1:
                    scalar_val = float(val.item())
                elif is_const:
                    const_bounds = _tensor_const_bounds(val)
                    interval = _tensor_const_interval(val)
            cid = eg.add(
                ENode("leaf", (), (node.name,)),
                ClassMeta(
                    shape=shape,
                    dtype=dtype,
                    is_const=is_const,
                    scalar_val=scalar_val,
                    const_bounds=const_bounds,
                    interval=interval,
                ),
            )
            fx_to_cid[node] = cid
            cid_to_leaf_fx[cid] = node
            continue

        # Algebraic node: lower to canonical E-Graph ops
        lifted_cid: int | None = None
        if node.op == "call_module":
            mod = modules[str(node.target)]
            if type(mod) is nn.Linear:
                lin_mod = mod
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
                        # Record where this synthetic constant came from so the
                        # block-template pass can rebuild it from every isomorphic
                        # instance's own module weight instead of copying one
                        # instance's values.
                        wt_fx.meta["markat_template_weight"] = ("weight_t", node.name)
                    wt_cid = eg.add(
                        ENode("leaf", (), (wt_fx.name,)),
                        ClassMeta(
                            shape=tuple(wt_tensor.shape),
                            dtype=wt_tensor.dtype,
                            is_const=True,
                            const_bounds=_tensor_const_bounds(wt_tensor),
                        ),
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
                            b_fx.meta["markat_template_weight"] = ("bias", node.name)
                        b_cid = eg.add(
                            ENode("leaf", (), (b_fx.name,)),
                            ClassMeta(
                                shape=tuple(b_tensor.shape),
                                dtype=b_tensor.dtype,
                                is_const=True,
                                const_bounds=_tensor_const_bounds(b_tensor),
                            ),
                        )
                        cid_to_leaf_fx[b_cid] = b_fx
                        lifted_cid = eg.add(
                            ENode("add", (mm_cid, b_cid)),
                            ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                        )
                    else:
                        lifted_cid = mm_cid
            elif type(mod) in (nn.Conv1d, nn.Conv2d, nn.Conv3d):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None and all(isinstance(v, int) for v in (*mod.stride, *mod.padding, *mod.dilation)):
                    w_cid = _lift_static_tensor_leaf(mod.weight, node, "_eg_conv_w")
                    conv_args: list[int] = [x_cid, w_cid]
                    if mod.bias is not None:
                        conv_args.append(_lift_static_tensor_leaf(mod.bias, node, "_eg_conv_b"))
                    conv_op = (
                        "conv1d"
                        if isinstance(mod, nn.Conv1d)
                        else ("conv2d" if isinstance(mod, nn.Conv2d) else "conv3d")
                    )
                    conv_attrs = (
                        *(int(v) for v in mod.stride),
                        *(int(v) for v in mod.padding),
                        *(int(v) for v in mod.dilation),
                        int(mod.groups),
                    )
                    lifted_cid = eg.add(
                        ENode(conv_op, tuple(conv_args), conv_attrs),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif type(mod) is nn.ConvTranspose2d:
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    w_cid = _lift_static_tensor_leaf(mod.weight, node, "_eg_convt_w")
                    ct_args: list[int] = [x_cid, w_cid]
                    if mod.bias is not None:
                        ct_args.append(_lift_static_tensor_leaf(mod.bias, node, "_eg_convt_b"))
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
                    lifted_cid = eg.add(
                        ENode("conv_transpose2d", tuple(ct_args), ct_attrs),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif type(mod) in (nn.BatchNorm1d, nn.BatchNorm2d):
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None and mod.running_mean is not None and mod.running_var is not None:
                    bn_args = [x_cid]
                    has_w = mod.weight is not None
                    has_b = mod.bias is not None
                    if has_w:
                        bn_args.append(_lift_static_tensor_leaf(mod.weight, node, "_eg_bn_w"))
                    if has_b:
                        bn_args.append(_lift_static_tensor_leaf(mod.bias, node, "_eg_bn_b"))
                    bn_args.append(_lift_static_tensor_leaf(mod.running_mean, node, "_eg_bn_rm"))
                    bn_args.append(_lift_static_tensor_leaf(mod.running_var, node, "_eg_bn_rv"))
                    bn_attrs = (
                        float(mod.momentum if mod.momentum is not None else 0.1),
                        float(mod.eps),
                        1,
                        int(has_w),
                        int(has_b),
                        1,
                        1,
                    )
                    lifted_cid = eg.add(
                        ENode("batch_norm", tuple(bn_args), bn_attrs),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif type(mod) is nn.LayerNorm:
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    ln_args = [x_cid]
                    if mod.weight is not None:
                        ln_args.append(_lift_static_tensor_leaf(mod.weight, node, "_eg_ln_w"))
                    if mod.bias is not None:
                        ln_args.append(_lift_static_tensor_leaf(mod.bias, node, "_eg_ln_b"))
                    ln_attrs = (tuple(int(d) for d in mod.normalized_shape), float(mod.eps), 1)
                    lifted_cid = eg.add(
                        ENode("layer_norm", tuple(ln_args), ln_attrs),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif getattr(nn, "RMSNorm", None) is not None and type(mod) is nn.RMSNorm:
                x_cid = _lift_arg(node.args[0])
                if x_cid is not None:
                    rms_args = [x_cid]
                    if mod.weight is not None:
                        rms_args.append(_lift_static_tensor_leaf(mod.weight, node, "_eg_rms_w"))
                    rms_eps = float(mod.eps) if mod.eps is not None else 1e-6
                    rms_attrs = (tuple(int(d) for d in mod.normalized_shape), rms_eps)
                    lifted_cid = eg.add(
                        ENode("rms_norm", tuple(rms_args), rms_attrs),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )

        elif unified_mode and _is_detach_node(node):
            c0 = _lift_arg(node.args[0])
            if c0 is not None:
                lifted_cid = eg.add(
                    ENode("detach", (c0,)),
                    ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                )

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
                # MKT-1350: a decomposed silu ``mul(x, sigmoid(x))`` lifts
                # directly to the canonical fused ``silu(x)`` e-node (the
                # addmm-style lift-time placement, so both engines share
                # the lift and the single-use sigmoid needs no separate
                # extraction). Every guard failure keeps the plain mul.
                silu_x = _silu_recombination_operand(node, algebraic_nodes)
                silu_cid = _lift_arg(silu_x) if silu_x is not None else None
                if silu_x is not None and silu_cid is not None:
                    lifted_cid = eg.add(ENode("silu", (silu_cid,)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
                else:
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
            elif op_name in ("relu", "gelu", "silu", "sigmoid") and len(node.args) == 1:
                c0 = _lift_arg(node.args[0])
                if c0 is not None:
                    lifted_cid = eg.add(ENode(op_name, (c0,)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif op_name in ("matmul", "mm", "bmm") and len(node.args) == 2:
                c0, c1 = _lift_arg(node.args[0]), _lift_arg(node.args[1])
                if c0 is not None and c1 is not None:
                    lifted_cid = eg.add(ENode("matmul", (c0, c1)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif (
                op_name == "addmm"
                and len(node.args) in (3, 5)
                and _addmm_beta_alpha_is_one(node)
            ):
                # MKT-1348: canonical expansion to ``add(matmul(mat1, mat2),
                # input)`` -- the same form ``linear``/``nn.Linear`` lift to
                # below, so the existing matmul rules (absorb, assoc,
                # affine) match across the bias add and no new e-node kind
                # (or per-engine rule copy) is needed. The gate already
                # validated beta/alpha == numeric 1; re-validating here
                # keeps the lowering sound on its own. Splice re-emits the
                # canonical matmul+add (exactly how ``mm`` splices to
                # ``torch.matmul``), and the post-splice resynthesis folds
                # a static-weight matmul+ bias-add back into ``nn.Linear``.
                c_in = _lift_arg(node.args[0])
                c1, c2 = _lift_arg(node.args[1]), _lift_arg(node.args[2])
                if c_in is not None and c1 is not None and c2 is not None:
                    mm_cid = eg.add(
                        ENode("matmul", (c1, c2)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
                    lifted_cid = eg.add(
                        ENode("add", (mm_cid, c_in)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "einsum" and len(node.args) >= 3:
                equation = node.args[0]
                raw_operands = node.args[1:]
                if len(raw_operands) == 2:
                    c0, c1 = _lift_arg(raw_operands[0]), _lift_arg(raw_operands[1])
                    if c0 is not None and c1 is not None:
                        lifted_cid = _lower_einsum(eg, equation, c0, c1, shape)
            elif op_name == "cat" and len(node.args) >= 1:
                raw_tensors = node.args[0]
                dim = node.args[1] if len(node.args) >= 2 else node.kwargs.get("dim", 0)
                if isinstance(raw_tensors, (tuple, list)) and raw_tensors:
                    operand_cids = [_lift_arg(item) for item in raw_tensors]
                    if all(cid is not None for cid in operand_cids):
                        lifted_cid = _lower_cat(
                            eg,
                            [cid for cid in operand_cids if cid is not None],
                            dim,
                            shape,
                        )
            elif op_name == "getitem" and len(node.args) == 2:
                base_node, index = node.args[0], node.args[1]
                if isinstance(base_node, fx.Node):
                    base_descriptor = lookup_op(base_node)
                    split_source: fx.Node | None = None
                    if (
                        base_descriptor is not None
                        and base_descriptor.name in ("split", "chunk")
                        and base_node.args
                        and isinstance(base_node.args[0], fx.Node)
                    ):
                        split_source = base_node.args[0]
                    target = split_source if split_source is not None else base_node
                    target_cid = fx_to_cid.get(target)
                    if target_cid is not None:
                        target_shape = symbolic_shape(
                            eg.classes[eg.find(target_cid)].meta.shape
                        )
                        bounds: tuple[int, int, int] | None = None
                        if target_shape is not None:
                            if split_source is not None:
                                bounds = _split_component_bounds(
                                    target_shape, base_node, index
                                )
                            else:
                                bounds = symbolic_slice_bounds(target_shape, index)
                        if bounds is not None:
                            guard = (
                                PRUNABLE_SLICE
                                if _matmul_single_use(target)
                                else PLAIN_SLICE
                            )
                            lifted_cid = eg.add(
                                ENode("slice", (target_cid,), (*bounds, guard)),
                                ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                            )
            elif op_name in ("conv1d_functional", "conv2d_functional"):
                dims = 1 if op_name == "conv1d_functional" else 2
                spelling_conv = _conv_spelling(node, dims)
                if spelling_conv is not None:
                    x_node, w_node, b_node, conv_attrs = spelling_conv
                    c_x = _lift_arg(x_node)
                    c_w = _lift_arg(w_node)
                    c_b = _lift_arg(b_node) if b_node is not None else None
                    if (
                        c_x is not None
                        and c_w is not None
                        and (b_node is None or c_b is not None)
                    ):
                        x_shape = concrete_shape(eg.classes[eg.find(c_x)].meta.shape)
                        w_shape = concrete_shape(eg.classes[eg.find(c_w)].meta.shape)
                        b_shape = (
                            concrete_shape(eg.classes[eg.find(c_b)].meta.shape)
                            if c_b is not None
                            else None
                        )
                        groups = conv_attrs[-1]
                        conv_ok = False
                        out_shape: Any = shape
                        out_dtype: Any = dtype
                        if x_shape is not None and w_shape is not None:
                            x_dtype = _lifted_node_dtype(x_node)
                            w_dtype = _lifted_node_dtype(w_node)
                            b_dtype = _lifted_node_dtype(b_node) if b_node is not None else x_dtype
                            node_dt = _lifted_node_dtype(node)
                            if (
                                len(x_shape) == 2 + dims
                                and len(w_shape) == 2 + dims
                                and x_shape[1] % groups == 0
                                and w_shape[0] % groups == 0
                                and w_shape[1] == x_shape[1] // groups
                                and (c_b is None or b_shape == (w_shape[0],))
                                and x_dtype in _MEASURED_FLOAT_DTYPES
                                and w_dtype == x_dtype
                                and b_dtype == x_dtype
                                and (node_dt is None or node_dt == x_dtype)
                            ):
                                spatial_out = tuple(
                                    (
                                        x_shape[2 + d]
                                        + 2 * conv_attrs[dims + d]
                                        - conv_attrs[2 * dims + d] * (w_shape[2 + d] - 1)
                                        - 1
                                    )
                                    // conv_attrs[d]
                                    + 1
                                    for d in range(dims)
                                )
                                if all(s > 0 for s in spatial_out):
                                    out_shape = (x_shape[0], w_shape[0], *spatial_out)
                                    out_dtype = x_dtype
                                    conv_ok = True
                        elif dims == 2:
                            conv_ok = True
                        if conv_ok:
                            conv_args = (c_x, c_w) if c_b is None else (c_x, c_w, c_b)
                            lifted_cid = eg.add(
                                ENode("conv1d" if dims == 1 else "conv2d", conv_args, conv_attrs),
                                ClassMeta(shape=out_shape, dtype=out_dtype, is_const=is_const),
                            )
            elif op_name == "conv3d_functional":
                spelling_c3 = _conv3d_spelling(node)
                if spelling_c3 is not None:
                    x_node, w_node, b_node, c3_attrs = spelling_c3
                    c_x = _lift_arg(x_node)
                    c_w = _lift_arg(w_node)
                    c_b = _lift_arg(b_node) if b_node is not None else None
                    if (
                        c_x is not None
                        and c_w is not None
                        and (b_node is None or c_b is not None)
                    ):
                        x_shape = concrete_shape(eg.classes[eg.find(c_x)].meta.shape)
                        w_shape = concrete_shape(eg.classes[eg.find(c_w)].meta.shape)
                        b_shape = (
                            concrete_shape(eg.classes[eg.find(c_b)].meta.shape)
                            if c_b is not None
                            else None
                        )
                        groups = c3_attrs[9]
                        x_dtype = _lifted_node_dtype(x_node)
                        w_dtype = _lifted_node_dtype(w_node)
                        b_dtype = _lifted_node_dtype(b_node) if b_node is not None else x_dtype
                        node_dt = _lifted_node_dtype(node)
                        if (
                            x_shape is not None
                            and w_shape is not None
                            and len(x_shape) == 5
                            and len(w_shape) == 5
                            and x_shape[1] % groups == 0
                            and w_shape[0] % groups == 0
                            and w_shape[1] == x_shape[1] // groups
                            and (c_b is None or b_shape == (w_shape[0],))
                            and x_dtype in _MEASURED_FLOAT_DTYPES
                            and w_dtype == x_dtype
                            and b_dtype == x_dtype
                            and (node_dt is None or node_dt == x_dtype)
                        ):
                            spatial_out = tuple(
                                (
                                    x_shape[2 + d]
                                    + 2 * c3_attrs[3 + d]
                                    - c3_attrs[6 + d] * (w_shape[2 + d] - 1)
                                    - 1
                                )
                                // c3_attrs[d]
                                + 1
                                for d in range(3)
                            )
                            if all(s > 0 for s in spatial_out):
                                conv_args = (c_x, c_w) if c_b is None else (c_x, c_w, c_b)
                                lifted_cid = eg.add(
                                    ENode("conv3d", conv_args, c3_attrs),
                                    ClassMeta(
                                        shape=(x_shape[0], w_shape[0], *spatial_out),
                                        dtype=x_dtype,
                                        is_const=is_const,
                                    ),
                                )
            elif op_name == "conv_transpose2d_functional":
                spelling_tc = _conv_transpose2d_spelling(node)
                if spelling_tc is not None:
                    x_node, w_node, b_node, tc_attrs = spelling_tc
                    c_x = _lift_arg(x_node)
                    c_w = _lift_arg(w_node)
                    c_b = _lift_arg(b_node) if b_node is not None else None
                    if (
                        c_x is not None
                        and c_w is not None
                        and (b_node is None or c_b is not None)
                    ):
                        x_shape = concrete_shape(eg.classes[eg.find(c_x)].meta.shape)
                        w_shape = concrete_shape(eg.classes[eg.find(c_w)].meta.shape)
                        b_shape = (
                            concrete_shape(eg.classes[eg.find(c_b)].meta.shape)
                            if c_b is not None
                            else None
                        )
                        groups = tc_attrs[6]
                        x_dtype = _lifted_node_dtype(x_node)
                        w_dtype = _lifted_node_dtype(w_node)
                        b_dtype = _lifted_node_dtype(b_node) if b_node is not None else x_dtype
                        node_dt = _lifted_node_dtype(node)
                        if (
                            x_shape is not None
                            and w_shape is not None
                            and len(x_shape) == 4
                            and len(w_shape) == 4
                            and x_shape[1] == w_shape[0]
                            and x_shape[1] % groups == 0
                            and (c_b is None or b_shape == (w_shape[1] * groups,))
                            and x_dtype in _MEASURED_FLOAT_DTYPES
                            and w_dtype == x_dtype
                            and b_dtype == x_dtype
                            and (node_dt is None or node_dt == x_dtype)
                        ):
                            spatial_out = tuple(
                                (x_shape[2 + d] - 1) * tc_attrs[d]
                                - 2 * tc_attrs[2 + d]
                                + tc_attrs[7 + d] * (w_shape[2 + d] - 1)
                                + tc_attrs[4 + d]
                                + 1
                                for d in range(2)
                            )
                            if all(s > 0 for s in spatial_out):
                                conv_args = (c_x, c_w) if c_b is None else (c_x, c_w, c_b)
                                lifted_cid = eg.add(
                                    ENode("conv_transpose2d", conv_args, tc_attrs),
                                    ClassMeta(
                                        shape=(x_shape[0], w_shape[1] * groups, *spatial_out),
                                        dtype=x_dtype,
                                        is_const=is_const,
                                    ),
                                )
            elif op_name == "scaled_dot_product_attention":
                # MKT-1379: transparent whole-block lift. The gate validated
                # the spelling; lifting additionally requires PROVABLE
                # concrete operand shapes/dtypes here: q/k/v (and a present
                # mask) classes carry concrete shapes satisfying the SDPA
                # contract (``_sdpa_expected_shape``), one shared measured
                # float dtype, and a node dtype (when known) equal to it.
                # Canonical attrs are (is_causal, has_scale, scale) ints/
                # float -- dropout is the declined-zero spelling and GQA
                # declines, so neither rides in attrs. Splice re-emits the
                # F.* call with exactly these attrs.
                spelling = _sdpa_spelling(node)
                if spelling is not None:
                    mask_node, sdpa_attrs = spelling
                    q_node, k_node, v_node = node.args[0], node.args[1], node.args[2]
                    c_q = _lift_arg(q_node)
                    c_k = _lift_arg(k_node)
                    c_v = _lift_arg(v_node)
                    c_mask = _lift_arg(mask_node) if mask_node is not None else None
                    if (
                        c_q is not None
                        and c_k is not None
                        and c_v is not None
                        and (mask_node is None or c_mask is not None)
                    ):
                        operand_dtypes = [
                            _lifted_node_dtype(q_node),
                            _lifted_node_dtype(k_node),
                            _lifted_node_dtype(v_node),
                        ]
                        mask_dtype = (
                            _lifted_node_dtype(mask_node)
                            if mask_node is not None
                            else None
                        )
                        q_shape = concrete_shape(
                            eg.classes[eg.find(c_q)].meta.shape
                        )
                        k_shape = concrete_shape(
                            eg.classes[eg.find(c_k)].meta.shape
                        )
                        v_shape = concrete_shape(
                            eg.classes[eg.find(c_v)].meta.shape
                        )
                        mask_shape = (
                            concrete_shape(eg.classes[eg.find(c_mask)].meta.shape)
                            if c_mask is not None
                            else None
                        )
                        expected_shape = (
                            _sdpa_expected_shape(
                                q_shape,
                                k_shape,
                                v_shape,
                                mask_shape,
                                bool(sdpa_attrs[0]),
                            )
                            if q_shape is not None
                            and k_shape is not None
                            and v_shape is not None
                            and (mask_node is None or mask_shape is not None)
                            else None
                        )
                        node_dtype = _lifted_node_dtype(node)
                        if (
                            expected_shape is not None
                            and operand_dtypes[0] in _MEASURED_FLOAT_DTYPES
                            and operand_dtypes[0] == operand_dtypes[1] == operand_dtypes[2]
                            and (node_dtype is None or node_dtype == operand_dtypes[0])
                            and (
                                mask_node is None
                                or mask_dtype is torch.bool
                                or mask_dtype in _MEASURED_FLOAT_DTYPES
                            )
                        ):
                            sdpa_args = (c_q, c_k, c_v) + (
                                (c_mask,) if c_mask is not None else ()
                            )
                            lifted_cid = eg.add(
                                ENode("sdpa", sdpa_args, sdpa_attrs),
                                ClassMeta(
                                    shape=expected_shape,
                                    dtype=operand_dtypes[0],
                                    is_const=is_const,
                                ),
                            )
                            if node.kwargs.get("enable_gqa", False):
                                sdpa_gqa_cids.add(eg.find(lifted_cid))
            elif op_name == "layer_norm_functional":
                # MKT-1379: transparent whole-block lift, the norm twin of
                # the SDPA branch. The gate validated the spelling; lifting
                # additionally requires PROVABLE concrete metadata: the
                # input class shape ends with normalized_shape exactly,
                # weight/bias classes (when present) match it, one shared
                # measured float dtype holds across input/affine/node, and
                # the output is the input shape. Canonical attrs are
                # (normalized_shape, eps, cudnn_enable); splice re-emits the
                # ATen default overload with exactly these attrs.
                spelling_ln = _layer_norm_spelling(node)
                if spelling_ln is not None:
                    x_node, w_node, b_node, ln_attrs = spelling_ln
                    normalized_shape = ln_attrs[0]
                    c_x = _lift_arg(x_node)
                    c_w = _lift_arg(w_node) if w_node is not None else None
                    c_b = _lift_arg(b_node) if b_node is not None else None
                    if (
                        c_x is not None
                        and (w_node is None or c_w is not None)
                        and (b_node is None or c_b is not None)
                    ):
                        x_shape = concrete_shape(
                            eg.classes[eg.find(c_x)].meta.shape
                        )
                        w_shape = (
                            concrete_shape(eg.classes[eg.find(c_w)].meta.shape)
                            if c_w is not None
                            else None
                        )
                        b_shape = (
                            concrete_shape(eg.classes[eg.find(c_b)].meta.shape)
                            if c_b is not None
                            else None
                        )
                        x_dtype = _lifted_node_dtype(x_node)
                        node_dtype_ln = _lifted_node_dtype(node)
                        suffix = (
                            x_shape[-len(normalized_shape):]
                            if x_shape is not None and len(normalized_shape) <= len(x_shape)
                            else None
                        )
                        if (
                            x_shape is not None
                            and suffix == normalized_shape
                            and (w_node is None or w_shape == normalized_shape)
                            and (b_node is None or b_shape == normalized_shape)
                            and x_dtype in _MEASURED_FLOAT_DTYPES
                            and (
                                w_node is None
                                or _lifted_node_dtype(w_node) == x_dtype
                            )
                            and (
                                b_node is None
                                or _lifted_node_dtype(b_node) == x_dtype
                            )
                            and (node_dtype_ln is None or node_dtype_ln == x_dtype)
                        ):
                            # (x,) / (x, w) / (x, w, b); a lone bias (kwarg
                            # spelling with weight=None) has no unambiguous
                            # arg tuple and declines to the opaque leaf.
                            if c_w is None and c_b is not None:
                                ln_args = ()
                            elif c_w is not None and c_b is not None:
                                ln_args = (c_x, c_w, c_b)
                            elif c_w is not None:
                                ln_args = (c_x, c_w)
                            else:
                                ln_args = (c_x,)
                            if ln_args:
                                lifted_cid = eg.add(
                                    ENode("layer_norm", ln_args, ln_attrs),
                                    ClassMeta(
                                        shape=x_shape,
                                        dtype=x_dtype,
                                        is_const=is_const,
                                    ),
                                )
            elif op_name == "batch_norm_functional":
                spelling_bn = _batch_norm_spelling(node)
                if spelling_bn is not None:
                    x_node, w_node, b_node, rm_node, rv_node, bn_attrs = spelling_bn
                    c_x = _lift_arg(x_node)
                    opt_nodes = (w_node, b_node, rm_node, rv_node)
                    opt_cids = tuple(
                        _lift_arg(opt) if opt is not None else None
                        for opt in opt_nodes
                    )
                    if c_x is not None and all(
                        opt is None or cid is not None
                        for opt, cid in zip(opt_nodes, opt_cids)
                    ):
                        x_shape = concrete_shape(eg.classes[eg.find(c_x)].meta.shape)
                        x_dtype = _lifted_node_dtype(x_node)
                        node_dt = _lifted_node_dtype(node)
                        if (
                            x_shape is not None
                            and len(x_shape) >= 2
                            and x_dtype in _MEASURED_FLOAT_DTYPES
                            and (node_dt is None or node_dt == x_dtype)
                            and all(
                                concrete_shape(eg.classes[eg.find(cid)].meta.shape) == (x_shape[1],)
                                and _lifted_node_dtype(opt) == x_dtype
                                for opt, cid in zip(opt_nodes, opt_cids)
                                if opt is not None and cid is not None
                            )
                        ):
                            bn_args = (c_x,) + tuple(cid for cid in opt_cids if cid is not None)
                            lifted_cid = eg.add(
                                ENode("batch_norm", bn_args, bn_attrs),
                                ClassMeta(shape=x_shape, dtype=x_dtype, is_const=is_const),
                            )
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
                elif c0 is not None:
                    # MKT-1357: size()-arg spellings resolve from propagated
                    # metadata only under the concrete+consistent contract
                    # in ``_resolve_size_arg_transpose_dims`` (the MKT-1351
                    # reshape precedent); the resolved pair is normalized
                    # absolute, so splice re-emission carries literal dims.
                    # Every other spelling keeps the opaque-leaf fallback.
                    dims = _resolve_size_arg_transpose_dims(node)
                    if dims is not None:
                        lifted_cid = eg.add(
                            ENode("transpose", (c0,), dims),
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
                resolved_dims: tuple[int, ...] | None = None
                if all(isinstance(d, int) for d in raw_dims):
                    resolved_dims = tuple(int(d) for d in raw_dims)
                elif c0 is not None:
                    # MKT-1351: size()-arg spellings resolve from propagated
                    # metadata only under the concrete+consistent contract
                    # in ``_resolve_size_arg_reshape_dims``; every other
                    # spelling keeps the opaque-leaf fallback below.
                    resolved_dims = _resolve_size_arg_reshape_dims(node)
                if c0 is not None and resolved_dims is not None:
                    lifted_cid = eg.add(
                        ENode("reshape", (c0,), (resolved_dims,)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "contiguous" and len(node.args) == 1:
                c0 = _lift_arg(node.args[0])
                if c0 is not None:
                    lifted_cid = eg.add(
                        ENode("contiguous", (c0,)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif (
                op_name == "clone"
                and len(node.args) == 1
                and _clone_memory_format_kind(node) is not None
            ):
                # MKT-1349: kind 0 = preserve (the default), 1 = contiguous;
                # the gate already declined load-bearing clones, and the
                # kind is re-validated in the branch condition so the
                # lowering is sound on its own (as addmm does above).
                kind = _clone_memory_format_kind(node)
                c0 = _lift_arg(node.args[0])
                if c0 is not None and kind is not None:
                    lifted_cid = eg.add(
                        ENode("clone", (c0,), (kind,)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "expand" and _expand_sizes(node) is not None:
                # MKT-1349: a broadcast view e-node over concrete sizes.
                # Slot layouts stay rooted at the expand class (duplication
                # is not representable); identity expands fold by rule.
                sizes = _expand_sizes(node)
                c0 = _lift_arg(node.args[0])
                if c0 is not None and sizes is not None:
                    lifted_cid = eg.add(
                        ENode("expand", (c0,), (sizes,)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "select" and _select_dim_index(node) is not None:
                # MKT-1353: an axis-dropping view e-node over normalized
                # absolute (dim, index) attrs. The lowering re-validates
                # the gate's literal spelling against the concrete input
                # class shape -- out-of-range coordinates, symbolic or
                # missing shapes, and a node output shape inconsistent
                # with dropping the selected axis all decline to the
                # opaque-leaf fallback below. Slot layouts stay rooted at
                # the select class (dropping elements is not bijective).
                dim_index = _select_dim_index(node)
                c0 = _lift_arg(node.args[0])
                if c0 is not None and dim_index is not None:
                    in_shape = symbolic_shape(
                        eg.classes[eg.find(c0)].meta.shape
                    )
                    normalized = (
                        _normalize_select_dim_index(in_shape, *dim_index)
                        if in_shape is not None
                        else None
                    )
                    if normalized is not None:
                        dim_norm, _index_norm = normalized
                        expected_shape = (
                            in_shape[:dim_norm] + in_shape[dim_norm + 1 :]
                        )
                        node_shape = symbolic_shape(shape)
                        if node_shape is None or node_shape == expected_shape:
                            lifted_cid = eg.add(
                                ENode("select", (c0,), normalized),
                                ClassMeta(
                                    shape=expected_shape
                                    if node_shape is None
                                    else shape,
                                    dtype=dtype,
                                    is_const=is_const,
                                ),
                            )
            elif op_name == "flatten" and len(node.args) >= 1:
                c0 = _lift_arg(node.args[0])
                start = node.args[1] if len(node.args) >= 2 else 0
                end = node.args[2] if len(node.args) >= 3 else -1
                if (
                    c0 is not None
                    and isinstance(start, int)
                    and not isinstance(start, bool)
                    and isinstance(end, int)
                    and not isinstance(end, bool)
                ):
                    lifted_cid = eg.add(
                        ENode("flatten", (c0,), (int(start), int(end))),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "unsqueeze" and len(node.args) == 2:
                c0 = _lift_arg(node.args[0])
                dim = node.args[1]
                if c0 is not None and isinstance(dim, int) and not isinstance(dim, bool):
                    lifted_cid = eg.add(
                        ENode("unsqueeze", (c0,), (int(dim),)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "squeeze" and 1 <= len(node.args) <= 2:
                c0 = _lift_arg(node.args[0])
                attrs: tuple[Any, ...] | None = None
                if len(node.args) == 1:
                    attrs = ()
                else:
                    dim = node.args[1]
                    if isinstance(dim, int) and not isinstance(dim, bool):
                        attrs = (int(dim),)
                    elif isinstance(dim, (tuple, list)) and all(
                        isinstance(value, int) and not isinstance(value, bool)
                        for value in dim
                    ):
                        attrs = (tuple(int(value) for value in dim),)
                if c0 is not None and attrs is not None:
                    lifted_cid = eg.add(
                        ENode("squeeze", (c0,), attrs),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "unflatten" and len(node.args) == 3:
                c0 = _lift_arg(node.args[0])
                dim = node.args[1]
                sizes = node.args[2]
                if (
                    c0 is not None
                    and isinstance(dim, int)
                    and not isinstance(dim, bool)
                    and isinstance(sizes, (tuple, list))
                    and all(
                        isinstance(value, int) and not isinstance(value, bool)
                        for value in sizes
                    )
                ):
                    lifted_cid = eg.add(
                        ENode(
                            "unflatten",
                            (c0,),
                            (int(dim), tuple(int(value) for value in sizes)),
                        ),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )

        if lifted_cid is None:
            # Fallback to opaque leaf if arguments couldn't be lifted. A
            # static tensor constant still carries its element bounds so
            # the tensor-constant fold guards can judge it (MKT-1331).
            fallback_scalar: float | None = None
            fallback_bounds: tuple[float, float, bool] | None = None
            if node.op == "get_attr" and is_const:
                try:
                    fallback_val = resolve_attr(gm, str(node.target))
                except Exception:
                    fallback_val = None
                if isinstance(fallback_val, torch.Tensor) and fallback_val.numel() == 1:
                    fallback_scalar = float(fallback_val.item())
                else:
                    fallback_bounds = _tensor_const_bounds(fallback_val)
            cid = eg.add(
                ENode("leaf", (), (node.name,)),
                ClassMeta(
                    shape=shape,
                    dtype=dtype,
                    is_const=is_const,
                    scalar_val=fallback_scalar,
                    const_bounds=fallback_bounds,
                ),
            )
            fx_to_cid[node] = cid
            cid_to_leaf_fx[cid] = node
        else:
            fx_to_cid[node] = lifted_cid
            algebraic_nodes.add(node)

    if cost_stats is not None:
        cost_stats["egraph_lifted_nodes"] = (
            cost_stats.get("egraph_lifted_nodes", 0) + len(fx_to_cid)
        )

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

    if not sink_nodes:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        return []

    # 3. Saturation driver (MKT-1376): decompose the lifted graph into
    # connected islands at the non-lifted separators, copy each island's
    # sink closure into its own e-graph, and saturate / price / splice per
    # island in graph order. An island at or over ``egraph_node_limit``
    # declines individually with a diagnostic instead of skipping the whole
    # graph, and acceptance is per island: strict work-cost improvement, or
    # an equal-work-cost tie whose deterministic size strictly improves.
    # Rule names, not rule objects: the Rust loop is name-driven, and
    # ``standard_rule_names`` already applies the ``MARKAT_SLOT_ALGEBRA``
    # filter. Equality with the old object list (order included) is pinned
    # by the bridge tests and the Rust golden signatures.
    rules = standard_rule_names()
    if unified_mode:
        rules.extend(unified_ported_rule_names())
        if config.enable_affine_folding:
            rules.extend(affine_fold_rule_names())
        rules.extend(idiom_structured_rule_names())
        rules.extend(multistream_zipper_rule_names())
        if not config.enable_horizontal_fusion:
            rules = [
                r
                for r in rules
                if "horizontal" not in r and r != "matmul_concat_fuse"
            ]
    if _sdpa_head_restructure_enabled():
        rules.extend(sdpa_head_rule_names())
    cost_model = RooflineCostModel(hardware)
    # MKT-1382: extraction prices epilogue/reformat edge terms from the
    # target profile's declarations (generic ORT CPU when none is given).
    fusion_profile = resolve_profile(target_backend)
    bounds = _collect_dim_bounds(gm)
    samples = _sample_bindings(bounds)
    typical_bindings = bindings_from_bounds(bounds, "typical")
    typical_key = _binding_key(typical_bindings)
    islands = _algebraic_islands(
        eg, fx_to_cid, algebraic_nodes, sink_nodes, list(gm.graph.nodes)
    )

    def _splice_island(
        eg_i: Any,
        post_best_i: dict[int, tuple[float, ENode]],
        island_sinks: list[fx.Node],
        sink_cid_map: dict[fx.Node, int],
        gqa_cids_i: set[int] | None = None,
    ) -> tuple[bool, list[RewriteEvent], tuple[str, ...]]:
        """Emit one accepted island's extraction and rewire its sinks.

        The MKT-1368 dtype guard runs exactly as in the whole-graph driver:
        every emitted class is probed through ``_emitted_dtype`` and a sink
        whose subtree contains a poisoned class (or whose root dtype
        disagrees with the sink node's graph dtype) keeps its pre-lift
        form while sibling sinks of the same island still land.
        """
        name_to_leaf: dict[str, fx.Node] = {n.name: n for n in gm.graph.nodes}
        emitted: dict[int, Any] = {}
        # MKT-1368: runtime dtype of each emitted class's FX form, probed at
        # emission (see ``_emitted_dtype``). A class whose probed dtype
        # disagrees with its e-graph meta dtype is *poisoned*.
        emitted_dtype: dict[int, Any] = {}
        poisoned_classes: set[int] = set()
        emitted_names: set[str] = set()
        gqa_roots_i = {eg_i.find(c) for c in (gqa_cids_i or ())}

        def _note_emitted_dtype(rcid: int, inferred: Any) -> None:
            emitted_dtype[rcid] = inferred
            meta = eg_i.classes[rcid].meta
            # MKT-1381: a class the dtype lattice already poisoned at merge
            # time is declined through this same guard -- its stored dtype
            # may match the emitted form (first-wins), but the class claims
            # two concrete dtypes at once, so no form it contributes to may
            # splice. Shape-only conflicts are recorded on the class but do
            # not decline (see `ClassMeta.conflict` in `core.py`).
            if meta.dtype_conflict:
                poisoned_classes.add(rcid)
            meta_dtype = _normalize_emitted_dtype(meta.dtype)
            norm = _normalize_emitted_dtype(inferred)
            if meta_dtype is not None and norm is not None and meta_dtype != norm:
                poisoned_classes.add(rcid)

        def _sink_dtype_declined(sink: fx.Node, root: int) -> bool:
            stack = [root]
            seen: set[int] = set()
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                if cur in poisoned_classes:
                    return True
                _, node_ = post_best_i[cur]
                stack.extend(eg_i.find(arg) for arg in node_.args)
            sink_dtype = _normalize_emitted_dtype(_lifted_node_dtype(sink))
            root_dtype = _normalize_emitted_dtype(emitted_dtype.get(root))
            return (
                sink_dtype is not None
                and root_dtype is not None
                and sink_dtype != root_dtype
            )

        def _topo_index_map() -> dict[fx.Node, int]:
            return {n: idx for idx, n in enumerate(gm.graph.nodes)}

        first_non_placeholder = next(
            (n for n in gm.graph.nodes if n.op != "placeholder"),
            next(iter(gm.graph.nodes)),
        )

        # Count references to each e-class across the extracted DAG (plus sink
        # outputs) so single-use nested same-dim binary `cat` nodes can be
        # coalesced back into a single N-ary `torch.cat` without materialising
        # intermediate buffers.
        sink_classes_i = [eg_i.find(sink_cid_map[sink]) for sink in island_sinks]
        extracted_uses: dict[int, int] = {}
        for sink_cid in sink_classes_i:
            rs = eg_i.find(sink_cid)
            extracted_uses[rs] = extracted_uses.get(rs, 0) + 1
        visited_dag: set[int] = set()
        dag_stack = [eg_i.find(s) for s in sink_classes_i]
        while dag_stack:
            cur = dag_stack.pop()
            if cur in visited_dag:
                continue
            visited_dag.add(cur)
            _, cur_enode = post_best_i[cur]
            for arg in cur_enode.args:
                ra = eg_i.find(arg)
                extracted_uses[ra] = extracted_uses.get(ra, 0) + 1
                if ra not in visited_dag:
                    dag_stack.append(ra)

        def _collect_cat_operands(cat_enode: ENode, dim: Any) -> list[Any]:
            operands: list[Any] = []
            for arg in cat_enode.args:
                ra = eg_i.find(arg)
                _, sub_enode = post_best_i[ra]
                if (
                    ra not in emitted
                    and extracted_uses.get(ra, 0) == 1
                    and sub_enode.op == "cat"
                    and sub_enode.attrs[0] == dim
                ):
                    operands.extend(_collect_cat_operands(sub_enode, dim))
                else:
                    operands.append(_emit_class(ra))
            return operands

        weight_eval = WeightRecipeEvaluator({})

        def _emit_class(cid: int) -> Any:
            nonlocal linear_weight_buf_idx
            rcid = eg_i.find(cid)
            if rcid in emitted:
                return emitted[rcid]

            _, enode = post_best_i[rcid]
            if enode.op == "leaf":
                leaf_node = name_to_leaf[enode.attrs[0]]
                emitted[rcid] = leaf_node
                _note_emitted_dtype(rcid, _lifted_node_dtype(leaf_node))
                return leaf_node
            if enode.op in ("scalar", "const"):
                val = enode.attrs[0]
                emitted[rcid] = val
                _note_emitted_dtype(rcid, _emitted_dtype(enode, [], []))
                return val

            if is_symbolic_weight_op(enode.op):
                child_vals_w = [_emit_class(a) for a in enode.args]
                child_tensors: dict[int, torch.Tensor] = {}
                all_static = True
                for arg_cid, cval in zip(enode.args, child_vals_w):
                    t = _resolve_static_fx(gm, cval)
                    if t is None:
                        all_static = False
                        break
                    child_tensors[arg_cid] = t
                if not all_static:
                    raise RuntimeError(
                        f"Cannot materialize symbolic weight op {enode.op!r} with dynamic operand"
                    )
                w_tensor = weight_eval.evaluate_node(enode, lambda c: child_tensors[c])
                w_buf_name = f"_eg_w_{linear_weight_buf_idx}"
                linear_weight_buf_idx += 1
                gm.register_buffer(w_buf_name, w_tensor.detach().contiguous())
                with gm.graph.inserting_before(first_non_placeholder):
                    fx_w = gm.graph.get_attr(w_buf_name)
                fx_w.meta["markat_shape"] = tuple(w_tensor.shape)
                fx_w.meta["markat_dtype"] = w_tensor.dtype
                fx_w.meta["is_static_const"] = True
                emitted[rcid] = fx_w
                _note_emitted_dtype(rcid, w_tensor.dtype)
                return fx_w

            if enode.op == "cat":
                child_vals = _collect_cat_operands(enode, enode.attrs[0])
            else:
                child_vals = [_emit_class(a) for a in enode.args]
            _note_emitted_dtype(
                rcid,
                _emitted_dtype(
                    enode,
                    [emitted_dtype.get(eg_i.find(arg)) for arg in enode.args],
                    [eg_i.classes[eg_i.find(arg)].meta.shape for arg in enode.args],
                ),
            )
            idx_map = _topo_index_map()
            fx_deps = [v for v in child_vals if isinstance(v, fx.Node)]
            if fx_deps:
                anchor = max(fx_deps, key=lambda n: idx_map[n])
                insert_ctx = gm.graph.inserting_after(anchor)
            else:
                insert_ctx = gm.graph.inserting_before(first_non_placeholder)

            with insert_ctx:
                if enode.op == "add":
                    fx_n = gm.graph.call_function(
                        operator.add, (child_vals[0], child_vals[1])
                    )
                elif enode.op == "sub":
                    fx_n = gm.graph.call_function(
                        operator.sub, (child_vals[0], child_vals[1])
                    )
                elif enode.op == "mul":
                    fx_n = gm.graph.call_function(
                        operator.mul, (child_vals[0], child_vals[1])
                    )
                elif enode.op == "div":
                    fx_n = gm.graph.call_function(
                        operator.truediv, (child_vals[0], child_vals[1])
                    )
                elif enode.op == "neg":
                    fx_n = gm.graph.call_function(operator.neg, (child_vals[0],))
                elif enode.op == "relu":
                    fx_n = gm.graph.call_function(torch.relu, (child_vals[0],))
                elif enode.op == "gelu":
                    fx_n = gm.graph.call_function(
                        torch.nn.functional.gelu, (child_vals[0],)
                    )
                elif enode.op == "gelu_tanh":
                    fx_n = emit_gelu_tanh_fx(gm.graph, child_vals[0])
                elif enode.op == "silu":
                    fx_n = gm.graph.call_function(
                        torch.nn.functional.silu, (child_vals[0],)
                    )
                elif enode.op == "sigmoid":
                    fx_n = gm.graph.call_function(torch.sigmoid, (child_vals[0],))
                elif enode.op == "matmul":
                    fx_n = gm.graph.call_function(
                        torch.matmul, (child_vals[0], child_vals[1])
                    )
                elif enode.op == "cat":
                    fx_n = gm.graph.call_function(
                        torch.cat, (tuple(child_vals), enode.attrs[0])
                    )
                elif enode.op == "slice":
                    axis, start, end = enode.attrs[0], enode.attrs[1], enode.attrs[2]
                    fx_n = gm.graph.call_function(
                        torch.narrow, (child_vals[0], axis, start, end - start)
                    )
                elif enode.op == "conv1d":
                    fx_n = gm.graph.call_function(
                        torch.nn.functional.conv1d,
                        tuple(child_vals),
                        {
                            "stride": (enode.attrs[0],),
                            "padding": (enode.attrs[1],),
                            "dilation": (enode.attrs[2],),
                            "groups": enode.attrs[3],
                        },
                    )
                elif enode.op == "conv2d":
                    stride = (enode.attrs[0], enode.attrs[1])
                    padding = (enode.attrs[2], enode.attrs[3])
                    dilation = (enode.attrs[4], enode.attrs[5])
                    fx_n = gm.graph.call_function(
                        torch.nn.functional.conv2d,
                        tuple(child_vals),
                        {
                            "stride": stride,
                            "padding": padding,
                            "dilation": dilation,
                            "groups": enode.attrs[6],
                        },
                    )
                elif enode.op == "conv3d":
                    fx_n = gm.graph.call_function(
                        torch.nn.functional.conv3d,
                        tuple(child_vals),
                        {
                            "stride": tuple(enode.attrs[0:3]),
                            "padding": tuple(enode.attrs[3:6]),
                            "dilation": tuple(enode.attrs[6:9]),
                            "groups": enode.attrs[9],
                        },
                    )
                elif enode.op == "conv_transpose2d":
                    fx_n = gm.graph.call_function(
                        torch.nn.functional.conv_transpose2d,
                        tuple(child_vals),
                        {
                            "stride": tuple(enode.attrs[0:2]),
                            "padding": tuple(enode.attrs[2:4]),
                            "output_padding": tuple(enode.attrs[4:6]),
                            "groups": enode.attrs[6],
                            "dilation": tuple(enode.attrs[7:9]),
                        },
                    )
                elif enode.op == "transpose":
                    fx_n = gm.graph.call_function(
                        torch.transpose, (child_vals[0], enode.attrs[0], enode.attrs[1])
                    )
                elif enode.op == "permute":
                    fx_n = gm.graph.call_function(
                        torch.permute, (child_vals[0], enode.attrs[0])
                    )
                elif enode.op == "reshape":
                    fx_n = gm.graph.call_function(
                        torch.reshape, (child_vals[0], enode.attrs[0])
                    )
                elif enode.op == "flatten":
                    fx_n = gm.graph.call_function(
                        torch.flatten, (child_vals[0], enode.attrs[0], enode.attrs[1])
                    )
                elif enode.op == "unsqueeze":
                    fx_n = gm.graph.call_function(
                        torch.unsqueeze, (child_vals[0], enode.attrs[0])
                    )
                elif enode.op == "squeeze":
                    fx_n = gm.graph.call_function(
                        torch.squeeze, (child_vals[0], *enode.attrs)
                    )
                elif enode.op == "unflatten":
                    fx_n = gm.graph.call_function(
                        torch.unflatten, (child_vals[0], enode.attrs[0], enode.attrs[1])
                    )
                elif enode.op == "contiguous":
                    fx_n = gm.graph.call_method("contiguous", (child_vals[0],))
                elif enode.op == "clone":
                    if enode.attrs and enode.attrs[0] == 1:
                        fx_n = gm.graph.call_function(
                            torch.clone,
                            (child_vals[0],),
                            {"memory_format": torch.contiguous_format},
                        )
                    else:
                        fx_n = gm.graph.call_function(torch.clone, (child_vals[0],))
                elif enode.op == "expand":
                    expand_sizes = (
                        tuple(enode.attrs[0])
                        if enode.attrs and isinstance(enode.attrs[0], (tuple, list))
                        else ()
                    )
                    fx_n = gm.graph.call_method(
                        "expand", (child_vals[0], *expand_sizes)
                    )
                elif enode.op == "select":
                    # MKT-1353: canonical emission is the functional
                    # ``torch.select`` spelling over the normalized absolute
                    # (dim, index) attrs (the slice -> ``torch.narrow``
                    # precedent: the e-node attrs, not the source spelling,
                    # are re-emitted).
                    fx_n = gm.graph.call_function(
                        torch.select, (child_vals[0], enode.attrs[0], enode.attrs[1])
                    )
                elif enode.op == "sdpa":
                    # MKT-1379 / MKT-1405: canonical emission is the functional
                    # spelling over the canonical attrs -- numeric-0 dropout
                    # (the gate declined every other value), the encoded causal
                    # flag and scale, and enable_gqa preserved when lifted with
                    # enable_gqa=True or required by non-broadcast GQA shapes.
                    sdpa_kwargs: dict[str, Any] = {
                        "dropout_p": 0.0,
                        "is_causal": bool(enode.attrs[0]),
                    }
                    if enode.attrs[1]:
                        sdpa_kwargs["scale"] = enode.attrs[2]
                    q_meta = eg_i.classes[eg_i.find(enode.args[0])].meta
                    k_meta = eg_i.classes[eg_i.find(enode.args[1])].meta
                    if rcid in gqa_roots_i or _sdpa_needs_enable_gqa(q_meta.shape, k_meta.shape):
                        sdpa_kwargs["enable_gqa"] = True
                    fx_n = gm.graph.call_function(
                        F.scaled_dot_product_attention,
                        tuple(child_vals),
                        sdpa_kwargs,
                    )
                elif enode.op == "sdpa_bshd":
                    sdpa_kwargs = {
                        "dropout_p": 0.0,
                        "is_causal": bool(enode.attrs[0]),
                    }
                    if enode.attrs[1]:
                        sdpa_kwargs["scale"] = enode.attrs[2]
                    q_meta = eg_i.classes[eg_i.find(enode.args[0])].meta
                    k_meta = eg_i.classes[eg_i.find(enode.args[1])].meta
                    if q_meta.shape and k_meta.shape and len(q_meta.shape) == 4 and len(k_meta.shape) == 4 and q_meta.shape[2] != k_meta.shape[2]:
                        sdpa_kwargs["enable_gqa"] = True
                    q_t = gm.graph.call_function(torch.transpose, (child_vals[0], 1, 2))
                    with gm.graph.inserting_after(q_t):
                        k_t = gm.graph.call_function(torch.transpose, (child_vals[1], 1, 2))
                    with gm.graph.inserting_after(k_t):
                        v_t = gm.graph.call_function(torch.transpose, (child_vals[2], 1, 2))
                    sdpa_args = (q_t, k_t, v_t) + ((child_vals[3],) if len(child_vals) > 3 else ())
                    with gm.graph.inserting_after(v_t):
                        sdpa_out = gm.graph.call_function(
                            F.scaled_dot_product_attention,
                            sdpa_args,
                            sdpa_kwargs,
                        )
                    with gm.graph.inserting_after(sdpa_out):
                        fx_n = gm.graph.call_function(torch.transpose, (sdpa_out, 1, 2))
                elif enode.op == "layer_norm":
                    # MKT-1379: canonical emission is the ATen default
                    # overload over the canonical attrs (both spellings
                    # lower to it; the census form carries it natively).
                    fx_n = gm.graph.call_function(
                        torch.ops.aten.layer_norm.default,
                        (
                            child_vals[0],
                            list(enode.attrs[0]),
                            child_vals[1] if len(child_vals) > 1 else None,
                            child_vals[2] if len(child_vals) > 2 else None,
                            float(enode.attrs[1]),
                            bool(enode.attrs[2]),
                        ),
                    )
                elif enode.op == "batch_norm":
                    opt_iter = iter(child_vals[1:])
                    bn_opts = [
                        next(opt_iter) if flag else None
                        for flag in enode.attrs[3:7]
                    ]
                    fx_n = gm.graph.call_function(
                        torch.ops.aten.batch_norm.default,
                        (
                            child_vals[0],
                            bn_opts[0],
                            bn_opts[1],
                            bn_opts[2],
                            bn_opts[3],
                            False,
                            float(enode.attrs[0]),
                            float(enode.attrs[1]),
                            bool(enode.attrs[2]),
                        ),
                    )
                elif enode.op == "detach":
                    fx_n = child_vals[0]
                elif enode.op == "linear":
                    fx_n = gm.graph.call_function(
                        F.linear,
                        tuple(child_vals),
                    )
                elif enode.op == "rms_norm":
                    rms_fn = getattr(F, "rms_norm", None)
                    if rms_fn is None:
                        raise RuntimeError("F.rms_norm is unavailable in this PyTorch version")
                    fx_n = gm.graph.call_function(
                        rms_fn,
                        (
                            child_vals[0],
                            list(enode.attrs[0]),
                            child_vals[1] if len(child_vals) > 1 else None,
                            float(enode.attrs[1]),
                        ),
                    )
                elif enode.op == "layout":
                    layout = Layout.from_attrs(enode.attrs)
                    if (
                        layout is None
                    ):  # pragma: no cover - canonical nodes are well formed
                        raise RuntimeError("malformed layout e-node during extraction")
                    root_val = child_vals[0]
                    current = root_val
                    fx_n = current
                    size_cache: dict[int, fx.Node] = {}
                    for step in _layout_steps(layout):
                        if step[0] == "reshape":
                            target_dims, cursor = _emit_symbolic_reshape_dims(
                                gm, root_val, layout, step[1], size_cache, current
                            )
                            with gm.graph.inserting_after(cursor):
                                current = gm.graph.call_function(
                                    torch.reshape, (current, target_dims)
                                )
                        else:
                            with gm.graph.inserting_after(current):
                                current = gm.graph.call_function(
                                    torch.permute, (current, step[1])
                                )
                        fx_n = current
                else:
                    raise RuntimeError(
                        f"Unknown ENode op during extraction: {enode.op}"
                    )

                ec_meta = eg_i.classes[rcid].meta
                fx_n.meta["markat_shape"] = ec_meta.shape
                fx_n.meta["markat_dtype"] = ec_meta.dtype
                fx_n.meta["is_static_const"] = ec_meta.is_const

            emitted_names.add(fx_n.name)
            emitted[rcid] = fx_n
            return fx_n

        decline_events: list[RewriteEvent] = []
        accepted_replacements: list[Any] = []
        accepted_sink = False
        for sink in island_sinks:
            replacement = _emit_class(sink_cid_map[sink])
            sink_root = eg_i.find(sink_cid_map[sink])
            if _sink_dtype_declined(sink, sink_root):
                # MKT-1368: the extracted form mixes dtypes the graph forbids
                # downstream (index_put-family consumers require matching
                # destination/source dtypes). Decline only this sink -- its
                # pre-lift FX node keeps feeding its consumers -- and record
                # the decline instead of letting fidelity execution crash.
                # MKT-1381: when the decline is lattice poison (a merged
                # class carrying conflicting concrete dtype claims), the
                # diagnostic names that conflict instead of an
                # emitted-vs-graph dtype pair, which may well agree.
                conflict_reason = _sink_conflict_reason(eg_i, post_best_i, sink_root)
                if conflict_reason is not None:
                    decline_events.append(
                        RewriteEvent(
                            phase="algebraic_egraph",
                            rule_name="egraph_extraction_declined_class_conflict",
                            description=(
                                f"Declined e-graph extraction for sink {sink.name!r}: "
                                f"e-class metadata conflict ({conflict_reason}); "
                                f"kept pre-lift form"
                            ),
                            rewrite_id=egraph_key,
                            target_nodes=(sink.name,),
                        )
                    )
                    continue
                root_dtype = _normalize_emitted_dtype(emitted_dtype.get(sink_root))
                sink_dtype = _normalize_emitted_dtype(_lifted_node_dtype(sink))
                decline_events.append(
                    RewriteEvent(
                        phase="algebraic_egraph",
                        rule_name="egraph_extraction_declined_dtype_mismatch",
                        description=(
                            f"Declined e-graph extraction for sink {sink.name!r}: "
                            f"emitted dtype {root_dtype} does not match graph "
                            f"dtype {sink_dtype}; kept pre-lift form"
                        ),
                        rewrite_id=egraph_key,
                        target_nodes=(sink.name,),
                    )
                )
                continue
            accepted_sink = True
            if not isinstance(replacement, fx.Node):
                # Scalar constant result: wrap in tensor buffer if sink was a tensor
                buf_name = f"_eg_scalar_out_{sink.name}"
                s_shape = sink.meta.get("markat_shape") or ()
                s_dtype = sink.meta.get("markat_dtype") or torch.float32
                gm.register_buffer(
                    buf_name, torch.full(s_shape, float(replacement), dtype=s_dtype)
                )
                with gm.graph.inserting_before(sink):
                    replacement = gm.graph.get_attr(buf_name)
            accepted_replacements.append(replacement)

            for user in list(sink.users.keys()):
                if user not in algebraic_nodes:
                    if sink.op == "call_module" and isinstance(replacement, fx.Node):
                        replacement.meta["orig_module_name"] = str(sink.target)
                    user.replace_input_with(sink, replacement)

        # Target names are only the emitted nodes reachable from accepted
        # replacements, so a dtype-declined sink's dead emission never lands
        # on the island's accepted event.
        reachable_names: set[str] = set()
        seen_nodes: set[fx.Node] = set()
        walk_stack = [
            replacement
            for replacement in accepted_replacements
            if isinstance(replacement, fx.Node)
        ]
        while walk_stack:
            current_node = walk_stack.pop()
            if current_node in seen_nodes:
                continue
            seen_nodes.add(current_node)
            reachable_names.add(current_node.name)
            walk_stack.extend(
                _nested_input_nodes((current_node.args, current_node.kwargs))
            )
        target_names = tuple(
            sorted(
                (emitted_names & reachable_names)
                | {
                    replacement.name
                    for replacement in accepted_replacements
                    if isinstance(replacement, fx.Node)
                }
            )
        )
        return accepted_sink, decline_events, target_names

    events_all: list[RewriteEvent] = []
    accepted_events: list[RewriteEvent] = []
    any_spliced = False
    stat_iterations = 0
    stat_eclasses = 0
    stat_enodes = 0
    stat_triggered = 0

    # Saturation driver (MKT-1376 + MKT-1388): first evaluate every island
    # standalone without touching the graph, then land the outcome per
    # separator-adjacent cluster. A cluster with any declined island
    # (zero triggered rules, cost-monotone refusal, or node-limit
    # decline; all-accepted clusters keep their standalone events) gets
    # one joint attempt: the merged sink closure is copied, saturated and
    # extracted as a single island, and spliced only when the joint
    # extraction is cost-monotone against the joint pre-lift form, its
    # emitted FX node count strictly beats the standalone baseline (the
    # accepted islands' post counts plus the declined islands' pre
    # counts), and no sink dtype-declines under the joint selection.
    # That FX condition is the measured piggyback currency
    # (corpus census: the masked-attention narrow splice and the
    # multicam-stems node): a joint form that merely ties the baseline FX count
    # churns spellings for no emitted-graph gain and declines, landing
    # the standalone outcome byte for byte. A joint copy at/over
    # ``egraph_node_limit`` declines the same way, so a cluster spanning
    # the whole graph on a large model falls back to the per-island
    # outcomes instead of losing the graph to the limit (the failure
    # MKT-1376 fixed). The representative-clone probe
    # (``resynthesize=False``) never merges: its recipe semantics stay
    # exactly the standalone ones, size-tie gate included.
    topo_index = {node: idx for idx, node in enumerate(gm.graph.nodes)}
    island_records: list[dict[str, Any]] = []

    for island_members, island_sinks in islands:
        if not island_sinks:
            continue
        whole_roots = [eg.find(fx_to_cid[sink]) for sink in island_sinks]
        eg_i, cid_map = _copy_island_egraph(eg, whole_roots)
        sink_cid_map = {
            sink: cid_map[eg.find(fx_to_cid[sink])] for sink in island_sinks
        }
        sink_classes_i = [eg_i.find(cid_map[root]) for root in whole_roots]
        record: dict[str, Any] = {
            "members": island_members,
            "sinks": island_sinks,
            "eg_i": eg_i,
            "sink_cid_map": sink_cid_map,
            "gqa_cids": {
                cid_map[eg.find(c)] for c in sdpa_gqa_cids if eg.find(c) in cid_map
            },
            "pre_fx_count": _island_pre_fx_count(gm, island_members),
            "stats": (0, len(eg_i.classes), int(eg_i.num_nodes), 0),
        }
        island_records.append(record)

        if int(eg_i.num_nodes) >= config.egraph_node_limit:
            record["outcome"] = "node_limit"
            continue

        # Extract the pre artifact once at the typical binding, then price
        # that fixed selection (not a re-extracted endpoint optimum) at
        # every sample. The sink classes are the extraction roots: only
        # their closure is materialised, and shared e-classes inside it are
        # paid once (MKT-203).
        pre_best = eg_i.extract_best(
            _make_enode_cost_fn(
                cost_model, typical_bindings, fusion_profile, cost_surrogate=cost_surrogate
            ),
            roots=sink_classes_i,
        )
        pre_costs: dict[BindingKey, float] = {
            key: _fixed_selection_cost(
                pre_best,
                sink_classes_i,
                _make_enode_cost_fn(
                    cost_model, sample, fusion_profile, cost_surrogate=cost_surrogate
                ),
                eg_i,
                scope_owners=unified_mode,
            )
            for key, sample in samples
        }
        pre_size = _selection_size(pre_best, sink_classes_i, eg_i, typical_bindings)

        triggered_rules = _saturate_egraph_island(eg_i, rules, config)
        record["stats"] = (
            int(getattr(eg_i, "saturation_iterations", 0)),
            len(eg_i.classes),
            int(eg_i.num_nodes),
            len(triggered_rules),
        )
        if not triggered_rules:
            # MKT-1390: a zero-trigger island never reaches ``_splice_island``,
            # so a dtype-poisoned sink here (a lattice-conflicted class from
            # the lift's own hashcons merges) would keep its pre-lift form
            # silently. The class-conflict decline is emitted at landing
            # time from ``pre_best`` (identical fields to the splice path):
            # with zero triggered rules saturation merged and rebuilt
            # nothing (both engines stop on the empty pending list), so the
            # pre-saturation selection still describes this island's
            # extracted form. No emission or dtype probe happens on this
            # path, so the probe-exception-to-``None`` contract of
            # ``_emitted_dtype`` is untouched, and ``target_names``
            # telemetry (accepted sinks only) is unaffected. Triggering
            # islands keep the splice-path decline exactly as before.
            record["outcome"] = "zero_trigger"
            record["pre_best"] = pre_best
            continue

        # The post artifact is the single typical-optimal extraction that
        # will be spliced; price exactly that selection at every sample.
        post_best = eg_i.extract_best(
            _make_enode_cost_fn(
                cost_model, typical_bindings, fusion_profile, cost_surrogate=cost_surrogate
            ),
            roots=sink_classes_i,
            max_peak_memory_bytes=config.egraph_max_peak_memory_bytes,
            bindings=typical_bindings,
        )
        if not post_best and sink_classes_i:
            record["outcome"] = "declined"
            record["pre_best"] = pre_best
            continue
        post_costs: dict[BindingKey, float] = {
            key: _fixed_selection_cost(
                post_best,
                sink_classes_i,
                _make_enode_cost_fn(
                    cost_model, sample, fusion_profile, cost_surrogate=cost_surrogate
                ),
                eg_i,
                scope_owners=unified_mode,
            )
            for key, sample in samples
        }
        post_size = _selection_size(post_best, sink_classes_i, eg_i, typical_bindings)
        # The size tuple is (materialised e-node count, FX call-node count,
        # parameter/activation bytes): a layout form materialises fewer
        # e-nodes than the ops it replaces even when it emits as many
        # steps, and the FX count (pre-lift island members plus exclusive
        # boundary producers vs emitted nodes) breaks e-node ties -- the
        # size()-producer elimination case.
        post_fx_count = _emitted_node_count(post_best, sink_classes_i, eg_i)
        pre_tuple = (pre_size[0], record["pre_fx_count"], pre_size[1])
        post_tuple = (post_size[0], post_fx_count, post_size[1])

        # Splice only when the rewrite strictly improves at the typical
        # point without regressing at a sampled endpoint, or when the work
        # costs tie and the deterministic size strictly improves. The
        # size-tie path is disabled on representative-clone runs
        # (``resynthesize=False``, the block-template pass's recipe probe):
        # a tie canonicalisation there becomes a recipe whose realised
        # steps multiply across every instance without this invocation's
        # fold/resynthesis on the real graph to amortise them, which
        # measured strictly worse end-to-end (robotics_vla_flow_step
        # node_delta -9 with clone ties accepted, -45 without, baseline
        # strict-everywhere -36). The real-graph run keeps the size-tie.
        accepted = _rewrite_is_cost_monotone(
            pre_costs,
            post_costs,
            bounds,
            pre_size=pre_tuple if resynthesize else None,
            post_size=post_tuple if resynthesize else None,
        )
        record["outcome"] = "accepted" if accepted else "declined"
        record["post_best"] = post_best
        record["pre_costs"] = pre_costs
        record["post_costs"] = post_costs
        record["pre_tuple"] = pre_tuple
        record["post_tuple"] = post_tuple
        record["post_fx_count"] = post_fx_count
        record["triggered_rules"] = triggered_rules

    def _accumulate_stats(stats: tuple[int, int, int, int]) -> None:
        nonlocal stat_iterations, stat_eclasses, stat_enodes, stat_triggered
        stat_iterations += stats[0]
        stat_eclasses += stats[1]
        stat_enodes += stats[2]
        stat_triggered += stats[3]

    def _accepted_event(
        triggered_rules: list[str],
        pre_costs: dict[BindingKey, float],
        post_costs: dict[BindingKey, float],
        pre_tuple: tuple[int, int, int],
        post_tuple: tuple[int, int, int],
        nodes_before_i: int,
        target_names_i: tuple[str, ...],
        members: list[fx.Node],
    ) -> RewriteEvent:
        carried_lineage = tuple(
            lineage
            for lineage in (node.meta.get("markat_lineage") for node in members)
            if lineage is not None
        )
        rule_name = "+".join(triggered_rules[:5])
        if (
            any("horizontal" in r and r.endswith("_fuse") for r in triggered_rules)
            and "fusion" not in rule_name
        ):
            rule_name = f"{rule_name}+horizontal_fusion"
        return RewriteEvent(
            phase="algebraic_egraph",
            rule_name=rule_name,
            description=(
                f"Equality saturation applied {len(triggered_rules)} rule(s) "
                f"({', '.join(triggered_rules)}), reducing subgraph cost "
                f"{pre_costs[typical_key] * 1e3:.3f} us -> "
                f"{post_costs[typical_key] * 1e3:.3f} us; "
                f"size {pre_tuple[1]} -> {post_tuple[1]} fx nodes, "
                f"{pre_tuple[0]} -> {post_tuple[0]} e-nodes, "
                f"{pre_tuple[2]} -> {post_tuple[2]} bytes"
            ),
            nodes_before=nodes_before_i,
            nodes_after=_reachable_call_count(gm),
            rewrite_id=egraph_key,
            target_nodes=target_names_i,
            carried_lineage=carried_lineage,
        )

    def _land_standalone(record: dict[str, Any]) -> None:
        nonlocal any_spliced
        _accumulate_stats(record["stats"])
        outcome = record["outcome"]
        island_sinks = record["sinks"]
        eg_i = record["eg_i"]
        if outcome == "node_limit":
            events_all.append(
                RewriteEvent(
                    phase="algebraic_egraph",
                    rule_name="egraph_island_declined_node_limit",
                    description=(
                        f"Declined e-graph saturation for island headed by "
                        f"{island_sinks[0].name!r}: {int(eg_i.num_nodes)} e-nodes "
                        f"at or over egraph_node_limit="
                        f"{config.egraph_node_limit}; island left unchanged"
                    ),
                    rewrite_id=egraph_key,
                    target_nodes=tuple(sink.name for sink in island_sinks),
                )
            )
            return
        if outcome == "zero_trigger":
            seen_conflict_reasons: set[str] = set()
            for sink in island_sinks:
                conflict_reason = _sink_conflict_reason(
                    eg_i,
                    record["pre_best"],
                    eg_i.find(record["sink_cid_map"][sink]),
                )
                if conflict_reason is None or conflict_reason in seen_conflict_reasons:
                    continue
                seen_conflict_reasons.add(conflict_reason)
                events_all.append(
                    RewriteEvent(
                        phase="algebraic_egraph",
                        rule_name="egraph_extraction_declined_class_conflict",
                        description=(
                            f"Declined e-graph extraction for sink {sink.name!r}: "
                            f"e-class metadata conflict ({conflict_reason}); "
                            f"kept pre-lift form"
                        ),
                        rewrite_id=egraph_key,
                        target_nodes=(sink.name,),
                    )
                )
            return
        if outcome == "declined":
            return
        # outcome == "accepted"
        any_spliced = True
        nodes_before_i = _reachable_call_count(gm)
        accepted_sink, decline_events_i, target_names_i = _splice_island(
            eg_i,
            record["post_best"],
            island_sinks,
            record["sink_cid_map"],
            record["gqa_cids"],
        )
        if accepted_sink:
            accepted_event = _accepted_event(
                record["triggered_rules"],
                record["pre_costs"],
                record["post_costs"],
                record["pre_tuple"],
                record["post_tuple"],
                nodes_before_i,
                target_names_i,
                record["members"],
            )
            accepted_events.append(accepted_event)
            events_all.append(accepted_event)
        events_all.extend(decline_events_i)

    def _try_joint_merge(
        records: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Saturate and price one merged cluster, or ``None`` to decline.

        Decline is silent and total: the caller lands the standalone
        outcomes, so every decline path (joint copy at/over the node
        limit, zero joint triggers, joint cost-monotone refusal, joint
        FX count not strictly below the standalone baseline) leaves the
        graph and the event stream exactly as the per-island driver
        would. The joint saturation runs under the same
        ``egraph_node_limit`` / ``egraph_max_iterations`` expansion
        budget as a standalone island.
        """
        members = sorted(
            {node for record in records for node in record["members"]},
            key=lambda node: topo_index[node],
        )
        sinks = sorted(
            {sink for record in records for sink in record["sinks"]},
            key=lambda node: topo_index[node],
        )
        whole_roots = [eg.find(fx_to_cid[sink]) for sink in sinks]
        eg_j, cid_map_j = _copy_island_egraph(eg, whole_roots)
        if int(eg_j.num_nodes) >= config.egraph_node_limit:
            return None
        sink_cid_map_j = {
            sink: cid_map_j[eg.find(fx_to_cid[sink])] for sink in sinks
        }
        sink_classes_j = [eg_j.find(cid_map_j[root]) for root in whole_roots]
        # MKT-1382: joint pricing threads the same fusion profile as the
        # standalone evaluations above, so joint and standalone costs are
        # comparable on the epilogue/reformat edge terms.
        pre_best_j = eg_j.extract_best(
            _make_enode_cost_fn(
                cost_model, typical_bindings, fusion_profile, cost_surrogate=cost_surrogate
            ),
            roots=sink_classes_j,
        )
        pre_costs_j: dict[BindingKey, float] = {
            key: _fixed_selection_cost(
                pre_best_j,
                sink_classes_j,
                _make_enode_cost_fn(
                    cost_model, sample, fusion_profile, cost_surrogate=cost_surrogate
                ),
                eg_j,
                scope_owners=unified_mode,
            )
            for key, sample in samples
        }
        pre_size_j = _selection_size(pre_best_j, sink_classes_j, eg_j, typical_bindings)
        pre_fx_j = _island_pre_fx_count(gm, members)
        triggered_j = _saturate_egraph_island(eg_j, rules, config)
        if not triggered_j:
            return None
        post_best_j = eg_j.extract_best(
            _make_enode_cost_fn(
                cost_model, typical_bindings, fusion_profile, cost_surrogate=cost_surrogate
            ),
            roots=sink_classes_j,
            max_peak_memory_bytes=config.egraph_max_peak_memory_bytes,
            bindings=typical_bindings,
        )
        if not post_best_j and sink_classes_j:
            return None
        post_costs_j: dict[BindingKey, float] = {
            key: _fixed_selection_cost(
                post_best_j,
                sink_classes_j,
                _make_enode_cost_fn(
                    cost_model, sample, fusion_profile, cost_surrogate=cost_surrogate
                ),
                eg_j,
                scope_owners=unified_mode,
            )
            for key, sample in samples
        }
        post_size_j = _selection_size(
            post_best_j, sink_classes_j, eg_j, typical_bindings
        )
        post_fx_j = _emitted_node_count(post_best_j, sink_classes_j, eg_j)
        pre_tuple_j = (pre_size_j[0], pre_fx_j, pre_size_j[1])
        post_tuple_j = (post_size_j[0], post_fx_j, post_size_j[1])
        if not _rewrite_is_cost_monotone(
            pre_costs_j,
            post_costs_j,
            bounds,
            pre_size=pre_tuple_j if resynthesize else None,
            post_size=post_tuple_j if resynthesize else None,
        ):
            return None
        baseline_fx = sum(
            record["post_fx_count"]
            if record["outcome"] == "accepted"
            else record["pre_fx_count"]
            for record in records
        )
        if not post_fx_j < baseline_fx:
            return None
        # The joint FX gate above was computed on the full hypothetical
        # emission, so a joint splice that dtype-declines any sink would
        # land partially and could silently lose a standalone-accepted
        # island's splice. Probe every sink's emitted dtype over the
        # joint selection exactly as ``_splice_island`` would (same
        # ``_emitted_dtype`` calls, same poison rules); any declined
        # sink declines the whole merge and the standalone outcomes land.
        name_to_leaf_j = {n.name: n for n in gm.graph.nodes}
        emitted_j: dict[int, Any] = {}
        poisoned_j: set[int] = set()

        def _joint_emitted_dtype(cid: int) -> Any:
            rcid = eg_j.find(cid)
            if rcid in emitted_j:
                return emitted_j[rcid]
            _, enode_j = post_best_j[rcid]
            if enode_j.op == "leaf":
                inferred_j = _lifted_node_dtype(name_to_leaf_j[enode_j.attrs[0]])
            elif enode_j.op == "scalar":
                inferred_j = _emitted_dtype(enode_j, [], [])
            else:
                inferred_j = _emitted_dtype(
                    enode_j,
                    [_joint_emitted_dtype(arg) for arg in enode_j.args],
                    [
                        eg_j.classes[eg_j.find(arg)].meta.shape
                        for arg in enode_j.args
                    ],
                )
            emitted_j[rcid] = inferred_j
            meta_j = eg_j.classes[rcid].meta
            if meta_j.dtype_conflict:
                poisoned_j.add(rcid)
            meta_dtype_j = _normalize_emitted_dtype(meta_j.dtype)
            norm_j = _normalize_emitted_dtype(inferred_j)
            if (
                meta_dtype_j is not None
                and norm_j is not None
                and meta_dtype_j != norm_j
            ):
                poisoned_j.add(rcid)
            return inferred_j

        for sink_j in sinks:
            root_j = eg_j.find(sink_cid_map_j[sink_j])
            _joint_emitted_dtype(root_j)
            stack_j = [root_j]
            seen_j: set[int] = set()
            declined_j = False
            while stack_j and not declined_j:
                cur_j = stack_j.pop()
                if cur_j in seen_j:
                    continue
                seen_j.add(cur_j)
                if cur_j in poisoned_j:
                    declined_j = True
                    break
                entry_j = post_best_j.get(cur_j)
                if entry_j is None:
                    continue
                stack_j.extend(eg_j.find(arg) for arg in entry_j[1].args)
            if declined_j:
                return None
            sink_dtype_j = _normalize_emitted_dtype(_lifted_node_dtype(sink_j))
            root_dtype_j = _normalize_emitted_dtype(emitted_j.get(root_j))
            if (
                sink_dtype_j is not None
                and root_dtype_j is not None
                and sink_dtype_j != root_dtype_j
            ):
                return None
        return {
            "members": members,
            "sinks": sinks,
            "eg_j": eg_j,
            "sink_cid_map": sink_cid_map_j,
            "post_best": post_best_j,
            "pre_costs": pre_costs_j,
            "post_costs": post_costs_j,
            "pre_tuple": pre_tuple_j,
            "post_tuple": post_tuple_j,
            "triggered_rules": triggered_j,
            "stats": (
                int(getattr(eg_j, "saturation_iterations", 0)),
                len(eg_j.classes),
                int(eg_j.num_nodes),
                len(triggered_j),
            ),
        }

    def _land_joint_merge(joint: dict[str, Any]) -> bool:
        """Splice a merged cluster; ``False`` falls back to standalone.

        ``_try_joint_merge`` already probed every sink dtype-clean under
        the joint selection, so a splice here accepts every sink; the
        ``accepted_sink`` check is the defensive backstop (a joint
        splice whose every sink declined would rewire nothing, and the
        standalone outcomes then land instead, discarding the joint
        attempt's stats and decline events with it).
        """
        nonlocal any_spliced
        nodes_before_i = _reachable_call_count(gm)
        accepted_sink, decline_events_j, target_names_j = _splice_island(
            joint["eg_j"], joint["post_best"], joint["sinks"], joint["sink_cid_map"]
        )
        if not accepted_sink:
            return False
        any_spliced = True
        _accumulate_stats(joint["stats"])
        accepted_event = _accepted_event(
            joint["triggered_rules"],
            joint["pre_costs"],
            joint["post_costs"],
            joint["pre_tuple"],
            joint["post_tuple"],
            nodes_before_i,
            target_names_j,
            joint["members"],
        )
        accepted_events.append(accepted_event)
        events_all.append(accepted_event)
        events_all.extend(decline_events_j)
        return True

    if resynthesize and len(island_records) > 1:
        clusters = _adjacent_island_clusters(
            [(record["members"], record["sinks"]) for record in island_records],
            algebraic_nodes,
        )
    else:
        clusters = [[index] for index in range(len(island_records))]

    for cluster in clusters:
        records = [island_records[index] for index in cluster]
        joint = None
        if (
            resynthesize
            and len(records) > 1
            and any(record["outcome"] != "accepted" for record in records)
        ):
            joint = _try_joint_merge(records)
        if joint is not None and _land_joint_merge(joint):
            continue
        for record in records:
            _land_standalone(record)

    if cost_stats is not None:
        cost_stats["egraph_iterations"] = (
            cost_stats.get("egraph_iterations", 0) + stat_iterations
        )
        cost_stats["egraph_eclasses"] = (
            cost_stats.get("egraph_eclasses", 0) + stat_eclasses
        )
        cost_stats["egraph_enodes"] = cost_stats.get("egraph_enodes", 0) + stat_enodes
        cost_stats["egraph_triggered_rules"] = (
            cost_stats.get("egraph_triggered_rules", 0) + stat_triggered
        )

    if not any_spliced:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        return events_all

    gm.graph.eliminate_dead_code()
    gm.recompile()

    # Fold constant subtrees materialized by e-graph re-association/merging (e.g., W + A @ B)
    from markat.passes.folding import fold_constants

    fold_constants(gm)
    if resynthesize:
        resynthesize_modules(gm, include_conv2d=unified_mode)
    if unified_mode:
        _coalesce_contiguous_narrows_to_split(gm)
    _cleanup_unused_submodules_and_buffers(gm)
    # MKT-1379: spliced-away aten SDPA originals are impure to FX and would
    # otherwise survive as dead roots for their producer chains.
    _erase_dead_impure_whole_block_nodes(gm)
    gm.graph.lint()
    gm.recompile()
    propagate_metadata(gm, example_inputs, dynamic_shapes=dynamic_shapes)
    if accepted_events:
        # Per-island ``nodes_after`` counts above are measured right after
        # that island's splice, before the shared fold/resynthesis steps.
        # Attribute those steps' net effect to the last accepted island so
        # the event deltas telescope to the final graph (and a single-island
        # event keeps its legacy post-fold value).
        accepted_events[-1].nodes_after = _reachable_call_count(gm)
    return events_all


def _coalesce_contiguous_narrows_to_split(gm: fx.GraphModule) -> int:
    """Coalesce partitioning ``torch.narrow`` siblings into one ``torch.split`` + ``getitem``."""
    groups: dict[tuple[fx.Node, int], list[tuple[fx.Node, int, int]]] = {}
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target is not torch.narrow:
            continue
        if len(node.args) != 4 or node.kwargs:
            continue
        src, dim, start, length = node.args
        if (
            not isinstance(src, fx.Node)
            or not isinstance(dim, int)
            or isinstance(dim, bool)
            or not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(length, int)
            or isinstance(length, bool)
            or start < 0
            or length <= 0
        ):
            continue
        groups.setdefault((src, dim), []).append((node, start, start + length))

    coalesced = 0
    for (src, dim), items in groups.items():
        if len(items) < 2:
            continue
        src_shape = src.meta.get("markat_shape")
        if src_shape is None:
            tensor_meta = src.meta.get("tensor_meta")
            src_shape = getattr(tensor_meta, "shape", None)
        if not src_shape:
            continue
        dim_idx = dim if dim >= 0 else len(src_shape) + dim
        if dim_idx < 0 or dim_idx >= len(src_shape):
            continue
        extent = src_shape[dim_idx]
        if not isinstance(extent, int) or isinstance(extent, bool) or extent <= 0:
            continue

        ordered = sorted(items, key=lambda entry: (entry[1], entry[2]))
        cursor = 0
        partition_valid = True
        for _, start, end in ordered:
            if start != cursor:
                partition_valid = False
                break
            cursor = end
        if not partition_valid or cursor != extent:
            continue

        split_sizes = [end - start for _, start, end in ordered]
        with gm.graph.inserting_after(src):
            split_node = gm.graph.call_function(
                torch.split, (src, split_sizes), {"dim": dim}
            )
        split_vals = tuple(
            n.meta.get("val") for n, _, _ in ordered
        )
        if all(isinstance(v, torch.Tensor) for v in split_vals):
            split_node.meta["val"] = split_vals
        src_dtype = src.meta.get("markat_dtype")
        if src_dtype is None:
            src_dtype = getattr(src.meta.get("tensor_meta"), "dtype", None)
        if src_dtype is not None:
            split_node.meta["markat_dtype"] = src_dtype
        split_shapes: list[tuple[Any, ...]] = []
        for sz in split_sizes:
            sh = list(src_shape)
            sh[dim_idx] = sz
            split_shapes.append(tuple(sh))
        split_node.meta["markat_shape"] = tuple(split_shapes)
        insert_after = split_node
        for idx, (narrow_node, _, _) in enumerate(ordered):
            with gm.graph.inserting_after(insert_after):
                getitem_node = gm.graph.call_function(operator.getitem, (split_node, idx))
            getitem_node.meta.update(narrow_node.meta)
            getitem_node.meta["markat_shape"] = split_shapes[idx]
            if src_dtype is not None:
                getitem_node.meta["markat_dtype"] = src_dtype
            narrow_node.replace_all_uses_with(getitem_node)
            gm.graph.erase_node(narrow_node)
            insert_after = getitem_node
        coalesced += 1
    return coalesced


def _int_pairs(value: Any, rank: int) -> tuple[int, ...] | None:
    """Normalise a conv parameter to one non-negative int per spatial axis."""
    if isinstance(value, int) and not isinstance(value, bool):
        return (int(value),) * rank
    if isinstance(value, (tuple, list)) and len(value) == rank:
        if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
            return None
        items = tuple(int(item) for item in value)
        if any(item < 0 for item in items):
            return None
        return items
    return None


def _einsum_terms(
    equation: str, rank_a: int, rank_b: int
) -> tuple[list[str], list[str], list[str]] | None:
    """Expand a two-operand einsum equation into per-operand generic labels.

    Returns ``(term_a, term_b, out)`` where ``...`` has been replaced by
    synthetic leading batch labels shared by both operands. Only the
    documented subset is accepted: an explicit output, single-character index
    labels, at most one ``...`` per operand (shared leading batch extents), no
    repeated label inside one operand, exactly one contracted label, and no
    label of either operand missing from the output (an extra reduction is not
    a matmul). Everything else returns ``None`` and the call stays opaque.
    """
    if not isinstance(equation, str):
        return None
    compact = equation.replace(" ", "")
    if compact.count("->") != 1:
        return None
    lhs, rhs = compact.split("->")
    if lhs.count(",") != 1:
        return None
    term_a, term_b = lhs.split(",")

    def _tokens(term: str) -> list[str] | None:
        tokens: list[str] = []
        position = 0
        while position < len(term):
            if term.startswith("...", position):
                tokens.append("...")
                position += 3
            elif term[position].isalpha():
                tokens.append(term[position])
                position += 1
            else:
                return None
        return tokens

    parsed_a, parsed_b, parsed_out = _tokens(term_a), _tokens(term_b), _tokens(rhs)
    if parsed_a is None or parsed_b is None or parsed_out is None:
        return None
    if ("..." in parsed_a) != ("..." in parsed_b):
        return None
    if "..." in parsed_a:
        count_a = rank_a - (len(parsed_a) - 1)
        count_b = rank_b - (len(parsed_b) - 1)
        if count_a != count_b or count_a < 1:
            return None
        batch_labels = [f"...{index}" for index in range(count_a)]
        position_a = parsed_a.index("...")
        position_b = parsed_b.index("...")
        parsed_a = parsed_a[:position_a] + batch_labels + parsed_a[position_a + 1 :]
        parsed_b = parsed_b[:position_b] + batch_labels + parsed_b[position_b + 1 :]
        if parsed_out.count("...") > 1:
            return None
        if "..." in parsed_out:
            position_out = parsed_out.index("...")
            parsed_out = (
                parsed_out[:position_out] + batch_labels + parsed_out[position_out + 1 :]
            )
    elif "..." in parsed_out:
        return None
    if len(set(parsed_a)) != len(parsed_a) or len(set(parsed_b)) != len(parsed_b):
        return None
    if len(set(parsed_out)) != len(parsed_out):
        return None
    known = set(parsed_a) | set(parsed_b)
    if any(label not in known for label in parsed_out):
        return None
    batch = [label for label in parsed_a if label in parsed_b and label in parsed_out]
    contraction = [label for label in parsed_a if label in parsed_b and label not in parsed_out]
    if len(contraction) != 1:
        return None
    free_a = [label for label in parsed_a if label not in contraction and label not in batch]
    free_b = [label for label in parsed_b if label not in contraction and label not in batch]
    # The lowering emits `matmul(permute(a), permute(b))`, so each operand needs
    # a free axis: a matrix-vector or vector-matrix product is not this form.
    if not free_a or not free_b:
        return None
    if parsed_out != batch + free_a + free_b:
        return None
    return parsed_a, parsed_b, parsed_out


def _permuted(
    eg: Any,
    cid: int,
    labels: list[str],
    target: list[str],
    shape: tuple[int | SymDim, ...],
) -> int:
    """Return ``cid`` as a permute e-node whose axes follow ``target``."""
    permutation = tuple(labels.index(label) for label in target)
    if permutation == tuple(range(len(permutation))):
        return eg.find(cid)
    meta = eg.classes[eg.find(cid)].meta
    return eg.add(
        ENode("permute", (cid,), (permutation,)),
        ClassMeta(shape=shape, dtype=meta.dtype, is_const=meta.is_const),
    )


def _dim_add(lhs: int | SymDim, rhs: int | SymDim) -> int | SymDim | None:
    """Exact monomial sum ``lhs + rhs``, or ``None`` when not a monomial."""
    if isinstance(lhs, int) and isinstance(rhs, int):
        return lhs + rhs
    if isinstance(lhs, SymDim) and isinstance(rhs, SymDim) and lhs.factors == rhs.factors:
        return SymDim(lhs.coeff + rhs.coeff, lhs.factors)
    return None


def _lower_einsum(
    eg: Any,
    equation: Any,
    a_cid: int,
    b_cid: int,
    out_shape: tuple[Any, ...] | None,
) -> int | None:
    """Lower a supported two-operand einsum to ``permute``/``matmul`` e-nodes."""
    shape_a = symbolic_shape(eg.classes[eg.find(a_cid)].meta.shape)
    shape_b = symbolic_shape(eg.classes[eg.find(b_cid)].meta.shape)
    norm_out = symbolic_shape(out_shape)
    if shape_a is None or shape_b is None or norm_out is None:
        return None
    terms = _einsum_terms(equation, len(shape_a), len(shape_b))
    if terms is None:
        return None
    term_a, term_b, out = terms
    if len(term_a) != len(shape_a) or len(term_b) != len(shape_b):
        return None
    extents: dict[str, int | SymDim] = {}
    for label, extent in zip(term_a, shape_a):
        extents[label] = extent
    for label, extent in zip(term_b, shape_b):
        previous = extents.get(label)
        if previous is not None and previous != extent:
            return None
        extents[label] = extent
    batch = [label for label in term_a if label in term_b and label in out]
    contraction = [label for label in term_a if label in term_b and label not in out]
    free_a = [label for label in term_a if label not in contraction and label not in batch]
    free_b = [label for label in term_b if label not in contraction and label not in batch]
    a_order = batch + free_a + contraction
    b_order = batch + contraction + free_b
    a_shape = tuple(extents[label] for label in a_order)
    b_shape = tuple(extents[label] for label in b_order)
    result = batch + free_a + free_b
    result_shape = tuple(extents[label] for label in result)
    if result_shape != norm_out:
        return None
    left = _permuted(eg, a_cid, term_a, a_order, a_shape)
    right = _permuted(eg, b_cid, term_b, b_order, b_shape)
    left_meta = eg.classes[eg.find(left)].meta
    right_meta = eg.classes[eg.find(right)].meta
    return eg.add(
        ENode("matmul", (left, right)),
        ClassMeta(
            shape=result_shape,
            dtype=left_meta.dtype,
            is_const=left_meta.is_const and right_meta.is_const,
        ),
    )


def _lower_cat(
    eg: Any,
    operands: list[int],
    dim: Any,
    out_shape: tuple[Any, ...] | None,
) -> int | None:
    """Lower ``cat`` to a left-associated chain of binary ``cat`` e-nodes."""
    if not operands:
        return None
    if len(operands) == 1:
        return operands[0]
    first_shape = symbolic_shape(eg.classes[eg.find(operands[0])].meta.shape)
    if first_shape is None or not isinstance(dim, int) or isinstance(dim, bool):
        return None
    rank = len(first_shape)
    axis = dim + rank if dim < 0 else dim
    if axis < 0 or axis >= rank:
        return None
    current = operands[0]
    current_shape = first_shape
    for operand in operands[1:]:
        next_shape = symbolic_shape(eg.classes[eg.find(operand)].meta.shape)
        if next_shape is None or len(next_shape) != rank:
            return None
        if any(
            next_shape[other] != current_shape[other]
            for other in range(rank)
            if other != axis
        ):
            return None
        summed = _dim_add(current_shape[axis], next_shape[axis])
        if summed is None:
            return None
        combined = list(current_shape)
        combined[axis] = summed
        current_meta = eg.classes[eg.find(current)].meta
        next_meta = eg.classes[eg.find(operand)].meta
        current = eg.add(
            ENode("cat", (current, operand), (axis,)),
            ClassMeta(
                shape=tuple(combined),
                dtype=current_meta.dtype,
                is_const=current_meta.is_const and next_meta.is_const,
            ),
        )
        current_shape = tuple(combined)
    if out_shape is not None:
        norm_out = symbolic_shape(out_shape)
        if norm_out is None or norm_out != current_shape:
            return None
    return current


def _split_component_bounds(
    base_shape: tuple[int | SymDim, ...], split_node: fx.Node, index: Any
) -> tuple[int, int, int] | None:
    """Static ``(axis, start, end)`` of one ``split``/``chunk`` component.

    ``index`` must be a non-negative integer selecting the component; the
    size argument must be a static int (``split``) or a static int list, and
    the split dimension static (non-split axes may carry symbolic monomial
    extents). Anything else returns ``None`` so the projection stays opaque.
    """
    if not base_shape or isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return None
    descriptor = lookup_op(split_node)
    if descriptor is None or descriptor.name not in ("split", "chunk"):
        return None
    sizes = split_node.args[1] if len(split_node.args) >= 2 else None
    dim = split_node.args[2] if len(split_node.args) >= 3 else split_node.kwargs.get("dim", 0)
    if not isinstance(dim, int) or isinstance(dim, bool):
        return None
    rank = len(base_shape)
    axis = dim + rank if dim < 0 else dim
    if axis < 0 or axis >= rank:
        return None
    extent = base_shape[axis]
    if isinstance(extent, bool) or not isinstance(extent, int):
        return None
    if descriptor.name == "split":
        if isinstance(sizes, int) and not isinstance(sizes, bool):
            if sizes <= 0:
                return None
            start = index * sizes
            end = min(start + sizes, extent)
        elif isinstance(sizes, (tuple, list)) and sizes:
            if any(
                isinstance(size, bool) or not isinstance(size, int) or size < 0
                for size in sizes
            ):
                return None
            if index >= len(sizes):
                return None
            start = sum(int(size) for size in sizes[:index])
            end = start + int(sizes[index])
            if end > extent:
                return None
        else:
            return None
    else:
        if not isinstance(sizes, int) or isinstance(sizes, bool) or sizes <= 0:
            return None
        chunk = -(-extent // sizes)
        start = index * chunk
        end = min(start + chunk, extent)
    if start >= extent or start >= end:
        return None
    return axis, start, end


def _matmul_single_use(node: Any) -> bool:
    """Whether ``node`` is a matmul lifted from a single-consumer FX call."""
    if not isinstance(node, fx.Node):
        return False
    descriptor = lookup_op(node)
    if descriptor is None or descriptor.name not in ("matmul", "mm", "bmm"):
        return False
    return len(node.users) == 1


def _cleanup_unused_submodules_and_buffers(gm: fx.GraphModule) -> None:
    """Remove orphaned submodules and temporary `_eg_` buffers not referenced by the graph.

    Reference sets are the graph's own ``call_module``/``get_attr`` targets. A
    module is kept when it is referenced or when it *contains* a referenced
    module (deleting a container would detach the live child), so a spliced
    island whose nested ``nn.Linear`` layers were re-created as fresh modules
    does not leave the originals behind as dead parameters.
    """
    used_modules = {str(n.target) for n in gm.graph.nodes if n.op == "call_module"}
    used_attrs = {str(n.target) for n in gm.graph.nodes if n.op == "get_attr"}
    referenced = used_modules | used_attrs

    paths = sorted(
        (name for name, _ in gm.named_modules() if name),
        key=lambda name: name.count("."),
        reverse=True,
    )
    for name in paths:
        if any(target == name or target.startswith(f"{name}.") for target in referenced):
            continue
        # A live module may use its own children internally (a custom forward
        # that is not decomposed into graph nodes), so never prune inside one.
        if any(name.startswith(f"{target}.") for target in referenced):
            continue
        parent_path, _, child = name.rpartition(".")
        parent = gm.get_submodule(parent_path) if parent_path else gm
        if hasattr(parent, child):
            delattr(parent, child)

    for buf_name in list(gm._buffers.keys()):
        if buf_name not in used_attrs:
            del gm._buffers[buf_name]

    for param_name in list(gm._parameters.keys()):
        if param_name not in used_attrs:
            del gm._parameters[param_name]
