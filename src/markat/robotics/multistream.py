# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Zipper-vectorize N isomorphic sensor/camera streams into a single batched execution.

Single-input ops are packed by the generic zipper. ``F.grid_sample`` has two
per-stream tensor inputs (``input`` and ``grid``), so it uses a dedicated path
that packs both tensors along the batch axis before one batched sampling call.

MKT-1321 slice 1 adds repeated calls to one leaf submodule on sibling slices
of a single stacked tensor (``images[:, i]`` per camera): the slices are
folded back into one batched tensor, the submodule runs once, and its output
is split back per camera. Only calls to the *same* module target are batched
(distinct targets are distinct instances with distinct weights, MKT-1307 F4);
refusals are recorded in ``gm.meta["markat_multistream_submodule_declines"]``.

MKT-1332 slice 2 batches a *decomposed* plain tower (``tower.conv`` ->
``tower.norm`` -> relu -> flatten -> ``tower.fc``, no ``call_module[tower]``).
The per-camera slice extractions sit interleaved between the stages, so the
zipper's insertion guard (the batched stage must land after its latest input
but before its earliest consumer) fires only on the final Linear. Before
zippering, the pure slice-extraction nodes are therefore hoisted to
immediately after the stacked source (``_hoist_pure_slice_extractions``) and
the existing per-stage zipper batches each stage. The slice-1 guards are
re-derived at the new levels, not carried over: the hoist declines when a
live in-place mutation of the stacked storage lies between the source and
the last slice extraction, and the zipper itself declines a slice-fed stage
group when such a mutation lies between the source and the last stage call,
plus stage-level hook / training-mode batch-statistics guards for
``call_module`` groups.

MKT-1335 slice 3 recognizes the ATen spellings the ``torch.export``
frontend emits for the same structures (``aten.select.int``,
``aten.narrow.default``/``aten.slice.Tensor`` + ``aten.squeeze.dim``, and
decomposed stages such as ``aten.conv2d.default`` / ``aten.linear``),
reusing every slice-1/2 guard unchanged; hoisted recreation re-emits the
original ATen targets so dialects never mix. When no stream batches but
near-miss structures were seen and declined (unrecognized slice forms,
distinct-target clusters, insertion-window or mutation guards, declined
ATen stage forms), one target-less ``multistream_diagnostics`` event
summarizes the reasons; it carries no rewrite_id, so bisection never
collects it as an applied item.
"""

from __future__ import annotations

from collections import defaultdict
import math
import operator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from markat.ir.op_index import OpTypeIndex

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.cost_model import extract_node_shape_dtype
from markat.diagnostics.provenance import next_rewrite_key
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.ir.ops_registry import GRID_SAMPLE_TARGETS
from markat.report import RewriteEvent


def _aten_overload(name: str, overload: str) -> Any | None:
    """Resolve ``torch.ops.aten.<name>.<overload>`` defensively, or ``None``."""
    packet = getattr(torch.ops.aten, name, None)
    return getattr(packet, overload, None) if packet is not None else None


# Slice-extraction overloads the export frontend emits (MKT-1335 census on
# torch 2.13: ``images[:, i]`` -> aten.select.int, narrow+squeeze ->
# aten.narrow.default + aten.squeeze.dim, range+squeeze ->
# aten.slice.Tensor + aten.squeeze.dim). Identity comparisons only, so
# lookalikes (aten.select.t on lists, aten.narrow.Tensor with a tensor
# start, aten.squeeze.default without a dim) are never recognized here.
_ATEN_SELECT_INT = _aten_overload("select", "int")
_ATEN_SLICE_TENSOR = _aten_overload("slice", "Tensor")
_ATEN_NARROW_DEFAULT = _aten_overload("narrow", "default")
_ATEN_SQUEEZE_DIM = _aten_overload("squeeze", "dim")
_ATEN_SQUEEZE_DIMS = _aten_overload("squeeze", "dims")
_ATEN_FLATTEN_USING_INTS = _aten_overload("flatten", "using_ints")
_ATEN_BATCH_NORM_DEFAULT = _aten_overload("batch_norm", "default")
_ATEN_INSTANCE_NORM_DEFAULT = _aten_overload("instance_norm", "default")
_ATEN_MAX_POOL2D_DEFAULT = _aten_overload("max_pool2d", "default")
_ATEN_ADDMM_DEFAULT = _aten_overload("addmm", "default")
_ATEN_TRANSPOSE_INT = _aten_overload("transpose", "int")
_ATEN_PERMUTE_DEFAULT = _aten_overload("permute", "default")
_ATEN_VIEW_DEFAULT = _aten_overload("view", "default")
_ATEN_RESHAPE_DEFAULT = _aten_overload("reshape", "default")
_ATEN_CONTIGUOUS_DEFAULT = _aten_overload("contiguous", "default")
_ATEN_SDPA_DEFAULT = _aten_overload("scaled_dot_product_attention", "default")
_ATEN_MEAN_DIM = _aten_overload("mean", "dim")

# ATen stage overloads whose batch-equivariance the existing guards cover:
# the call_module whitelist mapped onto its decomposed forms (conv /
# convolution, norms, linear, pools, interpolate's upsample spellings) and
# the call_function whitelist mapped onto elementwise overloads. Training
# -mode batch-norm / instance-norm-with-running-stats and flatten covering
# the batch axis are declined per-node by ``_aten_stage_decline_reason``;
# multi-output native_* forms and ``.out`` overloads are not admitted.
_ATEN_BATCH_EQUIVARIANT_FUNCTIONS = {
    op
    for op in (
        _aten_overload(name, overload)
        for name, overload in (
            ("conv1d", "default"),
            ("conv2d", "default"),
            ("conv3d", "default"),
            ("convolution", "default"),
            ("conv_transpose1d", "default"),
            ("conv_transpose2d", "input"),
            ("conv_transpose3d", "input"),
            ("group_norm", "default"),
            ("layer_norm", "default"),
            ("rms_norm", "default"),
            ("linear", "default"),
            ("relu", "default"),
            ("gelu", "default"),
            ("silu", "default"),
            ("sigmoid", "default"),
            ("tanh", "default"),
            ("flatten", "using_ints"),
            ("batch_norm", "default"),
            ("instance_norm", "default"),
            ("max_pool2d", "default"),
            ("avg_pool2d", "default"),
            ("adaptive_avg_pool2d", "default"),
            ("upsample_bilinear2d", "default"),
            ("upsample_bilinear2d", "vec"),
            ("upsample_nearest2d", "default"),
            ("upsample_nearest2d", "vec"),
            ("upsample_bicubic2d", "default"),
            ("upsample_bicubic2d", "vec"),
            ("upsample_linear1d", "default"),
            ("upsample_linear1d", "vec"),
            ("upsample_trilinear3d", "default"),
            ("upsample_trilinear3d", "vec"),
            ("scaled_dot_product_attention", "default"),
            ("add", "Tensor"),
            ("sub", "Tensor"),
            ("mul", "Tensor"),
            ("div", "Tensor"),
            ("mean", "dim"),
            ("bmm", "default"),
            ("matmul", "default"),
            ("transpose", "int"),
            ("permute", "default"),
            ("view", "default"),
            ("reshape", "default"),
            ("contiguous", "default"),
        )
    )
    if op is not None
}

_ATEN_DECLINED_STAGE_FUNCTIONS = {
    op
    for op in (
        _aten_overload("native_batch_norm", "default"),
        _aten_overload("native_group_norm", "default"),
        _aten_overload("native_layer_norm", "default"),
    )
    if op is not None
}

# ATen view overloads aliasing their input's storage (the ATen spellings of
# ``_VIEW_METHODS``/``_VIEW_FUNCTIONS``), for the mutation-window scan.
_ATEN_VIEW_FUNCTIONS = {
    op
    for op in (
        _aten_overload(name, overload)
        for name, overload in (
            ("select", "int"),
            ("slice", "Tensor"),
            ("narrow", "default"),
            ("squeeze", "default"),
            ("squeeze", "dim"),
            ("squeeze", "dims"),
            ("permute", "default"),
            ("transpose", "int"),
            ("reshape", "default"),
            ("view", "default"),
            ("unsqueeze", "default"),
            ("expand", "default"),
            ("t", "default"),
            ("movedim", "default"),
            ("swapaxes", "default"),
            ("detach", "default"),
            ("contiguous", "default"),
            ("as_strided", "default"),
            ("flatten", "using_ints"),
            ("unflatten", "default"),
            ("split", "Tensor"),
            ("split", "sizes"),
            ("split", "default"),
            ("split_with_sizes", "default"),
            ("chunk", "default"),
        )
    )
    if op is not None
}


_BATCH_EQUIVARIANT_MODULES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose2d,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.InstanceNorm2d,
    nn.LayerNorm,
    nn.RMSNorm,
    nn.Linear,
    nn.ReLU,
    nn.GELU,
    nn.SiLU,
    nn.Sigmoid,
    nn.Tanh,
    nn.MaxPool2d,
    nn.AvgPool2d,
    nn.AdaptiveAvgPool2d,
    nn.Flatten,
)

_STATELESS_ACTIVATION_MODULES = (
    nn.ReLU,
    nn.GELU,
    nn.SiLU,
    nn.Sigmoid,
    nn.Tanh,
)


def _stateless_module_key(mod: nn.Module) -> tuple[Any, ...]:
    """Return a hashable equivalence key for a parameterless activation module."""
    return (
        type(mod),
        getattr(mod, "inplace", False),
        getattr(mod, "approximate", None),
    )


def _next_unique_buffer_name(gm: fx.GraphModule, prefix: str) -> str:
    """Return a buffer name not yet present on ``gm``."""
    existing = {name for name, _ in gm.named_buffers()}
    idx = 0
    while f"{prefix}_{idx}" in existing or hasattr(gm, f"{prefix}_{idx}"):
        idx += 1
    return f"{prefix}_{idx}"
# both its `input` and `grid` tensors together. Adding it here would batch only
# `input` and silently pair one stream's samples with another stream's grid.
_BATCH_EQUIVARIANT_FUNCTIONS = {
    torch.relu,
    F.relu,
    F.gelu,
    F.silu,
    torch.sigmoid,
    torch.tanh,
    torch.flatten,
    F.interpolate,
    F.conv2d,
    torch.conv2d,
    F.linear,
    F.layer_norm,
    torch.layer_norm,
    F.group_norm,
    torch.group_norm,
    F.scaled_dot_product_attention,
    operator.add,
    torch.add,
    operator.sub,
    torch.sub,
    operator.mul,
    torch.mul,
    operator.truediv,
    torch.div,
    torch.bmm,
    torch.matmul,
    operator.matmul,
    torch.mean,
    torch.transpose,
    torch.permute,
    torch.reshape,
}

_ZIPPER_BATCH_EQUIVARIANT_METHODS = {
    "flatten",
    "transpose",
    "permute",
    "reshape",
    "view",
    "contiguous",
    "mean",
}

_ZIPPER_LAYOUT_FUNCTIONS = {
    op
    for op in (
        torch.transpose,
        torch.permute,
        torch.reshape,
        _ATEN_TRANSPOSE_INT,
        _ATEN_PERMUTE_DEFAULT,
        _ATEN_VIEW_DEFAULT,
        _ATEN_RESHAPE_DEFAULT,
        _ATEN_CONTIGUOUS_DEFAULT,
    )
    if op is not None
}

_ZIPPER_LAYOUT_METHODS = {
    "transpose",
    "permute",
    "reshape",
    "view",
    "contiguous",
}

_RNG_MODULES = (
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.AlphaDropout,
    nn.FeatureAlphaDropout,
)

# Ops whose output shares storage with an input (so mutating the output, or
# an output of one of these, mutates the input tensor too).
_VIEW_METHODS = {
    "permute",
    "transpose",
    "squeeze",
    "unsqueeze",
    "narrow",
    "select",
    "view",
    "reshape",
    "expand",
    "t",
    "movedim",
    "swapaxes",
    "detach",
    "contiguous",
    "as_strided",
    "flatten",
    "unflatten",
    "split",
    "chunk",
}

_VIEW_FUNCTIONS = {
    torch.permute,
    torch.reshape,
    torch.transpose,
    torch.select,
    torch.narrow,
    torch.squeeze,
    torch.unsqueeze,
    torch.detach,
    torch.t,
    torch.movedim,
    torch.swapaxes,
    torch.as_strided,
    torch.flatten,
    torch.unflatten,
    torch.split,
    torch.chunk,
}

_INPLACE_OPERATOR_TARGETS = {
    operator.setitem,
    operator.iadd,
    operator.isub,
    operator.imul,
    operator.itruediv,
    operator.ifloordiv,
    operator.imod,
    operator.ipow,
    operator.ilshift,
    operator.irshift,
    operator.iand,
    operator.ior,
    operator.ixor,
}

_SUBMODULE_DECLINES_META = "markat_multistream_submodule_declines"


def _record_submodule_decline(gm: fx.GraphModule, reason: str) -> None:
    declines = gm.meta.setdefault(_SUBMODULE_DECLINES_META, [])
    if reason not in declines:
        declines.append(reason)


def _concrete_shape(shape: Any) -> tuple[int, ...] | None:
    if shape is None:
        return None
    shape = tuple(shape)
    if not shape or any(not isinstance(d, int) or isinstance(d, bool) for d in shape):
        return None
    return shape


def _is_full_slice(value: Any) -> bool:
    return (
        isinstance(value, slice)
        and value.start is None
        and value.stop is None
        and value.step is None
    )


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _hashable_key_arg(value: Any) -> Any:
    """Recursively hashable form of a node argument, for stage group keys.

    ATen stage arguments carry lists (strides, paddings, pool kernels) that
    the raw-arg key hashing elsewhere rejects; nodes stay identity-keyed.
    """
    if isinstance(value, fx.Node):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_hashable_key_arg(item) for item in value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _is_squeeze_terminal(node: fx.Node) -> bool:
    """True for squeeze spellings carrying one explicit dim (auto + ATen)."""
    if node.op == "call_method":
        return node.target == "squeeze"
    if node.op != "call_function":
        return False
    return (
        node.target is torch.squeeze
        or (_ATEN_SQUEEZE_DIM is not None and node.target is _ATEN_SQUEEZE_DIM)
        or (_ATEN_SQUEEZE_DIMS is not None and node.target is _ATEN_SQUEEZE_DIMS)
    )


def _squeeze_dim_arg(node: fx.Node) -> int | None:
    """The single explicit squeeze dim of a squeeze terminal, or None.

    Callers guarantee at least two args (``_narrow_slice_parts`` checks).
    """
    if (
        _ATEN_SQUEEZE_DIMS is not None
        and node.op == "call_function"
        and node.target is _ATEN_SQUEEZE_DIMS
    ):
        dims = node.args[1]
        if isinstance(dims, (list, tuple)) and len(dims) == 1 and _is_plain_int(dims[0]):
            return int(dims[0])
        return None
    return int(node.args[1]) if _is_plain_int(node.args[1]) else None


def _narrow_slice_parts(node: fx.Node) -> tuple[fx.Node, int, int] | None:
    """Unpack a ``squeeze(length-1 slice, dim)`` chain, if present.

    The inner length-1 form may be ``narrow(x, dim, start, 1)`` in torch,
    method, or ``aten.narrow.default`` spelling, or ``aten.slice.Tensor``
    with ``end - start == 1`` and step 1 (the export spelling of
    ``x[:, i:i+1]``). The squeeze terminal may be any spelling
    ``_squeeze_dim_arg`` reads. Open-ended slices (``end=None``) decline:
    their length is not statically one camera.
    """
    if len(node.args) < 2 or not isinstance(node.args[0], fx.Node):
        return None
    dim = _squeeze_dim_arg(node)
    if dim is None:
        return None
    narrow = node.args[0]
    narrow_args: tuple[Any, ...] | None = None
    if narrow.op == "call_function" and narrow.target is torch.narrow and len(narrow.args) == 4:
        narrow_args = narrow.args
    elif narrow.op == "call_method" and narrow.target == "narrow" and len(narrow.args) == 4:
        narrow_args = narrow.args
    elif (
        _ATEN_NARROW_DEFAULT is not None
        and narrow.op == "call_function"
        and narrow.target is _ATEN_NARROW_DEFAULT
        and len(narrow.args) == 4
    ):
        narrow_args = narrow.args
    if narrow_args is not None:
        src, narrow_dim, start, length = narrow_args
        if (
            not isinstance(src, fx.Node)
            or not _is_plain_int(narrow_dim)
            or not _is_plain_int(start)
            or narrow_dim != dim
            or length != 1
        ):
            return None
        return src, dim, start
    if (
        _ATEN_SLICE_TENSOR is not None
        and narrow.op == "call_function"
        and narrow.target is _ATEN_SLICE_TENSOR
        and len(narrow.args) in (4, 5)
    ):
        src, slice_dim, start, end = narrow.args[:4]
        step = narrow.args[4] if len(narrow.args) == 5 else 1
        if (
            not isinstance(src, fx.Node)
            or not _is_plain_int(slice_dim)
            or not _is_plain_int(start)
            or not _is_plain_int(end)
            or slice_dim != dim
            or step != 1
            or end - start != 1
        ):
            return None
        return src, dim, start
    return None


def _sibling_slice_info(node: fx.Node) -> tuple[fx.Node, int, int] | None:
    """Return ``(source, stack_dim, index)`` for a whole-slice camera extract.

    Recognizes exactly the forms the auto frontend emits for ``images[:, i]``
    style slicing (verified against ``ingest_model``): ``operator.getitem``
    with an int or a full-slice-plus-int tuple, ``torch.select``, and
    ``narrow(..., 1)`` followed by ``squeeze`` on the same dim; plus the
    ATen spellings the export frontend emits (MKT-1335 census):
    ``aten.select.int``, and ``aten.narrow.default`` /
    ``aten.slice.Tensor`` (length 1, step 1) followed by
    ``aten.squeeze.dim``/``aten.squeeze.dims``. Indices and dims are
    normalized against the source's concrete shape; anything else
    (strided slices, multi-int indexing, missing shape metadata) is None.
    """
    extracted: tuple[fx.Node, int, int] | None = None
    if _is_squeeze_terminal(node):
        extracted = _narrow_slice_parts(node)
    elif (
        node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) == 2
        and isinstance(node.args[0], fx.Node)
    ):
        src, index = node.args
        if isinstance(index, int) and not isinstance(index, bool):
            extracted = (src, 0, index)
        elif isinstance(index, tuple):
            int_positions = [
                pos
                for pos, value in enumerate(index)
                if isinstance(value, int) and not isinstance(value, bool)
            ]
            if len(int_positions) == 1 and all(
                _is_full_slice(value)
                for pos, value in enumerate(index)
                if pos != int_positions[0]
            ):
                extracted = (src, int_positions[0], index[int_positions[0]])
    elif (
        (node.op == "call_function" and node.target is torch.select)
        or (
            _ATEN_SELECT_INT is not None
            and node.op == "call_function"
            and node.target is _ATEN_SELECT_INT
        )
        or (node.op == "call_method" and node.target == "select")
    ):
        if (
            len(node.args) == 3
            and not node.kwargs
            and isinstance(node.args[0], fx.Node)
            and isinstance(node.args[1], int)
            and not isinstance(node.args[1], bool)
            and isinstance(node.args[2], int)
            and not isinstance(node.args[2], bool)
        ):
            extracted = (node.args[0], node.args[1], node.args[2])

    if extracted is None:
        return None
    src, dim, index = extracted
    src_shape = _concrete_shape(extract_node_shape_dtype(src)[0])
    if src_shape is None:
        return None
    rank = len(src_shape)
    dim_norm = dim + rank if dim < 0 else dim
    if not 0 <= dim_norm < rank:
        return None
    size = src_shape[dim_norm]
    index_norm = index + size if index < 0 else index
    if not 0 <= index_norm < size:
        return None
    return src, dim_norm, index_norm


def _submodule_batch_blocker(mod: nn.Module) -> str | None:
    """Return why batching calls to ``mod`` is unsafe, or None when safe.

    The existing zipper relies on its module whitelist for purity; a leaf
    submodule outside that whitelist is opaque, so only deterministic
    eval-mode executions are batched: any training-mode descendant (RNG
    modules and batch-statistics norms included) or a registered forward /
    forward-pre hook blocks the rewrite.

    Known limitation: randomness drawn *functionally* inside an opaque leaf
    forward (e.g. ``F.dropout`` with its default ``training=True``) is not
    visible to this module-tree audit -- only RNG *modules* are declined.
    """

    for sub in mod.modules():
        if isinstance(sub, _RNG_MODULES) and sub.training:
            return (
                "training-mode RNG submodule (dropout-family module in train "
                "mode draws per-row randomness that batching would change)"
            )
    for sub in mod.modules():
        if sub.training:
            return (
                "training-mode submodule (deterministic eval semantics "
                "required to batch streams)"
            )
        if getattr(sub, "_forward_hooks", None):
            return "submodule registers forward hooks (side effects cannot be batched safely)"
        if getattr(sub, "_forward_pre_hooks", None):
            return (
                "submodule registers forward pre-hooks "
                "(side effects cannot be batched safely)"
            )
    return None


def _target_op_name(target: Any) -> str:
    """Short op name for a trailing-underscore check across spellings.

    Covers method strings (``"mul_"``), plain functions (``torch.Tensor.mul_``
    descriptors, ``F.*``), and ATen overloads (``aten.mul_.Tensor`` /
    ``aten::mul_.Tensor``).
    """
    raw = getattr(target, "__name__", None) or str(target)
    if "::" in raw:
        raw = raw.split("::", 1)[1]
    if raw.startswith("aten."):
        raw = raw[len("aten.") :]
    return raw.split(".")[0].split("(")[0].strip()


def _is_mutating_node(node: fx.Node) -> bool:
    """True for nodes that write into an input tensor's storage in place."""
    if node.op == "call_function" and node.target in _INPLACE_OPERATOR_TARGETS:
        return True
    if node.kwargs.get("inplace") is True:
        return True
    if node.op not in ("call_function", "call_method"):
        return False
    op_name = _target_op_name(node.target)
    return len(op_name) > 1 and op_name.endswith("_")


def _is_view_node(node: fx.Node) -> bool:
    """True when ``node``'s output shares storage with one of its inputs."""
    if node.op == "call_method":
        return str(node.target) in _VIEW_METHODS
    if node.op == "call_function":
        # Tensor indexing (``x[:, i]``, ``x[i]``) is a view; ``split`` pieces
        # reached through ``getitem`` are views of the split source. ATen
        # view overloads (aten.select.int / slice.Tensor / squeeze.dim...)
        # alias identically and must join the mutation-window alias scan.
        return (
            node.target is operator.getitem
            or node.target in _VIEW_FUNCTIONS
            or node.target in _ATEN_VIEW_FUNCTIONS
        )
    return False


def _find_stacked_source_mutation(
    gm: fx.GraphModule,
    src: fx.Node,
    slice_nodes: list[fx.Node],
    group: list[fx.Node],
) -> fx.Node | None:
    """First in-place mutation of the stacked storage before the last call.

    The batched clone is inserted right after ``src`` and snapshots its
    values at that point, while the original calls read slice *views* at
    their own positions. A live mutation (e.g. ``images.mul_(0)`` whose
    result is used elsewhere) between ``src`` and the last group call would
    therefore be seen by later original calls but not by the batched clone,
    silently changing numerics. Scan graph order in that window for a
    mutating node reading ``src``, a slice, or any storage-aliasing view of
    them (views forward from them, and the view chain backward from ``src``
    itself). Mutations that *produce* ``src`` (the rebound
    ``images = images.relu_()`` form) sit before the window and stay safe.
    """
    alias: set[fx.Node] = {src, *slice_nodes}
    for start in (src, *slice_nodes):
        current = start
        while _is_view_node(current) and current.all_input_nodes:
            parent = current.all_input_nodes[0]
            alias.add(parent)
            current = parent
    for node in gm.graph.nodes:
        if (
            node not in alias
            and _is_view_node(node)
            and any(parent in alias for parent in node.all_input_nodes)
        ):
            alias.add(node)

    ordered = list(gm.graph.nodes)
    index_of = {node: idx for idx, node in enumerate(ordered)}
    last_call_idx = max(index_of[node] for node in group)
    for node in ordered[index_of[src] + 1 : last_call_idx]:
        if _is_mutating_node(node) and any(
            parent in alias for parent in node.all_input_nodes
        ):
            return node
    return None


def _slice_extraction_chain(terminal: fx.Node, src: fx.Node) -> list[fx.Node] | None:
    """Dependency-ordered extraction chain feeding a sibling-slice terminal.

    A ``narrow(..., 1)`` + ``squeeze`` camera extract is a two-node chain
    (in auto or ATen spelling: ``aten.narrow.default`` /
    ``aten.slice.Tensor`` + ``aten.squeeze.dim``); ``getitem``/``select``
    extracts (including ``aten.select.int``) are single nodes. Returns
    None when the terminal's chain does not hang directly off ``src``.
    """
    if _is_squeeze_terminal(terminal):
        parts = _narrow_slice_parts(terminal)
        if parts is None or parts[0] is not src:
            return None
        narrow = terminal.args[0]
        return [narrow, terminal] if isinstance(narrow, fx.Node) else None
    if not terminal.all_input_nodes or src not in terminal.all_input_nodes:
        return None
    return [terminal]


def _slice_chain_is_pure(chain: list[fx.Node], src: fx.Node) -> bool:
    """True when every chain node is a pure view of its chain predecessor.

    Each node must read exactly its predecessor (the source for the first
    node, constants such as dim/index aside), and every intermediate node
    must feed only the next chain node, so recreating the chain after the
    source cannot drag an unrelated consumer across the reschedule.
    """
    prev = src
    for idx, node in enumerate(chain):
        if node.op not in ("call_function", "call_method"):
            return False
        if set(node.all_input_nodes) != {prev}:
            return False
        if idx < len(chain) - 1 and set(node.users) != {chain[idx + 1]}:
            return False
        prev = node
    return True


def _hoist_pure_slice_extractions(gm: fx.GraphModule) -> None:
    """Move pure sibling-slice extractions to right after their source.

    MKT-1332 slice 2 (option b): in a decomposed tower the slice for camera
    ``i`` sits immediately before camera ``i``'s first stage, interleaved
    with the earlier cameras' stages. The zipper inserts its batched stage
    after the latest group input and before the earliest group consumer, so
    it can never fire while the last slice sits after the first consumer.
    Recreating each extraction chain (pure views only: ``getitem`` /
    ``select`` / ``narrow``+``squeeze`` in auto or ATen spelling, reading
    nothing but the source and their chain predecessor; recreated nodes
    reuse the original targets, so ATen chains stay ATen) immediately
    after the source groups every slice before every stage consumer and
    unlocks the per-stage zipper.
    Only the view nodes move; every consumer keeps its position and reads
    the recreated view, so data dependencies and side-effect order for all
    non-pure nodes are unchanged.

    Guards, re-derived at this level (not inherited from slice 1):

    * Purity: a chain node reading anything besides its predecessor, or an
      intermediate with consumers outside the chain, declines the group.
    * Mutation window: ``_find_stacked_source_mutation`` adapted with the
      slice terminals as the group -- a live in-place mutation aliasing the
      stacked storage between the source definition and the last slice
      extraction declines the hoist (recorded), because the zipper's
      ``cat`` after the hoisted slices would snapshot pre-mutation values
      the original stages never see. Mutations producing the source itself
      (the rebound form) sit before the window and stay safe.
    * Groups need >= 2 distinct slice indices of one source/dim; a lone or
      duplicated extraction is not a stream group and is left alone.

    The graph is linted after each hoisted group. Groups already sitting
    contiguously after their source are left untouched.
    """
    groups: dict[tuple[fx.Node, int], list[tuple[fx.Node, int]]] = defaultdict(list)
    for node in gm.graph.nodes:
        info = _sibling_slice_info(node)
        if info is not None:
            src, stack_dim, index = info
            groups[(src, stack_dim)].append((node, index))

    def _first_position(items: list[tuple[fx.Node, int]]) -> int:
        order = {node: idx for idx, node in enumerate(gm.graph.nodes)}
        return min(order[terminal] for terminal, _index in items)

    for (src, _stack_dim), items in sorted(
        groups.items(), key=lambda pair: _first_position(pair[1])
    ):
        if len(items) < 2:
            continue
        indices = [index for _terminal, index in items]
        if len(set(indices)) != len(indices):
            continue
        if src.next is None:
            continue
        ordered_items = sorted(items, key=lambda pair: pair[1])
        terminals = [terminal for terminal, _index in ordered_items]

        chains: list[list[fx.Node]] = []
        impure = False
        for terminal in terminals:
            chain = _slice_extraction_chain(terminal, src)
            if chain is None or not _slice_chain_is_pure(chain, src):
                impure = True
                break
            chains.append(chain)
        if impure:
            _record_submodule_decline(
                gm,
                f"slice hoist (source {src.name}): slice extraction chain is "
                "not a pure view chain off the stacked source; slices not hoisted",
            )
            continue

        mutation = _find_stacked_source_mutation(gm, src, terminals, terminals)
        if mutation is not None:
            _record_submodule_decline(
                gm,
                f"slice hoist (source {src.name}): in-place mutation of the "
                f"stacked source (node {mutation.name}) between the source "
                "definition and the last slice extraction; slices not hoisted "
                "past the mutation",
            )
            continue

        # Already grouped contiguously after the source: nothing to gain.
        flat_chain = [node for chain in chains for node in chain]
        ordered_nodes = list(gm.graph.nodes)
        src_pos = ordered_nodes.index(src)
        if ordered_nodes[src_pos + 1 : src_pos + 1 + len(flat_chain)] == flat_chain:
            continue

        mapping: dict[fx.Node, fx.Node] = {src: src}
        with gm.graph.inserting_before(src.next):
            for chain in chains:
                for old in chain:
                    mapped_args = fx.map_arg(old.args, lambda n: mapping.get(n, n))
                    mapped_kwargs = fx.map_arg(
                        old.kwargs, lambda n: mapping.get(n, n)
                    )
                    if old.op == "call_method":
                        created = gm.graph.call_method(
                            str(old.target), mapped_args, mapped_kwargs
                        )
                    else:
                        created = gm.graph.call_function(
                            old.target, mapped_args, mapped_kwargs
                        )
                    created.meta.update(old.meta)
                    mapping[old] = created
        for terminal, chain in zip(terminals, chains):
            terminal.replace_all_uses_with(mapping[terminal])
            for old in reversed(chain):
                gm.graph.erase_node(old)
        gm.graph.lint()


def _zipper_stage_blocker(mod: nn.Module) -> str | None:
    """Stage-level purity guard for one whitelisted ``call_module`` stage.

    Re-derived for decomposed stages rather than inherited from the
    slice-1 submodule audit: whitelisted leaf ops (conv, norms, linear,
    activations, pooling, flatten) are training-mode insensitive except
    where statistics or randomness are involved, so only those forms -- and
    hooks, whose per-call side effects batching would collapse to one --
    decline a stage group. A plain ``training`` flag on a conv is not a
    reason to decline.
    """
    for sub in mod.modules():
        if getattr(sub, "_forward_hooks", None):
            return (
                "stage module registers forward hooks "
                "(side effects cannot be batched safely)"
            )
        if getattr(sub, "_forward_pre_hooks", None):
            return (
                "stage module registers forward pre-hooks "
                "(side effects cannot be batched safely)"
            )
        if isinstance(sub, _RNG_MODULES) and sub.training:
            return (
                "training-mode RNG submodule (dropout-family module in train "
                "mode draws per-row randomness that batching would change)"
            )
        if isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and sub.training:
            return (
                "training-mode batch-norm submodule (per-stream batch "
                "statistics would become joint statistics over the packed batch)"
            )
        if (
            isinstance(sub, nn.InstanceNorm2d)
            and sub.training
            and sub.track_running_stats
        ):
            return (
                "training-mode instance-norm submodule with running "
                "statistics (batched call would update them once, not per stream)"
            )
    return None


def _are_independent_nodes(nodes: list[fx.Node], reachability: dict[fx.Node, set[fx.Node]]) -> bool:
    """Return True if no node in `nodes` is an ancestor of another node in `nodes`."""
    node_set = set(nodes)
    for n in nodes:
        if reachability[n] & (node_set - {n}):
            return False
    return True


def _build_ancestor_sets(gm: fx.GraphModule) -> dict[fx.Node, set[fx.Node]]:
    anc: dict[fx.Node, set[fx.Node]] = {}
    for node in gm.graph.nodes:
        s: set[fx.Node] = set()
        for inp in node.all_input_nodes:
            s.add(inp)
            s.update(anc.get(inp, ()))
        anc[node] = s
    return anc


def _try_unwrap_split_sequence(inputs: list[fx.Node]) -> fx.Node | None:
    """If `inputs` are `[split[0], split[1], ..., split[N-1]]` of a complete split on dim=0, return the unsplit source!"""
    if len(inputs) < 2:
        return None
    first = inputs[0]
    if first.op != "call_function" or first.target is not operator.getitem or len(first.args) != 2:
        return None
    split_node = first.args[0]
    if (
        not isinstance(split_node, fx.Node)
        or split_node.op != "call_function"
        or split_node.target is not torch.split
    ):
        return None
    if split_node.kwargs.get("dim", 0) != 0:
        return None
    sizes = split_node.args[1]
    if not isinstance(sizes, (list, tuple)) or len(sizes) != len(inputs):
        return None

    for idx, inp in enumerate(inputs):
        if (
            inp.op != "call_function"
            or inp.target is not operator.getitem
            or inp.args != (split_node, idx)
        ):
            return None

    src = split_node.args[0]
    return src if isinstance(src, fx.Node) else None


_GRID_SAMPLE_OPTION_NAMES = ("mode", "padding_mode", "align_corners")


def _grid_sample_options(node: fx.Node) -> tuple[Any, Any, Any]:
    """Normalize positional and keyword sampling options used for grouping."""
    values: list[Any] = ["bilinear", "zeros", None]
    for idx, value in enumerate(node.args[2:5]):
        values[idx] = value
    for idx, name in enumerate(_GRID_SAMPLE_OPTION_NAMES):
        if name in node.kwargs:
            values[idx] = node.kwargs[name]
    return values[0], values[1], values[2]


def _valid_grid_sample_shapes(
    in_shape: tuple[Any, ...], grid_shape: tuple[Any, ...]
) -> bool:
    """True for a concrete 4-D camera pair or 5-D volumetric pair with equal batch."""
    if len(in_shape) == 4 and len(grid_shape) == 4 and grid_shape[-1] == 2:
        pass
    elif len(in_shape) == 5 and len(grid_shape) == 5 and grid_shape[-1] == 3:
        pass
    else:
        return False
    batch = in_shape[0]
    return isinstance(batch, int) and batch > 0 and grid_shape[0] == batch


def _grid_sample_group_key(node: fx.Node) -> tuple[Any, ...] | None:
    """Group key for isomorphic ``F.grid_sample`` calls, or None when not batchable.

    ``torch.export`` graphs carry the ATen ``grid_sampler`` overloads (with
    integer interpolation/padding modes) instead of ``F.grid_sample``; both
    spellings group here so an exported VLA model vectorizes exactly like an
    eagerly traced one.
    """
    if node.op != "call_function" or node.target not in GRID_SAMPLE_TARGETS:
        return None
    if len(node.args) < 2:
        return None
    inp, grid = node.args[0], node.args[1]
    if not isinstance(inp, fx.Node) or not isinstance(grid, fx.Node):
        return None
    in_shape, in_dtype = extract_node_shape_dtype(inp)
    grid_shape, grid_dtype = extract_node_shape_dtype(grid)
    if in_shape is None or grid_shape is None:
        return None
    in_shape = tuple(in_shape)
    grid_shape = tuple(grid_shape)
    if not _valid_grid_sample_shapes(in_shape, grid_shape):
        return None
    return (
        "grid_sample",
        _grid_sample_options(node),
        in_shape,
        in_dtype,
        grid_shape,
        grid_dtype,
    )


def _try_merge_grid_sample_group(
    gm: fx.GraphModule,
    group: list[fx.Node],
    ancestry: dict[fx.Node, set[fx.Node]],
) -> tuple[str, ...] | None:
    """Pack a group of isomorphic ``F.grid_sample`` calls into one batched call."""
    in_nodes = [n.args[0] for n in group]
    grid_nodes = [n.args[1] for n in group]
    shared_grid_attr = len(grid_nodes) > 0 and all(
        g.op == "get_attr" and g.target == grid_nodes[0].target for g in grid_nodes
    )
    if len(set(in_nodes)) != len(in_nodes):
        return None
    if not shared_grid_attr and len(set(grid_nodes)) != len(grid_nodes):
        return None
    if set(in_nodes) & set(grid_nodes):
        return None
    if not _are_independent_nodes(group, ancestry):
        return None

    ref_in_shape, ref_in_dtype = extract_node_shape_dtype(in_nodes[0])
    ref_grid_shape, ref_grid_dtype = extract_node_shape_dtype(grid_nodes[0])
    assert ref_in_shape is not None and ref_grid_shape is not None
    in_shape = tuple(ref_in_shape)
    grid_shape = tuple(ref_grid_shape)

    idx_map = {n: i for i, n in enumerate(gm.graph.nodes)}
    dep_nodes = in_nodes if shared_grid_attr else in_nodes + grid_nodes
    latest_dep = max(dep_nodes, key=lambda n: idx_map[n])
    latest_dep_idx = idx_map[latest_dep]
    use_indices = [idx_map[user] for node in group for user in node.users]
    if not use_indices or latest_dep_idx >= min(use_indices):
        _record_submodule_decline(
            gm,
            f"{_target_op_name(group[0].target)}: stream insertion window "
            "closed (an earlier stream consumer precedes the latest stream "
            "input); stages not batched",
        )
        return None

    num_streams = len(group)
    b_each = int(in_shape[0])
    in_dtype = ref_in_dtype or torch.float32
    grid_dtype = ref_grid_dtype or in_dtype
    out_shape = (b_each,) + in_shape[1:2] + grid_shape[1:-1]
    batched_shape = (b_each * num_streams,) + in_shape[1:]
    batched_grid_shape = (b_each * num_streams,) + grid_shape[1:]
    batched_out_shape = (b_each * num_streams,) + out_shape[1:]
    rep = group[0]

    # Like the generic zipper, reuse the unsplit source when every stream input
    # (or grid) is one complete dim-0 split, so `cat(split(batched))` cancels
    # across consecutive sampling stages instead of round-tripping the batch axis.
    unwrapped_in = _try_unwrap_split_sequence(in_nodes)
    unwrapped_grid = None if shared_grid_attr else _try_unwrap_split_sequence(grid_nodes)

    with gm.graph.inserting_before(latest_dep.next):
        if unwrapped_in is not None:
            batched_in = unwrapped_in
        else:
            batched_in = gm.graph.call_function(torch.cat, (tuple(in_nodes),), {"dim": 0})
            batched_in.meta["markat_shape"] = batched_shape
            batched_in.meta["markat_dtype"] = in_dtype

        grid_attr_node: fx.Node | None = None
        if shared_grid_attr:
            grid_attr_node = gm.graph.get_attr(str(grid_nodes[0].target))
            grid_attr_node.meta["markat_shape"] = grid_shape
            grid_attr_node.meta["markat_dtype"] = grid_dtype
            batched_grid = gm.graph.call_function(
                torch.cat, (tuple([grid_attr_node] * num_streams),), {"dim": 0}
            )
            batched_grid.meta["markat_shape"] = batched_grid_shape
            batched_grid.meta["markat_dtype"] = grid_dtype
        elif unwrapped_grid is not None:
            batched_grid = unwrapped_grid
        else:
            batched_grid = gm.graph.call_function(torch.cat, (tuple(grid_nodes),), {"dim": 0})
            batched_grid.meta["markat_shape"] = batched_grid_shape
            batched_grid.meta["markat_dtype"] = grid_dtype

        batched_out = gm.graph.call_function(
            rep.target, (batched_in, batched_grid, *rep.args[2:]), dict(rep.kwargs)
        )
        batched_out.meta["markat_shape"] = batched_out_shape
        batched_out.meta["markat_dtype"] = in_dtype

        split_node = gm.graph.call_function(
            torch.split,
            (batched_out, [b_each] * num_streams),
            {"dim": 0},
        )
        split_node.meta["markat_shape"] = batched_out_shape
        split_node.meta["markat_dtype"] = in_dtype

        # Only nodes this rewrite actually creates belong to the event's
        # targets: a reused unsplit source predates the rewrite, and recording
        # it would fold the erased split's lineage into an unrelated node.
        created: list[str] = []
        if unwrapped_in is None:
            created.append(batched_in.name)
        if grid_attr_node is not None:
            created.append(grid_attr_node.name)
        if unwrapped_grid is None:
            created.append(batched_grid.name)
        created.extend([batched_out.name, split_node.name])
        for stream_idx, original in enumerate(group):
            item_node = gm.graph.call_function(operator.getitem, (split_node, stream_idx))
            item_node.meta["markat_shape"] = out_shape
            item_node.meta["markat_dtype"] = in_dtype
            original.replace_all_uses_with(item_node)
            created.append(item_node.name)

    return tuple(created)


def _vectorize_grid_sample_streams(
    gm: fx.GraphModule,
) -> tuple[int, set[int], tuple[str, ...], tuple[Any, ...]]:
    """Merge isomorphic ``F.grid_sample`` groups, returning stage and stream counts."""
    total_stages = 0
    stream_widths: set[int] = set()
    refused: set[tuple[Any, ...]] = set()
    created_names: list[str] = []
    carried_lineages: list[Any] = []

    while True:
        ancestry = _build_ancestor_sets(gm)
        candidates: dict[tuple[Any, ...], list[fx.Node]] = defaultdict(list)
        for node in gm.graph.nodes:
            key = _grid_sample_group_key(node)
            if key is None or key in refused:
                continue
            candidates[key].append(node)

        merged = False
        for key in sorted(candidates, key=repr):
            group = candidates[key]
            if len(group) < 2:
                continue
            merged_targets = _try_merge_grid_sample_group(gm, group, ancestry)
            if merged_targets is not None:
                total_stages += 1
                stream_widths.add(len(group))
                created_names.extend(merged_targets)
                carried_lineages.extend(
                    lineage
                    for lineage in (node.meta.get("markat_lineage") for node in group)
                    if lineage is not None
                )
                merged = True
                gm.graph.eliminate_dead_code()
                break
            refused.add(key)

        if not merged:
            break

    return total_stages, stream_widths, tuple(created_names), tuple(carried_lineages)


def _aten_stage_decline_reason(
    node: fx.Node, in_shape: tuple[int, ...] | None
) -> str | None:
    """Why an admitted ATen stage node must still decline, or None to admit.

    Mirrors the call_module stage guards at the argument level: training
    batch-norm would compute joint statistics over the packed batch,
    instance-norm with input statistics plus running stats would update
    them once instead of per stream, flatten covering dim 0 would collapse
    the batch axis itself, and max_pool returning indices is a tuple
    output the zipper cannot re-split.
    """
    target = node.target
    if _ATEN_FLATTEN_USING_INTS is not None and target is _ATEN_FLATTEN_USING_INTS:
        start = node.args[1] if len(node.args) >= 2 else node.kwargs.get("start_dim", 0)
        if not _is_plain_int(start):
            return (
                "aten.flatten.using_ints without a concrete start_dim "
                "is not batched"
            )
        if start < 0 and in_shape is not None:
            start = start + len(in_shape)
        if start == 0:
            return (
                "aten.flatten.using_ints with start_dim covering the "
                "batch axis is not batched"
            )
        return None
    if _ATEN_BATCH_NORM_DEFAULT is not None and target is _ATEN_BATCH_NORM_DEFAULT:
        training = node.args[5] if len(node.args) > 5 else node.kwargs.get("training")
        if training is not False:
            return (
                "aten.batch_norm.default in training mode (batch "
                "statistics would become joint over the packed batch) "
                "is not batched"
            )
        return None
    if (
        _ATEN_INSTANCE_NORM_DEFAULT is not None
        and target is _ATEN_INSTANCE_NORM_DEFAULT
    ):
        use_input_stats = (
            node.args[5] if len(node.args) > 5 else node.kwargs.get("use_input_stats", False)
        )
        running_mean = (
            node.args[3] if len(node.args) > 3 else node.kwargs.get("running_mean")
        )
        if use_input_stats is True and running_mean is not None:
            return (
                "aten.instance_norm.default with use_input_stats and "
                "running statistics is not batched (a batched call would "
                "update them once, not per stream)"
            )
        return None
    if _ATEN_MAX_POOL2D_DEFAULT is not None and target is _ATEN_MAX_POOL2D_DEFAULT:
        if node.kwargs.get("return_indices") is True:
            return (
                "aten.max_pool2d.default with return_indices=True "
                "(tuple output) is not batched"
            )
    return None


_ATEN_EQUIVARIANT_OP_NAMES = {
    _target_op_name(op) for op in _ATEN_BATCH_EQUIVARIANT_FUNCTIONS
}


def _aten_declined_stage_reason(node: fx.Node) -> str | None:
    """Decline reason for ATen stage forms outside the admitted set.

    Callers guarantee ``node`` is a ``call_function`` node.
    """
    target = node.target
    if target in _ATEN_DECLINED_STAGE_FUNCTIONS:
        return (
            f"{_target_op_name(target)}: multi-output ATen stage form "
            "is not batched"
        )
    overload_name = getattr(target, "_overloadname", "")
    base_name = _target_op_name(target)
    if overload_name in ("out", "vec_out") and base_name in _ATEN_EQUIVARIANT_OP_NAMES:
        return (
            f"{base_name}.{overload_name}: out= overload writes through "
            "a caller tensor and is not batched"
        )
    if (
        len(base_name) > 1
        and base_name.endswith("_")
        and base_name[:-1] in _ATEN_EQUIVARIANT_OP_NAMES
    ):
        return f"{base_name}: in-place ATen stage form is not batched"
    return None


_SLICE_LIKE_OPS = {
    "getitem",
    "select",
    "slice",
    "narrow",
    "squeeze",
    "unbind",
    "split",
    "chunk",
}

# Layout/plumbing ops are not stream stages: repeated reshapes/views over
# split pieces of one tensor are ordinary graph plumbing, and scanning
# them as unsupported stages would fire the near-miss diagnostic on
# graphs with no stream structure at all.
_LAYOUT_OPS = {
    "reshape",
    "view",
    "permute",
    "transpose",
    "squeeze",
    "unsqueeze",
    "narrow",
    "slice",
    "select",
    "detach",
    "contiguous",
    "expand",
    "clone",
    "as_strided",
    "movedim",
    "swapaxes",
    "t",
    "unflatten",
    "split",
    "chunk",
    "unbind",
    "getitem",
    "stack",
    "cat",
    "repeat",
    "tile",
    "broadcast_to",
    "type_as",
}


def _stream_input_index(node: fx.Node) -> int:
    """Positional index of a stage node's per-stream tensor input."""
    if (
        _ATEN_ADDMM_DEFAULT is not None
        and node.op == "call_function"
        and node.target is _ATEN_ADDMM_DEFAULT
    ):
        return 1
    return 0


def _slice_chain_root(node: fx.Node) -> fx.Node | None:
    """Ultimate source of a slice-like extraction chain, or None.

    Walks first-argument links while the node is a slice-family op
    (getitem/select/slice/narrow/squeeze/unbind/split/chunk in any
    spelling); returns the first non-slice node reached. A non-slice
    terminal (placeholder, stage output) yields None.
    """
    current = node
    walked = False
    for _ in range(8):
        if current.op not in ("call_function", "call_method"):
            break
        op_name = (
            str(current.target)
            if current.op == "call_method"
            else _target_op_name(current.target)
        )
        if op_name not in _SLICE_LIKE_OPS:
            break
        if not current.args or not isinstance(current.args[0], fx.Node):
            break
        current = current.args[0]
        walked = True
    return current if walked else None


def _near_miss_stream_reasons(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    *,
    include_zipper: bool,
    include_tower: bool,
) -> list[str]:
    """Near-miss reasons for repeated stream structures nothing batched.

    Read-only scan over stage-shaped nodes (single stream input, concrete
    input shape), grouped by target and remaining arguments. A group is a
    near miss when its stage form is not one the paths above recognize --
    a declined ATen stage form (training batch-norm, multi-output
    native_* overloads, ``.out``/in-place overloads), or an unrecognized
    target fed by >=2 slice extractions of one stacked source. Groups a
    path already recognizes are skipped: their declines are recorded in
    ``gm.meta`` at the guard sites. Governing-path skips (``skip_rewrites``)
    suppress the corresponding category entirely, and layout/plumbing ops
    (reshape/view/permute/...) are not stages and never count.
    """
    groups: dict[tuple[Any, ...], list[fx.Node]] = defaultdict(list)
    group_shapes: dict[tuple[Any, ...], tuple[int, ...]] = {}
    for node in gm.graph.nodes:
        if node.op not in ("call_module", "call_function", "call_method"):
            continue
        if node.op == "call_function" and node.target in GRID_SAMPLE_TARGETS:
            continue
        input_idx = _stream_input_index(node)
        if len(node.args) <= input_idx or not isinstance(node.args[input_idx], fx.Node):
            continue
        inp = node.args[input_idx]
        in_shape = _concrete_shape(extract_node_shape_dtype(inp)[0])
        if in_shape is None:
            continue
        key = (
            node.op,
            str(node.target),
            tuple(_hashable_key_arg(arg) for arg in node.args[input_idx + 1 :]),
            tuple(
                sorted(
                    (name, _hashable_key_arg(value))
                    for name, value in node.kwargs.items()
                )
            ),
            in_shape,
            extract_node_shape_dtype(inp)[1],
        )
        groups[key].append(node)
        group_shapes[key] = in_shape

    reasons: list[str] = []
    for key, group in groups.items():
        if len(group) < 2:
            continue
        input_idx = _stream_input_index(group[0])
        inputs = [node.args[input_idx] for node in group]
        if len({id(inp) for inp in inputs}) < 2:
            continue
        rep = group[0]
        in_shape = group_shapes[key]
        label = (
            str(rep.target)
            if rep.op == "call_module"
            else _target_op_name(rep.target)
        )
        aten_reason: str | None = None
        if rep.op == "call_function":
            if rep.target in _ATEN_BATCH_EQUIVARIANT_FUNCTIONS:
                aten_reason = _aten_stage_decline_reason(rep, in_shape)
            else:
                aten_reason = _aten_declined_stage_reason(rep)
        if aten_reason is not None:
            if include_zipper:
                reasons.append(aten_reason)
            continue

        # Governing path and whether it recognizes this stage form.
        if rep.op == "call_module":
            mod = modules.get(str(rep.target))
            if isinstance(mod, _BATCH_EQUIVARIANT_MODULES):
                # Zipper-recognized: guard declines are meta-recorded.
                continue
            if not include_tower:
                continue
            out_shape = _concrete_shape(extract_node_shape_dtype(rep)[0])
            if (
                len(rep.args) == 1
                and not rep.kwargs
                and out_shape is not None
                and out_shape[0] == in_shape[0]
            ):
                continue
        else:
            if not include_zipper:
                continue
            if rep.op == "call_function" and (
                rep.target in _BATCH_EQUIVARIANT_FUNCTIONS
                or rep.target in _ATEN_BATCH_EQUIVARIANT_FUNCTIONS
            ):
                continue
            if rep.op == "call_method" and rep.target in _ZIPPER_BATCH_EQUIVARIANT_METHODS:
                continue

        if label in _LAYOUT_OPS:
            continue
        root_counts: dict[int, int] = defaultdict(int)
        for inp in inputs:
            info = _sibling_slice_info(inp)
            root = info[0] if info is not None else _slice_chain_root(inp)
            if root is not None:
                root_counts[id(root)] += 1
        if not any(count >= 2 for count in root_counts.values()):
            continue
        reasons.append(
            f"{label}: repeated stream stage form is not a recognized "
            "batch-equivariant target; stages not batched"
        )
    return reasons


def _vectorize_submodule_streams(
    gm: fx.GraphModule,
) -> tuple[int, set[int], tuple[str, ...], tuple[Any, ...]]:
    """Batch repeated calls to one leaf submodule on sibling stacked slices.

    A group is >=2 ``call_module`` nodes with the same target, a single
    positional input, concrete in/out shapes with a preserved concrete batch,
    and inputs that are sibling slices of one stacked source covering every
    camera index. The batched input is rebuilt from the stacked source
    (``permute`` when the stack dim is not 0, then ``reshape`` and ``clone``;
    the clone keeps a hypothetical in-place tower op from writing through a
    view into the shared source), inserted right after the source -- an
    ancestor of every slice, call, and consumer, so the rewrite never
    crosses a consumer the way a ``cat`` of late slice nodes would. A live
    in-place mutation of the stacked storage between the source and the last
    call (``_find_stacked_source_mutation``) declines the group, since the
    clone would snapshot pre-mutation values the later original calls never
    see. Outputs are split back per camera. Whitelisted modules are left to
    the generic zipper. Refusals are recorded in ``gm.meta`` declines, never
    as rewrites.
    """
    total_stages = 0
    stream_widths: set[int] = set()
    created_names: list[str] = []
    carried_lineages: list[Any] = []
    modules = dict(gm.named_modules())
    ancestry = _build_ancestor_sets(gm)

    groups: dict[tuple[Any, ...], list[fx.Node]] = defaultdict(list)
    eligible: list[tuple[fx.Node, nn.Module, tuple[int, ...], Any]] = []
    for node in gm.graph.nodes:
        if node.op != "call_module":
            continue
        mod = modules.get(str(node.target))
        if mod is None or isinstance(mod, _BATCH_EQUIVARIANT_MODULES):
            continue
        if len(node.args) != 1 or not isinstance(node.args[0], fx.Node) or node.kwargs:
            continue
        in_shape = _concrete_shape(extract_node_shape_dtype(node.args[0])[0])
        in_dtype = extract_node_shape_dtype(node.args[0])[1]
        out_shape = _concrete_shape(extract_node_shape_dtype(node)[0])
        out_dtype = extract_node_shape_dtype(node)[1]
        if in_shape is None or out_shape is None or out_shape[0] != in_shape[0]:
            continue
        key = ("call_module", str(node.target), in_shape, in_dtype, out_shape, out_dtype)
        groups[key].append(node)
        eligible.append((node, mod, in_shape, in_dtype))

    # MKT-1307 F4: identical-structure calls on distinct targets are distinct
    # instances with distinct weights; record the refusal once per cluster
    # instead of silently dropping it.
    clusters: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for node, mod, in_shape, in_dtype in eligible:
        info = _sibling_slice_info(node.args[0])  # type: ignore[arg-type]
        if info is None:
            continue
        src, stack_dim, _index = info
        clusters[(type(mod), in_shape, in_dtype, id(src), stack_dim)].add(str(node.target))
    for targets in clusters.values():
        if len(targets) >= 2:
            _record_submodule_decline(
                gm,
                "distinct submodule targets "
                + ", ".join(sorted(targets))
                + ": calls on distinct targets are not batched together "
                "(separate module instances, weights differ); same-target "
                "groups may still batch",
            )

    for key in sorted(groups, key=repr):
        # Groups were snapshotted before any merge; an earlier merge in this
        # loop may have eliminated a later group's nodes as dead code.
        live_nodes = set(gm.graph.nodes)
        group = [node for node in groups[key] if node in live_nodes]
        if len(group) < 2:
            continue
        target = str(key[1])
        mod = modules[target]
        in_shape: tuple[int, ...] = key[2]
        in_dtype = key[3]
        out_shape: tuple[int, ...] = key[4]
        out_dtype = key[5]

        blocker = _submodule_batch_blocker(mod)
        if blocker is not None:
            _record_submodule_decline(gm, f"{target}: {blocker}")
            continue

        in_nodes = [n.args[0] for n in group]
        if len(set(in_nodes)) != len(in_nodes):
            _record_submodule_decline(gm, f"{target}: streams share an input node")
            continue
        if not _are_independent_nodes(group, ancestry):
            _record_submodule_decline(gm, f"{target}: calls are dependent, not independent streams")
            continue

        infos = [_sibling_slice_info(inp) for inp in in_nodes]
        if any(info is None for info in infos):
            _record_submodule_decline(
                gm,
                f"{target}: inputs are not sibling slices of one stacked tensor",
            )
            continue
        valid_infos = [info for info in infos if info is not None]
        sources = {info[0] for info in valid_infos}
        stack_dims = {info[1] for info in valid_infos}
        if len(sources) != 1 or len(stack_dims) != 1:
            _record_submodule_decline(
                gm,
                f"{target}: sibling slices do not share one stacked source and stack dim",
            )
            continue
        src = valid_infos[0][0]
        stack_dim = valid_infos[0][1]
        mutation = _find_stacked_source_mutation(gm, src, in_nodes, group)
        if mutation is not None:
            _record_submodule_decline(
                gm,
                f"{target}: in-place mutation of the stacked source "
                f"(node {mutation.name}) between the source definition and "
                "the last stream call; the batched clone would snapshot "
                "pre-mutation values",
            )
            continue
        src_shape = _concrete_shape(extract_node_shape_dtype(src)[0])
        src_dtype = extract_node_shape_dtype(src)[1]
        assert src_shape is not None  # _sibling_slice_info requires concrete source shape
        expected_slice_shape = src_shape[:stack_dim] + src_shape[stack_dim + 1 :]
        if in_shape != expected_slice_shape or (
            src_dtype is not None and in_dtype is not None and src_dtype != in_dtype
        ):
            _record_submodule_decline(
                gm,
                f"{target}: slice shape/dtype does not match the stacked source",
            )
            continue

        num_cameras = src_shape[stack_dim]
        indices = sorted(info[2] for info in valid_infos)
        if indices != list(range(num_cameras)):
            _record_submodule_decline(
                gm,
                f"{target}: incomplete camera set {indices} for {num_cameras} stacked slices",
            )
            continue

        ordered = [node for _info, node in sorted(zip(valid_infos, group), key=lambda pair: pair[0][2])]
        num_streams = len(ordered)
        b_each = in_shape[0]
        batched_in_shape = (num_streams * b_each,) + in_shape[1:]
        batched_out_shape = (num_streams * b_each,) + out_shape[1:]
        batch_dtype = in_dtype or src_dtype or torch.float32
        out_batch_dtype = out_dtype or batch_dtype

        with gm.graph.inserting_before(src.next):
            created: list[str] = []
            base = src
            if stack_dim > 0:
                perm = [stack_dim] + [d for d in range(len(src_shape)) if d != stack_dim]
                permuted = gm.graph.call_function(torch.permute, (src, tuple(perm)))
                permuted.meta["markat_shape"] = tuple(src_shape[d] for d in perm)
                permuted.meta["markat_dtype"] = src_dtype or batch_dtype
                created.append(permuted.name)
                base = permuted
            reshaped = gm.graph.call_function(torch.reshape, (base, list(batched_in_shape)))
            reshaped.meta["markat_shape"] = batched_in_shape
            reshaped.meta["markat_dtype"] = batch_dtype
            cloned = gm.graph.call_function(torch.clone, (reshaped,))
            cloned.meta["markat_shape"] = batched_in_shape
            cloned.meta["markat_dtype"] = batch_dtype
            created.extend([reshaped.name, cloned.name])

            batched_out = gm.graph.call_module(target, (cloned,))
            batched_out.meta["markat_shape"] = batched_out_shape
            batched_out.meta["markat_dtype"] = out_batch_dtype
            split_node = gm.graph.call_function(
                torch.split,
                (batched_out, [b_each] * num_streams),
                {"dim": 0},
            )
            split_node.meta["markat_shape"] = batched_out_shape
            split_node.meta["markat_dtype"] = out_batch_dtype
            created.extend([batched_out.name, split_node.name])
            for stream_idx, original in enumerate(ordered):
                item_node = gm.graph.call_function(operator.getitem, (split_node, stream_idx))
                item_node.meta["markat_shape"] = out_shape
                item_node.meta["markat_dtype"] = out_batch_dtype
                original.replace_all_uses_with(item_node)
                created.append(item_node.name)

        created_names.extend(created)
        carried_lineages.extend(
            lineage
            for lineage in (node.meta.get("markat_lineage") for node in group)
            if lineage is not None
        )
        total_stages += 1
        stream_widths.add(num_streams)
        gm.graph.eliminate_dead_code()

    return total_stages, stream_widths, tuple(created_names), tuple(carried_lineages)


def multistream_has_candidates(index: OpTypeIndex) -> bool:
    """True when ``vectorize_isomorphic_streams`` could act or diagnose (MKT-1354).

    Proof of the absence direction -- every sub-path needs one of:

    - a *slice extraction*: the hoisted slice groups and the distinct-target
      cluster declines key on ``_sibling_slice_info``, whose recognized
      terminals are exactly the squeeze spellings, ``operator.getitem`` and
      the select spellings counted below (method ``squeeze``/``select``,
      ``torch.squeeze``/``torch.select``, ``aten.squeeze.dim``/``dims``,
      ``aten.select.int``);
    - a *repeated target bucket*: the grid-sample merge needs two nodes
      whose targets are in ``GRID_SAMPLE_TARGETS`` (the group key omits the
      target, so the combined count matters), the zipper, submodule-stream
      and near-miss paths all group by ``(op, target)`` (near-miss by
      ``(op, str(target))``) and only act on groups of two or more -- the
      index's largest ``(op, str(target))`` bucket below two therefore
      empties all of them, including the meta declines recorded only while
      processing such a group and the near-miss diagnostic.

    Placeholder-fed repeated zipper stages (no slice nodes at all) still
    count through the repeated-bucket condition, so they are never gated.
    """
    if index.untrusted:
        return True
    if index.method_count("squeeze") > 0 or index.method_count("select") > 0:
        return True
    slice_function_targets = (
        operator.getitem,
        torch.select,
        torch.squeeze,
        _ATEN_SELECT_INT,
        _ATEN_SQUEEZE_DIM,
        _ATEN_SQUEEZE_DIMS,
    )
    if any(
        target is not None and index.target_count("call_function", target) > 0
        for target in slice_function_targets
    ):
        return True
    grid_target_count = sum(
        index.target_count("call_function", target) for target in GRID_SAMPLE_TARGETS
    )
    if grid_target_count >= 2:
        return True
    return index.max_str_target_bucket >= 2


def _normalize_dim(dim: Any, rank: int) -> int | None:
    """Normalize an integer dim against ``rank``, or return ``None``."""
    if not _is_plain_int(dim):
        return None
    d = int(dim)
    if d < 0:
        d += rank
    return d if 0 <= d < rank else None


def _is_reshape_or_view_node(node: fx.Node) -> bool:
    """True for reshape/view ops whose batch dim can be scaled by stream count."""
    if node.op == "call_method":
        return node.target in ("reshape", "view")
    if node.op == "call_function":
        return (
            node.target is torch.reshape
            or (_ATEN_RESHAPE_DEFAULT is not None and node.target is _ATEN_RESHAPE_DEFAULT)
            or (_ATEN_VIEW_DEFAULT is not None and node.target is _ATEN_VIEW_DEFAULT)
        )
    return False


def _is_zipper_layout_node(node: fx.Node) -> bool:
    """True for layout-only ops gated on having a repeated compute stage."""
    if node.op == "call_method":
        return str(node.target) in _ZIPPER_LAYOUT_METHODS
    if node.op == "call_function":
        return node.target in _ZIPPER_LAYOUT_FUNCTIONS
    return False


def _is_split_or_chunk_getitem(node: fx.Node) -> tuple[fx.Node, int, Any] | None:
    """Return ``(src, index, dim)`` if ``node`` indexes a ``split``/``chunk``."""
    if (
        node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) == 2
        and isinstance(node.args[0], fx.Node)
        and _is_plain_int(node.args[1])
    ):
        src = node.args[0]
        if src.op == "call_function" and (
            src.target is torch.split
            or src.target is torch.chunk
            or _target_op_name(src.target) in ("split", "split_with_sizes", "chunk")
        ):
            dim = src.args[2] if len(src.args) >= 3 else src.kwargs.get("dim", 0)
            return src, int(node.args[1]), dim
    return None


def _is_unbind_getitem(node: fx.Node) -> tuple[fx.Node, int] | None:
    """Return ``(unbind_node, index)`` if ``node`` indexes an ``unbind``."""
    if (
        node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) == 2
        and isinstance(node.args[0], fx.Node)
        and _is_plain_int(node.args[1])
    ):
        src = node.args[0]
        if (src.op == "call_function" and _target_op_name(src.target) == "unbind") or (
            src.op == "call_method" and src.target == "unbind"
        ):
            return src, int(node.args[1])
    return None


def _split0_slot_origins(
    split_node: fx.Node, origin: dict[fx.Node, Any]
) -> tuple[Any, ...] | None:
    """Recover per-slot origins when ``split_node`` unwraps a batched ``cat(..., dim=0)``."""
    cur: fx.Node | None = split_node.args[0] if split_node.args else None
    for _ in range(len(origin) + 1):
        if cur is None or not isinstance(cur, fx.Node):
            return None
        if cur.op == "call_function" and cur.target is torch.cat and cur.args:
            seq = cur.args[0]
            if isinstance(seq, (tuple, list)) and all(isinstance(n, fx.Node) for n in seq):
                slots = tuple(origin.get(n) for n in seq)
                return slots if all(s is not None for s in slots) else None
            return None
        stream_inputs = [
            inp
            for inp in cur.all_input_nodes
            if inp.op != "get_attr" and origin.get(inp) in (None, ("merged_stream",))
        ]
        if stream_inputs:
            cur = stream_inputs[0]
        else:
            return None
    return None


def _compute_stream_origins(gm: fx.GraphModule) -> dict[fx.Node, Any]:
    """Map each graph node to its stream origin token, or ``None`` for constants.

    Distinct origins arise only from distinct placeholders, sibling slices of a
    stacked tensor, ``dim=0`` ``torch.split`` pieces, or ``unbind`` pieces.
    Single-stream models (including QKV ``chunk``/``split`` along feature dims)
    share one origin across all branches and are never treated as multi-stream.
    """
    origin: dict[fx.Node, Any] = {}
    split_slots_cache: dict[fx.Node, tuple[Any, ...] | None] = {}
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            origin[node] = ("placeholder", node)
        elif node.op == "get_attr":
            origin[node] = None
        elif (split_info := _is_split_or_chunk_getitem(node)) is not None:
            src, idx, dim = split_info
            if dim == 0:
                if src not in split_slots_cache:
                    split_slots_cache[src] = _split0_slot_origins(src, origin)
                slots = split_slots_cache[src]
                if slots is not None and 0 <= idx < len(slots):
                    origin[node] = slots[idx]
                else:
                    origin[node] = ("split0", src, idx)
            else:
                origin[node] = origin.get(src)
        elif (unbind_info := _is_unbind_getitem(node)) is not None:
            origin[node] = ("unbind", unbind_info[0], unbind_info[1])
        elif (slice_info := _sibling_slice_info(node)) is not None:
            origin[node] = ("slice", slice_info[0], slice_info[1], slice_info[2])
        else:
            inp_origins = [
                origin.get(inp)
                for inp in node.all_input_nodes
                if inp.op != "get_attr" and origin.get(inp) is not None
            ]
            if not inp_origins:
                origin[node] = None
            elif len(set(inp_origins)) == 1:
                origin[node] = inp_origins[0]
            else:
                origin[node] = ("merged_stream",)
    return origin


def _has_repeated_compute_stage(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    origins: dict[fx.Node, Any],
) -> bool:
    """True when >=2 distinct stream origins share a batch-equivariant compute stage."""
    seen: dict[tuple[str, str], set[Any]] = defaultdict(set)
    for node in gm.graph.nodes:
        orig = origins.get(node)
        if orig is None:
            continue
        if node.op == "call_module":
            mod = modules.get(str(node.target))
            if isinstance(mod, _BATCH_EQUIVARIANT_MODULES):
                key = ("call_module", str(node.target))
                seen[key].add(orig)
                if len(seen[key]) >= 2:
                    return True
        elif (
            node.op == "call_function"
            and (
                node.target in _BATCH_EQUIVARIANT_FUNCTIONS
                or node.target in _ATEN_BATCH_EQUIVARIANT_FUNCTIONS
            )
            and not _is_zipper_layout_node(node)
        ):
            key = ("call_function", str(node.target))
            seen[key].add(orig)
            if len(seen[key]) >= 2:
                return True
        elif (
            node.op == "call_method"
            and node.target in _ZIPPER_BATCH_EQUIVARIANT_METHODS
            and not _is_zipper_layout_node(node)
        ):
            key = ("call_method", str(node.target))
            seen[key].add(orig)
            if len(seen[key]) >= 2:
                return True
    return False


def _batch_equivariant_op_valid(
    node: fx.Node, in_shape: tuple[int, ...], out_shape: tuple[int, ...]
) -> bool:
    """Check op-specific batch-axis preservation (dim 0 must stay batch)."""
    op_name = (
        str(node.target)
        if node.op == "call_method"
        else _target_op_name(node.target)
    )
    rank = len(in_shape)
    if op_name == "flatten":
        start_raw = (
            node.args[1]
            if len(node.args) >= 2
            else node.kwargs.get("start_dim", 0)
        )
        start = _normalize_dim(start_raw, rank)
        return start is not None and start != 0
    if op_name == "transpose":
        if len(node.args) < 3:
            return False
        d0 = _normalize_dim(node.args[1], rank)
        d1 = _normalize_dim(node.args[2], rank)
        return d0 is not None and d1 is not None and d0 != 0 and d1 != 0
    if op_name == "permute":
        if len(node.args) < 2:
            return False
        raw_dims = (
            node.args[1]
            if len(node.args) == 2 and isinstance(node.args[1], (list, tuple))
            else node.args[1:]
        )
        if len(raw_dims) != rank:
            return False
        norm_dims = [_normalize_dim(d, rank) for d in raw_dims]
        return all(d is not None for d in norm_dims) and norm_dims[0] == 0
    if op_name == "mean":
        dim_arg = node.args[1] if len(node.args) >= 2 else node.kwargs.get("dim")
        if dim_arg is None:
            return False
        raw_dims = dim_arg if isinstance(dim_arg, (list, tuple)) else (dim_arg,)
        norm_dims = [_normalize_dim(d, rank) for d in raw_dims]
        return (
            bool(norm_dims)
            and all(d is not None and d != 0 for d in norm_dims)
            and out_shape[0] == in_shape[0]
        )
    if op_name == "scaled_dot_product_attention":
        dropout_p = (
            node.args[4]
            if len(node.args) >= 5
            else node.kwargs.get("dropout_p", 0.0)
        )
        if isinstance(dropout_p, (int, float)) and dropout_p != 0.0:
            return False
    return True


def _classify_group_args(
    group: list[fx.Node], b_each: int
) -> list[tuple[Any, ...]] | None:
    """Classify each positional arg across ``group`` as shared or per-stream."""
    rep = group[0]
    if _is_reshape_or_view_node(rep):
        col0 = [n.args[0] for n in group]
        if not all(isinstance(v, fx.Node) for v in col0) or len(set(col0)) != len(group):
            return None
        s0_raw, dt0 = extract_node_shape_dtype(col0[0])
        s0 = _concrete_shape(s0_raw)
        if s0 is None or len(s0) < 2 or s0[0] != b_each:
            return None
        return [("stream", tuple(col0), s0, dt0), ("reshape_shape",)]

    classified: list[tuple[Any, ...]] = []
    has_stream = False
    for idx in range(len(rep.args)):
        col = [n.args[idx] for n in group]
        first = col[0]
        if isinstance(first, fx.Node):
            if all(v is first for v in col):
                classified.append(("shared", first))
                continue
            if len(set(col)) != len(group) or not all(isinstance(v, fx.Node) for v in col):
                return None
            s_raw, dt = extract_node_shape_dtype(first)
            s = _concrete_shape(s_raw)
            if s is None or len(s) < 2 or s[0] != b_each:
                return None
            for other in col[1:]:
                os_raw, odt = extract_node_shape_dtype(other)
                if _concrete_shape(os_raw) != s or odt != dt:
                    return None
            classified.append(("stream", tuple(col), s, dt))
            has_stream = True
        else:
            first_key = _hashable_key_arg(first)
            if all(_hashable_key_arg(v) == first_key for v in col[1:]):
                classified.append(("shared", first))
            else:
                return None
    return classified if has_stream else None


def _pack_stream_column(
    gm: fx.GraphModule,
    col: tuple[fx.Node, ...],
    shape_each: tuple[int, ...],
    dtype_each: Any,
    b_each: int,
    num_streams: int,
    cache: dict[tuple[fx.Node, ...], fx.Node],
) -> fx.Node:
    """Return a batched ``dim=0`` tensor for ``col``, reusing split sources."""
    if col in cache:
        return cache[col]
    unwrapped = _try_unwrap_split_sequence(list(col))
    if unwrapped is not None:
        cache[col] = unwrapped
        return unwrapped
    batched = gm.graph.call_function(torch.cat, (col,), {"dim": 0})
    batched.meta["markat_shape"] = (b_each * num_streams,) + tuple(shape_each[1:])
    batched.meta["markat_dtype"] = dtype_each
    cache[col] = batched
    return batched


def vectorize_isomorphic_streams(
    gm: fx.GraphModule, skip_rewrites: set[str] | None = None
) -> list[RewriteEvent]:
    """Pack N>=2 parallel calls to the same batch-equivariant op/module (e.g., multi-camera stems) into one batched op."""
    grid_key = next_rewrite_key(
        gm, "robotics_multistream", "isomorphic_grid_sample_vectorization"
    )
    batch_key = next_rewrite_key(
        gm, "robotics_multistream", "isomorphic_stream_batch_vectorization"
    )
    tower_key = next_rewrite_key(
        gm, "robotics_multistream", "isomorphic_submodule_stream_batching"
    )
    # MKT-1335: snapshot pre-existing declines so the near-miss diagnostic
    # only summarizes refusals recorded by this call.
    _gm_meta = getattr(gm, "meta", None)
    declines_before: list[str] = (
        list(_gm_meta.get(_SUBMODULE_DECLINES_META, []))
        if isinstance(_gm_meta, dict)
        else []
    )
    tower_skipped = bool(skip_rewrites and tower_key in skip_rewrites)
    if skip_rewrites and grid_key in skip_rewrites:
        grid_sample_stages = 0
        grid_sample_widths: set[int] = set()
        grid_targets: tuple[str, ...] = ()
        grid_carried: tuple[Any, ...] = ()
    else:
        (
            grid_sample_stages,
            grid_sample_widths,
            grid_targets,
            grid_carried,
        ) = _vectorize_grid_sample_streams(gm)

    modules = dict(gm.named_modules())
    total_zippered_stages = 0
    stream_widths: set[int] = set()
    batch_targets: list[str] = []
    batch_carried: list[Any] = []
    skip_batch = bool(skip_rewrites and batch_key in skip_rewrites)

    # MKT-1332 slice 2: group the pure per-camera slice extractions right
    # after their stacked source so each decomposed stage's inputs precede
    # every stage consumer (see `_hoist_pure_slice_extractions`). Runs after
    # the grid-sample path, whose grouping is unchanged, and only when the
    # batch zipper itself is not skipped.
    if not skip_batch:
        _hoist_pure_slice_extractions(gm)

    # Iterate layer-by-layer so `cat(split(batched))` cancels across entire multi-layer sensor stems!
    max_rounds = max(64, len(gm.graph.nodes) * 2) if not skip_batch else 0
    for _ in range(max_rounds):
        anc = _build_ancestor_sets(gm)
        origins = _compute_stream_origins(gm)
        allow_layout = total_zippered_stages > 0 or _has_repeated_compute_stage(
            gm, modules, origins
        )
        candidates: dict[tuple[Any, ...], list[fx.Node]] = defaultdict(list)

        for node in gm.graph.nodes:
            if node.op == "call_module":
                mod = modules.get(str(node.target))
                if not isinstance(mod, _BATCH_EQUIVARIANT_MODULES):
                    continue
                if len(node.args) != 1 or not isinstance(node.args[0], fx.Node) or node.kwargs:
                    continue
                in_shape = _concrete_shape(extract_node_shape_dtype(node.args[0])[0])
                in_dtype = extract_node_shape_dtype(node.args[0])[1]
                out_shape = _concrete_shape(extract_node_shape_dtype(node)[0])
                if in_shape is None or len(in_shape) < 2:
                    continue
                if out_shape is None or len(out_shape) < 2 or out_shape[0] != in_shape[0]:
                    continue
                key = ("call_module", str(node.target), in_shape, in_dtype)
                candidates[key].append(node)
                split_info = _is_split_or_chunk_getitem(node.args[0])
                tail_src: Any = split_info[0] if split_info is not None else None
                if tail_src is None and isinstance(mod, nn.Linear):
                    act_node = node.args[0]
                    act_mod = (
                        modules.get(str(act_node.target))
                        if act_node.op == "call_module"
                        else None
                    )
                    if (
                        isinstance(act_mod, _STATELESS_ACTIVATION_MODULES)
                        and len(act_node.args) == 1
                        and isinstance(act_node.args[0], fx.Node)
                    ):
                        lin_node = act_node.args[0]
                        act_split = _is_split_or_chunk_getitem(lin_node)
                        if act_split is not None:
                            tail_src = (
                                "act_split_fanout",
                                type(act_mod),
                                act_split[0],
                            )
                        else:
                            lin_mod = (
                                modules.get(str(lin_node.target))
                                if lin_node.op == "call_module"
                                else None
                            )
                            if (
                                isinstance(lin_mod, nn.Linear)
                                and len(lin_node.args) == 1
                                and isinstance(lin_node.args[0], fx.Node)
                            ):
                                tail_src = (
                                    "act_linear_fanout",
                                    type(act_mod),
                                    lin_node.args[0],
                                )
                if tail_src is not None:
                    if isinstance(mod, _STATELESS_ACTIVATION_MODULES):
                        tail_key: tuple[Any, ...] | None = (
                            "split_tail_stateless",
                            tail_src,
                            _stateless_module_key(mod),
                            in_shape,
                            in_dtype,
                        )
                    elif isinstance(mod, nn.Linear) and not any(
                        p.is_meta for p in mod.parameters()
                    ):
                        tail_key = (
                            "split_tail_linear",
                            tail_src,
                            in_shape,
                            in_dtype,
                            mod.in_features,
                            mod.out_features,
                            mod.bias is not None,
                            mod.weight.dtype,
                            mod.weight.device,
                        )
                    else:
                        tail_key = None
                    if tail_key is not None:
                        candidates[tail_key].append(node)

            elif (
                node.op == "call_function"
                and (
                    node.target in _BATCH_EQUIVARIANT_FUNCTIONS
                    or node.target in _ATEN_BATCH_EQUIVARIANT_FUNCTIONS
                )
            ) or (
                node.op == "call_method"
                and node.target in _ZIPPER_BATCH_EQUIVARIANT_METHODS
            ):
                if not allow_layout and _is_zipper_layout_node(node):
                    continue
                if not node.args or not isinstance(node.args[0], fx.Node):
                    # Allow binary ops whose first arg is a shared get_attr (e.g. pos_embed + x).
                    if not any(isinstance(a, fx.Node) for a in node.args):
                        continue
                out_shape, out_dtype = extract_node_shape_dtype(node)
                out_shape_c = _concrete_shape(out_shape)
                if out_shape_c is None or len(out_shape_c) < 2:
                    continue
                b_each = out_shape_c[0]

                if _is_reshape_or_view_node(node):
                    if not node.args or not isinstance(node.args[0], fx.Node):
                        continue
                    in_s_raw, in_dt = extract_node_shape_dtype(node.args[0])
                    in_s = _concrete_shape(in_s_raw)
                    if in_s is None or len(in_s) < 2 or in_s[0] != b_each:
                        continue
                    key_kwargs = tuple(
                        sorted((k, _hashable_key_arg(v)) for k, v in node.kwargs.items())
                    )
                    key = (node.op, node.target, out_shape_c, in_s, in_dt, key_kwargs)
                    candidates[key].append(node)
                    continue

                # Identify at least one per-stream tensor arg matching b_each.
                first_stream_shape: tuple[int, ...] | None = None
                arg_sig: list[Any] = []
                for arg in node.args:
                    if isinstance(arg, fx.Node) and arg.op != "get_attr":
                        s_raw, dt = extract_node_shape_dtype(arg)
                        s = _concrete_shape(s_raw)
                        if s is not None and len(s) >= 2 and s[0] == b_each:
                            if first_stream_shape is None:
                                first_stream_shape = s
                            arg_sig.append(("stream_or_shared", s, dt))
                        else:
                            arg_sig.append(("node", arg))
                    else:
                        arg_sig.append(("const", _hashable_key_arg(arg)))
                if first_stream_shape is None:
                    continue
                if not _batch_equivariant_op_valid(node, first_stream_shape, out_shape_c):
                    continue
                if (
                    node.op == "call_function"
                    and node.target in _ATEN_BATCH_EQUIVARIANT_FUNCTIONS
                    and _aten_stage_decline_reason(node, first_stream_shape) is not None
                ):
                    continue
                key_kwargs = tuple(
                    sorted(
                        (name, _hashable_key_arg(value))
                        for name, value in node.kwargs.items()
                    )
                )
                try:
                    key = (
                        node.op,
                        node.target,
                        tuple(arg_sig),
                        key_kwargs,
                        out_shape_c,
                        out_dtype,
                    )
                    hash(key)
                except TypeError:
                    continue
                candidates[key].append(node)

        merged_this_round = False
        for key, group in candidates.items():
            if len(group) < 2:
                continue
            is_split_tail = isinstance(key, tuple) and key[0] in (
                "split_tail_stateless",
                "split_tail_linear",
            )
            if is_split_tail:
                if (
                    len({str(n.target) for n in group}) != len(group)
                    or len({n.args[0] for n in group}) != len(group)
                    or not _are_independent_nodes(group, anc)
                ):
                    continue
            else:
                by_origin: dict[Any, list[fx.Node]] = defaultdict(list)
                for node in group:
                    orig = origins.get(node)
                    if orig is not None:
                        by_origin[orig].append(node)
                if len(by_origin) < 2:
                    continue
                group = [nodes[0] for nodes in by_origin.values()]
            if not _are_independent_nodes(group, anc):
                group_set = set(group)
                group = [n for n in group if not (anc[n] & group_set)]
                if len(group) < 2:
                    continue

            num_streams = len(group)
            out_shape_raw, out_dtype = extract_node_shape_dtype(group[0])
            out_shape_each = _concrete_shape(out_shape_raw)
            assert out_shape_each is not None
            b_each = out_shape_each[0]

            classified = _classify_group_args(group, b_each)
            if classified is None:
                continue
            stream_cols = [item for item in classified if item[0] == "stream"]
            all_in_nodes = [n for _kind, col, *_ in stream_cols for n in col]

            # Stage-level guards re-derived for the zipper (MKT-1332):
            # a whitelisted stage module with hooks or training-mode
            # batch-statistics/RNG behaviour cannot be packed (one batched
            # call would collapse its per-stream side effects), and a group
            # fed by sibling slices of one stacked source cannot be packed
            # when a live in-place mutation aliasing that storage sits
            # between the source definition and the last group call -- the
            # inserted ``cat`` snapshots at the latest slice, the original
            # calls read their views at their own positions.
            group_label = (
                str(group[0].target)
                if group[0].op == "call_module"
                else _target_op_name(group[0].target)
            )
            if group[0].op == "call_module":
                blocker = None
                for gnode in group:
                    stage_mod = modules.get(str(gnode.target))
                    blocker = (
                        _zipper_stage_blocker(stage_mod)
                        if stage_mod is not None
                        else None
                    )
                    if blocker is not None:
                        break
                if blocker is not None:
                    _record_submodule_decline(gm, f"{group_label}: {blocker}")
                    continue

            mutation_blocked = False
            for _kind, col, _s, _dt in stream_cols:
                col_list = list(col)
                slice_infos = [_sibling_slice_info(inp) for inp in col_list]
                if all(info is not None for info in slice_infos):
                    valid_slice_infos = [info for info in slice_infos if info is not None]
                    if len({info[0] for info in valid_slice_infos}) == 1 and len(
                        {info[1] for info in valid_slice_infos}
                    ) == 1:
                        mutation = _find_stacked_source_mutation(
                            gm, valid_slice_infos[0][0], col_list, group
                        )
                        if mutation is not None:
                            _record_submodule_decline(
                                gm,
                                f"{group_label}: in-place mutation of the stacked "
                                f"source (node {mutation.name}) between the source "
                                "definition and the last stream call; the batched "
                                "cat would snapshot pre-mutation values",
                            )
                            mutation_blocked = True
                            break
            if mutation_blocked:
                continue

            # Insert right after the latest input in topological order (which precedes the last node in group)
            idx_map = {n: i for i, n in enumerate(gm.graph.nodes)}
            shared_in_nodes = [
                item[1]
                for item in classified
                if item[0] == "shared" and isinstance(item[1], fx.Node)
            ]
            latest_input = max(all_in_nodes + shared_in_nodes, key=lambda n: idx_map[n])
            # The batched replacement lands after `latest_input`, so a consumer that
            # precedes it would read a node defined later in the graph and FX lint
            # would reject the rewrite. Mirror `_try_merge_grid_sample_group` and
            # leave such a group un-rewritten.
            use_indices = [idx_map[user] for node in group for user in node.users]
            if not use_indices or idx_map[latest_input] >= min(use_indices):
                _record_submodule_decline(
                    gm,
                    f"{group_label}: stream insertion window closed (an "
                    "earlier stream consumer precedes the latest stream "
                    "input); stages not batched",
                )
                continue

            packed_cache: dict[tuple[fx.Node, ...], fx.Node] = {}
            rep = group[0]
            distinct_linear_group = (
                rep.op == "call_module"
                and isinstance(modules.get(str(rep.target)), nn.Linear)
                and len({str(n.target) for n in group}) > 1
            )
            with gm.graph.inserting_before(latest_input.next):
                if distinct_linear_group:
                    _kind, col, s_each, dt_each = stream_cols[0]
                    in_features = int(s_each[-1])
                    out_features = int(out_shape_each[-1])
                    m_rows = math.prod(s_each[:-1])
                    linear_mods = [modules[str(n.target)] for n in group]
                    assert all(isinstance(m, nn.Linear) for m in linear_mods)
                    with torch.no_grad():
                        w_stack = torch.stack(
                            [m.weight.detach().t().contiguous() for m in linear_mods],  # type: ignore[union-attr]
                            dim=0,
                        )
                    w_name = _next_unique_buffer_name(gm, "batched_linear_weight")
                    gm.register_buffer(w_name, w_stack)

                    stacked = gm.graph.call_function(torch.stack, (col,), {"dim": 0})
                    stacked.meta["markat_shape"] = (num_streams, *s_each)
                    stacked.meta["markat_dtype"] = dt_each
                    if len(s_each) > 2:
                        flat_in = gm.graph.call_function(
                            torch.reshape, (stacked, (num_streams, m_rows, in_features))
                        )
                        flat_in.meta["markat_shape"] = (num_streams, m_rows, in_features)
                        flat_in.meta["markat_dtype"] = dt_each
                    else:
                        flat_in = stacked

                    w_node = gm.graph.get_attr(w_name)
                    w_node.meta["markat_shape"] = tuple(w_stack.shape)
                    w_node.meta["markat_dtype"] = w_stack.dtype
                    bmm_out = gm.graph.call_function(torch.bmm, (flat_in, w_node))
                    bmm_out.meta["markat_shape"] = (num_streams, m_rows, out_features)
                    bmm_out.meta["markat_dtype"] = out_dtype
                    batch_targets.extend([stacked.name, w_node.name, bmm_out.name])
                    if flat_in is not stacked:
                        batch_targets.append(flat_in.name)

                    has_bias = any(m.bias is not None for m in linear_mods)  # type: ignore[union-attr]
                    if has_bias:
                        with torch.no_grad():
                            b_stack = torch.stack(
                                [
                                    m.bias.detach()  # type: ignore[union-attr]
                                    if m.bias is not None  # type: ignore[union-attr]
                                    else torch.zeros(
                                        out_features,
                                        dtype=w_stack.dtype,
                                        device=w_stack.device,
                                    )
                                    for m in linear_mods
                                ],
                                dim=0,
                            ).unsqueeze(1)
                        b_name = _next_unique_buffer_name(gm, "batched_linear_bias")
                        gm.register_buffer(b_name, b_stack)
                        b_node = gm.graph.get_attr(b_name)
                        b_node.meta["markat_shape"] = tuple(b_stack.shape)
                        b_node.meta["markat_dtype"] = b_stack.dtype
                        bmm_out = gm.graph.call_function(operator.add, (bmm_out, b_node))
                        bmm_out.meta["markat_shape"] = (num_streams, m_rows, out_features)
                        bmm_out.meta["markat_dtype"] = out_dtype
                        batch_targets.extend([b_node.name, bmm_out.name])

                    if len(out_shape_each) > 2:
                        unflat = gm.graph.call_function(
                            torch.reshape, (bmm_out, (num_streams, *out_shape_each))
                        )
                        unflat.meta["markat_shape"] = (num_streams, *out_shape_each)
                        unflat.meta["markat_dtype"] = out_dtype
                        batch_targets.append(unflat.name)
                    else:
                        unflat = bmm_out

                    unbind_node = gm.graph.call_function(
                        torch.unbind, (unflat,), {"dim": 0}
                    )
                    batch_targets.append(unbind_node.name)
                    for s_idx, orig_node in enumerate(group):
                        item_node = gm.graph.call_function(
                            operator.getitem, (unbind_node, s_idx)
                        )
                        item_node.meta["markat_shape"] = out_shape_each
                        item_node.meta["markat_dtype"] = out_dtype
                        orig_node.replace_all_uses_with(item_node)
                        batch_targets.append(item_node.name)
                else:
                    batched_args: list[Any] = []
                    for item in classified:
                        if item[0] == "stream":
                            _kind, col, s_each, dt_each = item
                            batched_args.append(
                                _pack_stream_column(
                                    gm, col, s_each, dt_each, b_each, num_streams, packed_cache
                                )
                            )
                        elif item[0] == "reshape_shape":
                            new_shape = (b_each * num_streams, *out_shape_each[1:])
                            if rep.op == "call_method":
                                batched_args.extend(new_shape)
                            elif rep.target is torch.reshape:
                                batched_args.append(new_shape)
                            else:
                                batched_args.append(list(new_shape))
                        else:
                            batched_args.append(item[1])

                    if rep.op == "call_module":
                        batched_out = gm.graph.call_module(rep.target, tuple(batched_args))
                    elif rep.op == "call_method":
                        batched_out = gm.graph.call_method(
                            str(rep.target), tuple(batched_args), dict(rep.kwargs)
                        )
                    else:
                        batched_out = gm.graph.call_function(
                            rep.target, tuple(batched_args), dict(rep.kwargs)
                        )
                    batched_out.meta["markat_shape"] = (b_each * num_streams,) + tuple(out_shape_each[1:])
                    batched_out.meta["markat_dtype"] = out_dtype

                    split_sizes = [b_each] * num_streams
                    split_node = gm.graph.call_function(
                        torch.split, (batched_out, split_sizes), {"dim": 0}
                    )
                    batch_targets.extend([batched_out.name, split_node.name])
                    for s_idx, orig_node in enumerate(group):
                        item_node = gm.graph.call_function(operator.getitem, (split_node, s_idx))
                        item_node.meta["markat_shape"] = out_shape_each
                        item_node.meta["markat_dtype"] = out_dtype
                        orig_node.replace_all_uses_with(item_node)
                        batch_targets.append(item_node.name)

            for orig_node in group:
                if not orig_node.users:
                    gm.graph.erase_node(orig_node)

            batch_carried.extend(
                lineage
                for lineage in (node.meta.get("markat_lineage") for node in group)
                if lineage is not None
            )
            gm.graph.eliminate_dead_code()
            total_zippered_stages += 1
            stream_widths.add(num_streams)
            merged_this_round = True
            break

        if not merged_this_round:
            break

    if skip_rewrites and tower_key in skip_rewrites:
        tower_stages = 0
        tower_widths: set[int] = set()
        tower_targets: tuple[str, ...] = ()
        tower_carried: tuple[Any, ...] = ()
    else:
        tower_stages, tower_widths, tower_targets, tower_carried = (
            _vectorize_submodule_streams(gm)
        )

    if total_zippered_stages > 0 or grid_sample_stages > 0 or tower_stages > 0:
        _cleanup_unused_submodules_and_buffers(gm)
        gm.graph.lint()
        gm.recompile()

    events: list[RewriteEvent] = []
    if grid_sample_stages > 0:
        events.append(
            RewriteEvent(
                phase="robotics_multistream",
                rule_name="isomorphic_grid_sample_vectorization",
                description=(
                    f"Vectorized {grid_sample_stages} isomorphic F.grid_sample stage(s) "
                    f"(streams={sorted(grid_sample_widths)}) by packing both input and grid "
                    "tensors into one batched sampling call"
                ),
                rewrite_id=grid_key,
                target_nodes=grid_targets,
                carried_lineage=grid_carried,
            )
        )
    if total_zippered_stages > 0:
        events.append(
            RewriteEvent(
                phase="robotics_multistream",
                rule_name="isomorphic_stream_batch_vectorization",
                description=(
                    f"Vectorized {total_zippered_stages} parallel sensor/camera stage(s) "
                    f"(streams={sorted(stream_widths)}) into single batched execution"
                ),
                rewrite_id=batch_key,
                target_nodes=tuple(dict.fromkeys(batch_targets)),
                carried_lineage=tuple(batch_carried),
            )
        )
    if tower_stages > 0:
        events.append(
            RewriteEvent(
                phase="robotics_multistream",
                rule_name="isomorphic_submodule_stream_batching",
                description=(
                    f"Vectorized {tower_stages} repeated submodule stream group(s) "
                    f"(streams={sorted(tower_widths)}) into single batched execution "
                    "on sibling slices of one stacked tensor"
                ),
                rewrite_id=tower_key,
                target_nodes=tuple(dict.fromkeys(tower_targets)),
                carried_lineage=tower_carried,
            )
        )
    if total_zippered_stages == 0 and grid_sample_stages == 0 and tower_stages == 0:
        # MKT-1335 near-miss diagnostic: nothing batched, but repeated
        # stream structures were seen and declined. Surfacing the reasons
        # (meta declines recorded by this call plus the read-only scan for
        # unrecognized stage/slice forms) distinguishes "unsupported form"
        # from "not even looked at" in the simplifier report. Target-less
        # with an empty rewrite_id, so bisection never collects it and
        # provenance recording adds no applied item (MKT-1320 precedent).
        current_declines: list[str] = (
            list(_gm_meta.get(_SUBMODULE_DECLINES_META, []))
            if isinstance(_gm_meta, dict)
            else []
        )
        reasons = [d for d in current_declines if d not in declines_before]
        for reason in _near_miss_stream_reasons(
            gm,
            modules,
            include_zipper=not skip_batch,
            include_tower=not tower_skipped,
        ):
            if reason not in reasons:
                reasons.append(reason)
        if reasons:
            shown = reasons[:5]
            suffix = (
                f" (+{len(reasons) - len(shown)} more)" if len(reasons) > len(shown) else ""
            )
            events.append(
                RewriteEvent(
                    phase="multistream_diagnostics",
                    rule_name="near_miss_stream_batching_not_applied",
                    description=(
                        "Diagnostic only, no streams batched: detected "
                        f"near-miss stream structure(s) that were not "
                        f"batched ({len(reasons)} reason(s)): "
                        + "; ".join(shown)
                        + suffix
                    ),
                    rewrite_id="",
                    target_nodes=(),
                    carried_lineage=(),
                )
            )
    return events
