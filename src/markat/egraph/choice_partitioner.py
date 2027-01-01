# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Fusion-clean choice boundary partitioner and block-template choice-group tying (MKT-1810).

Partitions an FX graph into coarse, convex, fusion-clean :class:`ChoiceSiteSpec`
regions around whole MLP, attention, conv-norm-act, multistream, and
template-matched blocks while never splitting declared epilogue
producer-consumer edges (``target_profile.epilogue_producers`` ->
``target_profile.epilogue_consumers``) across separate choice sites.

Repeated isomorphic blocks discovered by
:func:`markat.passes.block_templates.discover_block_templates` receive the exact
same deterministic ``choice_group_id``, collapsing the search dimensionality
over ``L`` identical layers from ``K^L`` to ``K^1``.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
import heapq
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.cost_model import extract_node_shape_dtype
from markat.ir.ops_registry import lookup_op
from markat.passes.block_templates import (
    _boundary,
    choice_group_id_for_signature,
    discover_block_templates,
)

__all__ = [
    "ChoiceSiteSpec",
    "partition_choice_sites",
]

#: Canonical op aliases mapping FX registry names to e-graph cost-model names.
_CANONICAL_OP_ALIASES: dict[str, str] = {
    "linear": "matmul",
    "mm": "matmul",
    "bmm": "matmul",
    "addmm": "matmul",
    "conv1d_functional": "conv1d",
    "conv2d_functional": "conv2d",
    "conv3d_functional": "conv3d",
    "conv_transpose2d_functional": "conv_transpose2d",
    "layer_norm_functional": "layer_norm",
    "batch_norm_functional": "batch_norm",
    "scaled_dot_product_attention": "sdpa",
}

_MODULE_CLASS_OPS: tuple[tuple[type[nn.Module], str], ...] = (
    (nn.ReLU, "relu"),
    (nn.ReLU6, "relu6"),
    (nn.GELU, "gelu"),
    (nn.SiLU, "silu"),
    (nn.Hardswish, "hardswish"),
    (nn.Hardsigmoid, "hardsigmoid"),
    (nn.ELU, "elu"),
    (nn.SELU, "selu"),
    (nn.PReLU, "prelu"),
    (nn.Mish, "mish"),
    (nn.Sigmoid, "sigmoid"),
    (nn.Tanh, "tanh"),
    (nn.LeakyReLU, "leaky_relu"),
    (nn.LayerNorm, "layer_norm"),
    (nn.GroupNorm, "group_norm"),
    (nn.MultiheadAttention, "sdpa"),
    (nn.modules.batchnorm._BatchNorm, "batch_norm"),
    (nn.modules.instancenorm._InstanceNorm, "instance_norm"),
)

_CONV_OPS: frozenset[str] = frozenset(
    {"conv1d", "conv2d", "conv3d", "conv_transpose2d"}
)
_NORM_OPS: frozenset[str] = frozenset(
    {"batch_norm", "layer_norm", "rms_norm", "group_norm", "instance_norm"}
)
_ACT_OPS: frozenset[str] = frozenset(
    {
        "relu",
        "relu6",
        "gelu",
        "silu",
        "hardswish",
        "hardsigmoid",
        "elu",
        "selu",
        "prelu",
        "mish",
        "sigmoid",
        "tanh",
        "leaky_relu",
        "clip",
    }
)
_ABSORBABLE_SINGLETON_OPS: frozenset[str] = _ACT_OPS | frozenset({"add", "sub", "mul"})
_JOIN_OPS: frozenset[str] = frozenset({"add", "sub", "mul", "cat"})
_ATTN_BRIDGE_OPS: frozenset[str] = frozenset(
    {"div", "mul", "add", "reshape", "view", "transpose", "t", "permute", "contiguous"}
)
_MAX_MULTISTREAM_HOPS = 8
_SEQUENCE_CONSUMER_OP_NAMES: frozenset[str] = frozenset(
    {
        "stack",
        "cat",
        "concat",
        "concatenate",
        "hstack",
        "vstack",
        "dstack",
        "column_stack",
        "row_stack",
    }
)
_SEQUENCE_CONSUMER_OPS: frozenset[Any] = frozenset(
    {
        torch.stack,
        torch.cat,
        torch.concat,
        torch.concatenate,
        torch.hstack,
        torch.vstack,
        torch.dstack,
        torch.column_stack,
        torch.row_stack,
    }
)
_SEQUENCE_PRODUCER_OP_NAMES: frozenset[str] = frozenset(
    {
        "unbind",
        "split",
        "split_with_sizes",
        "chunk",
        "tensor_split",
        "hsplit",
        "vsplit",
        "dsplit",
        "broadcast_tensors",
    }
)
_SEQUENCE_PRODUCER_OPS: frozenset[Any] = frozenset(
    {
        torch.unbind,
        torch.split,
        torch.chunk,
        torch.tensor_split,
        torch.hsplit,
        torch.vsplit,
        torch.dsplit,
        torch.broadcast_tensors,
    }
)
_SEQUENCE_WRAPPER_OPS: frozenset[Any] = frozenset(
    {list, tuple, operator.add, operator.concat}
)

SequenceElementSpec = tuple[tuple[int | tuple[str, str], ...], torch.dtype] | None


@dataclass(frozen=True)
class ChoiceSiteSpec:
    """One coarse, convex, fusion-clean choice site in an FX graph."""

    site_id: str
    choice_group_id: str
    nodes: tuple[fx.Node, ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    template_signature: str | None = None


@dataclass
class _SiteBucket:
    """Mutable working state for one candidate choice site during partitioning."""

    nodes: set[fx.Node]
    template_signature: str | None = None
    template_group_id: str | None = None


class _UnionFind:
    """Deterministic union-find over FX nodes keyed by graph position."""

    def __init__(self, nodes: Iterable[fx.Node], order: Mapping[fx.Node, int]) -> None:
        self._order = order
        self._parent: dict[fx.Node, fx.Node] = {node: node for node in nodes}

    def find(self, node: fx.Node) -> fx.Node:
        root = node
        while self._parent[root] is not root:
            root = self._parent[root]
        curr = node
        while curr is not root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, left: fx.Node, right: fx.Node) -> None:
        if left not in self._parent or right not in self._parent:
            return
        rl = self.find(left)
        rr = self.find(right)
        if rl is rr:
            return
        if self._order[rl] <= self._order[rr]:
            self._parent[rr] = rl
        else:
            self._parent[rl] = rr

    def groups(self) -> list[list[fx.Node]]:
        buckets: dict[fx.Node, list[fx.Node]] = defaultdict(list)
        for node in self._parent:
            buckets[self.find(node)].append(node)
        return [
            sorted(members, key=self._order.__getitem__)
            for members in sorted(buckets.values(), key=lambda m: self._order[m[0]])
        ]


def _canonical_op(node: fx.Node, modules: Mapping[str, nn.Module]) -> str | None:
    """Map an FX node to its canonical e-graph/profile op spelling."""
    desc = lookup_op(node, modules)
    if desc is not None:
        return _CANONICAL_OP_ALIASES.get(desc.name, desc.name)

    if node.op == "call_module":
        mod = modules.get(str(node.target))
        if mod is not None:
            for cls, name in _MODULE_CLASS_OPS:
                if isinstance(mod, cls):
                    return name
        return None

    if node.op == "call_function":
        aname = _aten_op_name(node.target)
        if aname:
            aten_map = {
                "linear": "matmul",
                "mm": "matmul",
                "bmm": "matmul",
                "addmm": "matmul",
                "matmul": "matmul",
                "conv1d": "conv1d",
                "conv2d": "conv2d",
                "conv3d": "conv3d",
                "conv_transpose2d": "conv_transpose2d",
                "scaled_dot_product_attention": "sdpa",
                "layer_norm": "layer_norm",
                "native_layer_norm": "layer_norm",
                "rms_norm": "rms_norm",
                "batch_norm": "batch_norm",
                "_native_batch_norm_legit_no_training": "batch_norm",
                "group_norm": "group_norm",
                "relu": "relu",
                "relu6": "relu6",
                "gelu": "gelu",
                "silu": "silu",
                "hardswish": "hardswish",
                "hardsigmoid": "hardsigmoid",
                "sigmoid": "sigmoid",
                "tanh": "tanh",
                "leaky_relu": "leaky_relu",
                "add": "add",
                "sub": "sub",
                "mul": "mul",
                "div": "div",
                "cat": "cat",
                "reshape": "reshape",
                "view": "reshape",
                "transpose": "transpose",
                "t": "transpose",
                "permute": "permute",
                "contiguous": "contiguous",
                "softmax": "softmax",
                "_softmax": "softmax",
            }
            if aname in aten_map:
                return aten_map[aname]
        target_str = str(node.target).lower()
        if "softmax" in target_str:
            return "softmax"
        if "batch_norm" in target_str:
            return "batch_norm"
        if "layer_norm" in target_str:
            return "layer_norm"
        if "group_norm" in target_str:
            return "group_norm"
        if "rms_norm" in target_str:
            return "rms_norm"
        if "leaky_relu" in target_str:
            return "leaky_relu"
        if "clamp" in target_str or "clip" in target_str:
            return "clip"
    return None


def _is_compute_node(node: fx.Node) -> bool:
    return node.op not in ("placeholder", "output", "get_attr")


def _module_scope_root(node: fx.Node) -> str | None:
    """Return the coarsest non-root module scope for ``node``, if any."""
    stack = node.meta.get("nn_module_stack")
    if not isinstance(stack, dict) or not stack:
        return None
    for key in stack:
        scope = str(key)
        if scope:
            return scope
    return None


_MAX_UNCLAIMED_SCOPE_SIZE = 24


def _group_unclaimed_by_module_scope(
    uf: _UnionFind,
    unclaimed: list[fx.Node],
) -> None:
    """Union unclaimed nodes that belong to the same non-root module scope.

    Scopes larger than ``_MAX_UNCLAIMED_SCOPE_SIZE`` (e.g. multi-block CNN
    stages like ``stages_0`` or ``features.denseblock3``) are left for the
    structural block passes so they partition per-block instead of collapsing
    into a single monolithic ChoiceSite.
    """
    by_scope: dict[str, list[fx.Node]] = defaultdict(list)
    for node in unclaimed:
        scope = _module_scope_root(node)
        if scope is not None:
            by_scope[scope].append(node)
    # Do not collapse the entire model into one ChoiceSite when all nodes share
    # a single top-level wrapper scope (e.g. ``self.inner``, ``self.model``).
    if len(by_scope) <= 1:
        return
    for members in by_scope.values():
        if 2 <= len(members) <= _MAX_UNCLAIMED_SCOPE_SIZE:
            anchor = members[0]
            for member in members[1:]:
                uf.union(anchor, member)


def _group_conv_norm_act(
    uf: _UnionFind,
    unclaimed_set: set[fx.Node],
    op_map: Mapping[fx.Node, str | None],
) -> None:
    """Union Conv -> Norm -> Act and parallel-branch Conv+Conv/Conv+skip Add chains."""
    for node in unclaimed_set:
        op = op_map.get(node)
        if op in _CONV_OPS:
            for user in node.users:
                if user not in unclaimed_set:
                    continue
                user_op = op_map.get(user)
                if user_op in _NORM_OPS:
                    uf.union(node, user)
                    for act_user in user.users:
                        if act_user in unclaimed_set and op_map.get(act_user) in _ACT_OPS:
                            uf.union(user, act_user)
                elif user_op in _ACT_OPS:
                    uf.union(node, user)
        elif op == "add":
            # Keep parallel-branch Conv/BN reparameterization adds in one ChoiceSite.
            args = [a for a in node.args[:2] if isinstance(a, fx.Node)]
            if len(args) == 2:
                conv_producers = [
                    a
                    for a in args
                    if a in unclaimed_set and op_map.get(a) in (_CONV_OPS | _NORM_OPS)
                ]
                if len(conv_producers) == 2:
                    uf.union(conv_producers[0], node)
                    uf.union(conv_producers[1], node)
                elif len(conv_producers) == 1:
                    other = args[0] if args[1] is conv_producers[0] else args[1]
                    if other in conv_producers[0].all_input_nodes:
                        uf.union(conv_producers[0], node)


def _group_attention(
    uf: _UnionFind,
    unclaimed_set: set[fx.Node],
    op_map: Mapping[fx.Node, str | None],
) -> None:
    """Union whole attention blocks (Q/K/V proj -> SDPA/Softmax -> Out proj)."""
    for node in unclaimed_set:
        op = op_map.get(node)
        if op not in ("sdpa", "softmax"):
            continue
        if op == "softmax":
            # Require a matmul-like upstream path and a matmul downstream consumer
            # so standalone classifier softmax heads are not over-merged.
            has_out_mm = any(
                u in unclaimed_set and op_map.get(u) == "matmul" for u in node.users
            )
            if not has_out_mm:
                continue

        # Walk backward through shape/scale/mask bridge ops to Q/K/V projections.
        visited: set[fx.Node] = {node}
        stack = [src for src in node.all_input_nodes if src in unclaimed_set]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            curr_op = op_map.get(curr)
            if curr_op in _ATTN_BRIDGE_OPS or curr_op == "matmul":
                visited.add(curr)
                uf.union(node, curr)
                if curr_op in _ATTN_BRIDGE_OPS:
                    for src in curr.all_input_nodes:
                        if src in unclaimed_set and src not in visited:
                            stack.append(src)

        # Walk forward through optional view/transpose to output projection matmul.
        fwd_stack: list[tuple[fx.Node, int]] = [
            (u, 0) for u in node.users if u in unclaimed_set
        ]
        max_mm_hops = 2 if op == "softmax" else 1
        fwd_seen: set[fx.Node] = {node}
        while fwd_stack:
            curr, mm_count = fwd_stack.pop()
            if curr in fwd_seen:
                continue
            fwd_seen.add(curr)
            curr_op = op_map.get(curr)
            if curr_op in _ATTN_BRIDGE_OPS:
                uf.union(node, curr)
                for u in curr.users:
                    if u in unclaimed_set and u not in fwd_seen:
                        fwd_stack.append((u, mm_count))
            elif curr_op == "matmul" and mm_count < max_mm_hops:
                uf.union(node, curr)
                if mm_count + 1 < max_mm_hops:
                    for u in curr.users:
                        if u in unclaimed_set and u not in fwd_seen:
                            fwd_stack.append((u, mm_count + 1))


def _group_mlp(
    uf: _UnionFind,
    unclaimed_set: set[fx.Node],
    op_map: Mapping[fx.Node, str | None],
) -> None:
    """Union whole MLP blocks (Norm? -> Linear -> Act/Gate -> Linear)."""
    for node in unclaimed_set:
        if op_map.get(node) != "matmul":
            continue
        # Look forward from up-projection matmul through activation / gated mul to down-proj matmul.
        act_nodes: list[fx.Node] = []
        for user in node.users:
            if user not in unclaimed_set:
                continue
            uop = op_map.get(user)
            if uop in _ACT_OPS:
                act_nodes.append(user)
            elif uop == "add" and len(node.users) == 1:
                for add_user in user.users:
                    if add_user in unclaimed_set and op_map.get(add_user) in _ACT_OPS:
                        act_nodes.append(add_user)
                        uf.union(node, user)

        for act in act_nodes:
            for act_user in act.users:
                if act_user not in unclaimed_set:
                    continue
                auop = op_map.get(act_user)
                if auop == "matmul":
                    uf.union(node, act)
                    uf.union(act, act_user)
                elif auop == "mul":
                    # SwiGLU / GeGLU gated MLP: mul(act(gate), up) -> down_proj
                    for mul_user in act_user.users:
                        if mul_user in unclaimed_set and op_map.get(mul_user) == "matmul":
                            uf.union(node, act)
                            uf.union(act, act_user)
                            uf.union(act_user, mul_user)
                            for gate_in in act_user.all_input_nodes:
                                if gate_in in unclaimed_set and op_map.get(gate_in) == "matmul":
                                    uf.union(act_user, gate_in)


    # Union a direct single-consumer LayerNorm/RMSNorm prefix feeding a grouped
    # MLP or attention projection so norm-affine absorption can fire inside the site.
    for node in list(unclaimed_set):
        if op_map.get(node) not in ("layer_norm", "rms_norm"):
            continue
        users = [u for u in node.users if u in unclaimed_set]
        if users and all(op_map.get(u) == "matmul" for u in users):
            for u in users:
                uf.union(node, u)


def _group_horizontal_siblings(
    uf: _UnionFind,
    unclaimed: list[fx.Node],
    op_map: Mapping[fx.Node, str | None],
) -> None:
    """Union sibling linear/matmul/conv projections sharing the same input tensor.

    Groups Q/K/V attention projections, SwiGLU/GeGLU gate/up pairs, and parallel
    conv branches so horizontal fusion e-graph rules can merge them into a single
    GEMM/Conv launch followed by slices.
    """
    _SIBLING_OPS = frozenset({"matmul", "conv1d", "conv2d"})
    by_input_and_op: dict[tuple[fx.Node, str], list[fx.Node]] = defaultdict(list)
    for node in unclaimed:
        op = op_map.get(node)
        if op not in _SIBLING_OPS:
            continue
        if not node.args or not isinstance(node.args[0], fx.Node):
            continue
        by_input_and_op[(node.args[0], op)].append(node)
    for siblings in by_input_and_op.values():
        if len(siblings) >= 2:
            anchor = siblings[0]
            for sib in siblings[1:]:
                uf.union(anchor, sib)


def _group_multistream(
    uf: _UnionFind,
    unclaimed: list[fx.Node],
    unclaimed_set: set[fx.Node],
    op_map: Mapping[fx.Node, str | None],
) -> None:
    """Union local fork-join multistream / residual hammocks."""
    # Map each node to all unclaimed nodes reachable within _MAX_MULTISTREAM_HOPS.
    # For each join node with >=2 distinct input branches, check for a common fork ancestor.
    ancestors: dict[fx.Node, dict[fx.Node, int]] = {}
    for node in unclaimed:
        dist: dict[fx.Node, int] = {}
        frontier: deque[tuple[fx.Node, int]] = deque((src, 1) for src in node.all_input_nodes)
        while frontier:
            curr, d = frontier.popleft()
            if d > _MAX_MULTISTREAM_HOPS:
                continue
            prev_d = dist.get(curr)
            if prev_d is not None and prev_d <= d:
                continue
            dist[curr] = d
            if curr in unclaimed_set:
                for src in curr.all_input_nodes:
                    frontier.append((src, d + 1))
        ancestors[node] = dist

    for join in unclaimed:
        if op_map.get(join) not in _JOIN_OPS:
            continue
        inputs = list(dict.fromkeys(join.all_input_nodes))
        if len(inputs) < 2:
            continue
        # Find nearest common fork ancestor present in all input branches' ancestor sets.
        branch_ancestors: list[set[fx.Node]] = []
        for inp in inputs:
            if inp in unclaimed_set:
                branch_ancestors.append({inp} | set(ancestors[inp].keys()))
            else:
                branch_ancestors.append({inp})
        common = set.intersection(*branch_ancestors)
        if not common:
            continue
        # Pick the closest common fork (smallest max distance from join).
        fork = min(
            common,
            key=lambda f: max(ancestors[join].get(f, _MAX_MULTISTREAM_HOPS + 1), 1),
        )
        # Union all unclaimed nodes strictly between fork and join, plus join itself.
        fork_reachable: set[fx.Node] = set()
        queue: deque[fx.Node] = deque(u for u in fork.users if u in unclaimed_set)
        seen_fwd: set[fx.Node] = set()
        while queue:
            curr = queue.popleft()
            if curr in seen_fwd:
                continue
            seen_fwd.add(curr)
            if curr is join or join in _descendants_within(curr, unclaimed_set, _MAX_MULTISTREAM_HOPS):
                fork_reachable.add(curr)
                if curr is not join:
                    for u in curr.users:
                        if u in unclaimed_set and u not in seen_fwd:
                            queue.append(u)
        if len(fork_reachable) >= 2:
            for member in fork_reachable:
                uf.union(join, member)


def _descendants_within(
    start: fx.Node, allowed: set[fx.Node], max_hops: int
) -> set[fx.Node]:
    visited: set[fx.Node] = set()
    frontier: deque[tuple[fx.Node, int]] = deque([(start, 0)])
    while frontier:
        curr, d = frontier.popleft()
        if curr in visited or d > max_hops:
            continue
        visited.add(curr)
        if curr in allowed:
            for u in curr.users:
                frontier.append((u, d + 1))
    return visited


def _aten_op_name(target: Any) -> str:
    """Return the base op name for an ``aten`` overload or packet, else ``""``."""
    if getattr(target, "namespace", None) == "aten":
        return str(getattr(target, "_opname", ""))
    if str(getattr(target, "_qualified_op_name", "")).startswith("aten::"):
        return str(getattr(target, "__name__", ""))
    packet = getattr(target, "overloadpacket", None)
    if packet is not None and str(getattr(packet, "_qualified_op_name", "")).startswith("aten::"):
        return str(getattr(packet, "__name__", ""))
    return ""


def _sequence_element_specs(node: fx.Node) -> tuple[SequenceElementSpec, ...] | None:
    """Return per-element ``(shape, dtype)`` specs if ``node`` carries tensor-sequence metadata.

    Returns ``None`` when ``node`` has no ``val``/``tensor_meta`` sequence,
    when the sequence is empty, or when none of its elements are tensors.
    Non-tensor entries in a mixed sequence are preserved as ``None``.
    """
    for key in ("val", "tensor_meta"):
        meta = node.meta.get(key)
        if not isinstance(meta, (tuple, list)) or not meta:
            continue
        specs: list[SequenceElementSpec] = []
        has_tensor = False
        for item in meta:
            is_elem = isinstance(item, torch.Tensor) or (
                key == "tensor_meta" and hasattr(item, "shape") and hasattr(item, "dtype")
            )
            if is_elem:
                has_tensor = True
                shape_dims: list[int | tuple[str, str]] = []
                for d in item.shape:
                    if isinstance(d, bool):
                        raise ValueError(
                            f"Boolean dimension {d!r} is not valid in tensor shape {tuple(item.shape)!r}"
                        )
                    if isinstance(d, int):
                        shape_dims.append(int(d))
                    else:
                        shape_dims.append(("sym", str(d)))
                shape = tuple(shape_dims)
                specs.append((shape, item.dtype))
            else:
                specs.append(None)
        if has_tensor:
            return tuple(specs)
    return None


def _is_sequence_consumer(node: fx.Node) -> bool:
    """Return True for ``torch.*`` and ``aten.*`` stack/cat-family ops."""
    if node.op != "call_function":
        return False
    return (
        node.target in _SEQUENCE_CONSUMER_OPS
        or _aten_op_name(node.target) in _SEQUENCE_CONSUMER_OP_NAMES
    )


def _is_sequence_producer(node: fx.Node) -> bool:
    """Return True for ops known to return a list/tuple of tensors."""
    if node.op == "call_method":
        return str(node.target) in _SEQUENCE_PRODUCER_OP_NAMES
    if node.op == "call_function":
        return (
            node.target in _SEQUENCE_PRODUCER_OPS
            or node.target in (list, tuple)
            or _aten_op_name(node.target) in _SEQUENCE_PRODUCER_OP_NAMES
        )
    return False


def _sequence_input_node(node: fx.Node) -> fx.Node | None:
    """Return the single FX node feeding a stack/cat-family op, if any."""
    if not _is_sequence_consumer(node):
        return None
    tensors_arg = node.args[0] if node.args else node.kwargs.get("tensors")
    return tensors_arg if isinstance(tensors_arg, fx.Node) else None


def _merge_buckets(
    buckets: list[_SiteBucket],
    node_to_bucket: dict[fx.Node, int],
    src: fx.Node,
    dst: fx.Node,
) -> bool:
    bu = node_to_bucket.get(src)
    bv = node_to_bucket.get(dst)
    if bu is None or bv is None or bu == bv:
        return False
    for n in list(buckets[bv].nodes):
        buckets[bu].nodes.add(n)
        node_to_bucket[n] = bu
    buckets[bv].nodes.clear()
    buckets[bu].template_signature = None
    buckets[bu].template_group_id = None
    return True


def _enforce_sequence_boundaries(
    buckets: list[_SiteBucket],
    node_to_bucket: dict[fx.Node, int],
    gm: fx.GraphModule,
) -> None:
    """Never split a tensor-sequence producer node from a stack/cat or unannotated getitem consumer.

    When a node returning a ``tuple``/``list`` of tensors (e.g. ``unbind``,
    ``split``, ``chunk``, or an opaque list builder) is split across a
    ``ChoiceSite`` boundary from a ``torch.stack(seq)``/``torch.cat(seq)``
    (or ``aten.stack``/``aten.cat``) consumer — including through sequence
    wrappers like ``list``/``tuple``/``operator.add`` — a missing
    ``val``/``tensor_meta`` annotation causes the site boundary to degrade to a
    single tensor placeholder (``torch.stack(act_0)``).
    """
    changed = True
    while changed:
        changed = False
        for node in gm.graph.nodes:
            if not _is_compute_node(node):
                continue
            src = _sequence_input_node(node)
            if src is not None and _is_compute_node(src):
                worklist = [src]
                seen: set[fx.Node] = set()
                while worklist:
                    curr = worklist.pop()
                    if curr in seen or not _is_compute_node(curr):
                        continue
                    seen.add(curr)
                    if _merge_buckets(buckets, node_to_bucket, curr, node):
                        changed = True
                    if curr.op == "call_function" and curr.target in _SEQUENCE_WRAPPER_OPS:
                        for inp in curr.all_input_nodes:
                            if _is_compute_node(inp) and inp not in seen:
                                worklist.append(inp)
                continue
            if (
                node.op == "call_function"
                and node.target is operator.getitem
                and node.args
                and isinstance(node.args[0], fx.Node)
            ):
                seq_src = node.args[0]
                if (
                    _is_compute_node(seq_src)
                    and _is_sequence_producer(seq_src)
                    and _sequence_element_specs(seq_src) is None
                ):
                    if _merge_buckets(buckets, node_to_bucket, seq_src, node):
                        changed = True


def _enforce_epilogue_boundaries(
    buckets: list[_SiteBucket],
    node_to_bucket: dict[fx.Node, int],
    gm: fx.GraphModule,
    op_map: Mapping[fx.Node, str | None],
    profile: TargetBackendProfile,
) -> None:
    """Merge or absorb any declared epilogue producer-consumer edge across site boundaries."""
    if not profile.epilogue_producers or not profile.epilogue_consumers:
        return

    def _is_epilogue(u: fx.Node, v: fx.Node) -> bool:
        return (
            op_map.get(u) in profile.epilogue_producers
            and op_map.get(v) in profile.epilogue_consumers
        )

    changed = True
    while changed:
        changed = False
        for node in gm.graph.nodes:
            if not _is_compute_node(node):
                continue
            for user in node.users:
                if not _is_compute_node(user) or not _is_epilogue(node, user):
                    continue
                bu = node_to_bucket.get(node)
                bv = node_to_bucket.get(user)
                if bu is not None and bv is not None and bu != bv:
                    # Merge bv into bu; merged site is no longer a pure template instance.
                    for n in list(buckets[bv].nodes):
                        buckets[bu].nodes.add(n)
                        node_to_bucket[n] = bu
                    buckets[bv].nodes.clear()
                    buckets[bu].template_signature = None
                    buckets[bu].template_group_id = None
                    changed = True


def _absorb_orphan_elementwise_sites(
    buckets: list[_SiteBucket],
    node_to_bucket: dict[fx.Node, int],
    gm: fx.GraphModule,
    op_map: Mapping[fx.Node, str | None],
    profile: TargetBackendProfile,
) -> None:
    """Fold standalone 1-node activation/residual-join sites into an adjacent bucket.

    When block templates or module-scope caps leave a residual ``add`` or
    activation (e.g. ``relu6``, ``hardswish``) isolated as a 1-node site, that
    site cannot be lowered to reduced precision on its own and creates an
    FP32<->FP16 cast wall between neighboring compute sites. Absorbing it into
    an adjacent bucket (while respecting ``_MAX_UNCLAIMED_SCOPE_SIZE``) removes
    the cast wall without collapsing whole stages.
    """
    changed = True
    while changed:
        changed = False
        for node in gm.graph.nodes:
            if not _is_compute_node(node):
                continue
            b_idx = node_to_bucket.get(node)
            if b_idx is None:
                continue
            bucket = buckets[b_idx]
            if len(bucket.nodes) != 1 or bucket.template_signature is not None:
                continue
            op = op_map.get(node)
            if op not in _ABSORBABLE_SINGLETON_OPS:
                continue
            if op in _ACT_OPS and not profile.epilogue_consumers:
                continue
            # Prefer a producer bucket whose output feeds this singleton directly.
            target_b: int | None = None
            for src in node.all_input_nodes:
                if not _is_compute_node(src):
                    continue
                sb = node_to_bucket.get(src)
                if sb is None or sb == b_idx or not buckets[sb].nodes:
                    continue
                if (
                    op in _ACT_OPS
                    and op_map.get(src) not in profile.epilogue_producers
                ):
                    continue
                if len(buckets[sb].nodes) + 1 <= _MAX_UNCLAIMED_SCOPE_SIZE:
                    target_b = sb
                    break
            if target_b is None:
                continue
            buckets[target_b].nodes.add(node)
            node_to_bucket[node] = target_b
            buckets[target_b].template_signature = None
            buckets[target_b].template_group_id = None
            bucket.nodes.clear()
            changed = True


def _enforce_convexity(
    buckets: list[_SiteBucket],
    node_to_bucket: dict[fx.Node, int],
    gm: fx.GraphModule,
) -> None:
    """Contract each site to a supernode and merge any SCC cycle to guarantee convexity."""
    # Represent every active bucket as ("B", bucket_idx) and every unassigned compute node as ("N", node).
    def _rep(node: fx.Node) -> tuple[str, Any]:
        b = node_to_bucket.get(node)
        return ("B", b) if b is not None else ("N", node)

    adj: dict[tuple[str, Any], list[tuple[str, Any]]] = defaultdict(list)
    vertices: list[tuple[str, Any]] = []
    seen_v: set[tuple[str, Any]] = set()
    for node in gm.graph.nodes:
        if not _is_compute_node(node):
            continue
        u = _rep(node)
        if u not in seen_v:
            seen_v.add(u)
            vertices.append(u)
        for user in node.users:
            if not _is_compute_node(user):
                continue
            v = _rep(user)
            if u != v:
                adj[u].append(v)

    # Iterative/recursive Tarjan SCC (graph size per model is bounded, use iterative for safety).
    index_counter = 0
    indices: dict[tuple[str, Any], int] = {}
    lowlink: dict[tuple[str, Any], int] = {}
    on_stack: set[tuple[str, Any]] = set()
    stack: list[tuple[str, Any]] = []
    sccs: list[list[tuple[str, Any]]] = []

    def _strongconnect(start: tuple[str, Any]) -> None:
        nonlocal index_counter
        call_stack: list[tuple[tuple[str, Any], int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, edge_idx = call_stack[-1]
            neighbors = adj.get(v, ())
            if edge_idx < len(neighbors):
                call_stack[-1] = (v, edge_idx + 1)
                w = neighbors[edge_idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    scc: list[tuple[str, Any]] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        scc.append(w)
                        if w == v:
                            break
                    if len(scc) > 1:
                        sccs.append(scc)

    for v in vertices:
        if v not in indices:
            _strongconnect(v)

    for scc in sccs:
        bucket_ids = [item[1] for item in scc if item[0] == "B"]
        if not bucket_ids:
            continue
        target_b = min(bucket_ids)
        for kind, val in scc:
            if kind == "B" and val != target_b:
                for n in list(buckets[val].nodes):
                    buckets[target_b].nodes.add(n)
                    node_to_bucket[n] = target_b
                buckets[val].nodes.clear()
                buckets[target_b].template_signature = None
                buckets[target_b].template_group_id = None


def _canonicalize_choice_arg(
    arg: Any,
    local_index: Mapping[fx.Node, int],
    port_index: Mapping[fx.Node, int],
) -> Any:
    if isinstance(arg, fx.Node):
        if arg in local_index:
            return f"L{local_index[arg]}"
        if arg in port_index:
            return f"P{port_index[arg]}"
        return f"X:{arg.op}:{arg.target}"
    if isinstance(arg, (tuple, list)):
        return tuple(_canonicalize_choice_arg(item, local_index, port_index) for item in arg)
    if isinstance(arg, slice):
        return ("slice", arg.start, arg.stop, arg.step)
    if isinstance(arg, (int, float, bool, str, type(None), torch.dtype, torch.device)):
        return arg
    return repr(arg)


def _canonicalize_module_sig(
    mod: nn.Module,
    _seen: set[int] | None = None,
) -> tuple[Any, ...]:
    seen = set() if _seen is None else _seen
    mod_id = id(mod)
    if mod_id in seen:
        return (type(mod).__qualname__, "cycle")
    seen.add(mod_id)
    try:
        attrs = tuple(
            sorted(
                (
                    k,
                    _canonicalize_choice_arg(v, {}, {}),
                )
                for k, v in mod.__dict__.items()
                if not k.startswith("_")
                and isinstance(v, (int, float, bool, str, tuple, list, type(None), torch.dtype, torch.device))
            )
        )
        params = tuple(
            sorted(
                (name, tuple(int(d) for d in p.shape), str(p.dtype))
                for name, p in mod.named_parameters(recurse=False)
            )
        )
        buffers = tuple(
            sorted(
                (name, tuple(int(d) for d in b.shape), str(b.dtype))
                for name, b in mod.named_buffers(recurse=False)
            )
        )
        children = tuple(
            sorted(
                (child_name, _canonicalize_module_sig(child_mod, seen))
                for child_name, child_mod in mod.named_children()
            )
        )
        return (type(mod).__qualname__, attrs, params, buffers, children)
    finally:
        seen.discard(mod_id)


def _structural_choice_group_id(
    nodes: tuple[fx.Node, ...],
    boundary_inputs: tuple[fx.Node, ...],
    boundary_outputs: tuple[fx.Node, ...],
    op_map: Mapping[fx.Node, str | None],
    *,
    modules: Mapping[str, nn.Module] | None = None,
) -> str:
    """Compute a deterministic structural choice_group_id for a non-template site."""
    local_index = {node: idx for idx, node in enumerate(nodes)}
    port_index = {node: idx for idx, node in enumerate(boundary_inputs)}
    out_set = {node: idx for idx, node in enumerate(boundary_outputs)}

    parts: list[str] = []
    for idx, node in enumerate(nodes):
        op = op_map.get(node) or f"{node.op}:{node.target}"
        shape, dtype = extract_node_shape_dtype(node)
        shape_str = str(tuple(shape)) if shape is not None else "?"
        dtype_str = str(dtype) if dtype is not None else "?"
        srcs: list[str] = []
        for src in node.all_input_nodes:
            if src in local_index:
                srcs.append(f"L{local_index[src]}")
            elif src in port_index:
                srcs.append(f"P{port_index[src]}")
            else:
                srcs.append("X")
        args_sig = repr(_canonicalize_choice_arg(node.args, local_index, port_index))
        kwargs_sig = repr(
            tuple(
                sorted(
                    (k, _canonicalize_choice_arg(v, local_index, port_index))
                    for k, v in node.kwargs.items()
                )
            )
        )
        mod_sig = ""
        if node.op == "call_module" and modules is not None:
            mod = modules.get(str(node.target))
            if mod is not None:
                mod_sig = repr(_canonicalize_module_sig(mod))
        out_tag = f"O{out_set[node]}" if node in out_set else "-"
        parts.append(
            f"{idx}:{op}:{shape_str}:{dtype_str}:({','.join(srcs)}):"
            f"a={args_sig}:k={kwargs_sig}:m={mod_sig}:{out_tag}"
        )

    payload = "|".join(parts)
    digest = hashlib.sha256(f"mkt_site_struct:{payload}".encode("utf-8")).hexdigest()
    return f"cg_{digest[:16]}"


def partition_choice_sites(
    gm: fx.GraphModule,
    *,
    target_profile: TargetBackendProfile | None = None,
) -> list[ChoiceSiteSpec]:
    """Partition ``gm`` into coarse, convex, fusion-clean :class:`ChoiceSiteSpec` regions.

    Repeated isomorphic blocks discovered via
    :func:`markat.passes.block_templates.discover_block_templates` share a
    single deterministic ``choice_group_id``, while declared epilogue
    producer-consumer edges from ``target_profile`` are never split across
    separate choice sites.
    """
    if not isinstance(gm, fx.GraphModule):
        raise TypeError(f"Expected torch.fx.GraphModule, got {type(gm).__name__}")

    profile = resolve_profile(target_profile)
    modules = dict(gm.named_modules())
    node_order = {node: idx for idx, node in enumerate(gm.graph.nodes)}
    op_map: dict[fx.Node, str | None] = {
        node: _canonical_op(node, modules)
        for node in gm.graph.nodes
        if _is_compute_node(node)
    }

    buckets: list[_SiteBucket] = []
    node_to_bucket: dict[fx.Node, int] = {}

    # Stage 1: Block-template-backed sites (share choice_group_id across isomorphic instances).
    for group in discover_block_templates(gm):
        group_id = group.choice_group_id
        for instance in group.instances:
            node_set = set(instance.nodes)
            if any(node in node_to_bucket for node in node_set):
                continue
            b_idx = len(buckets)
            buckets.append(
                _SiteBucket(
                    nodes=node_set,
                    template_signature=group.signature,
                    template_group_id=group_id,
                )
            )
            for node in node_set:
                node_to_bucket[node] = b_idx

    # Stage 2: Coarse dataflow / module-scope partitioning for unclaimed compute nodes.
    unclaimed = [
        node
        for node in gm.graph.nodes
        if _is_compute_node(node) and node not in node_to_bucket
    ]
    if unclaimed:
        unclaimed_set = set(unclaimed)
        uf = _UnionFind(unclaimed, node_order)

        _group_unclaimed_by_module_scope(uf, unclaimed)

        # Union epilogue producer -> consumer edges among unclaimed nodes.
        if profile.epilogue_producers and profile.epilogue_consumers:
            for node in unclaimed:
                if op_map.get(node) not in profile.epilogue_producers:
                    continue
                for user in node.users:
                    if (
                        user in unclaimed_set
                        and op_map.get(user) in profile.epilogue_consumers
                    ):
                        uf.union(node, user)

        _group_conv_norm_act(uf, unclaimed_set, op_map)
        _group_attention(uf, unclaimed_set, op_map)
        _group_mlp(uf, unclaimed_set, op_map)
        _group_horizontal_siblings(uf, unclaimed, op_map)
        _group_multistream(uf, unclaimed, unclaimed_set, op_map)

        for group_nodes in uf.groups():
            b_idx = len(buckets)
            buckets.append(_SiteBucket(nodes=set(group_nodes)))
            for node in group_nodes:
                node_to_bucket[node] = b_idx

    # Stage 3: Enforce epilogue-fusion and tensor-sequence boundary invariants,
    # fold orphan elementwise singletons to prevent cast walls, and enforce
    # site convexity.
    _enforce_epilogue_boundaries(buckets, node_to_bucket, gm, op_map, profile)
    _absorb_orphan_elementwise_sites(buckets, node_to_bucket, gm, op_map, profile)
    _enforce_sequence_boundaries(buckets, node_to_bucket, gm)
    _enforce_convexity(buckets, node_to_bucket, gm)

    # Stage 4: Materialize ChoiceSiteSpecs in deterministic topological order.
    active_buckets = [b for b in buckets if b.nodes]
    active_buckets.sort(key=lambda b: min(node_order[n] for n in b.nodes))

    bucket_index_by_node: dict[fx.Node, int] = {}
    for b_idx, bucket in enumerate(active_buckets):
        for n in bucket.nodes:
            bucket_index_by_node[n] = b_idx

    num_active = len(active_buckets)
    preds: list[set[int]] = [set() for _ in range(num_active)]
    succs: list[set[int]] = [set() for _ in range(num_active)]
    for b_idx, bucket in enumerate(active_buckets):
        for n in bucket.nodes:
            for inp in n.all_input_nodes:
                src_idx = bucket_index_by_node.get(inp)
                if src_idx is not None and src_idx != b_idx:
                    preds[b_idx].add(src_idx)
                    succs[src_idx].add(b_idx)

    ready = [idx for idx in range(num_active) if not preds[idx]]
    heapq.heapify(ready)
    topo_buckets: list[_SiteBucket] = []
    while ready:
        cur = heapq.heappop(ready)
        topo_buckets.append(active_buckets[cur])
        for nxt in sorted(succs[cur]):
            preds[nxt].discard(cur)
            if not preds[nxt]:
                heapq.heappush(ready, nxt)
    if len(topo_buckets) == num_active:
        active_buckets = topo_buckets

    specs: list[ChoiceSiteSpec] = []
    for idx, bucket in enumerate(active_buckets):
        ordered_nodes = tuple(sorted(bucket.nodes, key=node_order.__getitem__))
        boundary_inputs, boundary_outputs = _boundary(list(ordered_nodes))
        input_names = tuple(n.name for n in boundary_inputs)
        output_names = tuple(n.name for n in boundary_outputs)

        if bucket.template_signature is not None:
            choice_group_id = (
                bucket.template_group_id
                or choice_group_id_for_signature(bucket.template_signature)
            )
        else:
            choice_group_id = _structural_choice_group_id(
                ordered_nodes,
                boundary_inputs,
                boundary_outputs,
                op_map,
                modules=modules,
            )

        site_payload = "|".join(
            [
                str(idx),
                choice_group_id,
                ",".join(input_names),
                ",".join(output_names),
                ",".join(n.name for n in ordered_nodes),
            ]
        )
        site_digest = hashlib.sha256(site_payload.encode("utf-8")).hexdigest()
        site_id = f"site_{idx:04d}_{site_digest[:12]}"

        specs.append(
            ChoiceSiteSpec(
                site_id=site_id,
                choice_group_id=choice_group_id,
                nodes=ordered_nodes,
                input_names=input_names,
                output_names=output_names,
                template_signature=bucket.template_signature,
            )
        )

    return specs
