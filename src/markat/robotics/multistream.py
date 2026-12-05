# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Zipper-vectorize N isomorphic sensor/camera streams into a single batched execution."""

from __future__ import annotations

from collections import defaultdict
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.cost_model import extract_node_shape_dtype
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.report import RewriteEvent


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

# `F.grid_sample` is deliberately absent: the zipper batches a single tensor
# input per group, but grid_sample needs both `input` and `grid` zippered
# along the batch axis. Batching only `input` while reusing one grid would
# silently compute the wrong streams, so it stays unvectorized.
_BATCH_EQUIVARIANT_FUNCTIONS = {
    torch.relu,
    F.relu,
    F.gelu,
    F.silu,
    torch.sigmoid,
    torch.tanh,
    torch.flatten,
    F.interpolate,
}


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


def vectorize_isomorphic_streams(gm: fx.GraphModule) -> list[RewriteEvent]:
    """Pack N>=2 parallel calls to the same batch-equivariant op/module (e.g., multi-camera stems) into one batched op."""
    modules = dict(gm.named_modules())
    total_zippered_stages = 0
    stream_widths: set[int] = set()

    # Iterate layer-by-layer so `cat(split(batched))` cancels across entire multi-layer sensor stems!
    for _ in range(32):
        anc = _build_ancestor_sets(gm)
        candidates: dict[tuple[Any, ...], list[fx.Node]] = defaultdict(list)

        for node in gm.graph.nodes:
            if node.op == "call_module":
                mod = modules.get(str(node.target))
                if not isinstance(mod, _BATCH_EQUIVARIANT_MODULES):
                    continue
                if len(node.args) != 1 or not isinstance(node.args[0], fx.Node) or node.kwargs:
                    continue
                in_shape, in_dtype = extract_node_shape_dtype(node.args[0])
                out_shape, _ = extract_node_shape_dtype(node)
                if in_shape is None or len(in_shape) < 2 or not isinstance(in_shape[0], int):
                    continue
                if out_shape is None or len(out_shape) < 2 or out_shape[0] != in_shape[0]:
                    continue
                key = ("call_module", str(node.target), in_shape, in_dtype)
                candidates[key].append(node)

            elif node.op == "call_function" and node.target in _BATCH_EQUIVARIANT_FUNCTIONS:
                if not node.args or not isinstance(node.args[0], fx.Node):
                    continue
                extra_args = node.args[1:]
                # Ensure flatten doesn't flatten batch dim 0!
                if node.target is torch.flatten:
                    start_dim = int(extra_args[0]) if len(extra_args) >= 1 else int(node.kwargs.get("start_dim", 0))
                    if start_dim == 0:
                        continue
                in_shape, in_dtype = extract_node_shape_dtype(node.args[0])
                out_shape, _ = extract_node_shape_dtype(node)
                if in_shape is None or len(in_shape) < 2 or not isinstance(in_shape[0], int):
                    continue
                if out_shape is None or len(out_shape) < 2 or out_shape[0] != in_shape[0]:
                    continue
                try:
                    key = (
                        "call_function",
                        node.target,
                        extra_args,
                        tuple(sorted(node.kwargs.items())),
                        in_shape,
                        in_dtype,
                    )
                    hash(key)
                except TypeError:
                    continue
                candidates[key].append(node)

        merged_this_round = False
        for key, group in candidates.items():
            if len(group) < 2:
                continue
            # Ensure distinct inputs (identical input already handled by CSE) and mutual independence
            in_nodes = [n.args[0] for n in group]
            if len(set(in_nodes)) != len(in_nodes):
                continue
            if not _are_independent_nodes(group, anc):
                continue

            num_streams = len(group)
            b_each = int(extract_node_shape_dtype(in_nodes[0])[0][0])  # type: ignore[index]
            out_shape_each, out_dtype = extract_node_shape_dtype(group[0])
            assert out_shape_each is not None

            # Insert right after the latest input in topological order (which precedes the last node in group)
            idx_map = {n: i for i, n in enumerate(gm.graph.nodes)}
            latest_input = max(in_nodes, key=lambda n: idx_map[n])
            # Also ensure insertion precedes the earliest node in `group` if `latest_input` is before `group[0]`,
            # otherwise move computation to right after `latest_input` (safe since none of `group` is an ancestor of `latest_input`!)
            unwrapped_batched = _try_unwrap_split_sequence(in_nodes)

            with gm.graph.inserting_before(latest_input.next):
                if unwrapped_batched is not None:
                    batched_in = unwrapped_batched
                else:
                    batched_in = gm.graph.call_function(torch.cat, (tuple(in_nodes),), {"dim": 0})
                    in_s_each, in_dt = extract_node_shape_dtype(in_nodes[0])
                    if in_s_each is not None:
                        batched_in.meta["markat_shape"] = (b_each * num_streams,) + tuple(in_s_each[1:])
                        batched_in.meta["markat_dtype"] = in_dt

                rep = group[0]
                if rep.op == "call_module":
                    batched_out = gm.graph.call_module(rep.target, (batched_in,))
                else:
                    batched_out = gm.graph.call_function(
                        rep.target, (batched_in, *rep.args[1:]), dict(rep.kwargs)
                    )
                batched_out.meta["markat_shape"] = (b_each * num_streams,) + tuple(out_shape_each[1:])
                batched_out.meta["markat_dtype"] = out_dtype

                split_sizes = [b_each] * num_streams
                split_node = gm.graph.call_function(
                    torch.split, (batched_out, split_sizes), {"dim": 0}
                )
                for s_idx, orig_node in enumerate(group):
                    item_node = gm.graph.call_function(operator.getitem, (split_node, s_idx))
                    item_node.meta["markat_shape"] = out_shape_each
                    item_node.meta["markat_dtype"] = out_dtype
                    orig_node.replace_all_uses_with(item_node)

            gm.graph.eliminate_dead_code()
            total_zippered_stages += 1
            stream_widths.add(num_streams)
            merged_this_round = True
            break

        if not merged_this_round:
            break

    if total_zippered_stages > 0:
        _cleanup_unused_submodules_and_buffers(gm)
        gm.graph.lint()
        gm.recompile()
        return [
            RewriteEvent(
                phase="robotics_multistream",
                rule_name="isomorphic_stream_batch_vectorization",
                description=(
                    f"Vectorized {total_zippered_stages} parallel sensor/camera stage(s) "
                    f"(streams={sorted(stream_widths)}) into single batched execution"
                ),
            )
        ]
    return []
