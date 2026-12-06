# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Zipper-vectorize N isomorphic sensor/camera streams into a single batched execution.

Single-input ops are packed by the generic zipper. ``F.grid_sample`` has two
per-stream tensor inputs (``input`` and ``grid``), so it uses a dedicated path
that packs both tensors along the batch axis before one batched sampling call.
"""

from __future__ import annotations

from collections import defaultdict
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.cost_model import extract_node_shape_dtype
from markat.diagnostics.provenance import next_rewrite_key
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.ir.ops_registry import GRID_SAMPLE_TARGETS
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

# `F.grid_sample` is handled by `_vectorize_grid_sample_streams`, which packs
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
    if len(set(in_nodes)) != len(in_nodes) or len(set(grid_nodes)) != len(grid_nodes):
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
    latest_dep = max(in_nodes + grid_nodes, key=lambda n: idx_map[n])
    latest_dep_idx = idx_map[latest_dep]
    use_indices = [idx_map[user] for node in group for user in node.users]
    if not use_indices or latest_dep_idx >= min(use_indices):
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
    unwrapped_grid = _try_unwrap_split_sequence(grid_nodes)

    with gm.graph.inserting_before(latest_dep.next):
        if unwrapped_in is not None:
            batched_in = unwrapped_in
        else:
            batched_in = gm.graph.call_function(torch.cat, (tuple(in_nodes),), {"dim": 0})
            batched_in.meta["markat_shape"] = batched_shape
            batched_in.meta["markat_dtype"] = in_dtype

        if unwrapped_grid is not None:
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

    # Iterate layer-by-layer so `cat(split(batched))` cancels across entire multi-layer sensor stems!
    for _ in range(32 if not skip_batch else 0):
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
            # The batched replacement lands after `latest_input`, so a consumer that
            # precedes it would read a node defined later in the graph and FX lint
            # would reject the rewrite. Mirror `_try_merge_grid_sample_group` and
            # leave such a group un-rewritten.
            use_indices = [idx_map[user] for node in group for user in node.users]
            if not use_indices or idx_map[latest_input] >= min(use_indices):
                continue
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
                batch_targets.extend([batched_out.name, split_node.name])
                for s_idx, orig_node in enumerate(group):
                    item_node = gm.graph.call_function(operator.getitem, (split_node, s_idx))
                    item_node.meta["markat_shape"] = out_shape_each
                    item_node.meta["markat_dtype"] = out_dtype
                    orig_node.replace_all_uses_with(item_node)
                    batch_targets.append(item_node.name)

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

    if total_zippered_stages > 0 or grid_sample_stages > 0:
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
    return events
