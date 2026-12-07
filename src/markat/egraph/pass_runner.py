# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Lift FX algebraic islands into an E-Graph, saturate, extract optimal DAG, and splice back."""

from __future__ import annotations

import itertools
import math
import operator
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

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
from markat.egraph._rs_bridge import make_egraph
from markat.egraph.core import ClassMeta, EGraph, ENode
from markat.egraph.rules import build_standard_rules
from markat.egraph.slots import Layout
from markat.frontend.metadata import propagate_metadata, resolve_attr
from markat.ir.ops_registry import lookup_op
from markat.report import RewriteEvent


def _is_algebraic_node(node: fx.Node, modules: dict[str, nn.Module]) -> bool:
    """Return True when `node` lifts into a canonical algebraic e-graph op.

    Function/method targets are resolved through the canonical operator
    registry (``markat.ir.ops_registry``); keyword-bearing calls, non-
    Linear modules, and cost-only descriptors (``liftable=False``) stay
    opaque, exactly as before the registry existed.
    """
    if node.op == "call_module":
        # Registry-driven exact-type matching mirrors the previous
        # ``type(mod) is nn.Linear`` check: only the linear descriptor lists
        # a module target (exact nn.Linear) and only it is liftable, so the
        # accepted module set is unchanged.
        descriptor = lookup_op(node, modules)
        return descriptor is not None and descriptor.liftable
    if node.op not in ("call_function", "call_method"):
        return False
    if node.kwargs:
        # Kernel-level defaults are interchangeable with their omission for the
        # pointwise activations: ``F.relu``/``F.silu`` traced by torch.fx carry
        # ``inplace=False``. An in-place spelling is rejected because reordering
        # it across a layout op could mutate a shared buffer. Every other
        # keyword-bearing call stays opaque.
        descriptor = lookup_op(node)
        if (
            descriptor is not None
            and descriptor.name in ("relu", "silu")
            and set(node.kwargs) == {"inplace"}
            and node.kwargs["inplace"] is False
        ):
            return True
        return False
    descriptor = lookup_op(node)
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
    cost_fn: Callable[[ENode, EGraph], float],
    eg: EGraph,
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
    total = 0.0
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
        total += float(cost_fn(enode, eg))
        stack.extend(eg.find(arg) for arg in enode.args)
    return total


def _rewrite_is_cost_monotone(
    pre_cost: dict[BindingKey, float],
    post_cost: dict[BindingKey, float],
    bounds: DimBounds,
) -> bool:
    """Accept only a strict typical improvement with no sampled endpoint regression."""
    typical_key = _binding_key(bindings_from_bounds(bounds, "typical"))
    if typical_key not in pre_cost or typical_key not in post_cost:
        return False
    if post_cost[typical_key] >= pre_cost[typical_key] - 1e-9:
        return False
    for key in _sample_binding_keys(bounds):
        if key in pre_cost and key in post_cost and post_cost[key] > pre_cost[key] + 1e-9:
            return False
    return True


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


def _make_enode_cost_fn(
    cost_model: RooflineCostModel, bindings: DimBindings | None = None
):
    """Build a deterministic per-e-node work cost.

    The returned value is in *work units*: ``flops * 1e-9 + bytes * 1e-9``
    plus a small fixed per-op term. It contains no peak-FLOPs, bandwidth, or
    kernel-launch constant, so equality-saturation extraction depends only on
    the graph's deterministic FLOP and byte counts, never on a hardware speed
    assumption.
    """
    resolved = {str(name): int(value) for name, value in (bindings or {}).items()}
    # Deterministic scale for FLOPs and bytes. The absolute scale is arbitrary;
    # only the flop/byte ratio affects extraction ordering.
    work_scale = 1e-9
    op_tiebreak = 1e-5
    const_op_cost = 1e-7

    def cost_fn(enode: ENode, eg: EGraph) -> float:
        if enode.op in ("leaf", "scalar"):
            return 0.0

        # If all arguments belong to compile-time constant e-classes, this op will be
        # constant-folded away before inference, so its runtime inference cost is ~0!
        if enode.args and all(eg.classes[eg.find(a)].meta.is_const for a in enode.args):
            return const_op_cost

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
        elif enode.op in ("relu", "gelu", "silu"):
            out_n = _numel_from_shape(arg_shapes[0], bindings=resolved)
            flops = float(out_n)
            mem_bytes = 2.0 * float(out_n) * dt_bytes
        elif enode.op == "layout":
            layout = Layout.from_attrs(enode.attrs)
            if layout is None:  # pragma: no cover - canonical nodes are well formed
                return op_tiebreak
            # A layout e-node is *realised* as its reshape/permute steps, so
            # price exactly those steps at the same rate as the raw op e-nodes
            # they replace. Pricing only the step count let the monotonicity
            # gate approve a splice whose emitted chain was more expensive.
            steps = _layout_steps(layout)
            out_n = _numel_from_shape(arg_shapes[0], bindings=resolved)
            mem_bytes = len(steps) * float(out_n) * dt_bytes * 0.2
            return mem_bytes * work_scale + float(len(steps)) * op_tiebreak
        elif enode.op in ("transpose", "permute", "reshape", "contiguous"):
            out_n = _numel_from_shape(arg_shapes[0], bindings=resolved)
            flops = 0.0
            mem_bytes = float(out_n) * dt_bytes * (0.5 if enode.op == "contiguous" else 0.2)

        # Work-proportional cost plus a tiny per-op tiebreak so equality
        # saturation never inflates asymptotic FLOPs/parameters on low-rank
        # bottlenecks.
        return (flops + mem_bytes) * work_scale + op_tiebreak

    return cost_fn


def resynthesize_linear_modules(gm: fx.GraphModule) -> int:
    """Convert `matmul(x, const_W) [+ const_b]` patterns into clean `nn.Linear` leaf modules."""
    count = 0
    existing_names = {name for name, _ in gm.named_modules()}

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

    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target not in (torch.matmul, operator.matmul, torch.mm):
            continue
        if len(node.args) != 2:
            continue
        x_node, w_node = node.args[0], node.args[1]
        if not isinstance(x_node, fx.Node) or not isinstance(w_node, fx.Node):
            continue
        if x_node.meta.get("is_static_const", False) or w_node.op != "get_attr":
            continue

        w_tensor = resolve_attr(gm, str(w_node.target))
        if not isinstance(w_tensor, torch.Tensor) or w_tensor.ndim != 2:
            continue

        in_features, out_features = w_tensor.shape
        bias_tensor: torch.Tensor | None = None
        target_replace_node = node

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
                    if isinstance(b_cand, torch.Tensor) and b_cand.shape == (out_features,):
                        bias_tensor = b_cand
                        target_replace_node = user

        lin = nn.Linear(
            in_features,
            out_features,
            bias=bias_tensor is not None,
            dtype=w_tensor.dtype,
            device=w_tensor.device,
        )
        with torch.no_grad():
            lin.weight.copy_(w_tensor.t().contiguous())
            if bias_tensor is not None and lin.bias is not None:
                lin.bias.copy_(bias_tensor.contiguous())
        lin.eval()
        for p in lin.parameters():
            p.requires_grad_(False)

        mod_prefix = str(target_replace_node.meta.get("orig_module_name", "simplified_linear")).replace(".", "_")
        # A lifted ``nn.Linear`` may leave its original module attribute behind
        # after the splice. Reuse that name when the graph no longer references
        # the module or anything inside it: a safety-critical module pattern
        # (``action_head``) must keep the name the protection policy matches on.
        # The reference set must include ``get_attr`` targets under the prefix
        # (``a.weight``), otherwise overwriting ``gm.a`` would silently rebind a
        # live attribute to the rebuilt Linear's parameters.
        used_modules = {str(n.target) for n in gm.graph.nodes if n.op == "call_module"}
        used_attrs = {str(n.target) for n in gm.graph.nodes if n.op == "get_attr"}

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
            call_lin.meta.update(target_replace_node.meta)
        target_replace_node.replace_all_uses_with(call_lin)
        count += 1

    if count > 0:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return count


def run_egraph_simplification(
    gm: fx.GraphModule,
    config: AlgebraicConfig,
    hardware: HardwareProfile,
    example_inputs: tuple[Any, ...] | None = None,
    dynamic_shapes: Any | None = None,
    skip_rewrites: set[str] | None = None,
    restrict_nodes: set[fx.Node] | None = None,
    resynthesize: bool = True,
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
    """
    if not config.enable_egraph:
        return []

    # The reported rule list is data-dependent, so the bisect key uses a stable
    # synthetic rule name instead of the joined triggered-rule names.
    egraph_key = next_rewrite_key(gm, "algebraic_egraph", "egraph_saturation")
    if skip_rewrites and egraph_key in skip_rewrites:
        return []

    propagate_metadata(gm, example_inputs, dynamic_shapes=dynamic_shapes)
    modules = dict(gm.named_modules())
    eg = make_egraph()
    fx_to_cid: dict[fx.Node, int] = {}
    cid_to_leaf_fx: dict[int, fx.Node] = {}
    algebraic_nodes: set[fx.Node] = set()

    def _lift_arg(arg: Any) -> int | None:
        if isinstance(arg, fx.Node):
            return fx_to_cid.get(arg)
        if isinstance(arg, (int, float)) and not isinstance(arg, bool):
            fval = float(arg)
            return eg.add(
                ENode("scalar", (), (fval,)),
                ClassMeta(shape=(), dtype=torch.float32, is_const=True, scalar_val=fval),
            )
        return None

    # 1. Lift FX graph into E-Graph
    linear_weight_buf_idx = 0
    for node in gm.graph.nodes:
        if node.op == "output":
            continue

        shape, dtype = extract_node_shape_dtype(node)
        is_const = bool(node.meta.get("is_static_const", node.op == "get_attr"))

        if (
            not _is_algebraic_node(node, modules)
            or (restrict_nodes is not None and node not in restrict_nodes)
        ):
            scalar_val: float | None = None
            if node.op == "get_attr":
                val = resolve_attr(gm, str(node.target))
                if isinstance(val, torch.Tensor) and val.numel() == 1:
                    scalar_val = float(val.item())
            cid = eg.add(
                ENode("leaf", (), (node.name,)),
                ClassMeta(shape=shape, dtype=dtype, is_const=is_const, scalar_val=scalar_val),
            )
            fx_to_cid[node] = cid
            cid_to_leaf_fx[cid] = node
            continue

        # Algebraic node: lower to canonical E-Graph ops
        lifted_cid: int | None = None
        if node.op == "call_module":
            lin_mod = modules[str(node.target)]
            assert isinstance(lin_mod, nn.Linear)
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
                    ClassMeta(shape=tuple(wt_tensor.shape), dtype=wt_tensor.dtype, is_const=True),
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
                        ClassMeta(shape=tuple(b_tensor.shape), dtype=b_tensor.dtype, is_const=True),
                    )
                    cid_to_leaf_fx[b_cid] = b_fx
                    lifted_cid = eg.add(
                        ENode("add", (mm_cid, b_cid)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
                else:
                    lifted_cid = mm_cid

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
            elif op_name in ("relu", "gelu", "silu") and len(node.args) == 1:
                c0 = _lift_arg(node.args[0])
                if c0 is not None:
                    lifted_cid = eg.add(ENode(op_name, (c0,)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
            elif op_name in ("matmul", "mm", "bmm") and len(node.args) == 2:
                c0, c1 = _lift_arg(node.args[0]), _lift_arg(node.args[1])
                if c0 is not None and c1 is not None:
                    lifted_cid = eg.add(ENode("matmul", (c0, c1)), ClassMeta(shape=shape, dtype=dtype, is_const=is_const))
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
                if c0 is not None and all(isinstance(d, int) for d in raw_dims):
                    lifted_cid = eg.add(
                        ENode("reshape", (c0,), (tuple(int(d) for d in raw_dims),)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
                    )
            elif op_name == "contiguous" and len(node.args) == 1:
                c0 = _lift_arg(node.args[0])
                if c0 is not None:
                    lifted_cid = eg.add(
                        ENode("contiguous", (c0,)),
                        ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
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
            # Fallback to opaque leaf if arguments couldn't be lifted
            cid = eg.add(
                ENode("leaf", (), (node.name,)),
                ClassMeta(shape=shape, dtype=dtype, is_const=is_const),
            )
            fx_to_cid[node] = cid
            cid_to_leaf_fx[cid] = node
        else:
            fx_to_cid[node] = lifted_cid
            algebraic_nodes.add(node)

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

    # 3. Run Equality Saturation with interval-aware cost acceptance
    rules = build_standard_rules()
    cost_model = RooflineCostModel(hardware)
    bounds = _collect_dim_bounds(gm)
    samples = _sample_bindings(bounds)
    typical_bindings = bindings_from_bounds(bounds, "typical")
    typical_key = _binding_key(typical_bindings)

    # Extract the pre artifact once at the typical binding, then price that
    # fixed selection (not a re-extracted endpoint optimum) at every sample.
    # The sink classes are the extraction roots: only their closure is
    # materialised, and shared e-classes inside it are paid once (MKT-203).
    pre_sink_classes = [eg.find(fx_to_cid[sink]) for sink in sink_nodes]
    pre_best = eg.extract_best(
        _make_enode_cost_fn(cost_model, typical_bindings), roots=pre_sink_classes
    )
    pre_costs: dict[BindingKey, float] = {
        key: _fixed_selection_cost(
            pre_best,
            pre_sink_classes,
            _make_enode_cost_fn(cost_model, sample),
            eg,
        )
        for key, sample in samples
    }

    triggered_rules = eg.saturate(
        rules,
        max_iterations=config.egraph_max_iterations,
        node_limit=config.egraph_node_limit,
    )
    if not triggered_rules:
        # Clean up temporary buffers we added for Linear lifting
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        return []

    # The post artifact is the single typical-optimal extraction that will be
    # spliced; price exactly that selection at every sampled binding.
    post_sink_classes = [eg.find(fx_to_cid[sink]) for sink in sink_nodes]
    post_best = eg.extract_best(
        _make_enode_cost_fn(cost_model, typical_bindings), roots=post_sink_classes
    )
    post_costs: dict[BindingKey, float] = {
        key: _fixed_selection_cost(
            post_best,
            post_sink_classes,
            _make_enode_cost_fn(cost_model, sample),
            eg,
        )
        for key, sample in samples
    }

    # Splice only when the rewrite strictly improves at the typical point and
    # never regresses at a sampled declared-interval endpoint.
    if not _rewrite_is_cost_monotone(pre_costs, post_costs, bounds):
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        return []

    pre_sink_cost = pre_costs[typical_key]
    post_sink_cost = post_costs[typical_key]

    # 4. Emit extracted optimal DAG back into FX graph in guaranteed topological order
    nodes_before = len([n for n in gm.graph.nodes if n.op in ("call_function", "call_method", "call_module")])
    name_to_leaf: dict[str, fx.Node] = {n.name: n for n in gm.graph.nodes}
    emitted: dict[int, Any] = {}
    target_names: set[str] = set()

    def _topo_index_map() -> dict[fx.Node, int]:
        return {n: idx for idx, n in enumerate(gm.graph.nodes)}

    first_non_placeholder = next(
        (n for n in gm.graph.nodes if n.op != "placeholder"),
        next(iter(gm.graph.nodes)),
    )

    def _emit_class(cid: int) -> Any:
        rcid = eg.find(cid)
        if rcid in emitted:
            return emitted[rcid]

        _, enode = post_best[rcid]
        if enode.op == "leaf":
            leaf_node = name_to_leaf[enode.attrs[0]]
            emitted[rcid] = leaf_node
            return leaf_node
        if enode.op == "scalar":
            val = enode.attrs[0]
            emitted[rcid] = val
            return val

        child_vals = [_emit_class(a) for a in enode.args]
        idx_map = _topo_index_map()
        fx_deps = [v for v in child_vals if isinstance(v, fx.Node)]
        if fx_deps:
            anchor = max(fx_deps, key=lambda n: idx_map[n])
            insert_ctx = gm.graph.inserting_after(anchor)
        else:
            insert_ctx = gm.graph.inserting_before(first_non_placeholder)

        with insert_ctx:
            if enode.op == "add":
                fx_n = gm.graph.call_function(operator.add, (child_vals[0], child_vals[1]))
            elif enode.op == "sub":
                fx_n = gm.graph.call_function(operator.sub, (child_vals[0], child_vals[1]))
            elif enode.op == "mul":
                fx_n = gm.graph.call_function(operator.mul, (child_vals[0], child_vals[1]))
            elif enode.op == "div":
                fx_n = gm.graph.call_function(operator.truediv, (child_vals[0], child_vals[1]))
            elif enode.op == "neg":
                fx_n = gm.graph.call_function(operator.neg, (child_vals[0],))
            elif enode.op == "relu":
                fx_n = gm.graph.call_function(torch.relu, (child_vals[0],))
            elif enode.op == "gelu":
                fx_n = gm.graph.call_function(torch.nn.functional.gelu, (child_vals[0],))
            elif enode.op == "silu":
                fx_n = gm.graph.call_function(torch.nn.functional.silu, (child_vals[0],))
            elif enode.op == "matmul":
                fx_n = gm.graph.call_function(torch.matmul, (child_vals[0], child_vals[1]))
            elif enode.op == "transpose":
                fx_n = gm.graph.call_function(
                    torch.transpose, (child_vals[0], enode.attrs[0], enode.attrs[1])
                )
            elif enode.op == "permute":
                fx_n = gm.graph.call_function(torch.permute, (child_vals[0], enode.attrs[0]))
            elif enode.op == "reshape":
                fx_n = gm.graph.call_function(torch.reshape, (child_vals[0], enode.attrs[0]))
            elif enode.op == "flatten":
                fx_n = gm.graph.call_function(
                    torch.flatten, (child_vals[0], enode.attrs[0], enode.attrs[1])
                )
            elif enode.op == "unsqueeze":
                fx_n = gm.graph.call_function(torch.unsqueeze, (child_vals[0], enode.attrs[0]))
            elif enode.op == "squeeze":
                fx_n = gm.graph.call_function(torch.squeeze, (child_vals[0], *enode.attrs))
            elif enode.op == "unflatten":
                fx_n = gm.graph.call_function(
                    torch.unflatten, (child_vals[0], enode.attrs[0], enode.attrs[1])
                )
            elif enode.op == "contiguous":
                fx_n = gm.graph.call_method("contiguous", (child_vals[0],))
            elif enode.op == "layout":
                layout = Layout.from_attrs(enode.attrs)
                if layout is None:  # pragma: no cover - canonical nodes are well formed
                    raise RuntimeError("malformed layout e-node during extraction")
                current = child_vals[0]
                fx_n = current
                for step in _layout_steps(layout):
                    with gm.graph.inserting_after(current):
                        if step[0] == "reshape":
                            current = gm.graph.call_function(torch.reshape, (current, step[1]))
                        else:
                            current = gm.graph.call_function(torch.permute, (current, step[1]))
                    fx_n = current
            else:
                raise RuntimeError(f"Unknown ENode op during extraction: {enode.op}")

            ec_meta = eg.classes[rcid].meta
            fx_n.meta["markat_shape"] = ec_meta.shape
            fx_n.meta["markat_dtype"] = ec_meta.dtype
            fx_n.meta["is_static_const"] = ec_meta.is_const

        target_names.add(fx_n.name)
        emitted[rcid] = fx_n
        return fx_n

    for sink in sink_nodes:
        replacement = _emit_class(fx_to_cid[sink])
        if not isinstance(replacement, fx.Node):
            # Scalar constant result: wrap in tensor buffer if sink was a tensor
            buf_name = f"_eg_scalar_out_{sink.name}"
            s_shape = sink.meta.get("markat_shape") or ()
            s_dtype = sink.meta.get("markat_dtype") or torch.float32
            gm.register_buffer(buf_name, torch.full(s_shape, float(replacement), dtype=s_dtype))
            with gm.graph.inserting_before(sink):
                replacement = gm.graph.get_attr(buf_name)
        if isinstance(replacement, fx.Node):
            target_names.add(replacement.name)

        for user in list(sink.users.keys()):
            if user not in algebraic_nodes:
                if sink.op == "call_module" and isinstance(replacement, fx.Node):
                    replacement.meta["orig_module_name"] = str(sink.target)
                user.replace_input_with(sink, replacement)

    carried_lineage = tuple(
        lineage
        for lineage in (node.meta.get("markat_lineage") for node in algebraic_nodes)
        if lineage is not None
    )
    gm.graph.eliminate_dead_code()
    gm.recompile()

    # Fold constant subtrees materialized by e-graph re-association/merging (e.g., W + A @ B)
    from markat.passes.folding import fold_constants

    fold_constants(gm)
    if resynthesize:
        resynthesize_linear_modules(gm)
    _cleanup_unused_submodules_and_buffers(gm)
    gm.graph.lint()
    gm.recompile()
    propagate_metadata(gm, example_inputs, dynamic_shapes=dynamic_shapes)

    nodes_after = len([n for n in gm.graph.nodes if n.op in ("call_function", "call_method", "call_module")])
    return [
        RewriteEvent(
            phase="algebraic_egraph",
            rule_name="+".join(triggered_rules[:5]),
            description=(
                f"Equality saturation applied {len(triggered_rules)} rule(s) "
                f"({', '.join(triggered_rules)}), reducing subgraph cost "
                f"{pre_sink_cost * 1e3:.3f} us -> {post_sink_cost * 1e3:.3f} us"
            ),
            nodes_before=nodes_before,
            nodes_after=nodes_after,
            rewrite_id=egraph_key,
            target_nodes=tuple(sorted(target_names)),
            carried_lineage=carried_lineage,
        )
    ]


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
