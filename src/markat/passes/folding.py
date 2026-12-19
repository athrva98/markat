# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Compile-time constant folding and Conv/Linear + BatchNorm / LayerNorm affine folding."""

from __future__ import annotations

import copy
import fnmatch
import math
import operator
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import (
    fuse_conv_bn_eval,
    fuse_conv_bn_weights,
    fuse_linear_bn_eval,
    fuse_linear_bn_weights,
)

from markat.config import warn_legacy_pass_deprecated
from markat.diagnostics.provenance import next_rewrite_key
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.frontend.metadata import resolve_attr
from markat.ir.op_index import OpTypeIndex
from markat.report import RewriteEvent


def _is_protected_target(name: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    from markat.quantization.planner import is_protected_module

    return is_protected_module(name, patterns)

_AFFINE_MUL_TARGETS = frozenset({operator.mul, torch.mul})
_AFFINE_ADD_TARGETS = frozenset({operator.add, torch.add})
_CONV_OR_LINEAR_TYPES = (
    nn.Linear,
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose2d,
)
_ATEN_LINEAR = getattr(getattr(torch.ops.aten, "linear", None), "default", None)
_ATEN_CONV1D = getattr(getattr(torch.ops.aten, "conv1d", None), "default", None)
_ATEN_CONV2D = getattr(getattr(torch.ops.aten, "conv2d", None), "default", None)
_ATEN_CONV3D = getattr(getattr(torch.ops.aten, "conv3d", None), "default", None)
_ATEN_BATCH_NORM = getattr(getattr(torch.ops.aten, "batch_norm", None), "default", None)
_ATEN_LAYER_NORM = getattr(getattr(torch.ops.aten, "layer_norm", None), "default", None)

_FUNC_LINEAR_TARGETS = frozenset(t for t in (F.linear, _ATEN_LINEAR) if t is not None)
_EINSUM_TARGETS = frozenset(
    t for t in (torch.einsum, getattr(torch.functional, "einsum", None)) if t is not None
)
_MAX_PRECONTRACT_ELEMS = 16_777_216
_FUNC_CONV_TARGETS = frozenset(
    t
    for t in (F.conv1d, F.conv2d, F.conv3d, _ATEN_CONV1D, _ATEN_CONV2D, _ATEN_CONV3D)
    if t is not None
)
_FUNC_LAYER_NORM_TARGETS = frozenset(
    t for t in (F.layer_norm, _ATEN_LAYER_NORM) if t is not None
)

#: ``fold_constants`` exclusions, shared verbatim by the folder and its
#: MKT-1358 gate predicate so the two can never drift apart.
_FOLD_IMPURE_TARGETS = frozenset(
    {
        torch.rand,
        torch.randn,
        torch.randint,
        torch.empty,
        torch.bernoulli,
        torch.normal,
    }
)
_FOLD_IMPURE_NAMES = frozenset(
    {"rand", "randn", "randint", "empty", "bernoulli", "normal", "normal_", "uniform_"}
)


def _fold_target_is_impure(target: Any) -> bool:
    """The folder's impure test, in its original short-circuit order."""
    tname = getattr(target, "__name__", str(target))
    return (
        target in _FOLD_IMPURE_TARGETS
        or tname in _FOLD_IMPURE_NAMES
        or tname.endswith("_")
    )


def fold_constants_has_candidates(
    index: OpTypeIndex,
    seed_nodes: Collection[Any] | None = None,
) -> bool:
    """True when ``fold_constants`` could fold any node (MKT-1358).

    Exact candidate definition (the folder's single in-order pass): a
    ``call_function``/``call_method``/``call_module`` node that is not
    impure (``_fold_target_is_impure``), whose ``all_input_nodes`` are all
    already in the compile-time environment when reached, whose execution
    succeeds, and whose result is a tensor/int/float/bool.  The environment
    admits only ``get_attr`` nodes (when ``resolve_attr`` succeeds) and
    previously folded calls; placeholders/outputs never enter it.

    Absence proof: suppose a scan is skipped (this returns ``False``) yet
    the folder would fold something, and take the earliest folded call in
    iteration order.  Its inputs were all in the environment before it;
    by earliness none of those inputs is a folded call, so every input is
    a resolved ``get_attr`` -- hence an earlier seed in the
    snapshot, including the vacuous case of a call with no node inputs at
    all (literal-only ops such as ``operator.mul(2, 3)`` and zero-input
    factories such as ``torch.full(...)``).  The impure test is the
    folder's own, so this predicate returns ``True`` at that node --
    contradiction.  With no folded node the folder returns ``[]`` before
    any graph mutation, and it evaluates no call at all (evaluation is
    reachable only past the all-inputs-in-environment check), so skipping
    it is behavior-identical, side effects included.

    Over-approximations kept deliberately (each only makes the scan run):
    every ``get_attr`` seeds regardless of resolvability, execution
    success and result type are not predicted, a ``call_module`` target is
    not resolved, and an untrusted index answers ``True`` outright.  The
    scan therefore still runs whenever a constant-rooted chain *might*
    exist -- a pure op over placeholder-derived inputs alone (the common
    no-fold graph) is what gets skipped, which op-type presence could
    never prove.
    """
    if index.untrusted:
        return True
    seeds: set[Any] = set(seed_nodes) if seed_nodes else set()
    for node, op, target, inputs in index.node_structure:
        if op == "get_attr":
            seeds.add(node)
            continue
        if op not in ("call_function", "call_method", "call_module"):
            continue
        if _fold_target_is_impure(target):
            continue
        if target in _EINSUM_TARGETS:
            static_count = sum(1 for inp in inputs if inp in seeds)
            if static_count >= 2 or (
                static_count >= 1
                and any(
                    inp.op == "call_function" and inp.target in _EINSUM_TARGETS
                    for inp in inputs
                )
            ):
                return True
        if all(inp in seeds for inp in inputs):
            return True
    return False


def _parse_einsum_call(node: fx.Node) -> tuple[str, list[fx.Node]] | None:
    """Extract ``(equation, operand_nodes)`` from an explicit ``torch.einsum`` call."""
    if node.op != "call_function" or node.target not in _EINSUM_TARGETS or node.kwargs:
        return None
    if len(node.args) < 2:
        return None
    eq = node.args[0]
    if not isinstance(eq, str) or "->" not in eq or "..." in eq:
        return None
    if len(node.args) == 2 and isinstance(node.args[1], (list, tuple)):
        operands = list(node.args[1])
    else:
        operands = list(node.args[1:])
    if len(operands) < 2 or not all(isinstance(op, fx.Node) for op in operands):
        return None
    lhs, rhs = eq.split("->", 1)
    in_terms = lhs.split(",")
    if len(in_terms) != len(operands):
        return None
    if not all(term.isascii() and term.isalpha() for term in in_terms):
        return None
    if rhs and not (rhs.isascii() and rhs.isalpha()):
        return None
    if not set(rhs).issubset("".join(in_terms)):
        return None
    return eq, operands


def _concrete_node_shape(node: fx.Node, env: dict[fx.Node, Any]) -> tuple[int, ...] | None:
    """Concrete non-negative integer shape of ``node``, or ``None`` if unknown."""
    if node in env and isinstance(env[node], torch.Tensor):
        return tuple(int(d) for d in env[node].shape)
    shape = node.meta.get("markat_shape")
    if shape is None:
        tmeta = node.meta.get("tensor_meta")
        shape = getattr(tmeta, "shape", None) if tmeta is not None else None
    if not isinstance(shape, (tuple, list)):
        return None
    out: list[int] = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            return None
        out.append(dim)
    return tuple(out)


def _einsum_dim_sizes(
    in_terms: Sequence[str],
    shapes: Sequence[tuple[int, ...]],
) -> dict[str, int] | None:
    """Validate term ranks and return consistent ``label -> extent`` mapping."""
    dims: dict[str, int] = {}
    for term, shape in zip(in_terms, shapes):
        if len(term) != len(shape):
            return None
        for ch, extent in zip(term, shape):
            prev = dims.get(ch)
            if prev is not None and prev != extent:
                return None
            dims[ch] = extent
    return dims


def _estimate_einsum_macs(
    in_terms: Sequence[str],
    out_term: str,
    dim_sizes: dict[str, int],
) -> int:
    """Minimum pairwise contraction MAC estimate for an explicit einsum."""
    out_set = set(out_term)

    def _min_rec(terms: tuple[frozenset[str], ...]) -> int:
        if len(terms) <= 1:
            return 0
        if len(terms) == 2:
            return math.prod(dim_sizes[ch] for ch in (terms[0] | terms[1]))
        best: int | None = None
        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                union_ij = terms[i] | terms[j]
                step_cost = math.prod(dim_sizes[ch] for ch in union_ij)
                needed = set(out_set)
                for k, other in enumerate(terms):
                    if k != i and k != j:
                        needed |= other
                res = frozenset(union_ij & needed)
                rest = tuple(r for k, r in enumerate(terms) if k not in (i, j)) + (res,)
                total = step_cost + _min_rec(rest)
                if best is None or total < best:
                    best = total
        return 0 if best is None else best

    if len(in_terms) <= 6:
        return _min_rec(tuple(frozenset(t) for t in in_terms))

    remaining = [set(term) for term in in_terms]
    total_macs = 0
    while len(remaining) > 1:
        best_cost: int | None = None
        best_pair = (0, 1)
        best_result: set[str] = set()
        for i in range(len(remaining)):
            for j in range(i + 1, len(remaining)):
                union_ij = remaining[i] | remaining[j]
                cost = math.prod(dim_sizes[ch] for ch in union_ij)
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
                    needed = set(out_set)
                    for k, other in enumerate(remaining):
                        if k != i and k != j:
                            needed |= other
                    best_result = union_ij & needed
        assert best_cost is not None
        total_macs += best_cost
        i, j = best_pair
        remaining = [r for k, r in enumerate(remaining) if k not in (i, j)]
        remaining.append(best_result)
    return total_macs


def _einsum_scope_is_protected(
    node: fx.Node,
    operands: Sequence[fx.Node],
    patterns: Sequence[str],
) -> bool:
    """Whether ``node`` or any static ``get_attr`` operand matches ``patterns``."""
    if not patterns:
        return False
    candidates: list[str] = []
    for op in operands:
        if op.op == "get_attr":
            candidates.append(str(op.target))
    stack = node.meta.get("nn_module_stack")
    if isinstance(stack, dict):
        for entry in stack.values():
            if isinstance(entry, (tuple, list)) and entry:
                candidates.append(str(entry[0]))
    for cand in candidates:
        for pat in patterns:
            if fnmatch.fnmatch(cand, pat) or pat in cand:
                return True
    return False


def _alloc_einsum_labels(used: set[str], count: int) -> list[str] | None:
    """Allocate ``count`` fresh single-character einsum labels not in ``used``."""
    pool = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    fresh = [ch for ch in pool if ch not in used]
    if len(fresh) < count:
        return None
    return fresh[:count]


def _compose_einsum_chain(
    inner_in: list[str],
    inner_out: str,
    outer_in: list[str],
    outer_out: str,
    inner_pos: int,
) -> tuple[list[str], str] | None:
    """Inline ``inner`` into ``outer`` at ``inner_pos`` with alpha-renaming."""
    if len(inner_out) != len(outer_in[inner_pos]):
        return None
    used = set(outer_out)
    for t in outer_in:
        used |= set(t)
    rename: dict[str, str] = {}
    for ch_in, ch_out in zip(inner_out, outer_in[inner_pos]):
        prev = rename.get(ch_in)
        if prev is not None and prev != ch_out:
            return None
        rename[ch_in] = ch_out
    internal = [ch for t in inner_in for ch in t if ch not in rename]
    unique_internal = list(dict.fromkeys(internal))
    fresh = _alloc_einsum_labels(used | set(rename.values()), len(unique_internal))
    if fresh is None:
        return None
    for ch, new_ch in zip(unique_internal, fresh):
        rename[ch] = new_ch
    inlined_terms = ["".join(rename[ch] for ch in t) for t in inner_in]
    composed_in = outer_in[:inner_pos] + inlined_terms + outer_in[inner_pos + 1 :]
    return composed_in, outer_out


def _try_precontract_operands(
    gm: fx.GraphModule,
    node: fx.Node,
    in_terms: list[str],
    out_term: str,
    operands: list[fx.Node],
    env: dict[fx.Node, Any],
    before_macs: int,
    buf_idx: int,
    protected_module_patterns: Sequence[str],
) -> tuple[bool, int, str | None]:
    """Pre-contract 2+ static ``get_attr`` operands if strictly fewer runtime FLOPs."""
    if _einsum_scope_is_protected(node, operands, protected_module_patterns):
        return False, buf_idx, None
    static_indices = [
        i
        for i, op in enumerate(operands)
        if op.op == "get_attr"
        and op in env
        and isinstance(env[op], torch.Tensor)
        and not env[op].is_meta
    ]
    dyn_indices = [i for i in range(len(operands)) if i not in static_indices]
    if len(static_indices) < 2 or not dyn_indices:
        return False, buf_idx, None

    static_tensors = [env[operands[i]] for i in static_indices]
    ref = static_tensors[0]
    if any(t.dtype != ref.dtype or t.device != ref.device for t in static_tensors[1:]):
        return False, buf_idx, None
    if ref.dtype.is_floating_point or ref.dtype.is_complex:
        if any(not bool(torch.isfinite(t).all()) for t in static_tensors):
            return False, buf_idx, None

    shapes = [_concrete_node_shape(op, env) for op in operands]
    if any(s is None for s in shapes):
        return False, buf_idx, None
    dim_sizes = _einsum_dim_sizes(in_terms, [s for s in shapes if s is not None])
    if dim_sizes is None:
        return False, buf_idx, None

    needed_by_dyn_or_out = set(out_term)
    for j in dyn_indices:
        needed_by_dyn_or_out |= set(in_terms[j])
    kept_labels: list[str] = []
    for i in static_indices:
        for ch in in_terms[i]:
            if ch in needed_by_dyn_or_out and ch not in kept_labels:
                kept_labels.append(ch)

    if math.prod(dim_sizes[ch] for ch in kept_labels) > _MAX_PRECONTRACT_ELEMS:
        return False, buf_idx, None

    kept_term = "".join(kept_labels)
    sub_eq = f"{','.join(in_terms[i] for i in static_indices)}->{kept_term}"
    new_in_terms = [in_terms[j] for j in dyn_indices] + [kept_term]
    new_eq = f"{','.join(new_in_terms)}->{out_term}"
    after_macs = _estimate_einsum_macs(new_in_terms, out_term, dim_sizes)
    if after_macs >= before_macs:
        return False, buf_idx, None

    try:
        with torch.no_grad():
            pre_val = torch.einsum(sub_eq, *static_tensors)
    except Exception:
        return False, buf_idx, None
    if not isinstance(pre_val, torch.Tensor):
        return False, buf_idx, None
    if (pre_val.dtype.is_floating_point or pre_val.dtype.is_complex) and not bool(
        torch.isfinite(pre_val).all()
    ):
        return False, buf_idx, None

    while hasattr(gm, f"_einsum_pre_{buf_idx}"):
        buf_idx += 1
    bname = f"_einsum_pre_{buf_idx}"
    buf_idx += 1
    gm.register_buffer(bname, pre_val.detach().clone().contiguous())
    with gm.graph.inserting_before(node):
        attr_node = gm.graph.get_attr(bname)
        attr_node.meta["markat_shape"] = tuple(pre_val.shape)
        attr_node.meta["markat_dtype"] = pre_val.dtype
        attr_node.meta["is_static_const"] = True
    node.args = (new_eq, *[operands[j] for j in dyn_indices], attr_node)
    return True, buf_idx, attr_node.name


def _precontract_static_einsum(
    gm: fx.GraphModule,
    env: dict[fx.Node, Any],
    skip_rewrites: set[str] | None = None,
    protected_module_patterns: Sequence[str] = (),
) -> list[RewriteEvent]:
    """Pre-contract static ``get_attr`` operands in linear ``einsum`` chains (MKT-1709)."""
    key = next_rewrite_key(gm, "constant_folding", "precontract_static_einsum")
    if skip_rewrites and key in skip_rewrites:
        return []

    buf_idx = 0
    replaced_targets: list[str] = []
    for node in list(gm.graph.nodes):
        parsed = _parse_einsum_call(node)
        if parsed is None:
            continue
        eq, operands = parsed
        lhs, out_term = eq.split("->", 1)
        in_terms = lhs.split(",")
        # First try inlining a single-user producer einsum into this einsum.
        inlined = False
        for pos, op in enumerate(operands):
            if len(op.users) != 1:
                continue
            inner_parsed = _parse_einsum_call(op)
            if inner_parsed is None:
                continue
            if _einsum_scope_is_protected(op, inner_parsed[1], protected_module_patterns):
                continue
            inner_eq, inner_ops = inner_parsed
            inner_lhs, inner_out = inner_eq.split("->", 1)
            inner_terms = inner_lhs.split(",")
            inner_shapes = [_concrete_node_shape(iop, env) for iop in inner_ops]
            if any(s is None for s in inner_shapes):
                continue
            inner_dims = _einsum_dim_sizes(inner_terms, [s for s in inner_shapes if s is not None])
            if inner_dims is None:
                continue
            inner_macs = _estimate_einsum_macs(inner_terms, inner_out, inner_dims)
            inferred_inner_shape = tuple(inner_dims[ch] for ch in inner_out)
            outer_shapes: list[tuple[int, ...] | None] = [
                inferred_inner_shape if idx == pos else _concrete_node_shape(oop, env)
                for idx, oop in enumerate(operands)
            ]
            if any(s is None for s in outer_shapes):
                continue
            outer_dims = _einsum_dim_sizes(in_terms, [s for s in outer_shapes if s is not None])
            if outer_dims is None:
                continue
            outer_macs = _estimate_einsum_macs(in_terms, out_term, outer_dims)
            composed = _compose_einsum_chain(inner_terms, inner_out, in_terms, out_term, pos)
            if composed is None:
                continue
            comp_in, comp_out = composed
            comp_ops = operands[:pos] + inner_ops + operands[pos + 1 :]
            ok, buf_idx, bname = _try_precontract_operands(
                gm,
                node,
                comp_in,
                comp_out,
                comp_ops,
                env,
                outer_macs + inner_macs,
                buf_idx,
                protected_module_patterns,
            )
            if ok and bname is not None:
                replaced_targets.append(bname)
                inlined = True
                break
        if inlined:
            continue

        shapes = [_concrete_node_shape(op, env) for op in operands]
        if any(s is None for s in shapes):
            continue
        dim_sizes = _einsum_dim_sizes(in_terms, [s for s in shapes if s is not None])
        if dim_sizes is None:
            continue
        outer_macs = _estimate_einsum_macs(in_terms, out_term, dim_sizes)

        ok, buf_idx, bname = _try_precontract_operands(
            gm,
            node,
            in_terms,
            out_term,
            operands,
            env,
            outer_macs,
            buf_idx,
            protected_module_patterns,
        )
        if ok and bname is not None:
            replaced_targets.append(bname)

    if not replaced_targets:
        return []
    gm.graph.eliminate_dead_code()
    _cleanup_unused_submodules_and_buffers(gm)
    gm.recompile()
    return [
        RewriteEvent(
            phase="constant_folding",
            rule_name="precontract_static_einsum",
            description=f"Pre-contracted {len(replaced_targets)} static einsum factor(s)",
            rewrite_id=key,
            target_nodes=tuple(replaced_targets),
        )
    ]


def fold_constants(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    seed_env: Mapping[fx.Node, Any] | None = None,
    protected_module_patterns: Sequence[str] = (),
) -> list[RewriteEvent]:
    """Evaluate all pure static subgraphs (depending only on parameters/buffers/literals) at compile time."""
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())
    env: dict[fx.Node, Any] = dict(seed_env) if seed_env else {}
    folded_nodes: list[fx.Node] = []

    for node in list(gm.graph.nodes):
        if node.op == "placeholder" or node.op == "output":
            continue
        if node.op == "get_attr":
            try:
                env[node] = resolve_attr(gm, str(node.target))
            except Exception:
                pass
            continue

        if _fold_target_is_impure(node.target):
            continue

        # Check if every Node dependency is already evaluated as a compile-time constant
        in_nodes = node.all_input_nodes
        if not all(n in env for n in in_nodes):
            continue

        # Evaluate node under torch.no_grad()
        try:
            args = fx.map_arg(node.args, lambda n: env[n])
            kwargs = fx.map_arg(node.kwargs, lambda n: env[n])
            with torch.no_grad():
                if node.op == "call_function":
                    val = node.target(*args, **kwargs)
                elif node.op == "call_method":
                    self_obj = args[0]
                    val = getattr(self_obj, str(node.target))(*args[1:], **kwargs)
                elif node.op == "call_module":
                    submod = modules[str(node.target)]
                    val = submod(*args, **kwargs)
                else:
                    continue
            if isinstance(val, (torch.Tensor, int, float, bool)):
                env[node] = val
                folded_nodes.append(node)
        except Exception:
            continue

    if not folded_nodes:
        return _precontract_static_einsum(
            gm, env, skip_rewrites=skip_rewrites, protected_module_patterns=protected_module_patterns
        )

    key = next_rewrite_key(gm, "constant_folding", "compile_time_const_eval")
    if skip_rewrites and key in skip_rewrites:
        return _precontract_static_einsum(
            gm, env, skip_rewrites=skip_rewrites, protected_module_patterns=protected_module_patterns
        )

    # Replace maximal folded nodes (those consumed by non-folded nodes) with registered buffers
    folded_set = set(folded_nodes)
    buf_idx = 0
    replaced_count = 0
    target_names: list[str] = []
    carried: list[Any] = []
    for node in folded_nodes:
        if not any(u not in folded_set for u in node.users):
            continue
        lineage_raw = node.meta.get("markat_lineage")
        if lineage_raw is not None:
            carried.append(lineage_raw)
        val = env[node]
        if isinstance(val, torch.Tensor):
            while hasattr(gm, f"_folded_const_{buf_idx}"):
                buf_idx += 1
            bname = f"_folded_const_{buf_idx}"
            buf_idx += 1
            gm.register_buffer(bname, val.detach().clone().contiguous())
            with gm.graph.inserting_before(node):
                attr_node = gm.graph.get_attr(bname)
                attr_node.meta["markat_shape"] = tuple(val.shape)
                attr_node.meta["markat_dtype"] = val.dtype
                attr_node.meta["is_static_const"] = True
            target_names.append(attr_node.name)
            for user in list(node.users.keys()):
                if user not in folded_set:
                    user.replace_input_with(node, attr_node)
            replaced_count += 1
        else:
            for user in list(node.users.keys()):
                if user not in folded_set:
                    user.replace_input_with(node, val)
            replaced_count += 1

    if replaced_count > 0:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        events.append(
            RewriteEvent(
                phase="constant_folding",
                rule_name="compile_time_const_eval",
                description=f"Folded {len(folded_nodes)} static op(s) into {replaced_count} precomputed buffer(s)",
                rewrite_id=key,
                target_nodes=tuple(target_names),
                carried_lineage=tuple(carried),
            )
        )
        for node in list(gm.graph.nodes):
            if node.op == "get_attr" and node not in env:
                try:
                    env[node] = resolve_attr(gm, str(node.target))
                except Exception:
                    pass
    events.extend(
        _precontract_static_einsum(
            gm, env, skip_rewrites=skip_rewrites, protected_module_patterns=protected_module_patterns
        )
    )
    return events


def _set_submodule(gm: fx.GraphModule, target: str, new_mod: nn.Module) -> None:
    parts = target.split(".")
    parent: nn.Module = gm
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _module_call_count(gm: fx.GraphModule, target: str) -> int:
    """Number of ``call_module`` nodes that invoke ``target``."""
    return sum(
        1 for node in gm.graph.nodes if node.op == "call_module" and str(node.target) == target
    )


def _module_is_observed(gm: fx.GraphModule, target: str) -> bool:
    """Whether any ``get_attr`` reads ``target`` itself or one of its parameters/buffers."""
    prefix = f"{target}."
    return any(
        node.op == "get_attr"
        and (str(node.target) == target or str(node.target).startswith(prefix))
        for node in gm.graph.nodes
    )


def _can_mutate_module(gm: fx.GraphModule, target: str) -> bool:
    """A module may be folded in place only with one call site and no ``get_attr`` readers."""
    return _module_call_count(gm, target) == 1 and not _module_is_observed(gm, target)


def _is_meta_module(mod: nn.Module) -> bool:
    """Whether every parameter and buffer of ``mod`` lives on the meta device.

    Meta modules carry shape and dtype but no storage. An analytic fold cannot
    read the weights: ``copy_`` on meta tensors is a metadata-only no-op, so
    folding would drop the norm node while the conv weight stays un-folded —
    wrong numerics once the module is materialized (e.g. by the mmap/CoW
    weight store). Folds are therefore refused on meta modules and stay
    available after the module loads real storage.
    """
    tensors = [*mod.parameters(recurse=False), *mod.buffers(recurse=False)]
    return bool(tensors) and all(t.is_meta for t in tensors)


def _install_folded_module(
    gm: fx.GraphModule, modules: dict[str, nn.Module], target: str, new_mod: nn.Module
) -> None:
    """Install a folded module in eval/no-grad mode and refresh the module index."""
    new_mod.eval()
    for param in new_mod.parameters():
        param.requires_grad_(False)
    _set_submodule(gm, target, new_mod)
    modules[target] = new_mod


def _spatial_rank(mod: nn.Module) -> int:
    if isinstance(mod, nn.Conv1d):
        return 1
    if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
        return 2
    if isinstance(mod, nn.Conv3d):
        return 3
    raise TypeError(f"Unsupported affine-folding target {type(mod).__name__}")  # pragma: no cover - callers filter


def _out_channels(mod: nn.Module) -> int:
    if isinstance(mod, nn.Linear):
        return mod.out_features
    return mod.out_channels


def _static_tensor(gm: fx.GraphModule, node: Any) -> torch.Tensor | None:
    """Resolve a static tensor operand, refusing anything not provably a registered constant."""
    if not isinstance(node, fx.Node) or node.op != "get_attr":
        return None
    try:
        value = resolve_attr(gm, str(node.target))
    except Exception:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach()
    return None


def _other_operand(node: fx.Node, expected: fx.Node) -> fx.Node | None:
    """Return the non-``expected`` operand of a two-operand call, or ``None``."""
    if node.op not in ("call_function", "call_method") or len(node.args) != 2 or node.kwargs:
        return None
    lhs, rhs = node.args
    if lhs is expected and isinstance(rhs, fx.Node):
        return rhs
    if rhs is expected and isinstance(lhs, fx.Node):
        return lhs
    return None


def _scalar_operand(node: fx.Node, expected: fx.Node) -> float | None:
    """Return a finite Python float/int scalar operand paired with ``expected``, else ``None``."""
    if node.op not in ("call_function", "call_method") or len(node.args) != 2 or node.kwargs:
        return None
    lhs, rhs = node.args
    if lhs is expected:
        other = rhs
    elif rhs is expected:
        other = lhs
    else:
        return None
    if isinstance(other, bool) or not isinstance(other, (int, float)):
        return None
    val = float(other)
    if not math.isfinite(val):
        return None
    return val


def _is_affine_op(node: fx.Node, targets: frozenset[Any], method: str) -> bool:
    if node.op == "call_function":
        return node.target in targets
    return node.op == "call_method" and node.target == method


def _normalize_per_channel(
    tensor: torch.Tensor, mod: nn.Module, out_rank: int | None = None
) -> torch.Tensor | None:
    """Return a flat ``(out_channels,)`` per-channel view, or ``None`` if the broadcast is ambiguous.

    Linear outputs are ``[..., out_features]``, so ``(out_features,)`` and ``(1, out_features)``
    broadcast over the feature axis exactly. Convolution outputs are channels-first, so a
    per-channel constant must be ``(out_channels, 1, ...)``. A plain ``(out_channels,)``
    tensor is *not* accepted for a convolution: PyTorch would broadcast it over the trailing
    spatial axis, which is not a per-channel affine and cannot be folded into the weights.

    Leading-singleton forms broadcast identically to the canonical shapes and are folded
    too: ``(1, C, 1, ...)`` for a convolution, whose output rank is fixed by the module
    type, and ``(1, 1, O)`` for a Linear whose propagated output rank is exactly 3. The
    Linear form needs that rank: broadcast against a 2-D output would grow the rank to
    ``(1, N, O)``, so without shape metadata the form stays refused as ambiguous.
    """
    out_channels = _out_channels(mod)
    if isinstance(mod, nn.Linear):
        if tensor.shape == (out_channels,):
            return tensor
        if tensor.dim() == 2 and tensor.shape == (1, out_channels):
            return tensor.reshape(out_channels)
        if out_rank == 3 and tensor.shape == (1, 1, out_channels):
            return tensor.reshape(out_channels)
        return None
    rank = _spatial_rank(mod)
    if tensor.dim() == rank + 1:
        if tensor.shape[0] != out_channels or any(dim != 1 for dim in tensor.shape[1:]):
            return None
        return tensor.reshape(out_channels)
    # One extra leading axis: ``(1, C, 1, ...)`` right-aligns against the fixed
    # output rank exactly like the canonical ``(C, 1, ...)`` form.
    if tensor.dim() == rank + 2 and tensor.shape == (1, out_channels) + (1,) * rank:
        return tensor.reshape(out_channels)
    return None


def _per_channel_scale_view(scale: torch.Tensor, mod: nn.Module) -> torch.Tensor:
    """Shape a flat per-channel scale to broadcast against ``mod.weight``."""
    if isinstance(mod, nn.Linear):
        return scale.unsqueeze(1)
    rank = _spatial_rank(mod)
    if isinstance(mod, nn.ConvTranspose2d):
        # ConvTranspose weights are [in, out // groups, kH, kW].
        return scale.reshape(1, mod.weight.shape[1], *([1] * rank))
    return scale.reshape(mod.out_channels, *([1] * (rank + 1)))


def _apply_per_channel_scale(weight: torch.Tensor, scale: torch.Tensor, mod: nn.Module) -> torch.Tensor:
    """Multiply a Conv/Linear weight by a flat per-output-channel scale."""
    if isinstance(mod, nn.ConvTranspose2d) and mod.groups > 1:
        # Grouping splits the *input* channel axis; each group's weights live in
        # a different input-channel block but share the ``out // groups`` axis.
        # Expose the group axis from the input channels before broadcasting.
        per_group = mod.out_channels // mod.groups
        in_per_group = weight.shape[0] // mod.groups
        rank = _spatial_rank(mod)
        grouped = weight.reshape(mod.groups, in_per_group, per_group, *weight.shape[2:])
        view = scale.reshape(mod.groups, 1, per_group, *([1] * rank))
        return (grouped * view).reshape_as(weight)
    return weight * _per_channel_scale_view(scale, mod)


def _fold_transposed_conv_bn(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    conv_node: fx.Node,
    bn_node: fx.Node,
    conv: nn.ConvTranspose2d,
    bn: nn.BatchNorm2d,
    skip_rewrites: set[str] | None = None,
) -> RewriteEvent | None:
    """Fold ``BatchNorm2d`` into a ``ConvTranspose2d`` weight/bias analytically.

    ``BN(conv(x)) = scale * conv(x) + beta - scale * running_mean`` with
    ``scale = gamma / sqrt(running_var + eps)``. Since ``ConvTranspose2d`` stores
    weights as ``[in, out // groups, kH, kW]``, the scale broadcasts on axis 1.
    """
    if _is_meta_module(conv) or _is_meta_module(bn):
        return None
    if not _can_mutate_module(gm, str(conv_node.target)):
        return None
    if conv.training or bn.training:
        return None
    if bn.running_mean is None or bn.running_var is None:
        return None
    if bn.num_features != conv.out_channels:
        return None
    key = next_rewrite_key(gm, "affine_folding", "conv_transpose_bn_fusion")
    if skip_rewrites and key in skip_rewrites:
        return None
    lineage_raw = bn_node.meta.get("markat_lineage")
    carried = (lineage_raw,) if lineage_raw is not None else ()

    weight = conv.weight.detach()
    if bn.affine:
        gamma = bn.weight.detach()
        beta = bn.bias.detach()
        if gamma.dtype != weight.dtype or beta.dtype != weight.dtype:
            return None
        if gamma.device != weight.device or beta.device != weight.device:
            return None
    else:
        gamma = torch.ones(conv.out_channels, dtype=weight.dtype, device=weight.device)
        beta = torch.zeros(conv.out_channels, dtype=weight.dtype, device=weight.device)
    running_mean = bn.running_mean.detach()
    running_var = bn.running_var.detach()
    if running_mean.dtype != weight.dtype or running_var.dtype != weight.dtype:
        return None
    if running_mean.device != weight.device or running_var.device != weight.device:
        return None

    scale = gamma / torch.sqrt(running_var + bn.eps)
    if conv.groups == 1:
        new_weight = weight * scale.reshape(1, conv.out_channels, 1, 1)
    else:
        # Grouping splits the input-channel axis; each group's weights share the
        # ``out // groups`` axis, so expose the group axis from the input channels.
        per_group = conv.out_channels // conv.groups
        in_per_group = weight.shape[0] // conv.groups
        grouped = weight.reshape(conv.groups, in_per_group, per_group, *weight.shape[2:])
        new_weight = (grouped * scale.reshape(conv.groups, 1, per_group, 1, 1)).reshape_as(weight)
    base_bias = (
        conv.bias.detach()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=weight.dtype, device=weight.device)
    )
    new_bias = (base_bias - running_mean) * scale + beta

    fused = copy.deepcopy(conv)
    with torch.no_grad():
        fused.weight.copy_(new_weight)
        if fused.bias is None:
            fused.bias = nn.Parameter(new_bias.clone())
        else:
            fused.bias.copy_(new_bias)
    _install_folded_module(gm, modules, str(conv_node.target), fused)
    bn_node.replace_all_uses_with(conv_node)
    return RewriteEvent(
        phase="affine_folding",
        rule_name="conv_transpose_bn_fusion",
        description=(
            f"Folded {bn_node.target} ({type(bn).__name__}) into "
            f"{conv_node.target} ({type(conv).__name__})"
        ),
        rewrite_id=key,
        target_nodes=(conv_node.name,),
        carried_lineage=carried,
    )


def _fold_per_channel_scale(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    producer: fx.Node,
    mul_node: fx.Node,
    scale_operand: fx.Node | float,
    skip_rewrites: set[str] | None = None,
) -> RewriteEvent | None:
    """Fold a trailing static per-channel or scalar ``mul`` into Conv/Linear."""
    if not _can_mutate_module(gm, str(producer.target)):
        return None
    mod = modules[str(producer.target)]
    if _is_meta_module(mod):
        return None
    weight = mod.weight.detach()
    if isinstance(scale_operand, float):
        if not weight.is_floating_point():
            return None
        scale_flat: torch.Tensor | float = scale_operand
    else:
        scale = _static_tensor(gm, scale_operand)
        if scale is None:
            return None
        out_shape = producer.meta.get("markat_shape")
        out_rank = len(out_shape) if out_shape is not None else None
        scale_flat_t = _normalize_per_channel(scale, mod, out_rank)
        if scale_flat_t is None:
            return None
        if scale_flat_t.dtype != weight.dtype or scale_flat_t.device != weight.device:
            return None
        scale_flat = scale_flat_t

    key = next_rewrite_key(gm, "affine_folding", "per_channel_scale_fold")
    if skip_rewrites and key in skip_rewrites:
        return None
    lineage_raw = mul_node.meta.get("markat_lineage")
    carried = (lineage_raw,) if lineage_raw is not None else ()

    if isinstance(scale_flat, float):
        new_weight = weight * scale_flat
    else:
        new_weight = _apply_per_channel_scale(weight, scale_flat, mod)
    folded = copy.deepcopy(mod)
    with torch.no_grad():
        folded.weight.copy_(new_weight)
        if folded.bias is not None:
            folded.bias.copy_(mod.bias.detach() * scale_flat)
    _install_folded_module(gm, modules, str(producer.target), folded)

    mul_node.replace_all_uses_with(producer)
    gm.graph.erase_node(mul_node)
    return RewriteEvent(
        phase="affine_folding",
        rule_name="per_channel_scale_fold",
        description=(
            f"Folded static per-channel scale into "
            f"{producer.target} ({type(mod).__name__})"
        ),
        rewrite_id=key,
        target_nodes=(producer.name,),
        carried_lineage=carried,
    )


def _pad_conv2d_kernel(weight: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Center-pad a 4D Conv2d kernel ``(C_out, C_in_g, kH, kW)`` to ``(target_h, target_w)``."""
    _, _, kh, kw = weight.shape
    if kh == target_h and kw == target_w:
        return weight
    pad_h = (target_h - kh) // 2
    pad_w = (target_w - kw) // 2
    return F.pad(weight, (pad_w, target_w - kw - pad_w, pad_h, target_h - kh - pad_h))


def _identity_conv2d_params(
    channels: int,
    groups: int,
    kh: int,
    kw: int,
    dtype: torch.dtype,
    device: torch.device,
    bn_mod: nn.BatchNorm2d | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build an equivalent ``(kh, kw)`` Conv2d weight/bias for an identity or BatchNorm2d branch."""
    c_per_group = channels // groups
    weight = torch.zeros((channels, c_per_group, kh, kw), dtype=dtype, device=device)
    cy, cx = kh // 2, kw // 2
    if bn_mod is None:
        for i in range(channels):
            weight[i, i % c_per_group, cy, cx] = 1.0
        return weight, None
    assert bn_mod.running_mean is not None and bn_mod.running_var is not None
    std = torch.sqrt(bn_mod.running_var.detach() + bn_mod.eps)
    gamma = bn_mod.weight.detach() if bn_mod.weight is not None else torch.ones_like(std)
    beta = bn_mod.bias.detach() if bn_mod.bias is not None else torch.zeros_like(std)
    scale = (gamma / std).to(dtype=dtype, device=device)
    bias = (beta - bn_mod.running_mean.detach() * (gamma / std)).to(dtype=dtype, device=device)
    for i in range(channels):
        weight[i, i % c_per_group, cy, cx] = scale[i]
    return weight, bias


def _collapse_parallel_conv2d(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    skip_rewrites: set[str] | None = None,
) -> list[RewriteEvent]:
    """Collapse parallel Conv2d + Conv2d/BatchNorm2d/Identity branches (RepVGG-style)."""
    events: list[RewriteEvent] = []
    changed = True
    while changed:
        changed = False
        for node in list(gm.graph.nodes):
            if not _is_affine_op(node, _AFFINE_ADD_TARGETS, "add"):
                continue
            if len(node.args) != 2:
                continue
            lhs, rhs = node.args[0], node.args[1]
            if not isinstance(lhs, fx.Node) or not isinstance(rhs, fx.Node) or lhs is rhs:
                continue

            def _as_conv(n: fx.Node) -> nn.Conv2d | None:
                if n.op != "call_module" or len(n.users) != 1 or len(n.args) != 1:
                    return None
                m = modules.get(str(n.target))
                if (
                    isinstance(m, nn.Conv2d)
                    and not _is_meta_module(m)
                    and _can_mutate_module(gm, str(n.target))
                    and m.padding_mode == "zeros"
                ):
                    return m
                return None

            c_lhs = _as_conv(lhs)
            c_rhs = _as_conv(rhs)
            if c_lhs is None and c_rhs is None:
                continue

            # Orient so primary is a Conv2d with >= kernel area (if both are Conv2d).
            if c_lhs is not None and c_rhs is not None:
                if (c_lhs.kernel_size[0] * c_lhs.kernel_size[1]) >= (
                    c_rhs.kernel_size[0] * c_rhs.kernel_size[1]
                ):
                    prim_node, prim_mod, sec_node, sec_mod = lhs, c_lhs, rhs, c_rhs
                else:
                    prim_node, prim_mod, sec_node, sec_mod = rhs, c_rhs, lhs, c_lhs
            elif c_lhs is not None:
                prim_node, prim_mod, sec_node, sec_mod = lhs, c_lhs, rhs, None
            else:
                prim_node, prim_mod, sec_node, sec_mod = rhs, c_rhs, lhs, None

            assert prim_mod is not None
            shared_in = prim_node.args[0]
            if not isinstance(shared_in, fx.Node):
                continue

            if not isinstance(prim_mod.padding, tuple):
                continue
            kh_p, kw_p = prim_mod.kernel_size
            pad_h_p, pad_w_p = prim_mod.padding
            w_p = prim_mod.weight.detach()
            b_p = prim_mod.bias.detach() if prim_mod.bias is not None else None

            if sec_mod is not None:
                if len(sec_node.args) != 1 or sec_node.args[0] is not shared_in:
                    continue
                if not isinstance(sec_mod.padding, tuple):
                    continue
                if (
                    prim_mod.in_channels != sec_mod.in_channels
                    or prim_mod.out_channels != sec_mod.out_channels
                    or prim_mod.stride != sec_mod.stride
                    or prim_mod.dilation != sec_mod.dilation
                    or prim_mod.groups != sec_mod.groups
                ):
                    continue
                kh_s, kw_s = sec_mod.kernel_size
                pad_h_s, pad_w_s = sec_mod.padding
                if (
                    kh_s > kh_p
                    or kw_s > kw_p
                    or (kh_p - kh_s) % 2 != 0
                    or (kw_p - kw_s) % 2 != 0
                    or pad_h_p - pad_h_s != prim_mod.dilation[0] * ((kh_p - kh_s) // 2)
                    or pad_w_p - pad_w_s != prim_mod.dilation[1] * ((kw_p - kw_s) // 2)
                ):
                    continue
                w_s = sec_mod.weight.detach()
                b_s = sec_mod.bias.detach() if sec_mod.bias is not None else None
                if w_s.dtype != w_p.dtype or w_s.device != w_p.device:
                    continue
                w_s_padded = _pad_conv2d_kernel(w_s, kh_p, kw_p)
                sec_desc = f"{sec_node.target} (Conv2d)"
            else:
                # Secondary branch is either BatchNorm2d(shared_in) or identity(shared_in).
                if (
                    prim_mod.in_channels != prim_mod.out_channels
                    or prim_mod.stride != (1, 1)
                    or prim_mod.dilation != (1, 1)
                    or kh_p % 2 != 1
                    or kw_p % 2 != 1
                    or pad_h_p != kh_p // 2
                    or pad_w_p != kw_p // 2
                ):
                    continue
                if sec_node is shared_in:
                    bn_mod = None
                    sec_desc = "identity"
                elif (
                    sec_node.op == "call_module"
                    and len(sec_node.users) == 1
                    and len(sec_node.args) == 1
                    and sec_node.args[0] is shared_in
                    and isinstance(modules.get(str(sec_node.target)), nn.BatchNorm2d)
                    and not _is_meta_module(modules[str(sec_node.target)])
                ):
                    bn_mod = modules[str(sec_node.target)]
                    assert isinstance(bn_mod, nn.BatchNorm2d)
                    if (
                        bn_mod.training
                        or bn_mod.running_mean is None
                        or bn_mod.running_var is None
                        or bn_mod.num_features != prim_mod.out_channels
                    ):
                        continue
                    if bn_mod.weight is not None and (
                        bn_mod.weight.dtype != w_p.dtype or bn_mod.weight.device != w_p.device
                    ):
                        continue
                    sec_desc = f"{sec_node.target} (BatchNorm2d)"
                else:
                    continue
                w_s_padded, b_s = _identity_conv2d_params(
                    prim_mod.out_channels,
                    prim_mod.groups,
                    kh_p,
                    kw_p,
                    w_p.dtype,
                    w_p.device,
                    bn_mod=bn_mod,
                )

            key = next_rewrite_key(gm, "affine_folding", "parallel_conv2d_collapse")
            if skip_rewrites and key in skip_rewrites:
                continue

            new_weight = w_p + w_s_padded
            if b_p is not None and b_s is not None:
                new_bias: torch.Tensor | None = b_p + b_s
            elif b_p is not None:
                new_bias = b_p.clone()
            elif b_s is not None:
                new_bias = b_s.clone()
            else:
                new_bias = None

            fused = nn.Conv2d(
                prim_mod.in_channels,
                prim_mod.out_channels,
                kernel_size=prim_mod.kernel_size,
                stride=prim_mod.stride,
                padding=prim_mod.padding,
                dilation=prim_mod.dilation,
                groups=prim_mod.groups,
                bias=new_bias is not None,
                padding_mode=prim_mod.padding_mode,
                dtype=w_p.dtype,
                device=w_p.device,
            ).eval()
            with torch.no_grad():
                fused.weight.copy_(new_weight)
                if new_bias is not None and fused.bias is not None:
                    fused.bias.copy_(new_bias)
            for p in fused.parameters():
                p.requires_grad_(False)
            _set_submodule(gm, str(prim_node.target), fused)
            modules[str(prim_node.target)] = fused

            lineage_raw = node.meta.get("markat_lineage")
            carried = (lineage_raw,) if lineage_raw is not None else ()
            node.replace_all_uses_with(prim_node)
            gm.graph.erase_node(node)
            if sec_node is not shared_in and len(sec_node.users) == 0:
                gm.graph.erase_node(sec_node)

            events.append(
                RewriteEvent(
                    phase="affine_folding",
                    rule_name="parallel_conv2d_collapse",
                    description=f"Collapsed parallel {sec_desc} into {prim_node.target} (Conv2d)",
                    rewrite_id=key,
                    target_nodes=(prim_node.name,),
                    carried_lineage=carried,
                )
            )
            changed = True
            break
    return events


def _fold_per_channel_affine(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    producer: fx.Node,
    first: fx.Node,
    second: fx.Node,
    order: str,
    scale_node: fx.Node,
    shift_node: fx.Node,
    skip_rewrites: set[str] | None = None,
) -> RewriteEvent | None:
    """Fold ``scale * x + shift`` (or ``(x + shift) * scale``) into a Conv/Linear weight and bias.

    Algebraically ``y = x * scale + shift`` becomes ``W' = W * scale`` and
    ``b' = b * scale + shift``. For ``(x + shift) * scale`` the effective shift is
    ``shift * scale``, so ``b' = (b + shift) * scale``. All operands must be
    static tensors that broadcast exactly per output channel.
    """
    if not _can_mutate_module(gm, str(producer.target)):
        return None
    mod = modules[str(producer.target)]
    if _is_meta_module(mod):
        return None
    scale = _static_tensor(gm, scale_node)
    shift = _static_tensor(gm, shift_node)
    if scale is None or shift is None:
        return None
    # The propagated output shape gates the 3-D Linear broadcast ``(1, 1, O)``:
    # only a rank-3 output makes that form shape-preserving per-channel.
    out_shape = producer.meta.get("markat_shape")
    out_rank = len(out_shape) if out_shape is not None else None
    scale_flat = _normalize_per_channel(scale, mod, out_rank)
    shift_flat = _normalize_per_channel(shift, mod, out_rank)
    if scale_flat is None or shift_flat is None:
        return None

    weight = mod.weight.detach()
    if (
        scale_flat.dtype != weight.dtype
        or shift_flat.dtype != weight.dtype
        or scale_flat.device != weight.device
        or shift_flat.device != weight.device
    ):
        return None
    key = next_rewrite_key(gm, "affine_folding", "per_channel_affine_fold")
    if skip_rewrites and key in skip_rewrites:
        return None
    carried = tuple(
        lineage
        for lineage in (first.meta.get("markat_lineage"), second.meta.get("markat_lineage"))
        if lineage is not None
    )

    base_bias = (
        mod.bias.detach()
        if mod.bias is not None
        else torch.zeros(_out_channels(mod), dtype=weight.dtype, device=weight.device)
    )
    new_weight = _apply_per_channel_scale(weight, scale_flat, mod)
    if order == "mul_add":
        new_bias = base_bias * scale_flat + shift_flat
    else:
        new_bias = (base_bias + shift_flat) * scale_flat

    folded = copy.deepcopy(mod)
    with torch.no_grad():
        folded.weight.copy_(new_weight)
        if folded.bias is None:
            folded.bias = nn.Parameter(new_bias.clone())
        else:
            folded.bias.copy_(new_bias)
    _install_folded_module(gm, modules, str(producer.target), folded)

    second.replace_all_uses_with(producer)
    gm.graph.erase_node(second)
    gm.graph.erase_node(first)
    return RewriteEvent(
        phase="affine_folding",
        rule_name="per_channel_affine_fold",
        description=(
            f"Folded static per-channel affine ({order}) into "
            f"{producer.target} ({type(mod).__name__})"
        ),
        rewrite_id=key,
        target_nodes=(producer.name,),
        carried_lineage=carried,
    )


def _register_fused_tensor(
    gm: fx.GraphModule, before_node: fx.Node, prefix: str, tensor: torch.Tensor
) -> fx.Node:
    """Register a fresh parameter for a fused weight/bias without mutating existing storage."""
    idx = 0
    while hasattr(gm, f"{prefix}_{idx}"):
        idx += 1
    pname = f"{prefix}_{idx}"
    gm.register_parameter(
        pname, nn.Parameter(tensor.detach().clone().contiguous(), requires_grad=False)
    )
    with gm.graph.inserting_before(before_node):
        attr_node = gm.graph.get_attr(pname)
        attr_node.meta["markat_shape"] = tuple(tensor.shape)
        attr_node.meta["markat_dtype"] = tensor.dtype
        attr_node.meta["is_static_const"] = True
    return attr_node


def _replace_func_weight_bias(
    gm: fx.GraphModule, node: fx.Node, fused_w: torch.Tensor, fused_b: torch.Tensor
) -> None:
    """Point a functional linear/conv call at fresh fused weight and bias parameters."""
    if "orig_module_name" not in node.meta and len(node.args) >= 2:
        orig_w = node.args[1]
        if isinstance(orig_w, fx.Node) and orig_w.op == "get_attr":
            target_str = str(orig_w.target)
            if target_str.endswith(".weight"):
                node.meta["orig_module_name"] = target_str[: -len(".weight")]
    w_attr = _register_fused_tensor(gm, node, "_markat_fused_weight", fused_w)
    b_attr = _register_fused_tensor(gm, node, "_markat_fused_bias", fused_b)
    new_args = list(node.args)
    new_args[1] = w_attr
    if len(new_args) >= 3:
        new_args[2] = b_attr
    else:
        new_args.append(b_attr)
    node.args = tuple(new_args)
    if "bias" in node.kwargs:
        new_kwargs = dict(node.kwargs)
        new_kwargs.pop("bias")
        node.kwargs = new_kwargs


def _parse_functional_bn(
    gm: fx.GraphModule, node: fx.Node
) -> tuple[
    fx.Node,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    float,
] | None:
    """Extract static eval-mode BatchNorm parameters from an ATen or F.batch_norm call."""
    if node.op != "call_function":
        return None
    if node.target is _ATEN_BATCH_NORM:
        if len(node.args) < 8:
            return None
        inp, w_arg, b_arg, rm_arg, rv_arg, training, _momentum, eps = node.args[:8]
    elif node.target is F.batch_norm:
        if len(node.args) < 3:
            return None
        inp, rm_arg, rv_arg = node.args[0], node.args[1], node.args[2]
        w_arg = node.args[3] if len(node.args) >= 4 else node.kwargs.get("weight")
        b_arg = node.args[4] if len(node.args) >= 5 else node.kwargs.get("bias")
        training = node.args[5] if len(node.args) >= 6 else node.kwargs.get("training", False)
        eps = node.args[7] if len(node.args) >= 8 else node.kwargs.get("eps", 1e-5)
    else:
        return None

    if not isinstance(inp, fx.Node) or training is not False:
        return None
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        return None
    rm = _static_tensor(gm, rm_arg)
    rv = _static_tensor(gm, rv_arg)
    if rm is None or rv is None or rm.is_meta or rv.is_meta:
        return None
    w = None if w_arg is None else _static_tensor(gm, w_arg)
    b = None if b_arg is None else _static_tensor(gm, b_arg)
    if (w_arg is not None and (w is None or w.is_meta)) or (
        b_arg is not None and (b is None or b.is_meta)
    ):
        return None
    return inp, w, b, rm, rv, float(eps)


def _fold_functional_norms(
    gm: fx.GraphModule, skip_rewrites: set[str] | None
) -> list[RewriteEvent]:
    """Fold ATen/functional Conv/Linear+BatchNorm and LayerNorm+Linear from torch.export."""
    events: list[RewriteEvent] = []

    # 1. Functional/ATen Conv/Linear + eval-mode BatchNorm
    for node in list(gm.graph.nodes):
        parsed = _parse_functional_bn(gm, node)
        if parsed is None:
            continue
        prev, bn_w, bn_b, bn_rm, bn_rv, eps = parsed
        if (
            prev.op != "call_function"
            or len(prev.users) != 1
            or len(prev.args) < 2
            or (
                prev.target not in _FUNC_CONV_TARGETS
                and prev.target not in _FUNC_LINEAR_TARGETS
            )
        ):
            continue
        w = _static_tensor(gm, prev.args[1])
        b_arg = prev.args[2] if len(prev.args) >= 3 else prev.kwargs.get("bias")
        b = None if b_arg is None else _static_tensor(gm, b_arg)
        if (
            w is None
            or w.is_meta
            or (b_arg is not None and (b is None or b.is_meta))
            or w.device != bn_rm.device
            or bn_rm.shape != (w.shape[0],)
        ):
            continue

        if prev.target in _FUNC_CONV_TARGETS:
            key = next_rewrite_key(gm, "affine_folding", "conv_bn_fusion")
            if skip_rewrites and key in skip_rewrites:
                continue
            lineage_raw = node.meta.get("markat_lineage")
            carried = (lineage_raw,) if lineage_raw is not None else ()
            with torch.no_grad():
                fused_w, fused_b = fuse_conv_bn_weights(
                    w, b, bn_rm, bn_rv, eps, bn_w, bn_b
                )
            _replace_func_weight_bias(gm, prev, fused_w, fused_b)
            node.replace_all_uses_with(prev)
            events.append(
                RewriteEvent(
                    phase="affine_folding",
                    rule_name="conv_bn_fusion",
                    description=f"Folded functional BatchNorm {node.name} into {prev.name}",
                    rewrite_id=key,
                    target_nodes=(prev.name,),
                    carried_lineage=carried,
                )
            )
        else:
            prev_shape = prev.meta.get("markat_shape")
            if prev_shape is not None and len(prev_shape) != 2:
                continue
            key = next_rewrite_key(gm, "affine_folding", "linear_bn_fusion")
            if skip_rewrites and key in skip_rewrites:
                continue
            lineage_raw = node.meta.get("markat_lineage")
            carried = (lineage_raw,) if lineage_raw is not None else ()
            bn_w_eff = bn_w if bn_w is not None else torch.ones_like(bn_rm)
            bn_b_eff = bn_b if bn_b is not None else torch.zeros_like(bn_rm)
            with torch.no_grad():
                fused_w, fused_b = fuse_linear_bn_weights(
                    w, b, bn_rm, bn_rv, eps, bn_w_eff, bn_b_eff
                )
            _replace_func_weight_bias(gm, prev, fused_w, fused_b)
            node.replace_all_uses_with(prev)
            events.append(
                RewriteEvent(
                    phase="affine_folding",
                    rule_name="linear_bn_fusion",
                    description=f"Folded functional BatchNorm {node.name} into {prev.name}",
                    rewrite_id=key,
                    target_nodes=(prev.name,),
                    carried_lineage=carried,
                )
            )

    # 2. Functional/ATen LayerNorm affine absorption into exclusively-Linear consumers
    for node in list(gm.graph.nodes):
        if (
            node.op != "call_function"
            or node.target not in _FUNC_LAYER_NORM_TARGETS
            or not node.users
            or len(node.args) < 2
        ):
            continue
        norm_shape = node.args[1]
        if not isinstance(norm_shape, (list, tuple)) or len(norm_shape) != 1:
            continue
        d_norm = norm_shape[0]
        if isinstance(d_norm, bool) or not isinstance(d_norm, int):
            continue
        w_arg = node.args[2] if len(node.args) >= 3 else node.kwargs.get("weight")
        b_arg = node.args[3] if len(node.args) >= 4 else node.kwargs.get("bias")
        if w_arg is None and b_arg is None:
            continue
        ln_w = None if w_arg is None else _static_tensor(gm, w_arg)
        ln_b = None if b_arg is None else _static_tensor(gm, b_arg)
        if (w_arg is not None and (ln_w is None or ln_w.is_meta)) or (
            b_arg is not None and (ln_b is None or ln_b.is_meta)
        ):
            continue
        ref_t = ln_w if ln_w is not None else ln_b
        assert ref_t is not None
        gamma = ln_w if ln_w is not None else torch.ones(d_norm, dtype=ref_t.dtype, device=ref_t.device)
        beta = ln_b if ln_b is not None else torch.zeros(d_norm, dtype=ref_t.dtype, device=ref_t.device)
        if gamma.shape != (d_norm,) or beta.shape != (d_norm,):
            continue

        users = list(node.users.keys())
        consumer_specs: list[tuple[fx.Node, torch.Tensor, torch.Tensor | None]] = []
        eligible = True
        for u in users:
            if (
                u.op != "call_function"
                or u.target not in _FUNC_LINEAR_TARGETS
                or len(u.args) < 2
                or u.args[0] is not node
            ):
                eligible = False
                break
            uw = _static_tensor(gm, u.args[1])
            ub_arg = u.args[2] if len(u.args) >= 3 else u.kwargs.get("bias")
            ub = None if ub_arg is None else _static_tensor(gm, ub_arg)
            if (
                uw is None
                or uw.is_meta
                or uw.ndim != 2
                or uw.shape[1] != d_norm
                or uw.dtype != gamma.dtype
                or uw.device != gamma.device
                or (ub_arg is not None and (ub is None or ub.is_meta))
            ):
                eligible = False
                break
            consumer_specs.append((u, uw, ub))
        if not eligible or not consumer_specs:
            continue

        key = next_rewrite_key(gm, "affine_folding", "layernorm_affine_absorption")
        if skip_rewrites and key in skip_rewrites:
            continue

        with torch.no_grad():
            for u, uw, ub in consumer_specs:
                w_new = uw * gamma.unsqueeze(0)
                b_shift = torch.matmul(uw, beta)
                b_new = ub + b_shift if ub is not None else b_shift
                _replace_func_weight_bias(gm, u, w_new, b_new)

        new_args = (node.args[0], node.args[1], None, None, *node.args[4:])
        node.args = new_args
        if "weight" in node.kwargs or "bias" in node.kwargs:
            new_kwargs = dict(node.kwargs)
            new_kwargs.pop("weight", None)
            new_kwargs.pop("bias", None)
            node.kwargs = new_kwargs

        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name="layernorm_affine_absorption",
                description=(
                    f"Absorbed affine scale/shift of functional LayerNorm {node.name} "
                    f"into {len(consumer_specs)} downstream Linear call(s)"
                ),
                rewrite_id=key,
                target_nodes=(node.name, *(u.name for u, _, _ in consumer_specs)),
            )
        )

    return events


def _resolve_linear_slice(
    cur: fx.Node,
    modules: dict[str, nn.Module],
) -> tuple[fx.Node, nn.Linear, int, int] | None:
    """Resolve a single-consumer ``narrow`` or ``getitem(split/chunk)`` of ``nn.Linear``."""
    if len(cur.users) != 1:
        return None
    if cur.op == "call_function" and cur.target is torch.narrow and len(cur.args) == 4:
        src, dim, start, length = cur.args
        if not (
            isinstance(src, fx.Node)
            and isinstance(dim, int)
            and not isinstance(dim, bool)
            and isinstance(start, int)
            and not isinstance(start, bool)
            and isinstance(length, int)
            and not isinstance(length, bool)
        ):
            return None
    elif cur.op == "call_function" and cur.target is operator.getitem and len(cur.args) == 2:
        split_node, idx = cur.args
        if not (
            isinstance(split_node, fx.Node)
            and isinstance(idx, int)
            and not isinstance(idx, bool)
            and idx >= 0
            and split_node.op == "call_function"
            and split_node.target in (torch.split, torch.chunk)
            and len(split_node.args) >= 2
            and isinstance(split_node.args[0], fx.Node)
        ):
            return None
        # Ensure every user of split_node is a getitem and no sibling reads the same idx.
        for u in split_node.users:
            if u.op != "call_function" or u.target is not operator.getitem or len(u.args) != 2:
                return None
            if u is not cur and u.args[1] == idx:
                return None
        src = split_node.args[0]
        src_tm = src.meta.get("tensor_meta")
        src_shape = src.meta.get("markat_shape") or (
            tuple(src_tm.shape) if src_tm is not None else None
        )
        if not isinstance(src_shape, tuple) or not src_shape:
            return None
        dim = split_node.kwargs.get("dim", split_node.args[2] if len(split_node.args) > 2 else 0)
        if not isinstance(dim, int) or isinstance(dim, bool):
            return None
        norm_dim = dim if dim >= 0 else len(src_shape) + dim
        if norm_dim != len(src_shape) - 1 or not isinstance(src_shape[-1], int):
            return None
        total = src_shape[-1]
        spec = split_node.args[1]
        if split_node.target is torch.chunk:
            if not isinstance(spec, int) or isinstance(spec, bool) or spec <= 0:
                return None
            chunk_sz = (total + spec - 1) // spec
            start = idx * chunk_sz
            length = min(chunk_sz, max(total - start, 0))
        else:
            if isinstance(spec, int) and not isinstance(spec, bool) and spec > 0:
                start = idx * spec
                length = min(spec, max(total - start, 0))
            elif isinstance(spec, (tuple, list)) and all(
                isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in spec
            ):
                if idx >= len(spec):
                    return None
                start = sum(spec[:idx])
                length = spec[idx]
            else:
                return None
        dim = norm_dim
    else:
        return None

    if src.op != "call_module":
        return None
    mod = modules.get(str(src.target))
    if not isinstance(mod, nn.Linear):
        return None
    src_tm = src.meta.get("tensor_meta")
    src_shape = src.meta.get("markat_shape") or (
        tuple(src_tm.shape) if src_tm is not None else None
    )
    if not isinstance(src_shape, tuple) or not src_shape or src_shape[-1] != mod.out_features:
        return None
    norm_dim = dim if dim >= 0 else len(src_shape) + dim
    if norm_dim != len(src_shape) - 1:
        return None
    if start < 0 or length <= 0 or start + length > mod.out_features:
        return None
    return src, mod, start, length


def _extract_offset_vector(
    gm: fx.GraphModule,
    offset_arg: Any,
    length: int,
    chain_ndim: int,
    channel_axis: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    """Convert a static scalar or aligned per-channel offset tensor into shape ``(length,)``."""
    if isinstance(offset_arg, (int, float)) and not isinstance(offset_arg, bool):
        if not math.isfinite(float(offset_arg)):
            return None
        return torch.full((length,), float(offset_arg), dtype=dtype, device=device)
    if isinstance(offset_arg, fx.Node):
        t = _static_tensor(gm, offset_arg)
        if t is None or t.is_complex() or not torch.isfinite(t).all():
            return None
        if t.numel() == 1:
            return torch.full((length,), float(t.item()), dtype=dtype, device=device)
        if t.ndim <= chain_ndim:
            padded = (1,) * (chain_ndim - t.ndim) + tuple(t.shape)
            if padded[channel_axis] == length and all(
                d == 1 for idx, d in enumerate(padded) if idx != channel_axis
            ):
                return t.reshape(length).to(dtype=dtype, device=device)
    return None


def _has_overlapping_slice_consumer(
    src: fx.Node,
    cur: fx.Node,
    start: int,
    length: int,
    src_ndim: int,
    modules: dict[str, nn.Module],
) -> bool:
    """True when another consumer of *src* may read channels in ``[start, start + length)``."""
    end = start + length
    cur_parent = cur.args[0] if cur.op == "call_function" and cur.target is operator.getitem else None
    for user in src.users:
        if user is cur:
            continue
        if user is cur_parent:
            # Sibling getitems of the same split/chunk are disjoint (validated in _resolve_linear_slice).
            continue
        if user.op == "call_function" and user.target is torch.narrow and len(user.args) == 4:
            _, u_dim, u_start, u_len = user.args
            if (
                isinstance(u_dim, int)
                and not isinstance(u_dim, bool)
                and isinstance(u_start, int)
                and not isinstance(u_start, bool)
                and isinstance(u_len, int)
                and not isinstance(u_len, bool)
            ):
                norm_u_dim = u_dim if u_dim >= 0 else src_ndim + u_dim
                if norm_u_dim != src_ndim - 1:
                    return True
                if u_start < end and start < u_start + u_len:
                    return True
                continue
        if user.op == "call_function" and user.target in (torch.split, torch.chunk):
            for gi in user.users:
                resolved = _resolve_linear_slice(gi, modules)
                if resolved is None:
                    return True
                _, _, gi_start, gi_len = resolved
                if gi_start < end and start < gi_start + gi_len:
                    return True
            continue
        return True
    return False


def _fold_linear_bias_offsets(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    skip_rewrites: set[str] | None,
) -> list[RewriteEvent]:
    """Fold ``1.0 + unsqueeze(slice(Linear(c)))`` offsets into Linear bias (MKT-1704)."""
    events: list[RewriteEvent] = []
    for node in list(gm.graph.nodes):
        if not _is_affine_op(node, _AFFINE_ADD_TARGETS, "add"):
            continue
        if len(node.args) != 2 or node.kwargs:
            continue
        a, b = node.args
        matched: tuple[fx.Node, Any, fx.Node, nn.Linear, int, int, list[int]] | None = None
        for chain_arg, off_arg in ((a, b), (b, a)):
            if not isinstance(chain_arg, fx.Node):
                continue
            cur = chain_arg
            ok_chain = True
            unsqueeze_dims: list[int] = []
            while (
                (cur.op == "call_function" and cur.target is torch.unsqueeze)
                or (cur.op == "call_method" and cur.target == "unsqueeze")
            ) and cur.args:
                u_dim = cur.kwargs.get("dim", cur.args[1] if len(cur.args) > 1 else None)
                if (
                    len(cur.users) != 1
                    or not isinstance(cur.args[0], fx.Node)
                    or not isinstance(u_dim, int)
                    or isinstance(u_dim, bool)
                ):
                    ok_chain = False
                    break
                unsqueeze_dims.append(u_dim)
                cur = cur.args[0]
            if not ok_chain:
                continue
            resolved = _resolve_linear_slice(cur, modules)
            if resolved is not None:
                src, mod, start, length = resolved
                matched = (chain_arg, off_arg, src, mod, start, length, unsqueeze_dims)
                break
        if matched is None:
            continue
        chain_arg, off_arg, src, mod, start, length, unsqueeze_dims = matched
        if _is_meta_module(mod) or not _can_mutate_module(gm, str(src.target)):
            continue
        src_tm = src.meta.get("tensor_meta")
        src_shape = src.meta.get("markat_shape") or (
            tuple(src_tm.shape) if src_tm is not None else ()
        )
        src_ndim = len(src_shape)
        chain_ndim = src_ndim
        channel_axis = src_ndim - 1
        for u_dim in reversed(unsqueeze_dims):
            norm_u = u_dim if u_dim >= 0 else chain_ndim + 1 + u_dim
            if norm_u <= channel_axis:
                channel_axis += 1
            chain_ndim += 1
        slice_node = chain_arg
        while (
            (slice_node.op == "call_function" and slice_node.target is torch.unsqueeze)
            or (slice_node.op == "call_method" and slice_node.target == "unsqueeze")
        ):
            slice_node = slice_node.args[0]
        if _has_overlapping_slice_consumer(src, slice_node, start, length, src_ndim, modules):
            continue
        offset_vec = _extract_offset_vector(
            gm, off_arg, length, chain_ndim, channel_axis, mod.weight.dtype, mod.weight.device
        )
        if offset_vec is None:
            continue
        key = next_rewrite_key(gm, "affine_folding", "linear_bias_offset_fold")
        if skip_rewrites and key in skip_rewrites:
            continue
        new_lin = copy.deepcopy(mod)
        if new_lin.bias is None:
            new_lin.bias = nn.Parameter(
                torch.zeros(
                    new_lin.out_features,
                    dtype=new_lin.weight.dtype,
                    device=new_lin.weight.device,
                ),
                requires_grad=new_lin.weight.requires_grad,
            )
        with torch.no_grad():
            new_lin.bias[start : start + length] += offset_vec
        _set_submodule(gm, str(src.target), new_lin)
        modules[str(src.target)] = new_lin
        lineage_raw = node.meta.get("markat_lineage")
        carried = (lineage_raw,) if lineage_raw is not None else ()
        node.replace_all_uses_with(chain_arg)
        gm.graph.erase_node(node)
        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name="linear_bias_offset_fold",
                description=f"Folded constant offset into {src.target}.bias[{start}:{start + length}]",
                rewrite_id=key,
                target_nodes=(src.name,),
                carried_lineage=carried,
            )
        )
    return events


def _parse_spatial_gap(
    node: fx.Node,
    modules: dict[str, nn.Module],
) -> tuple[bool, bool] | None:
    """Return ``(is_gap, keepdim)`` if *node* is a 2D spatial global average pool."""
    if node.op == "call_method" and node.target == "mean":
        dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else None)
        keepdim = bool(node.kwargs.get("keepdim", node.args[2] if len(node.args) > 2 else False))
        if dim in ((2, 3), [2, 3], (-2, -1), [-2, -1]):
            return True, keepdim
        return None
    if node.op == "call_function" and node.target is torch.mean:
        dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else None)
        keepdim = bool(node.kwargs.get("keepdim", node.args[2] if len(node.args) > 2 else False))
        if dim in ((2, 3), [2, 3], (-2, -1), [-2, -1]):
            return True, keepdim
        return None
    if node.op == "call_function" and node.target is F.adaptive_avg_pool2d:
        out_sz = node.kwargs.get("output_size", node.args[1] if len(node.args) > 1 else None)
        if out_sz in (1, (1, 1), [1, 1]):
            return True, True
        return None
    if node.op == "call_module":
        mod = modules.get(str(node.target))
        if isinstance(mod, nn.AdaptiveAvgPool2d) and mod.output_size in (1, (1, 1)):
            return True, True
    return None


def _commute_bn2d_across_gap(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    skip_rewrites: set[str] | None,
    protected_module_patterns: Sequence[str],
) -> list[RewriteEvent]:
    """Commute eval-mode ``BatchNorm2d`` across spatial GlobalAvgPool (MKT-1708)."""
    events: list[RewriteEvent] = []
    existing_names = set(modules)
    bn_idx = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_module" or len(node.args) != 1 or not isinstance(node.args[0], fx.Node):
            continue
        bn_mod = modules.get(str(node.target))
        if (
            not isinstance(bn_mod, nn.BatchNorm2d)
            or bn_mod.training
            or not bn_mod.track_running_stats
            or bn_mod.running_mean is None
            or bn_mod.running_var is None
            or _is_meta_module(bn_mod)
            or not _can_mutate_module(gm, str(node.target))
            or len(node.users) != 1
        ):
            continue
        if _is_protected_target(str(node.target), protected_module_patterns):
            continue
        gap_node = next(iter(node.users))
        parsed_gap = _parse_spatial_gap(gap_node, modules)
        if parsed_gap is None:
            continue
        _, keepdim = parsed_gap
        in_node = node.args[0]
        in_tm = in_node.meta.get("tensor_meta")
        in_shape = in_node.meta.get("markat_shape") or (
            tuple(in_tm.shape) if in_tm is not None else None
        )
        if not isinstance(in_shape, tuple) or len(in_shape) != 4 or in_shape[1] != bn_mod.num_features:
            continue
        key = next_rewrite_key(gm, "affine_folding", "bn_gap_commute")
        if skip_rewrites and key in skip_rewrites:
            continue

        if keepdim:
            new_bn_target = str(node.target)
        else:
            dtype = bn_mod.weight.dtype if bn_mod.weight is not None else (
                bn_mod.running_mean.dtype if bn_mod.running_mean is not None else torch.float32
            )
            device = bn_mod.weight.device if bn_mod.weight is not None else (
                bn_mod.running_mean.device if bn_mod.running_mean is not None else torch.device("cpu")
            )
            bn1d = nn.BatchNorm1d(
                bn_mod.num_features,
                eps=bn_mod.eps,
                momentum=bn_mod.momentum,
                affine=bn_mod.affine,
                track_running_stats=bn_mod.track_running_stats,
                device=device,
                dtype=dtype,
            )
            with torch.no_grad():
                if bn_mod.affine and bn1d.weight is not None and bn_mod.weight is not None:
                    bn1d.weight.copy_(bn_mod.weight.detach())
                if bn_mod.affine and bn1d.bias is not None and bn_mod.bias is not None:
                    bn1d.bias.copy_(bn_mod.bias.detach())
                if bn1d.running_mean is not None and bn_mod.running_mean is not None:
                    bn1d.running_mean.copy_(bn_mod.running_mean.detach())
                if bn1d.running_var is not None and bn_mod.running_var is not None:
                    bn1d.running_var.copy_(bn_mod.running_var.detach())
                if bn1d.num_batches_tracked is not None and bn_mod.num_batches_tracked is not None:
                    bn1d.num_batches_tracked.copy_(bn_mod.num_batches_tracked.detach())
            bn1d.eval()
            while f"commuted_bn1d_{bn_idx}" in existing_names or hasattr(gm, f"commuted_bn1d_{bn_idx}"):
                bn_idx += 1
            new_bn_target = f"commuted_bn1d_{bn_idx}"
            existing_names.add(new_bn_target)
            gm.add_submodule(new_bn_target, bn1d)
            modules[new_bn_target] = bn1d

        with gm.graph.inserting_before(node):
            if gap_node.op == "call_method":
                new_gap = gm.graph.call_method(
                    str(gap_node.target), (in_node, *gap_node.args[1:]), dict(gap_node.kwargs)
                )
            elif gap_node.op == "call_function":
                new_gap = gm.graph.call_function(
                    gap_node.target, (in_node, *gap_node.args[1:]), dict(gap_node.kwargs)
                )
            else:
                new_gap = gm.graph.call_module(str(gap_node.target), (in_node,))
            new_bn = gm.graph.call_module(new_bn_target, (new_gap,))
        new_bn.meta.update(gap_node.meta)
        carried = tuple(
            lineage
            for lineage in (node.meta.get("markat_lineage"), gap_node.meta.get("markat_lineage"))
            if lineage is not None
        )
        gap_node.replace_all_uses_with(new_bn)
        gm.graph.erase_node(gap_node)
        gm.graph.erase_node(node)
        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name="bn_gap_commute",
                description=f"Commuted {node.target} across {gap_node.name}",
                rewrite_id=key,
                target_nodes=(new_bn.name,),
                carried_lineage=carried,
            )
        )
    return events


def _is_relu_node(node: fx.Node, modules: dict[str, nn.Module]) -> bool:
    if node.op == "call_module":
        return isinstance(modules.get(str(node.target)), nn.ReLU)
    if node.op == "call_function":
        return node.target in (F.relu, torch.relu)
    return False


def _migrate_bn_scale_across_relu(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    skip_rewrites: set[str] | None,
    protected_module_patterns: Sequence[str],
) -> list[RewriteEvent]:
    """Migrate positive eval-mode ``BatchNorm2d`` scale across ``ReLU`` into ``Conv2d`` (MKT-1708)."""
    events: list[RewriteEvent] = []
    existing_names = {name for name, _ in gm.named_buffers()}
    shift_idx = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_module" or len(node.args) != 1 or not isinstance(node.args[0], fx.Node):
            continue
        bn_mod = modules.get(str(node.target))
        if (
            not isinstance(bn_mod, nn.BatchNorm2d)
            or bn_mod.training
            or bn_mod.running_mean is None
            or bn_mod.running_var is None
            or _is_meta_module(bn_mod)
            or not _can_mutate_module(gm, str(node.target))
            or len(node.users) != 1
        ):
            continue
        if _is_protected_target(str(node.target), protected_module_patterns):
            continue
        relu_node = next(iter(node.users))
        if not _is_relu_node(relu_node, modules) or len(relu_node.users) != 1:
            continue
        conv_node = next(iter(relu_node.users))
        if conv_node.op != "call_module" or len(conv_node.args) != 1:
            continue
        conv_mod = modules.get(str(conv_node.target))
        if (
            not isinstance(conv_mod, nn.Conv2d)
            or conv_mod.groups != 1
            or conv_mod.in_channels != bn_mod.num_features
            or _is_meta_module(conv_mod)
            or not _can_mutate_module(gm, str(conv_node.target))
        ):
            continue
        if _is_protected_target(str(conv_node.target), protected_module_patterns):
            continue

        with torch.no_grad():
            inv_std = torch.rsqrt(bn_mod.running_var.detach() + bn_mod.eps)
            scale = (
                bn_mod.weight.detach() * inv_std
                if bn_mod.affine and bn_mod.weight is not None
                else inv_std
            )
            beta = (
                bn_mod.bias.detach()
                if bn_mod.affine and bn_mod.bias is not None
                else torch.zeros_like(inv_std)
            )
            shift = beta - scale * bn_mod.running_mean.detach()
        if (
            not torch.isfinite(scale).all()
            or not torch.isfinite(shift).all()
            or not bool((scale > 0).all())
            or scale.dtype != conv_mod.weight.dtype
            or scale.device != conv_mod.weight.device
        ):
            continue

        key = next_rewrite_key(gm, "affine_folding", "bn_relu_scale_migrate")
        if skip_rewrites and key in skip_rewrites:
            continue

        relu_shift = (shift / scale).view(1, -1, 1, 1)
        new_conv = copy.deepcopy(conv_mod)
        with torch.no_grad():
            new_conv.weight.mul_(scale.view(1, -1, 1, 1))
        _set_submodule(gm, str(conv_node.target), new_conv)
        modules[str(conv_node.target)] = new_conv

        if bool(torch.any(relu_shift != 0)):
            while f"bn_relu_shift_{shift_idx}" in existing_names or hasattr(
                gm, f"bn_relu_shift_{shift_idx}"
            ):
                shift_idx += 1
            buf_name = f"bn_relu_shift_{shift_idx}"
            existing_names.add(buf_name)
            gm.register_buffer(buf_name, relu_shift.detach().clone())
            with gm.graph.inserting_before(relu_node):
                buf_get = gm.graph.get_attr(buf_name)
                new_in = gm.graph.call_function(operator.add, (node.args[0], buf_get))
        else:
            new_in = node.args[0]

        lineage_raw = node.meta.get("markat_lineage")
        carried = (lineage_raw,) if lineage_raw is not None else ()
        node.replace_all_uses_with(new_in)
        gm.graph.erase_node(node)
        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name="bn_relu_scale_migrate",
                description=f"Migrated {node.target} scale across ReLU into {conv_node.target}",
                rewrite_id=key,
                target_nodes=(conv_node.name,),
                carried_lineage=carried,
            )
        )
    return events


def _is_protected_target(target: str, patterns: tuple[str, ...]) -> bool:
    """True when *target* matches any precision-lock pattern (lazy import avoids cycle)."""
    if not patterns:
        return False
    from markat.quantization.protection import is_protected_module

    return is_protected_module(target, patterns)


def _has_hooks(mod: nn.Module) -> bool:
    """True when *mod* has forward, pre-forward, or backward hooks attached."""
    return bool(mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks)


def _is_1x1_conv2d(mod: Any) -> bool:
    """True when *mod* is a plain 1x1 Conv2d (padding=0, groups=1, dilation=1)."""
    return (
        isinstance(mod, nn.Conv2d)
        and mod.kernel_size == (1, 1)
        and mod.padding == (0, 0)
        and mod.groups == 1
        and mod.dilation == (1, 1)
    )


def _fold_group_or_instance_norms(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    skip_rewrites: set[str] | None,
    protected_module_patterns: tuple[str, ...] = (),
) -> list[RewriteEvent]:
    """Absorb GroupNorm / InstanceNorm affine weight/bias into exclusively-1x1-Conv2d consumers."""
    events: list[RewriteEvent] = []
    for node in list(gm.graph.nodes):
        if node.op != "call_module" or not node.users:
            continue
        norm_mod = modules.get(str(node.target))
        if isinstance(norm_mod, nn.GroupNorm):
            if not norm_mod.affine:
                continue
            num_channels = norm_mod.num_channels
            rule_name = "groupnorm_affine_absorption"
            norm_label = "GroupNorm"
        elif isinstance(norm_mod, (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
            if not norm_mod.affine:
                continue
            num_channels = norm_mod.num_features
            rule_name = "instancenorm_affine_absorption"
            norm_label = type(norm_mod).__name__
        else:
            continue

        if _is_meta_module(norm_mod) or _has_hooks(norm_mod):
            continue
        if not _can_mutate_module(gm, str(node.target)):
            continue
        if _is_protected_target(str(node.target), protected_module_patterns):
            continue

        users = list(node.users.keys())
        if not all(
            u.op == "call_module"
            and _is_1x1_conv2d(modules.get(str(u.target)))
            and modules[str(u.target)].in_channels == num_channels
            and not _is_meta_module(modules[str(u.target)])
            and not _has_hooks(modules[str(u.target)])
            and _can_mutate_module(gm, str(u.target))
            and not _is_protected_target(str(u.target), protected_module_patterns)
            for u in users
        ):
            continue

        gamma = (
            norm_mod.weight.detach()
            if norm_mod.weight is not None
            else torch.ones(num_channels)
        )
        beta = (
            norm_mod.bias.detach()
            if norm_mod.bias is not None
            else torch.zeros(num_channels)
        )
        if not (torch.isfinite(gamma).all() and torch.isfinite(beta).all()):
            continue

        # Ensure every consumer Conv2d matches gamma/beta dtype & device and has finite weights.
        compatible = True
        for u in users:
            c_mod = modules[str(u.target)]
            assert isinstance(c_mod, nn.Conv2d)
            w = c_mod.weight.detach()
            if (
                w.dtype != gamma.dtype
                or w.device != gamma.device
                or not torch.isfinite(w).all()
                or (c_mod.bias is not None and not torch.isfinite(c_mod.bias.detach()).all())
            ):
                compatible = False
                break
        if not compatible:
            continue

        key = next_rewrite_key(gm, "affine_folding", rule_name)
        if skip_rewrites and key in skip_rewrites:
            continue

        with torch.no_grad():
            for u in users:
                conv_mod = copy.deepcopy(modules[str(u.target)])
                assert isinstance(conv_mod, nn.Conv2d)
                w_orig = conv_mod.weight.detach()
                w_2d = w_orig.reshape(conv_mod.out_channels, conv_mod.in_channels)
                b_shift = torch.matmul(w_2d, beta)
                w_new = w_orig * gamma.view(1, conv_mod.in_channels, 1, 1)

                new_conv = nn.Conv2d(
                    conv_mod.in_channels,
                    conv_mod.out_channels,
                    kernel_size=1,
                    stride=conv_mod.stride,
                    padding=0,
                    dilation=1,
                    groups=1,
                    bias=True,
                    padding_mode=conv_mod.padding_mode,
                    dtype=w_orig.dtype,
                    device=w_orig.device,
                )
                new_conv.weight.copy_(w_new)
                assert new_conv.bias is not None
                if conv_mod.bias is not None:
                    new_conv.bias.copy_(conv_mod.bias.detach() + b_shift)
                else:
                    new_conv.bias.copy_(b_shift)
                _install_folded_module(gm, modules, str(u.target), new_conv)

        if isinstance(norm_mod, nn.GroupNorm):
            raw_norm: nn.Module = nn.GroupNorm(
                norm_mod.num_groups,
                norm_mod.num_channels,
                eps=norm_mod.eps,
                affine=False,
            ).eval()
        else:
            raw_norm = type(norm_mod)(
                norm_mod.num_features,
                eps=norm_mod.eps,
                momentum=norm_mod.momentum,
                affine=False,
                track_running_stats=norm_mod.track_running_stats,
                device=gamma.device,
                dtype=gamma.dtype,
            ).eval()
            if norm_mod.track_running_stats:
                with torch.no_grad():
                    if norm_mod.running_mean is not None and raw_norm.running_mean is not None:
                        raw_norm.running_mean.copy_(norm_mod.running_mean.detach())
                    if norm_mod.running_var is not None and raw_norm.running_var is not None:
                        raw_norm.running_var.copy_(norm_mod.running_var.detach())
                    if (
                        norm_mod.num_batches_tracked is not None
                        and raw_norm.num_batches_tracked is not None
                    ):
                        raw_norm.num_batches_tracked.copy_(norm_mod.num_batches_tracked.detach())
        _set_submodule(gm, str(node.target), raw_norm)
        modules[str(node.target)] = raw_norm
        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name=rule_name,
                description=(
                    f"Absorbed affine scale/bias of {node.target} ({norm_label}) "
                    f"into {len(users)} downstream 1x1 Conv2d layer(s)"
                ),
                rewrite_id=key,
                target_nodes=(node.name, *(u.name for u in users)),
            )
        )
    return events


def _extract_per_channel_static_shift(
    gm: fx.GraphModule,
    add_node: fx.Node,
    channels: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[fx.Node, fx.Node, torch.Tensor] | None:
    """Match ``add(dynamic, static_bias)`` or ``add(static_bias, dynamic)``."""
    if not _is_affine_op(add_node, _AFFINE_ADD_TARGETS, "add") or add_node.kwargs:
        return None
    if len(add_node.args) != 2:
        return None
    a0, a1 = add_node.args
    for dyn_cand, bias_cand in ((a0, a1), (a1, a0)):
        if not isinstance(dyn_cand, fx.Node):
            continue
        t = _static_tensor(gm, bias_cand)
        if t is None:
            continue
        if (
            t.numel() == channels
            and t.ndim >= 1
            and t.shape[-1] == channels
            and all(d == 1 for d in t.shape[:-1])
            and t.dtype == dtype
            and t.device == device
            and torch.isfinite(t).all()
        ):
            return (dyn_cand, bias_cand, t.reshape(channels))
    return None


def _fold_linear_residual_shifts(
    gm: fx.GraphModule,
    modules: dict[str, nn.Module],
    skip_rewrites: set[str] | None,
    protected_module_patterns: tuple[str, ...] = (),
) -> list[RewriteEvent]:
    """Absorb static per-channel bias terms in residual adds feeding a single-use nn.Linear."""
    events: list[RewriteEvent] = []
    for lin_node in list(gm.graph.nodes):
        if lin_node.op != "call_module" or len(lin_node.args) != 1 or lin_node.kwargs:
            continue
        lin_mod = modules.get(str(lin_node.target))
        if not isinstance(lin_mod, nn.Linear):
            continue
        if _is_meta_module(lin_mod) or _has_hooks(lin_mod):
            continue
        if not _can_mutate_module(gm, str(lin_node.target)):
            continue
        if _is_protected_target(str(lin_node.target), protected_module_patterns):
            continue
        src = lin_node.args[0]
        if not isinstance(src, fx.Node) or len(src.users) != 1:
            continue

        w_orig = lin_mod.weight.detach()
        c_in = lin_mod.in_features
        if not torch.isfinite(w_orig).all():
            continue
        if lin_mod.bias is not None and not torch.isfinite(lin_mod.bias.detach()).all():
            continue

        # Case 1: direct add(dyn, static_bias) -> Linear
        direct = _extract_per_channel_static_shift(
            gm, src, c_in, w_orig.dtype, w_orig.device
        )
        replace_target: fx.Node | None = None
        replace_with: fx.Node | None = None
        bias_node: fx.Node | None = None
        beta: torch.Tensor | None = None
        if direct is not None:
            replace_target = src
            replace_with, bias_node, beta = direct
        elif _is_affine_op(src, _AFFINE_ADD_TARGETS, "add") and not src.kwargs and len(src.args) == 2:
            # Case 2: nested add(add(dyn, static_bias), other) -> Linear
            for branch in src.args:
                if isinstance(branch, fx.Node) and len(branch.users) == 1:
                    nested = _extract_per_channel_static_shift(
                        gm, branch, c_in, w_orig.dtype, w_orig.device
                    )
                    if nested is not None:
                        replace_target = branch
                        replace_with, bias_node, beta = nested
                        break

        if replace_target is None or replace_with is None or bias_node is None or beta is None:
            continue

        key = next_rewrite_key(gm, "affine_folding", "linear_residual_shift_absorption")
        if skip_rewrites and key in skip_rewrites:
            continue

        with torch.no_grad():
            b_shift = torch.matmul(w_orig, beta)
            new_lin = nn.Linear(
                lin_mod.in_features,
                lin_mod.out_features,
                bias=True,
                dtype=w_orig.dtype,
                device=w_orig.device,
            )
            new_lin.weight.copy_(w_orig)
            assert new_lin.bias is not None
            if lin_mod.bias is not None:
                new_lin.bias.copy_(lin_mod.bias.detach() + b_shift)
            else:
                new_lin.bias.copy_(b_shift)
            _install_folded_module(gm, modules, str(lin_node.target), new_lin)

        replace_target.replace_all_uses_with(replace_with)
        gm.graph.erase_node(replace_target)
        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name="linear_residual_shift_absorption",
                description=(
                    f"Absorbed static per-channel shift {bias_node.name!r} "
                    f"into downstream Linear {lin_node.target!r}"
                ),
                rewrite_id=key,
                target_nodes=(lin_node.name, bias_node.name),
            )
        )
    return events


def fold_affine_norms(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    protected_module_patterns: Sequence[str] = (),
    *,
    _warn: bool = True,
) -> list[RewriteEvent]:
    """Fold Conv/ConvTranspose+BatchNorm, norm affine absorption, and per-channel affine chains."""
    if _warn:
        warn_legacy_pass_deprecated("fold_affine_norms")
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())

    # 1. Conv1d/2d/3d + BatchNorm and Linear + BatchNorm1d
    for node in list(gm.graph.nodes):
        if node.op != "call_module":
            continue
        bn_mod = modules.get(str(node.target))
        if not isinstance(bn_mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            continue
        if len(node.args) != 1 or not isinstance(node.args[0], fx.Node):
            continue
        prev = node.args[0]
        if prev.op != "call_module" or len(prev.users) != 1:
            continue
        prev_mod = modules.get(str(prev.target))

        if isinstance(prev_mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            if _is_meta_module(prev_mod) or _is_meta_module(bn_mod):
                continue
            if not _can_mutate_module(gm, str(prev.target)):
                continue
            key = next_rewrite_key(gm, "affine_folding", "conv_bn_fusion")
            if skip_rewrites and key in skip_rewrites:
                continue
            lineage_raw = node.meta.get("markat_lineage")
            carried = (lineage_raw,) if lineage_raw is not None else ()
            fused_conv = fuse_conv_bn_eval(copy.deepcopy(prev_mod).eval(), copy.deepcopy(bn_mod).eval())
            _set_submodule(gm, str(prev.target), fused_conv)
            modules[str(prev.target)] = fused_conv
            node.replace_all_uses_with(prev)
            events.append(
                RewriteEvent(
                    phase="affine_folding",
                    rule_name="conv_bn_fusion",
                    description=f"Folded {node.target} ({type(bn_mod).__name__}) into {prev.target} ({type(prev_mod).__name__})",
                    rewrite_id=key,
                    target_nodes=(prev.name,),
                    carried_lineage=carried,
                )
            )
        elif isinstance(prev_mod, nn.Linear) and isinstance(bn_mod, nn.BatchNorm1d):
            # Valid when input is 2D [B, C]
            if _is_meta_module(prev_mod) or _is_meta_module(bn_mod):
                continue
            if not _can_mutate_module(gm, str(prev.target)):
                continue
            in_shape = prev.meta.get("markat_shape")
            if in_shape is None or len(in_shape) == 2:
                key = next_rewrite_key(gm, "affine_folding", "linear_bn_fusion")
                if skip_rewrites and key in skip_rewrites:
                    continue
                lineage_raw = node.meta.get("markat_lineage")
                carried = (lineage_raw,) if lineage_raw is not None else ()
                fused_lin = fuse_linear_bn_eval(copy.deepcopy(prev_mod).eval(), copy.deepcopy(bn_mod).eval())
                _set_submodule(gm, str(prev.target), fused_lin)
                modules[str(prev.target)] = fused_lin
                node.replace_all_uses_with(prev)
                events.append(
                    RewriteEvent(
                        phase="affine_folding",
                        rule_name="linear_bn_fusion",
                        description=f"Folded {node.target} (BatchNorm1d) into {prev.target} (Linear)",
                        rewrite_id=key,
                        target_nodes=(prev.name,),
                        carried_lineage=carried,
                    )
                )
        elif isinstance(prev_mod, nn.ConvTranspose2d) and isinstance(bn_mod, nn.BatchNorm2d):
            event = _fold_transposed_conv_bn(
                gm, modules, prev, node, prev_mod, bn_mod, skip_rewrites
            )
            if event is not None:
                events.append(event)

    # 2. LayerNorm affine absorption into exclusively-Linear consumers:
    #    LN(x) = LN_raw(x) * gamma + beta
    #    Linear(LN(x)) = LN_raw(x) @ diag(gamma) @ W^T + (beta @ W^T + b)
    for node in list(gm.graph.nodes):
        if node.op != "call_module" or not node.users:
            continue
        ln_mod = modules.get(str(node.target))
        if not isinstance(ln_mod, nn.LayerNorm) or not ln_mod.elementwise_affine:
            continue
        if len(ln_mod.normalized_shape) != 1:
            continue
        d_norm = ln_mod.normalized_shape[0]
        if not _can_mutate_module(gm, str(node.target)):
            continue

        # Check that ALL consumers of this LayerNorm are nn.Linear modules with in_features == d_norm
        users = list(node.users.keys())
        if _is_meta_module(ln_mod) or any(
            u.op == "call_module" and _is_meta_module(modules[str(u.target)])
            for u in users
        ):
            continue
        if not all(
            u.op == "call_module"
            and isinstance(modules.get(str(u.target)), nn.Linear)
            and modules[str(u.target)].in_features == d_norm
            # Each consumer Linear must have one call site and no get_attr readers.
            and _can_mutate_module(gm, str(u.target))
            for u in users
        ):
            continue
        key = next_rewrite_key(gm, "affine_folding", "layernorm_affine_absorption")
        if skip_rewrites and key in skip_rewrites:
            continue

        gamma = ln_mod.weight.detach() if ln_mod.weight is not None else torch.ones(d_norm)
        beta = ln_mod.bias.detach() if ln_mod.bias is not None else torch.zeros(d_norm)

        with torch.no_grad():
            for u in users:
                lin_mod = copy.deepcopy(modules[str(u.target)])
                assert isinstance(lin_mod, nn.Linear)
                # W_new = W * gamma.unsqueeze(0)  [out_features, in_features]
                w_orig = lin_mod.weight.detach()
                b_shift = torch.matmul(w_orig, beta)
                w_new = w_orig * gamma.unsqueeze(0)

                new_lin = nn.Linear(
                    lin_mod.in_features,
                    lin_mod.out_features,
                    bias=True,
                    dtype=w_orig.dtype,
                    device=w_orig.device,
                )
                new_lin.weight.copy_(w_new)
                if lin_mod.bias is not None:
                    new_lin.bias.copy_(lin_mod.bias.detach() + b_shift)
                else:
                    new_lin.bias.copy_(b_shift)
                new_lin.eval()
                for p in new_lin.parameters():
                    p.requires_grad_(False)
                _set_submodule(gm, str(u.target), new_lin)
                modules[str(u.target)] = new_lin

        # Replace LayerNorm with affine-free LayerNorm
        raw_ln = nn.LayerNorm(
            ln_mod.normalized_shape,
            eps=ln_mod.eps,
            elementwise_affine=False,
        ).eval()
        _set_submodule(gm, str(node.target), raw_ln)
        modules[str(node.target)] = raw_ln
        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name="layernorm_affine_absorption",
                description=(
                    f"Absorbed affine scale/shift of {node.target} (LayerNorm) into "
                    f"{len(users)} downstream Linear layer(s)"
                ),
                rewrite_id=key,
                target_nodes=(node.name, *(u.name for u in users)),
            )
        )

    # 3. RMSNorm affine absorption into exclusively-Linear consumers:
    #    RMSNorm(x) = x / rms(x) * gamma
    #    Linear(RMSNorm(x)) = RMSNorm_raw(x) @ diag(gamma) @ W^T + b
    for node in list(gm.graph.nodes):
        if node.op != "call_module" or not node.users:
            continue
        rms_mod = modules.get(str(node.target))
        if not isinstance(rms_mod, nn.RMSNorm) or not rms_mod.elementwise_affine:
            continue
        if rms_mod.weight is None or len(rms_mod.normalized_shape) != 1:
            continue
        d_norm = rms_mod.normalized_shape[0]
        gamma = rms_mod.weight.detach()
        if gamma.shape != (d_norm,):
            continue
        if not _can_mutate_module(gm, str(node.target)):
            continue

        users = list(node.users.keys())
        if _is_meta_module(rms_mod) or any(
            u.op == "call_module" and _is_meta_module(modules[str(u.target)])
            for u in users
        ):
            continue
        consumer_linears: list[tuple[fx.Node, nn.Linear]] = []
        eligible = True
        for u in users:
            lin_mod = modules.get(str(u.target))
            if not isinstance(lin_mod, nn.Linear) or lin_mod.in_features != d_norm:
                eligible = False
                break
            # Each consumer Linear must have one call site and no get_attr readers.
            if not _can_mutate_module(gm, str(u.target)):
                eligible = False
                break
            if lin_mod.weight.dtype != gamma.dtype or lin_mod.weight.device != gamma.device:
                eligible = False
                break
            consumer_linears.append((u, lin_mod))
        if not eligible or not consumer_linears:
            continue
        key = next_rewrite_key(gm, "affine_folding", "rmsnorm_affine_absorption")
        if skip_rewrites and key in skip_rewrites:
            continue

        with torch.no_grad():
            for u, lin_mod in consumer_linears:
                folded = copy.deepcopy(lin_mod)
                # W_new = W * gamma.unsqueeze(0); no beta shift for RMSNorm.
                folded.weight.copy_(lin_mod.weight.detach() * gamma.unsqueeze(0))
                _install_folded_module(gm, modules, str(u.target), folded)

        # Preserve eps and normalized_shape, drop only the affine parameters.
        raw_rms = nn.RMSNorm(
            rms_mod.normalized_shape,
            eps=rms_mod.eps,
            elementwise_affine=False,
        ).eval()
        _set_submodule(gm, str(node.target), raw_rms)
        modules[str(node.target)] = raw_rms
        events.append(
            RewriteEvent(
                phase="affine_folding",
                rule_name="rmsnorm_affine_absorption",
                description=(
                    f"Absorbed affine scale of {node.target} (RMSNorm) into "
                    f"{len(consumer_linears)} downstream Linear layer(s)"
                ),
                rewrite_id=key,
                target_nodes=(
                    node.name,
                    *(consumer.name for consumer, _ in consumer_linears),
                ),
            )
        )

    # 3b. Functional/ATen Conv/Linear+BatchNorm and LayerNorm+Linear (torch.export)
    events.extend(_fold_functional_norms(gm, skip_rewrites))

    # 3b-bis. GroupNorm/InstanceNorm affine absorption into exclusively-1x1-Conv2d consumers
    events.extend(
        _fold_group_or_instance_norms(gm, modules, skip_rewrites, protected_module_patterns)
    )

    # 3b-ter. Static per-channel residual shift absorption into single-use nn.Linear
    events.extend(
        _fold_linear_residual_shifts(gm, modules, skip_rewrites, protected_module_patterns)
    )

    # 3c. Structural re-parameterization: collapse parallel Conv2d + Conv2d/BN/Identity
    if events:
        gm.graph.eliminate_dead_code()
    events.extend(_collapse_parallel_conv2d(gm, modules, skip_rewrites))

    # 4. Static per-channel Mul/Add chains (and single-op LayerScale Mul) into a
    #    preceding Conv1d/2d/3d, ConvTranspose2d, or Linear. Remove nodes made dead
    #    by the norm fusions first so a fused producer really has the chain as its
    #    only consumer.
    if events:
        gm.graph.eliminate_dead_code()

    for producer in list(gm.graph.nodes):
        if producer.op != "call_module":
            continue
        producer_mod = modules.get(str(producer.target))
        if not isinstance(producer_mod, _CONV_OR_LINEAR_TYPES):
            continue
        producer_users = list(producer.users.keys())
        if len(producer_users) != 1:
            continue
        first = producer_users[0]
        if first.kwargs:
            continue
        first_users = list(first.users.keys())
        if len(first_users) != 1:
            continue
        second = first_users[0]
        if _is_affine_op(first, _AFFINE_MUL_TARGETS, "mul") and _is_affine_op(
            second, _AFFINE_ADD_TARGETS, "add"
        ):
            scale_node = _other_operand(first, producer)
            shift_node = _other_operand(second, first)
            if scale_node is not None and shift_node is not None:
                if _static_tensor(gm, shift_node) is not None:
                    event = _fold_per_channel_affine(
                        gm, modules, producer, first, second, "mul_add", scale_node, shift_node, skip_rewrites
                    )
                    if event is not None:
                        events.append(event)
                    continue
        if _is_affine_op(first, _AFFINE_ADD_TARGETS, "add") and _is_affine_op(
            second, _AFFINE_MUL_TARGETS, "mul"
        ):
            shift_node = _other_operand(first, producer)
            scale_node = _other_operand(second, first)
            if scale_node is not None and shift_node is not None:
                event = _fold_per_channel_affine(
                    gm, modules, producer, first, second, "add_mul", scale_node, shift_node, skip_rewrites
                )
                if event is not None:
                    events.append(event)
            continue

        if _is_affine_op(first, _AFFINE_MUL_TARGETS, "mul") and not (
            second.op == "call_function" and second.target in _AFFINE_ADD_TARGETS and bool(second.kwargs)
        ):
            scale_operand: fx.Node | float | None = _other_operand(first, producer)
            if scale_operand is None:
                scale_operand = _scalar_operand(first, producer)
            if scale_operand is not None:
                event = _fold_per_channel_scale(
                    gm, modules, producer, first, scale_operand, skip_rewrites
                )
                if event is not None:
                    events.append(event)

    events.extend(_fold_linear_bias_offsets(gm, modules, skip_rewrites))
    events.extend(_commute_bn2d_across_gap(gm, modules, skip_rewrites, protected_module_patterns))
    events.extend(_migrate_bn_scale_across_relu(gm, modules, skip_rewrites, protected_module_patterns))

    if events:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
    return events
