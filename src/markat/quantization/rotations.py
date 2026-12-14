# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Residual-stream orthogonal rotation: QuaRot/SpinQuant-style weight conjugation (MKT-301 slice 1).

Identifies ``Embedding/PatchEmbed -> [Norm -> branch -> ResidualAdd]* -> FinalNorm -> Head`` components and
conjugates the residual stream by an exact orthonormal Sylvester Walsh-Hadamard matrix ``Q`` (``Q^T Q = I``):
Linears reading the normed stream fuse ``W_in <- W_in @ diag(gamma) @ Q`` (each norm is swapped to a bare
``RMSNorm`` with its gain/bias folded into the adjacent weights) and projections writing into the stream fuse
``W_out <- Q^T @ W_out`` (``nn.Linear.weight`` stores exactly that column-convention matrix); with
``branch_rot(y) = Q^T f(Q y)`` and unchanged residual adds the composed function is equivalent up to float
rounding with zero inserted operators. LayerNorm mean-centering: when the scale/gain structure permits (all
component norms are LayerNorms) the stream writers fold the rotated mean projection ``P = I - (1/D) 1 1^T``
(``P_y = Q^T P Q`` zeroes stream channel 0 for the Sylvester order) and each LayerNorm is swapped to a bare
``RMSNorm`` with gain/bias fused into adjacent weights; all-RMSNorm components need no projection, mixed ones
skip by name. A ``Conv2d`` patch-embed source folds its output-channel axis through the same writer matrix
(grouped/depthwise patch embeds are refused by name: their rows read disjoint input subsets, so output-row
mixing would smear weights across inputs). ``Q`` exists only for power-of-two stream dimensions (others skip, never approximate); the fusion
is a pure pre-pass inserting no operator.

Slice 2 (``enable_fwht_insertion``): a stream that crosses an elementwise nonlinearity between blocks
(``F.gelu``/``F.silu``/``torch.relu``) no longer forces a skip — the pass inserts an ``(FWHT, FWHT)``
counter-rotation pair around each nonlinearity (the Sylvester matrix is symmetric orthonormal, hence exactly
self-inverse: the nonlinearity still computes unchanged original-basis values and the folded consumers keep the
rotated basis), gated on a measured static-INT8 end-to-end SQNR gain exceeding ``fwht_min_sqnr_gain_db`` on the
calibration batches (deterministic, never wall-clock; both arms are measured in float64 so the decision is
reproducible across CPU kernel dispatches — see ``_fwht_insertion_gate``). Insertion requires all-RMSNorm components (the
LayerNorm mean-centering projection ``P`` folded into writers cannot pass through a nonlinearity) and
``dim >= 4`` (the dim-2 fold matrix is sign-adjusted, not the symmetric butterfly matrix).
"""

from __future__ import annotations

import copy, math, operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.calibration.profiler import CalibrationProfiler
from markat.config import QuantScheme
from markat.diagnostics.provenance import next_rewrite_key
from markat.fwht import FastWalshHadamard
from markat.passes.folding import _set_submodule
from markat.quantization.ops import _bf16_round, _emulate_bf16_on_cpu, build_quantized_module
from markat.quantization.smoothing import _materialize_owned
from markat.report import RewriteEvent

_EMBEDDER_TYPES = (nn.Linear, nn.Conv2d, nn.Embedding)
_NORM_TYPES = (nn.LayerNorm, nn.RMSNorm)
_LAYOUT_METHODS = frozenset({"view", "reshape", "transpose", "flatten", "permute", "contiguous", "mean"})
_HEAD_FUNCTIONS = frozenset({torch.flatten, torch.transpose, torch.reshape, torch.permute, torch.mean})
# Ops allowed INSIDE a branch (norm -> writer Linear); none may sit between the writer
# and the residual add: the conjugation folds only the writer's weight.
_CORE_FUNCTIONS = _HEAD_FUNCTIONS | frozenset({
    operator.getitem, operator.add, operator.mul, torch.add, getattr, F.gelu, F.silu, F.relu, torch.relu,
    torch.sigmoid, torch.softmax, F.softmax, torch.matmul, torch.mul, torch.split, torch.chunk,
})
# Elementwise nonlinearities that may sit ON the residual stream between blocks. Folding
# through them is impossible (a nonlinearity is not rotation-invariant); with insertion
# enabled they are wrapped in FWHT counter-rotation pairs instead of skipping the
# component. Functional spellings only, matching the _CORE_FUNCTIONS convention;
# module-spelled activations stay opaque this slice.
_STREAM_NONLINEAR_FUNCTIONS = frozenset({F.gelu, F.silu, torch.relu})

def build_sylvester_hadamard(dim: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32):
    """Build the exact orthonormal Sylvester Walsh-Hadamard matrix (``Q^T Q = I``).

    Sylvester recursion normalized by ``1/sqrt(dim)``; requires a power-of-two ``dim`` (otherwise ``None``:
    the component is skipped). ``dim >= 4`` is symmetric, ``det = +1``; the ``dim == 2`` reflection is
    sign-adjusted to keep ``det = +1`` while orthonormal."""
    if dim < 2 or dim & (dim - 1) != 0:
        return None
    q = torch.tensor([[1.0]], dtype=torch.float64)  # exact recursion, normalized before the dtype cast
    n = 1
    while n < dim:
        q = torch.cat([torch.cat([q, q], dim=1), torch.cat([q, -q], dim=1)], dim=0)
        n *= 2
    q = q / math.sqrt(float(dim))
    if dim == 2:
        q[:, 1] = -q[:, 1]  # base-case reflection -> proper rotation
    return q.to(device=device, dtype=dtype)

def _passthrough(node: fx.Node, core: bool = False) -> bool:
    if node.op == "call_method":
        return str(node.target) in _LAYOUT_METHODS or (core and str(node.target) in ("chunk", "split"))
    return node.op == "call_function" and node.target in (_CORE_FUNCTIONS if core else _HEAD_FUNCTIONS)

def _norm_width(mod: nn.Module | None) -> int | None:
    return int(mod.normalized_shape[0]) if isinstance(mod, _NORM_TYPES) and len(mod.normalized_shape) == 1 else None

def _back_to_module(node: fx.Node | None) -> fx.Node | None:
    while node is not None and node.op in ("call_function", "call_method"):
        if not _passthrough(node):
            return None
        node = node.args[0] if node.args and isinstance(node.args[0], fx.Node) else None
    return node if node is not None and node.op == "call_module" else None

def _gain(norm: nn.Module, dim: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Fold arithmetic runs at float32 or wider: half-precision gains upcast exactly as before, float64
    # gains (the insertion gate's probe arms) stay float64 instead of being downcast.
    gamma = (
        norm.weight.detach().to(torch.promote_types(norm.weight.dtype, torch.float32))
        if norm.weight is not None
        else torch.ones(dim)
    )
    beta = (
        norm.bias.detach().to(torch.promote_types(norm.bias.dtype, torch.float32))
        if isinstance(norm, nn.LayerNorm) and norm.bias is not None
        else None
    )
    return gamma, beta

def _branch_norm_and_inputs(writer: fx.Node, modules: dict[str, nn.Module], dim: int):
    norm, seen, calls = None, set(), []
    work = [a for a in writer.args if isinstance(a, fx.Node)]
    while work:
        node = work.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op == "call_module":
            mod = modules[str(node.target)]
            width = _norm_width(mod)
            if width is not None:
                if width != dim or (norm is not None and norm != node.target):
                    return None, [], "unsupported_norm_kind_mix"
                norm = node.target
                continue
            if not isinstance(mod, nn.Linear):
                return None, [], "unsupported_branch_structure"
            calls.append(node)
        elif not _passthrough(node, core=True):
            return None, [], "unsupported_branch_structure"
        work.extend(a for a in node.args if isinstance(a, fx.Node))
    if norm is None:
        return None, [], "unsupported_branch_structure"
    inputs = [n for n in [writer, *calls] if any(getattr(a, "target", None) == norm for a in n.args if isinstance(a, fx.Node))]
    return norm, inputs, None

def _anchored_heads(gm: fx.GraphModule, modules: dict[str, nn.Module]):
    """``(final-norm, head Linears)`` per norm whose consumers reach a graph output, plus rejected anchors."""
    results, rejected_anchors = [], []
    for node in gm.graph.nodes:
        if node.op != "call_module" or _norm_width(modules.get(str(node.target))) is None:
            continue
        frontier, seen, heads = [(u, False) for u in node.users], set(), []
        anchored = rejected = False
        while frontier:
            u, past = frontier.pop()
            if (u, past) in seen:
                continue
            seen.add((u, past))
            if u.op == "output":
                if past:
                    anchored = True
                else:
                    rejected = True  # a raw norm-value edge straight to a graph output
            elif u.op == "call_module" and isinstance(modules[str(u.target)], nn.Linear):
                if not past:
                    heads.append(u)
                frontier.extend((v, True) for v in u.users)  # reachability only past a head
            elif _passthrough(u):
                frontier.extend((v, past) for v in u.users)
            else:
                rejected = rejected or not past  # unfolded consumer of the raw norm value
        if rejected:
            rejected_anchors.append(node.name)
        elif anchored:
            results.append((node, heads))
    return results, rejected_anchors

def _absorb_stream_nonlinearities(
    cur: fx.Node | None, boundary: tuple[fx.Node, ...]
) -> tuple[fx.Node | None, tuple[fx.Node, ...], list[fx.Node], str | None]:
    """Walk a run of stream-nonlinearity nodes backward, extending the boundary path.

    Every user of every absorbed node must already be in the stream boundary —
    the anchor, a previously absorbed nonlinearity of the run, or the
    (norm_node, residual add) pair of the block just above it. A consumer
    outside the boundary (a raw graph-output edge, or a mid-graph tap like an
    aux head) would be silently re-based by the inserted counter-rotation
    while reading original-basis values, so any such user refuses the anchor
    (a non-``None`` reason). A non-node input is likewise not a stream
    boundary.
    """
    absorbed: list[fx.Node] = []
    while isinstance(cur, fx.Node) and cur.op == "call_function" and cur.target in _STREAM_NONLINEAR_FUNCTIONS:
        if not cur.args or not isinstance(cur.args[0], fx.Node) or any(u not in boundary for u in cur.users):
            return None, boundary, [], "unsupported_stream_consumer"
        absorbed.append(cur)
        boundary = (*boundary, cur)
        cur = cur.args[0]
    return cur, boundary, absorbed, None


def _identify_component(
    gm: fx.GraphModule, anchor: fx.Node, modules: dict[str, nn.Module], heads: list[fx.Node],
    accept_nonlinear: bool = False,
):
    dim = _norm_width(modules[str(anchor.target)])
    by_target = {str(n.target): n for n in gm.graph.nodes if n.op == "call_module"}
    blocks, cur = [], anchor.args[0]
    kinds = {type(modules[str(anchor.target)])}
    boundary: tuple[fx.Node, ...] = (anchor,)
    boundaries: list[fx.Node] = []
    if accept_nonlinear:
        cur, boundary, absorbed, reason = _absorb_stream_nonlinearities(cur, boundary)
        if reason is not None:
            return anchor.name, reason
        boundaries.extend(absorbed)
    while isinstance(cur, fx.Node) and cur.op == "call_function" and cur.target in (operator.add, torch.add):
        writer = carry = norm = w_ins = None
        reason = None
        for a, b in ((cur.args[0], cur.args[1]), (cur.args[1], cur.args[0])):
            candidate = _back_to_module(b)
            if candidate is None:
                continue
            # only the ordering whose writer's branch BFS reaches a norm is the branch
            norm, w_ins, bfs_reason = _branch_norm_and_inputs(candidate, modules, dim)
            if bfs_reason is None:
                writer, carry = candidate, a
                break
            reason = bfs_reason if reason is None else reason
        if writer is None:
            return anchor.name, reason or "unsupported_branch_structure"
        if not isinstance(modules[str(writer.target)], nn.Linear) or modules[str(writer.target)].out_features != dim:
            return str(writer.target), "unsupported_branch_structure"
        norm_node = by_target[norm]
        if norm_node.args[0] is not carry or any(u not in w_ins for u in norm_node.users):
            return norm, "unsupported_stream_consumer"
        if any(u not in boundary for u in cur.users) or any(u not in (norm_node, cur) for u in carry.users):
            return anchor.name, "unsupported_stream_consumer"
        blocks.append((norm, w_ins, str(writer.target)))
        kinds.add(type(modules[norm]))
        boundary = (*boundary, norm_node, cur)
        cur = carry
        if accept_nonlinear:
            cur, boundary, absorbed, reason = _absorb_stream_nonlinearities(cur, boundary)
            if reason is not None:
                return anchor.name, reason
            boundaries.extend(absorbed)
    source = _back_to_module(cur) if isinstance(cur, fx.Node) else None
    if source is None or not isinstance(modules[str(source.target)], _EMBEDDER_TYPES) or any(
        u not in boundary for u in cur.users
    ):
        return anchor.name, "unsupported_stream_source"
    emb = modules[str(source.target)]
    if isinstance(emb, nn.Conv2d) and emb.groups != 1:
        # Grouped/depthwise rows read disjoint input-channel subsets, so mixing
        # output rows would smear weights onto inputs they never read: refuse.
        return anchor.name, "unsupported_grouped_conv_writer"
    if isinstance(emb, nn.Conv2d) and emb.out_channels != dim:
        return anchor.name, "unsupported_stream_source"
    if len(kinds) != 1:
        return anchor.name, "unsupported_norm_kind_mix"
    return {"dim": dim, "blocks": blocks, "heads": heads, "emb": str(source.target), "boundaries": boundaries,
            "ln": issubclass(kinds.pop(), nn.LayerNorm)}

def _fold(module: nn.Module, mat: torch.Tensor, beta: torch.Tensor | None = None, write: bool = False) -> None:
    with torch.no_grad():
        # Compute dtype preserves the historical float32 floor for half-precision weights while letting
        # float64 probe arms (the insertion gate) fold in float64; for float32 modules this is identity.
        w = module.weight.detach()
        # floored at float32 on BOTH paths: the writer matrix carries the parameter
        # dtype, so an unfloored promote would compute half-precision writer folds
        # in half precision while the reader path floors through ``_gain``
        compute = torch.promote_types(torch.promote_types(w.dtype, mat.dtype), torch.float32)
        w = w.to(compute)
        mat = mat.to(compute)
        if isinstance(module, nn.Embedding):
            module.weight.copy_((w @ mat.t()).to(module.weight.dtype))
            return
        if isinstance(module, nn.Conv2d):
            shape = tuple(w.shape)
            module.weight.copy_((mat @ w.reshape(shape[0], -1)).to(module.weight.dtype).reshape(shape))
        else:
            module.weight.copy_(((mat @ w) if write else (w @ mat)).to(module.weight.dtype))
        if module.bias is not None:
            b = module.bias.detach().to(compute)
            module.bias.copy_(
                ((mat @ b) if write else (b if beta is None else b + w @ beta.to(compute))).to(module.bias.dtype)
            )

def rotate_residual_streams(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    *,
    enable_fwht_insertion: bool = False,
    fwht_min_sqnr_gain_db: float = 3.0,
    calibration_batches: list[tuple[Any, ...]] | None = None,
    _force_insertion: bool = False,
) -> tuple[list[dict], list[tuple[str, str]]]:
    """Identify and conjugate every connected residual component; returns (components, skips) records.

    With ``enable_fwht_insertion`` the identification also accepts components whose stream
    crosses elementwise nonlinearities between blocks; each is measured against the
    static-INT8 SQNR gate and its counter-rotation pairs inserted only when the measured
    gain exceeds ``fwht_min_sqnr_gain_db``. ``_force_insertion`` bypasses the gate (the
    gate's own with-rotation probe arm and the mutation tests use it).
    """
    components, skips = [], []
    modules = dict(gm.named_modules())
    anchors, rejected = _anchored_heads(gm, modules)
    skips.extend((name, "unsupported_stream_consumer") for name in rejected)
    graph_mutated = False
    for anchor, heads in anchors:
        key = next_rewrite_key(gm, "outlier_smoothing", "residual_stream_rotation")
        if skip_rewrites and key in skip_rewrites:
            continue
        comp = _identify_component(gm, anchor, modules, heads, accept_nonlinear=enable_fwht_insertion)
        if isinstance(comp, tuple):
            skips.append(comp); continue
        dim = comp["dim"]
        param = next(modules[comp["emb"]].parameters())
        q = build_sylvester_hadamard(dim, device=param.device, dtype=param.dtype)
        if q is None:
            skips.append((anchor.name, "stream_dim_not_power_of_two")); continue
        occurrences = [(comp["emb"], None, "emb")] + [(str(c.target), None, "head") for c in heads]
        for block_index, (_, inputs, writer_name) in enumerate(comp["blocks"]):
            occurrences += [(str(c.target), block_index, "reader") for c in inputs]
            occurrences.append((writer_name, block_index, "writer"))
        roles_by_path: dict[str, list] = {}
        for path, block, role in occurrences:
            roles_by_path.setdefault(path, []).append((block, role))
        owners: dict[int, str] = {}
        tied = False
        for path, roles in roles_by_path.items():
            # the minimal residual branch x + fc(norm(x)) folds fc as both the block's
            # reader and writer: the dual role composes exactly (Q^T P W diag(gamma) Q).
            # Every other repetition shares one weight across roles or blocks and would
            # fold it twice under the owned copies.
            dual = len(roles) == 2 and roles[0][0] == roles[1][0] and {r[1] for r in roles} == {"reader", "writer"}
            if len(roles) > 1 and not dual:
                tied = True
            mod = modules[path]
            for param in (mod.weight, getattr(mod, "bias", None)):
                if param is not None and owners.setdefault(id(param), path) != path:
                    tied = True
        if tied:
            skips.append((anchor.name, "tied_weights_unsupported")); continue
        gate_numbers: dict[str, float] | None = None
        inserted_pairs = 0
        if comp["boundaries"]:
            if comp["ln"] or dim < 4:
                # LayerNorm components fold the mean-centering projection P into the stream
                # writers: an inserted FWHT pair undoes the rotation Q but not P, so the
                # nonlinearity would see the stream shifted by the accumulated mean-part.
                # dim < 4: the dim-2 fold matrix is sign-adjusted for det = +1, not the
                # symmetric self-inverse matrix the FWHT butterfly implements.
                skips.append((anchor.name, "fwht_mean_centering_blocks_insertion" if comp["ln"] else "fwht_dim_unsupported"))
                continue
            if not _force_insertion and calibration_batches is None:
                skips.append((anchor.name, "fwht_gate_unmeasured")); continue
            if not _force_insertion:
                approved, without_db, with_db = _fwht_insertion_gate(
                    gm, comp, fwht_min_sqnr_gain_db, calibration_batches
                )
                if not approved:
                    skips.append((anchor.name, "fwht_gain_below_threshold")); continue
                gate_numbers = {"sqnr_without_db": without_db, "sqnr_with_db": with_db}
            inserted_pairs = _insert_fwht_pairs(gm, anchor.name, comp["boundaries"], dim)
        # MKT-1310: on CPU BF16 these two products are raw ATen BF16 GEMMs, which
        # execute instructions some hosts lack (STATUS_ILLEGAL_INSTRUCTION,
        # 0xc000001d — the crash class PR #113 fixed for HalfPrecisionLinear/Conv
        # eager paths in ops.py; this Householder construction was its uncovered
        # sibling). Mirror that emulation exactly: BF16-rounded operands (exact
        # BF16 values held in FP32), contraction in FP32, result rounded back to
        # BF16 before ``_fold`` (which itself floors at FP32) consumes it. CUDA
        # BF16 GEMM is universally supported, so ``_emulate_bf16_on_cpu`` scopes
        # this to CPU and every other dtype/device keeps the native path.
        emulate_bf16 = _emulate_bf16_on_cpu(q, q.dtype)
        q_compute = _bf16_round(q) if emulate_bf16 else q
        ones = torch.ones(dim, device=q.device, dtype=q.dtype)
        eye = torch.eye(dim, device=q.device, dtype=q.dtype)
        if emulate_bf16:
            ones, eye = _bf16_round(ones), _bf16_round(eye)
        u = q_compute.t() @ ones
        write = ((eye - torch.outer(u, u) / dim) if comp["ln"] else eye) @ q_compute.t()
        if emulate_bf16:
            write = write.to(q.dtype)

        ln_fusions = sum(isinstance(modules[n], nn.LayerNorm) for n, _, _ in comp["blocks"])
        ln_fusions += int(isinstance(modules[str(anchor.target)], nn.LayerNorm))
        for norm_name, inputs, writer_name in comp["blocks"]:
            gamma, beta = _gain(modules[norm_name], dim)
            for call in inputs:
                _fold(_materialize_owned(gm, modules, str(call.target)), gamma.unsqueeze(1) * q, beta)
            _set_submodule(gm, norm_name, (bare := nn.RMSNorm(dim, eps=modules[norm_name].eps, elementwise_affine=False).eval()))
            modules[norm_name] = bare
            _fold(_materialize_owned(gm, modules, writer_name), write, write=True)
        gamma, beta = _gain(modules[str(anchor.target)], dim)
        for call in heads:
            _fold(_materialize_owned(gm, modules, str(call.target)), gamma.unsqueeze(1) * q, beta)
        anchor_name = str(anchor.target)
        _set_submodule(gm, anchor_name, (bare := nn.RMSNorm(dim, eps=modules[anchor_name].eps, elementwise_affine=False).eval()))
        modules[anchor_name] = bare
        _fold(_materialize_owned(gm, modules, comp["emb"]), write, write=True)
        components.append({
            "rewrite_id": key, "anchor": anchor.name, "stream_dim": dim, "blocks": len(comp["blocks"]),
            "layernorm_fusions": ln_fusions,
            "fused_linears": sum(len(i) for _, i, _ in comp["blocks"]) + len(comp["blocks"]) + len(heads),
            "inserted_fwht": 2 * inserted_pairs, **(gate_numbers or {}),
        })
        graph_mutated = graph_mutated or inserted_pairs > 0
    if graph_mutated:
        gm.recompile()  # inserted call_module nodes are live only after recompile
    return components, skips


def _component_linear_paths(comp: dict) -> list[str]:
    """Every projection-module path the component's fold touches (deduped, in order)."""
    paths = [comp["emb"], *(str(call.target) for call in comp["heads"])]
    for _, inputs, writer_name in comp["blocks"]:
        paths.extend([*(str(call.target) for call in inputs), writer_name])
    return list(dict.fromkeys(paths))


def _extract_output_tensors(out: Any) -> list[torch.Tensor]:
    """Every tensor leaf of a graph output, depth-first in container order."""
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (tuple, list)):
        tensors: list[torch.Tensor] = []
        for item in out:
            tensors.extend(_extract_output_tensors(item))
        return tensors
    if isinstance(out, dict):
        tensors = []
        for item in out.values():
            tensors.extend(_extract_output_tensors(item))
        return tensors
    return []


def _output_reference_tensor(out: Any) -> torch.Tensor | None:
    """Per-batch flattened concatenation of every tensor output.

    Returns shape ``(batch, total_numel)`` when the outputs share a leading
    batch dim (scalar outputs broadcast on it), so the gate's per-batch
    ``reshape(-1)`` flattening keeps its exact single-output semantics.
    Outputs with disagreeing leading dims fall back to one flattened
    per-forward vector of shape ``(1, N)``. ``None`` when the output carries
    no tensor at all. Mirrors the profiler's all-output reference with
    identical semantics; duplicated here because this base predates that
    helper -- unify to a shared import when it lands.
    """
    tensors = _extract_output_tensors(out)
    if not tensors:
        return None
    detached = [t.detach() for t in tensors]
    batch = next((t.shape[0] for t in detached if t.ndim >= 1), None)
    if batch is not None and all(t.ndim == 0 or t.shape[0] == batch for t in detached):
        parts = [
            t.reshape(1, 1).expand(batch, 1) if t.ndim == 0 else t.reshape(batch, -1)
            for t in detached
        ]
        return torch.cat(parts, dim=1)
    return torch.cat([t.reshape(-1) for t in detached]).unsqueeze(0)


def _output_signature(out: Any) -> tuple[tuple[int, ...], ...]:
    """Per-output tensor shapes in extraction order (count + shape identity)."""
    return tuple(tuple(t.shape) for t in _extract_output_tensors(out))


def _fwht_insertion_gate(
    gm: fx.GraphModule,
    comp: dict,
    min_gain_db: float,
    batches: list[tuple[Any, ...]],
) -> tuple[bool, float, float]:
    """Measured cost gate: insert FWHT pairs only when static-INT8 SQNR improves.

    The ticket's cost rule — insert only when the W8A8/FP8/NVFP4 distortion savings
    exceed the O(D log D) kernel cost — realized as a measurement: the component's
    projections are quantized with the pipeline's ``INT8_STATIC_QDQ`` modules, each
    arm calibrated by the pipeline's own profiler on the same fixed calibration
    batches. The measured quantity is the WHOLE-MODEL output SQNR against the
    unmodified FP32 model (the aggregate distortion the artifact would deploy with,
    not the component's marginal distortion), without the rotation and with the
    rotation + inserted pairs. Every tensor output of the graph enters the
    measurement (batch-flattened concatenation, MKT-1375): a rotation that
    helps the primary output but degrades a later one must not certify. An
    arm whose output count or shapes differ from the reference declines
    (-inf) instead of comparing misaligned flattened vectors. Approved only
    when the measured gain strictly exceeds ``min_gain_db``. Deterministic;
    no wall-clock enters the decision.

    Both arms are measured in float64 on deep-copied probes. The float32 statistic
    this gate used previously is discontinuous under kernel-level rounding
    differences: quantizer tie-flips amplify a ~1e-6 relative activation difference
    (AVX2 vs AVX-512 vs scalar CPU dispatch) into >1 dB of measured-gain movement,
    so a fixture sitting within that band of the threshold approved on some hosts
    and refused on others. In float64 the same variation moves the measured gain by
    <1e-3 dB (pinned by ``test_gate_gain_is_cpu_dispatch_invariant``), making the
    recorded decision reproducible across hosts by construction. A probe graph that
    cannot evaluate in float64 at all is unmeasurable by this gate and refuses,
    exactly like the existing no-output-tensor path — refusal never inserts.
    """
    def all_outputs(
        graph: fx.GraphModule, probe_batches: list[tuple[Any, ...]]
    ) -> tuple[torch.Tensor, list[tuple[tuple[int, ...], ...]]] | None:
        flattened: list[torch.Tensor] = []
        signatures: list[tuple[tuple[int, ...], ...]] = []
        with torch.no_grad():
            for batch in probe_batches:
                out = graph(*batch)
                reference = _output_reference_tensor(out)
                if reference is None:
                    return None
                flattened.append(reference.detach().double().reshape(-1).cpu())
                signatures.append(_output_signature(out))
        return torch.cat(flattened), signatures

    def sqnr_db(reference: torch.Tensor, approximated: torch.Tensor) -> float:
        # float64 sums with the same caps as FidelityMetrics: diff_norm <= 1e-12 -> 120 dB,
        # ref_norm <= 1e-12 -> 0 dB (squared forms of the same thresholds)
        diff = reference - approximated
        diff_power = float((diff * diff).sum())
        if diff_power <= 1e-24:
            return 120.0
        ref_power = float((reference * reference).sum())
        if ref_power <= 1e-24:
            return 0.0
        return 10.0 * math.log10(ref_power / diff_power)

    def double_batches() -> list[tuple[Any, ...]]:
        def conv(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                # Only floating/complex tensors promote: integral indices (e.g.
                # Embedding lookups) and bool masks keep their dtype, or the
                # float64 probe graph fails lookup and refuses forever.
                return value.double() if value.is_floating_point() or value.is_complex() else value
            if isinstance(value, tuple):
                return tuple(conv(v) for v in value)
            if isinstance(value, list):
                return [conv(v) for v in value]
            if isinstance(value, dict):
                return {k: conv(v) for k, v in value.items()}
            return value

        return [conv(batch) for batch in batches]

    try:
        probe_gm = copy.deepcopy(gm).double()  # the caller's model is never touched
        probe_batches = double_batches()
        measured = all_outputs(probe_gm, probe_batches)
        if measured is None:
            return False, float("-inf"), float("-inf")
        references, reference_signatures = measured

        def arm(with_rotation: bool) -> float:
            probe = copy.deepcopy(probe_gm)
            if with_rotation:
                rotate_residual_streams(
                    probe, enable_fwht_insertion=True, fwht_min_sqnr_gain_db=min_gain_db,
                    calibration_batches=list(probe_batches), _force_insertion=True,
                )
            stats = CalibrationProfiler().collect_layer_activations_and_sensitivity(probe, probe_batches).layer_stats
            for path in _component_linear_paths(comp):
                # an Embedding source has no INT8 lowering: only Linears/Convs quantize
                quantized = build_quantized_module(probe.get_submodule(path), QuantScheme.INT8_STATIC_QDQ, stats=stats.get(path))
                if quantized is not None:
                    _set_submodule(probe, path, quantized)
            measured_arm = all_outputs(probe, probe_batches)
            if measured_arm is None:
                return float("-inf")
            approximated, signatures = measured_arm
            if signatures != reference_signatures:
                return float("-inf")  # output count/shape mismatch: never compare misaligned
            return sqnr_db(references, approximated)

        without_db, with_db = arm(False), arm(True)
        if without_db == float("-inf") or with_db == float("-inf"):
            # An arm that cannot be measured (no output tensor, or output
            # count/shape mismatch against the reference) never approves:
            # a -inf without-arm would otherwise manufacture infinite gain.
            return False, without_db, with_db
    except Exception:
        # A graph that cannot be probed in float64 is unmeasurable here: refuse by
        # name upstream (fwht_gain_below_threshold) rather than inserting blind.
        return False, float("-inf"), float("-inf")
    return with_db - without_db > min_gain_db, without_db, with_db


def _insert_fwht_pairs(gm: fx.GraphModule, anchor_name: str, boundaries: list[fx.Node], dim: int) -> int:
    """Insert an ``(FWHT, FWHT)`` counter-rotation pair around each stream nonlinearity: the
    first member returns the rotated stream to the original basis so the nonlinearity computes
    unchanged values, the second re-enters the rotated basis for the folded consumers. Returns
    the number of pairs (two graph ops each)."""
    inserted = 0
    for index, node in enumerate(boundaries):
        tail = node.args[0]
        if not isinstance(tail, fx.Node):  # identification guarantees a stream boundary
            raise RuntimeError("fwht insertion reached a non-node stream boundary")
        pre_name, post_name = f"{anchor_name}_fwht_pre_{index}", f"{anchor_name}_fwht_post_{index}"
        gm.add_submodule(pre_name, FastWalshHadamard(dim))  # call_module validates existence
        gm.add_submodule(post_name, FastWalshHadamard(dim))
        with gm.graph.inserting_before(node):
            pre = gm.graph.call_module(pre_name, args=(tail,))
        node.args = (pre,)
        with gm.graph.inserting_after(node):
            post = gm.graph.call_module(post_name, args=(node,))
        for user in list(node.users):  # every consumer (norm + residual add) now reads the re-rotated value
            if user is not post:
                user.replace_input_with(node, post)
        inserted += 1
    return inserted

def apply_residual_stream_rotations(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    *,
    enable_fwht_insertion: bool = False,
    fwht_min_sqnr_gain_db: float = 3.0,
    calibration_batches: list[tuple[Any, ...]] | None = None,
) -> list[RewriteEvent]:
    """Opt-in quantization pre-pass: conjugate residual streams by Hadamard ``Q``.

    Zero inserted operators for fully foldable components; with
    ``enable_fwht_insertion``, components whose stream crosses a nonlinearity
    gain measured, gate-approved ``(FWHT, FWHT)`` counter-rotation pairs.
    """
    components, _ = rotate_residual_streams(
        gm,
        skip_rewrites=skip_rewrites,
        enable_fwht_insertion=enable_fwht_insertion,
        fwht_min_sqnr_gain_db=fwht_min_sqnr_gain_db,
        calibration_batches=calibration_batches,
    )
    events = []
    for c in components:
        description = (
            f"Conjugated residual stream (dim={c['stream_dim']}, blocks={c['blocks']}, "
            f"layernorm_fusions={c['layernorm_fusions']}, fused_linears={c['fused_linears']})"
            " by an orthonormal Sylvester Walsh-Hadamard matrix: "
        )
        if c["inserted_fwht"]:
            description += (
                f"{c['inserted_fwht']} inserted FastWalshHadamard ops "
                f"(static-INT8 SQNR {c['sqnr_without_db']:.2f} -> {c['sqnr_with_db']:.2f} dB)"
            )
        else:
            description += "0 inserted operators"
        events.append(
            RewriteEvent(
                "outlier_smoothing", "residual_stream_rotation", description,
                rewrite_id=c["rewrite_id"], target_nodes=(c["anchor"],),
            )
        )
    if events:
        gm.recompile()
    return events
