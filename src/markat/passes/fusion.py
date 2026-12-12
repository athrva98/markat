# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Horizontal sibling Linear fusion (e.g., QKV / SwiGLU) and graph-level CSE / identity cleanup."""

from __future__ import annotations

from collections import defaultdict
import math
import operator
from typing import Any, Sequence

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.diagnostics.provenance import next_rewrite_key
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.frontend.metadata import resolve_attr
from markat.quantization.protection import is_protected_module
from markat.report import RewriteEvent


def _cse_key_component(value: Any) -> Any:
    """CSE key component that keeps ``-0.0`` distinct from ``+0.0``.

    ``-0.0 == 0.0`` and their hashes agree, so a raw args tuple would merge
    ``x + -0.0`` with ``x + 0.0`` and flip a negative-zero input's sign
    (MKT-1306). Floats therefore key on (value, sign bit); tuples recurse.
    Every other value (including unhashable containers, which the caller's
    ``hash()`` guard then skips exactly as before) is passed through.
    """
    if isinstance(value, float):
        return ("__cse_float__", value, math.copysign(1.0, value))
    if isinstance(value, tuple):
        return tuple(_cse_key_component(item) for item in value)
    return value


#: ``call_function`` targets the functional sibling matcher accepts: the
#: spelling FX symbolic tracing records for ``F.linear`` and the
#: ``torch.export`` spelling for the same op.
_LINEAR_FUNCTION_TARGETS = (F.linear, torch.ops.aten.linear.default)


def _make_fused_linear(
    *,
    in_features: int,
    total_out: int,
    dtype: torch.dtype,
    device: torch.device,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> nn.Linear:
    """Build the fused ``nn.Linear`` shared by both sibling matchers.

    The fused weights are ordinary ``nn.Linear`` Parameters on a submodule
    registered with ``gm.add_submodule`` by the caller, so they are reachable
    from ``state_dict`` exactly like the originals (MKT-1312: never bare
    buffers or orphaned top-level parameters). A missing bias in a mixed
    group contributes zeros, matching the historical ``call_module`` path;
    the functional matcher never mixes bias presence (it declines instead).
    """
    has_any_bias = any(bias is not None for bias in biases)
    fused_lin = nn.Linear(in_features, total_out, bias=has_any_bias, dtype=dtype, device=device)
    with torch.no_grad():
        fused_lin.weight.copy_(torch.cat([weight.detach() for weight in weights], dim=0))
        if has_any_bias and fused_lin.bias is not None:
            # ``weights``/``biases`` are parallel: the zero block for a
            # missing bias is sized by that sibling's out_features.
            cat_biases = [
                bias.detach()
                if bias is not None
                else torch.zeros(int(weights[i].shape[0]), dtype=dtype, device=device)
                for i, bias in enumerate(biases)
            ]
            fused_lin.bias.copy_(torch.cat(cat_biases, dim=0))
    fused_lin.eval()
    for param in fused_lin.parameters():
        param.requires_grad_(False)
    return fused_lin


def _tensor_arg(
    gm: fx.GraphModule, arg: Any, kind: str
) -> tuple[torch.Tensor | None, tuple[str, Any] | None, str | None]:
    """Resolve a weight/bias argument to ``(tensor, identity_key, decline_reason)``.

    Only two forms are supported, both verified on traced/exported graphs:
    a ``get_attr`` node naming a tensor registered on ``gm``, and a tensor
    carried directly as the argument. Anything else (a placeholder, a
    computed node, a non-tensor) declines rather than guessing.
    """
    if isinstance(arg, fx.Node):
        if arg.op != "get_attr":
            return None, None, (
                f"unsupported {kind} form: {arg.op} node {arg.name!r} "
                f"(expected a get_attr node or a tensor)"
            )
        target = str(arg.target)
        try:
            value = resolve_attr(gm, target)
        except (AttributeError, TypeError) as exc:
            return None, None, f"unresolvable {kind} get_attr {target!r} ({type(exc).__name__}: {exc})"
        if not isinstance(value, torch.Tensor):
            return None, None, (
                f"unsupported {kind} form: get_attr {target!r} resolves to "
                f"{type(value).__name__}, not a tensor"
            )
        return value, ("get_attr", target), None
    if isinstance(arg, torch.Tensor):
        return arg, ("tensor", id(arg)), None
    return None, None, (
        f"unsupported {kind} form: {type(arg).__name__} (expected a get_attr node or a tensor)"
    )


def _parse_functional_linear(
    gm: fx.GraphModule, node: fx.Node
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse one ``F.linear``/``aten.linear`` node, or return a decline reason."""
    extra_kwargs = sorted(set(node.kwargs) - {"bias"})
    if extra_kwargs:
        return None, f"unsupported kwargs {extra_kwargs} (expected at most 'bias')"
    if len(node.args) not in (2, 3):
        return None, (
            f"unsupported argument count {len(node.args)} (expected input, weight[, bias])"
        )
    weight, weight_key, err = _tensor_arg(gm, node.args[1], "weight")
    if err is not None or weight is None or weight_key is None:
        return None, err or "unsupported weight form"
    if weight.is_meta:
        return None, "weight tensor is a meta tensor with no concrete storage"
    if weight.is_sparse:
        return None, "weight tensor is sparse (expected a dense 2D weight)"
    if weight.ndim != 2:
        return None, f"weight is not 2D [out, in] (shape {tuple(weight.shape)})"
    if weight.shape[0] == 0 or weight.shape[1] == 0:
        return None, f"weight has a degenerate shape {tuple(weight.shape)}"
    bias_arg = node.args[2] if len(node.args) == 3 else node.kwargs.get("bias")
    bias: torch.Tensor | None = None
    if bias_arg is not None:
        bias_tensor, _bias_key, err = _tensor_arg(gm, bias_arg, "bias")
        if err is not None or bias_tensor is None:
            return None, err or "unsupported bias form"
        if bias_tensor.is_meta:
            return None, "bias tensor is a meta tensor with no concrete storage"
        if bias_tensor.is_sparse:
            return None, "bias tensor is sparse (expected a dense 1D bias)"
        if bias_tensor.ndim != 1 or bias_tensor.shape[0] != weight.shape[0]:
            return None, (
                f"bias shape mismatch: bias shape {tuple(bias_tensor.shape)} "
                f"vs weight out_features {int(weight.shape[0])}"
            )
        bias = bias_tensor
    return {"weight": weight, "weight_key": weight_key, "bias": bias}, None


def _functional_sibling_is_protected(node: fx.Node, patterns: Sequence[str]) -> bool:
    """True when a functional sibling's weight/bias path is precision-locked.

    The lock is name-based (MKT-230): for the functional form the names the
    planner can match are the ``get_attr`` targets (``gate_proj.weight``),
    which contain the owning module's path as a substring.
    """
    if not patterns:
        return False
    names: list[str] = []
    candidates: list[Any] = []
    if len(node.args) > 1:
        candidates.append(node.args[1])
    if len(node.args) > 2:
        candidates.append(node.args[2])
    if "bias" in node.kwargs:
        candidates.append(node.kwargs["bias"])
    for cand in candidates:
        if isinstance(cand, fx.Node) and cand.op == "get_attr":
            names.append(str(cand.target))
    orig = node.meta.get("orig_module_name")
    if orig is not None:
        names.append(str(orig))
    return any(is_protected_module(name, patterns) for name in names)


def fuse_horizontal_linears(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    protected_module_patterns: Sequence[str] = (),
) -> list[RewriteEvent]:
    """Fuse 2+ sibling `nn.Linear` ops sharing the same input tensor into one GEMM + `torch.split`.

    Two sibling spellings are matched, in this order so rewrite keys for the
    historical spelling do not shift: ``call_module`` nodes targeting an
    exact ``nn.Linear`` (mixed bias presence zero-fills, as before), and
    ``call_function`` ``F.linear``/``aten.linear`` nodes as emitted by the
    trace-auto and export frontends when a block is decomposed (MKT-1319).
    The functional matcher is stricter: bias must be present on every
    sibling or on none. A functional group that cannot fuse is left
    unchanged and reported as a ``sibling_linear_fusion_declined`` event
    carrying the reason -- never a silent skip.

    A sibling whose module path matches ``protected_module_patterns`` is never
    merged (MKT-230): the fused module's generated name matches no protection
    pattern, so the name-based precision lock would silently stop applying to
    its weights and the planner could plan INT8 for FP32/FP16/BF16-only heads.
    """
    events: list[RewriteEvent] = []
    fused_any = False
    modules = dict(gm.named_modules())
    existing_names = {name for name, _ in gm.named_modules()}

    # Group Linear call_module nodes by their single input FX node
    groups: dict[fx.Node, list[fx.Node]] = defaultdict(list)
    for node in gm.graph.nodes:
        if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            mod = modules.get(str(node.target))
            if type(mod) is nn.Linear:
                groups[node.args[0]].append(node)

    fuse_idx = 0
    for src_node, siblings in groups.items():
        if len(siblings) < 2:
            continue
        # Precision-locked members are excluded before any fusion decision:
        # their weights must stay under module paths the planner still
        # protects. The list preserves graph order, so [0] below remains the
        # topologically earliest fuseable sibling.
        fuseable = [
            sib
            for sib in siblings
            if not is_protected_module(str(sib.target), protected_module_patterns)
        ]
        if len(fuseable) < 2:
            continue
        lin_mods = [modules[str(s.target)] for s in fuseable]
        assert all(isinstance(m, nn.Linear) for m in lin_mods)

        # Ensure compatible in_features, dtype, and device
        in_f = lin_mods[0].in_features
        dtype = lin_mods[0].weight.dtype
        device = lin_mods[0].weight.device
        if not all(m.in_features == in_f and m.weight.dtype == dtype and m.weight.device == device for m in lin_mods):
            continue
        key = next_rewrite_key(gm, "horizontal_fusion", "sibling_linear_fusion")
        if skip_rewrites and key in skip_rewrites:
            continue
        carried = tuple(
            lineage
            for lineage in (s.meta.get("markat_lineage") for s in fuseable)
            if lineage is not None
        )

        split_sizes = [m.out_features for m in lin_mods]
        total_out = sum(split_sizes)

        fused_lin = _make_fused_linear(
            in_features=in_f,
            total_out=total_out,
            dtype=dtype,
            device=device,
            weights=[m.weight for m in lin_mods],
            biases=[m.bias for m in lin_mods],
        )

        while f"fused_horizontal_linear_{fuse_idx}" in existing_names or hasattr(
            gm, f"fused_horizontal_linear_{fuse_idx}"
        ):
            fuse_idx += 1
        fused_name = f"fused_horizontal_linear_{fuse_idx}"
        existing_names.add(fused_name)
        gm.add_submodule(fused_name, fused_lin)

        # Insert fused call right before the earliest sibling in topological order
        anchor = fuseable[0]
        with gm.graph.inserting_before(anchor):
            fused_call = gm.graph.call_module(fused_name, (src_node,))
            split_call = gm.graph.call_function(torch.split, (fused_call, split_sizes), {"dim": -1})
            for idx, sib in enumerate(fuseable):
                chunk_node = gm.graph.call_function(operator.getitem, (split_call, idx))
                chunk_node.meta.update(sib.meta)
                sib.replace_all_uses_with(chunk_node)

        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="sibling_linear_fusion",
                description=(
                    f"Fused {len(fuseable)} parallel Linear projections "
                    f"({[str(s.target) for s in fuseable]}) -> {fused_name} ({in_f} -> {total_out})"
                ),
                rewrite_id=key,
                target_nodes=(fused_call.name,),
                carried_lineage=carried,
            )
        )
        fused_any = True

    # Functional siblings (MKT-1319): F.linear / aten.linear call_function
    # nodes sharing one input, as the trace-auto and export frontends emit
    # for decomposed blocks (e.g. SwiGLU gate/up). Grouping is computed
    # after the call_module loop so the two spellings never claim the same
    # node, and dead-code cleanup is deferred to the single pass below so a
    # weight reached through both spellings still resolves here.
    def _record_decline(siblings_: list[fx.Node], reason: str) -> None:
        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="sibling_linear_fusion_declined",
                description=(
                    f"Declined horizontal fusion of {len(siblings_)} F.linear "
                    f"sibling(s) {[s.name for s in siblings_]}: {reason}; graph unchanged"
                ),
                target_nodes=tuple(s.name for s in siblings_),
            )
        )

    functional_groups: dict[fx.Node, list[fx.Node]] = defaultdict(list)
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target in _LINEAR_FUNCTION_TARGETS
            and node.args
            and isinstance(node.args[0], fx.Node)
        ):
            functional_groups[node.args[0]].append(node)

    for src_node, siblings in functional_groups.items():
        if len(siblings) < 2:
            continue
        fuseable = [
            sib
            for sib in siblings
            if not _functional_sibling_is_protected(sib, protected_module_patterns)
        ]
        if len(fuseable) < 2:
            _record_decline(
                siblings,
                "protected sibling(s) excluded by protected_module_patterns; "
                "fewer than 2 fuseable siblings remain",
            )
            continue
        parsed: list[dict[str, Any]] = []
        decline_reason: str | None = None
        for sib in fuseable:
            info, err = _parse_functional_linear(gm, sib)
            if err is not None or info is None:
                decline_reason = f"{err or 'unsupported weight form'} (node {sib.name})"
                break
            parsed.append(info)
        if decline_reason is None:
            weight_keys = [info["weight_key"] for info in parsed]
            weight_ids = [id(info["weight"]) for info in parsed]
            if len(set(weight_keys)) != len(weight_keys) or len(set(weight_ids)) != len(weight_ids):
                decline_reason = "siblings must have distinct weight tensors (shared weight)"
        if decline_reason is None:
            in_features_list = [int(info["weight"].shape[1]) for info in parsed]
            if len(set(in_features_list)) != 1:
                decline_reason = f"in_features mismatch: {in_features_list}"
        if decline_reason is None:
            dtype = parsed[0]["weight"].dtype
            device = parsed[0]["weight"].device
            if not all(info["weight"].dtype == dtype for info in parsed):
                decline_reason = (
                    f"weight dtype mismatch: {[str(info['weight'].dtype) for info in parsed]}"
                )
            elif not all(info["weight"].device == device for info in parsed):
                decline_reason = (
                    f"weight device mismatch: {[str(info['weight'].device) for info in parsed]}"
                )
        if decline_reason is None:
            bias_presence = [info["bias"] is not None for info in parsed]
            if any(bias_presence) and not all(bias_presence):
                decline_reason = (
                    f"bias presence mismatch: {[bool(p) for p in bias_presence]} "
                    "(expected bias on every sibling or none)"
                )
            elif all(bias_presence) and parsed:
                if not all(
                    info["bias"].dtype == dtype and info["bias"].device == device
                    for info in parsed
                ):
                    decline_reason = "bias dtype/device mismatch with the sibling weights"
        if decline_reason is not None:
            _record_decline(fuseable, decline_reason)
            continue

        key = next_rewrite_key(gm, "horizontal_fusion", "sibling_linear_fusion")
        if skip_rewrites and key in skip_rewrites:
            continue
        carried = tuple(
            lineage
            for lineage in (s.meta.get("markat_lineage") for s in fuseable)
            if lineage is not None
        )
        in_f = int(parsed[0]["weight"].shape[1])
        split_sizes = [int(info["weight"].shape[0]) for info in parsed]
        total_out = sum(split_sizes)
        fused_lin = _make_fused_linear(
            in_features=in_f,
            total_out=total_out,
            dtype=dtype,
            device=device,
            weights=[info["weight"] for info in parsed],
            biases=[info["bias"] for info in parsed],
        )
        while f"fused_horizontal_linear_{fuse_idx}" in existing_names or hasattr(
            gm, f"fused_horizontal_linear_{fuse_idx}"
        ):
            fuse_idx += 1
        fused_name = f"fused_horizontal_linear_{fuse_idx}"
        existing_names.add(fused_name)
        gm.add_submodule(fused_name, fused_lin)

        anchor = fuseable[0]
        with gm.graph.inserting_before(anchor):
            fused_call = gm.graph.call_module(fused_name, (src_node,))
            split_call = gm.graph.call_function(torch.split, (fused_call, split_sizes), {"dim": -1})
            for idx, sib in enumerate(fuseable):
                chunk_node = gm.graph.call_function(operator.getitem, (split_call, idx))
                chunk_node.meta.update(sib.meta)
                sib.replace_all_uses_with(chunk_node)

        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="sibling_linear_fusion",
                description=(
                    f"Fused {len(fuseable)} parallel F.linear projections "
                    f"({[s.name for s in fuseable]}) -> {fused_name} ({in_f} -> {total_out})"
                ),
                rewrite_id=key,
                target_nodes=(fused_call.name,),
                carried_lineage=carried,
            )
        )
        fused_any = True

    if fused_any:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
    return events


def eliminate_identities_and_cse(
    gm: fx.GraphModule,
    enable_cse: bool = True,
    skip_rewrites: set[str] | None = None,
) -> list[RewriteEvent]:
    """Remove identity slices/casts/dropouts and deduplicate common pure subexpressions."""
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())
    removed_identities = 0
    key = next_rewrite_key(gm, "cleanup", "identity_and_cse")
    # A bisect selection disables only the identity-elision half of this pass;
    # common-subexpression elimination is always kept because it is required by
    # later phases and is not a separately addressable transformation.
    skip_identities = bool(skip_rewrites and key in skip_rewrites)
    target_names: list[str] = []
    carried: list[Any] = []

    def _replaced(node: fx.Node, survivor: Any) -> None:
        if not isinstance(survivor, fx.Node):
            return
        lineage_raw = node.meta.get("markat_lineage")
        if lineage_raw is not None:
            carried.append(lineage_raw)
        target_names.append(survivor.name)

    # 1. Remove eval-time no-op modules (nn.Identity, nn.Dropout) and full-range slices
    identity_nodes = [] if skip_identities else list(gm.graph.nodes)
    for node in identity_nodes:
        if node.op == "call_module":
            mod = modules.get(str(node.target))
            if isinstance(mod, (nn.Identity, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
                if node.args:
                    _replaced(node, node.args[0])
                    node.replace_all_uses_with(node.args[0])
                    removed_identities += 1
        elif node.op == "call_function" and node.target is operator.getitem and len(node.args) == 2:
            idx_spec = node.args[1]
            # Detect x[:] or x[:, :, :] where all slice bounds are None
            if isinstance(idx_spec, slice) and idx_spec == slice(None, None, None):
                _replaced(node, node.args[0])
                node.replace_all_uses_with(node.args[0])
                removed_identities += 1
            elif isinstance(idx_spec, tuple) and all(
                isinstance(s, slice) and s == slice(None, None, None) for s in idx_spec
            ):
                _replaced(node, node.args[0])
                node.replace_all_uses_with(node.args[0])
                removed_identities += 1
        elif node.op == "call_method" and str(node.target) in ("to", "type") and len(node.args) == 2:
            src = node.args[0]
            if isinstance(src, fx.Node) and src.meta.get("markat_dtype") == node.args[1]:
                _replaced(node, src)
                node.replace_all_uses_with(src)
                removed_identities += 1

    # 2. Common Subexpression Elimination (CSE) for pure functional/method ops
    cse_count = 0
    if enable_cse:
        seen_exprs: dict[tuple[Any, ...], fx.Node] = {}
        impure_names = {"rand", "randn", "randint", "bernoulli", "dropout", "empty", "normal_"}
        for node in list(gm.graph.nodes):
            if node.op not in ("call_function", "call_method"):
                continue
            tname = getattr(node.target, "__name__", str(node.target))
            if tname in impure_names or tname.endswith("_"):
                continue
            try:
                expr_key = (
                    node.op,
                    node.target,
                    _cse_key_component(node.args),
                    tuple(
                        (key, _cse_key_component(val))
                        for key, val in sorted(node.kwargs.items())
                    ),
                )
                hash(expr_key)
            except TypeError:
                continue
            existing = seen_exprs.get(expr_key)
            if existing is not None and existing is not node:
                _replaced(node, existing)
                node.replace_all_uses_with(existing)
                cse_count += 1
            else:
                seen_exprs[expr_key] = node

    if removed_identities > 0 or cse_count > 0:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
        # When bisect disabled the identity half, a CSE-only event must not
        # claim the skipped key in the applied-items list; the addressable
        # transformation did not run.
        applied_key = "" if skip_identities and removed_identities == 0 else key
        events.append(
            RewriteEvent(
                phase="cleanup",
                rule_name="identity_and_cse",
                description=f"Removed {removed_identities} no-op/identity node(s) and merged {cse_count} duplicate subexpression(s)",
                rewrite_id=applied_key,
                target_nodes=tuple(dict.fromkeys(target_names)),
                carried_lineage=tuple(carried),
            )
        )
    return events
