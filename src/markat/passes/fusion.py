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

from markat.config import warn_legacy_pass_deprecated
from markat.cost_model import extract_node_shape_dtype
from markat.diagnostics.provenance import next_rewrite_key
from markat.egraph.pass_runner import _cleanup_unused_submodules_and_buffers
from markat.egraph.slots import concrete_shape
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


def _select_bias_subgroups(
    fuseable: list[fx.Node],
    split_sizes: list[int],
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    labels: list[str],
) -> list[tuple[list[fx.Node], list[int], list[torch.Tensor], list[torch.Tensor | None], list[str]]]:
    """Avoid zero-bias parameter bloat when siblings have mixed bias presence (MKT-1713).

    When a mixed-bias group has 2+ siblings in either same-bias partition
    (biased vs. bias-free), fuse each 2+ same-bias partition separately so
    neither zero-padding parameter bloat nor extra ``torch.add`` FLOPs are
    introduced. A 1-biased + 1-unbiased pair falls back to unified fusion.
    """
    biased_idx = [i for i, b in enumerate(biases) if b is not None]
    unbiased_idx = [i for i, b in enumerate(biases) if b is None]
    if not biased_idx or not unbiased_idx:
        return [(fuseable, split_sizes, list(weights), list(biases), labels)]
    subgroups = [idxs for idxs in (biased_idx, unbiased_idx) if len(idxs) >= 2]
    if not subgroups:
        return [(fuseable, split_sizes, list(weights), list(biases), labels)]
    return [
        (
            [fuseable[i] for i in idxs],
            [split_sizes[i] for i in idxs],
            [weights[i] for i in idxs],
            [biases[i] for i in idxs],
            [labels[i] for i in idxs],
        )
        for idxs in subgroups
    ]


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
    group contributes zeros, matching the historical ``call_module`` path.
    The functional and cross-spelling matchers apply the same rule
    (MKT-1323): ``F.linear(x, w, None)`` equals ``F.linear(x, w, 0)``, so a
    zero-filled bias block is exact and one fused bias serves every sibling.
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


def _weight_problem(weight: torch.Tensor) -> str | None:
    """Decline reason for a linear weight tensor, or ``None`` if usable."""
    if weight.is_meta:
        return "weight tensor is a meta tensor with no concrete storage"
    if weight.is_sparse:
        return "weight tensor is sparse (expected a dense 2D weight)"
    if weight.ndim != 2:
        return f"weight is not 2D [out, in] (shape {tuple(weight.shape)})"
    if weight.shape[0] == 0 or weight.shape[1] == 0:
        return f"weight has a degenerate shape {tuple(weight.shape)}"
    return None


def _bias_problem(bias: torch.Tensor, weight: torch.Tensor) -> str | None:
    """Decline reason for a linear bias tensor, or ``None`` if usable."""
    if bias.is_meta:
        return "bias tensor is a meta tensor with no concrete storage"
    if bias.is_sparse:
        return "bias tensor is sparse (expected a dense 1D bias)"
    if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
        return (
            f"bias shape mismatch: bias shape {tuple(bias.shape)} "
            f"vs weight out_features {int(weight.shape[0])}"
        )
    return None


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
    problem = _weight_problem(weight)
    if problem is not None:
        return None, problem
    bias_arg = node.args[2] if len(node.args) == 3 else node.kwargs.get("bias")
    bias: torch.Tensor | None = None
    if bias_arg is not None:
        bias_tensor, _bias_key, err = _tensor_arg(gm, bias_arg, "bias")
        if err is not None or bias_tensor is None:
            return None, err or "unsupported bias form"
        problem = _bias_problem(bias_tensor, weight)
        if problem is not None:
            return None, problem
        bias = bias_tensor
    return {"weight": weight, "weight_key": weight_key, "bias": bias}, None


def _stack_candidate_names(stack: Any) -> list[str]:
    """Candidate module names carried by a ``nn_module_stack`` meta value.

    Two spellings occur on real graphs: FX symbolic tracing records
    ``OrderedDict({path: (path, module_type)})`` while ``torch.export``
    records ``{f"L__self__{path}": (path, "qualname.ModuleType")}`` (with
    ``""`` for the root module). The dict keys and the first element of each
    tuple value are module paths in both forms, so both are candidates. The
    class element is deliberately excluded so a protection pattern cannot
    match a class name (e.g. ``Head``) for a module whose path is
    unprotected. List/tuple stacks and plain-string values (hand-built
    graphs) are handled the same way, and every candidate is stringified.
    """
    names: list[str] = []

    def _add(value: Any) -> None:
        text = str(value)
        if text and text not in names:
            names.append(text)

    def _add_value(value: Any) -> None:
        if isinstance(value, (tuple, list)):
            if value:
                _add(value[0])
        elif isinstance(value, str):
            _add(value)

    if isinstance(stack, dict):
        for key, value in stack.items():
            _add(key)
            _add_value(value)
    elif isinstance(stack, (tuple, list)):
        for item in stack:
            if isinstance(item, (tuple, list)):
                _add_value(item)
            elif isinstance(item, str):
                _add(item)
    elif stack is not None:
        _add(stack)
    return names


def _sibling_is_protected(node: fx.Node, patterns: Sequence[str]) -> bool:
    """True when a sibling is precision-locked under any name it carries.

    The lock is name-based (MKT-230). For ``call_module`` the name is the
    target path; for the functional form the planner-matchable names are the
    ``get_attr`` targets (``gate_proj.weight``), which contain the owning
    module's path as a substring. Both spellings also consult
    ``orig_module_name`` and the ``nn_module_stack`` meta (MKT-1323): a
    decomposed sibling may carry its owning module only there, with direct
    tensor weights and no ``get_attr`` path at all.
    """
    if not patterns:
        return False
    names: list[str] = []
    if node.op == "call_module":
        names.append(str(node.target))
    else:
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
    names.extend(_stack_candidate_names(node.meta.get("nn_module_stack")))
    return any(is_protected_module(name, patterns) for name in names)


def _validate_sibling_group(parsed: Sequence[dict[str, Any]]) -> str | None:
    """Cross-sibling compatibility for parsed functional/mixed groups.

    Returns a decline reason, or ``None`` when the group may fuse. Bias
    *presence* is not a compatibility axis (MKT-1323): a missing bias
    zero-fills in the fused module, matching the historical ``call_module``
    path, so only a present bias with a mismatched dtype/device declines.
    """
    weight_keys = [info["weight_key"] for info in parsed]
    weight_ids = [id(info["weight"]) for info in parsed]
    if len(set(weight_keys)) != len(weight_keys) or len(set(weight_ids)) != len(weight_ids):
        return "siblings must have distinct weight tensors (shared weight)"
    in_features_list = [int(info["weight"].shape[1]) for info in parsed]
    if len(set(in_features_list)) != 1:
        return f"in_features mismatch: {in_features_list}"
    dtype = parsed[0]["weight"].dtype
    device = parsed[0]["weight"].device
    if not all(info["weight"].dtype == dtype for info in parsed):
        return f"weight dtype mismatch: {[str(info['weight'].dtype) for info in parsed]}"
    if not all(info["weight"].device == device for info in parsed):
        return f"weight device mismatch: {[str(info['weight'].device) for info in parsed]}"
    for info in parsed:
        bias = info["bias"]
        if bias is not None and (bias.dtype != dtype or bias.device != device):
            return "bias dtype/device mismatch with the sibling weights"
    return None


def _module_linear_descriptor(
    mod: nn.Linear, node: fx.Node
) -> tuple[dict[str, Any] | None, str | None]:
    """Descriptor for a ``call_module`` sibling in a cross-spelling group."""
    weight = mod.weight
    if not isinstance(weight, torch.Tensor):
        return None, "unsupported weight form: module weight is not a tensor"
    problem = _weight_problem(weight)
    if problem is not None:
        return None, problem
    bias = mod.bias
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            return None, "unsupported bias form: module bias is not a tensor"
        problem = _bias_problem(bias, weight)
        if problem is not None:
            return None, problem
    return (
        {"weight": weight, "weight_key": ("call_module", str(node.target)), "bias": bias},
        None,
    )


def fuse_horizontal_linears(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    protected_module_patterns: Sequence[str] = (),
    *,
    _warn: bool = True,
) -> list[RewriteEvent]:
    """Fuse 2+ sibling `nn.Linear` ops sharing the same input tensor into one GEMM + `torch.split`.

    Siblings are grouped by their single input FX node across spellings
    (MKT-1323): ``call_module`` nodes targeting an exact ``nn.Linear``,
    ``call_function`` ``F.linear``/``aten.linear`` nodes as emitted by the
    trace-auto and export frontends when a block is decomposed (MKT-1319),
    and cross-spelling mixtures of the two. A mixed group needs only 2+
    siblings in total (at least one per spelling by construction); its
    members must still agree on in-features, weight dtype/device, and
    distinct weight tensors -- the same tensor reached through both
    spellings (module weight vs ``get_attr`` vs direct tensor) declines.

    Bias presence is unified across spellings: a sibling without a bias
    contributes a zero block when any sibling has one, exactly as the
    historical ``call_module`` path always did (``F.linear(x, w, None)``
    equals ``F.linear(x, w, 0)``); a present bias with a mismatched
    dtype/device still declines.

    Processing order preserves the historical rewrite keys: effective
    ``call_module``-only groups first (in their original group order,
    silent skips included), then effective functional-only groups, then
    mixed groups. Functional and mixed groups validate every sibling
    before allocating a rewrite key or building anything, so declines
    consume no key. A functional or mixed group that cannot fuse is left
    unchanged and reported as a ``sibling_linear_fusion_declined`` event
    carrying the reason -- never a silent skip.

    A sibling whose module path matches ``protected_module_patterns`` is
    never merged (MKT-230): the fused module's generated name matches no
    protection pattern, so the name-based precision lock would silently stop
    applying to its weights and the planner could plan INT8 for
    FP32/FP16/BF16-only heads. Protection consults the ``call_module``
    target, ``get_attr`` paths, ``orig_module_name``, and the
    ``nn_module_stack`` meta for both spellings.
    """
    if _warn:
        warn_legacy_pass_deprecated("fuse_horizontal_linears")
    events: list[RewriteEvent] = []
    fused_any = False
    modules = dict(gm.named_modules())
    existing_names = {name for name, _ in gm.named_modules()}
    fuse_idx = 0
    # Sibling -> split chunk replacements made by earlier groups, so a later
    # group whose shared input was itself a fused sibling reads the chunk
    # (as the graph does after ``replace_all_uses_with``), not the dead node.
    replacements: dict[fx.Node, fx.Node] = {}

    def _resolve(node: fx.Node) -> fx.Node:
        seen: set[fx.Node] = set()
        while node in replacements and node not in seen:
            seen.add(node)
            node = replacements[node]
        return node

    def _record_decline(
        siblings_: list[fx.Node], reason: str, *, functional: bool
    ) -> None:
        kind = "F.linear" if functional else "linear"
        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="sibling_linear_fusion_declined",
                description=(
                    f"Declined horizontal fusion of {len(siblings_)} {kind} "
                    f"sibling(s) {[s.name for s in siblings_]}: {reason}; graph unchanged"
                ),
                target_nodes=tuple(s.name for s in siblings_),
            )
        )

    def _emit_fusion(
        src_node: fx.Node,
        fuseable: list[fx.Node],
        *,
        key: str,
        in_f: int,
        split_sizes: list[int],
        weights: Sequence[torch.Tensor],
        biases: Sequence[torch.Tensor | None],
        dtype: torch.dtype,
        device: torch.device,
        labels: list[str],
        phrase: str,
    ) -> None:
        nonlocal fuse_idx, fused_any
        total_out = sum(split_sizes)
        fused_lin = _make_fused_linear(
            in_features=in_f,
            total_out=total_out,
            dtype=dtype,
            device=device,
            weights=weights,
            biases=biases,
        )
        while f"fused_horizontal_linear_{fuse_idx}" in existing_names or hasattr(
            gm, f"fused_horizontal_linear_{fuse_idx}"
        ):
            fuse_idx += 1
        fused_name = f"fused_horizontal_linear_{fuse_idx}"
        existing_names.add(fused_name)
        gm.add_submodule(fused_name, fused_lin)

        carried = tuple(
            lineage
            for lineage in (s.meta.get("markat_lineage") for s in fuseable)
            if lineage is not None
        )
        # Insert fused call right before the earliest sibling in topological order
        anchor = fuseable[0]
        with gm.graph.inserting_before(anchor):
            fused_call = gm.graph.call_module(fused_name, (_resolve(src_node),))
            split_call = gm.graph.call_function(torch.split, (fused_call, split_sizes), {"dim": -1})
            for idx, sib in enumerate(fuseable):
                chunk_node = gm.graph.call_function(operator.getitem, (split_call, idx))
                chunk_node.meta.update(sib.meta)
                sib.replace_all_uses_with(chunk_node)
                replacements[sib] = chunk_node

        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="sibling_linear_fusion",
                description=(
                    f"Fused {len(fuseable)} {phrase} ({labels}) -> "
                    f"{fused_name} ({in_f} -> {total_out})"
                ),
                rewrite_id=key,
                target_nodes=(fused_call.name,),
                carried_lineage=carried,
            )
        )
        fused_any = True

    # Snapshot the unified sibling groups before any rewrite: one group per
    # shared input node, members in graph order across both spellings.
    # Dead-code cleanup stays deferred to the single pass at the end, so a
    # weight reached through both spellings still resolves while later
    # groups are validated.
    graph_nodes = list(gm.graph.nodes)
    position = {node: idx for idx, node in enumerate(graph_nodes)}
    unified_groups: dict[fx.Node, list[fx.Node]] = defaultdict(list)
    for node in graph_nodes:
        if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            mod = modules.get(str(node.target))
            if type(mod) is nn.Linear:
                unified_groups[node.args[0]].append(node)
        elif (
            node.op == "call_function"
            and node.target in _LINEAR_FUNCTION_TARGETS
            and node.args
            and isinstance(node.args[0], fx.Node)
        ):
            unified_groups[node.args[0]].append(node)

    protected_reason = (
        "protected sibling(s) excluded by protected_module_patterns; "
        "fewer than 2 fuseable siblings remain"
    )
    records: list[dict[str, Any]] = []
    for src_node, siblings in unified_groups.items():
        if len(siblings) < 2:
            continue
        fuseable = [
            sib for sib in siblings if not _sibling_is_protected(sib, protected_module_patterns)
        ]
        module_positions = [position[s] for s in siblings if s.op == "call_module"]
        functional_positions = [position[s] for s in siblings if s.op == "call_function"]
        if len(fuseable) >= 2:
            fuse_spellings = {s.op for s in fuseable}
            if fuse_spellings == {"call_module"}:
                category, order = "module", min(module_positions)
            elif fuse_spellings == {"call_function"}:
                category, order = "functional", min(functional_positions)
            else:
                category = "mixed"
                order = min(position[s] for s in siblings)
        elif module_positions and functional_positions:
            category = "mixed"
            order = min(position[s] for s in siblings)
        elif functional_positions:
            category, order = "functional", min(functional_positions)
        else:
            # call_module-only group with <2 fuseable siblings: the
            # historical silent skip (no decline event, no key consumed).
            continue
        records.append(
            {
                "category": category,
                "order": order,
                "src": src_node,
                "siblings": siblings,
                "fuseable": fuseable,
            }
        )

    def _records(category: str) -> list[dict[str, Any]]:
        return sorted(
            (r for r in records if r["category"] == category), key=lambda r: r["order"]
        )

    # Effective call_module-only groups: the historical path, unchanged
    # (silent protected/incompatibility skips, key allocated before the
    # skip_rewrites check).
    for rec in _records("module"):
        src_node = rec["src"]
        fuseable = rec["fuseable"]
        # Deduplicate repeated calls to the exact same nn.Linear on the same input
        # (e.g., AlphaFold2 TriMul calling g_proj(z) twice) so weights are never duplicated.
        seen_targets: dict[str, fx.Node] = {}
        unique_fuseable: list[fx.Node] = []
        dup_pairs: list[tuple[fx.Node, fx.Node]] = []
        for s in fuseable:
            tgt = str(s.target)
            if tgt in seen_targets:
                dup_pairs.append((s, seen_targets[tgt]))
            else:
                seen_targets[tgt] = s
                unique_fuseable.append(s)
        if len(unique_fuseable) < 2:
            for dup_node, canonical_node in dup_pairs:
                dup_node.replace_all_uses_with(canonical_node)
                replacements[dup_node] = canonical_node
                fused_any = True
            continue
        fuseable = unique_fuseable
        lin_mods = [modules[str(s.target)] for s in fuseable]
        assert all(isinstance(m, nn.Linear) for m in lin_mods)

        # Ensure compatible in_features, dtype, and device
        in_f = lin_mods[0].in_features
        dtype = lin_mods[0].weight.dtype
        device = lin_mods[0].weight.device
        if not all(m.in_features == in_f and m.weight.dtype == dtype and m.weight.device == device for m in lin_mods):
            continue
        for sub_fuseable, sub_splits, sub_weights, sub_biases, sub_labels in _select_bias_subgroups(
            fuseable,
            [m.out_features for m in lin_mods],
            [m.weight for m in lin_mods],
            [m.bias for m in lin_mods],
            [str(s.target) for s in fuseable],
        ):
            key = next_rewrite_key(gm, "horizontal_fusion", "sibling_linear_fusion")
            if skip_rewrites and key in skip_rewrites:
                continue
            _emit_fusion(
                src_node,
                sub_fuseable,
                key=key,
                in_f=in_f,
                split_sizes=sub_splits,
                weights=sub_weights,
                biases=sub_biases,
                dtype=dtype,
                device=device,
                labels=sub_labels,
                phrase="parallel Linear projections",
            )
        for dup_node, canonical_node in dup_pairs:
            target_chunk = replacements.get(canonical_node, canonical_node)
            dup_node.replace_all_uses_with(target_chunk)
            replacements[dup_node] = target_chunk

    # Effective functional-only groups (MKT-1319): validated as a whole
    # before a key is allocated; declines are recorded, never silent.
    for rec in _records("functional"):
        src_node = rec["src"]
        siblings = rec["siblings"]
        fuseable = rec["fuseable"]
        if len(fuseable) < 2:
            _record_decline(siblings, protected_reason, functional=True)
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
            decline_reason = _validate_sibling_group(parsed)
        if decline_reason is not None:
            _record_decline(fuseable, decline_reason, functional=True)
            continue

        for sub_fuseable, sub_splits, sub_weights, sub_biases, sub_labels in _select_bias_subgroups(
            fuseable,
            [int(info["weight"].shape[0]) for info in parsed],
            [info["weight"] for info in parsed],
            [info["bias"] for info in parsed],
            [s.name for s in fuseable],
        ):
            key = next_rewrite_key(gm, "horizontal_fusion", "sibling_linear_fusion")
            if skip_rewrites and key in skip_rewrites:
                continue
            _emit_fusion(
                src_node,
                sub_fuseable,
                key=key,
                in_f=int(parsed[0]["weight"].shape[1]),
                split_sizes=sub_splits,
                weights=sub_weights,
                biases=sub_biases,
                dtype=parsed[0]["weight"].dtype,
                device=parsed[0]["weight"].device,
                labels=sub_labels,
                phrase="parallel F.linear projections",
            )

    # Cross-spelling groups (MKT-1323): same validation as the functional
    # path, with call_module siblings described by their module weights.
    for rec in _records("mixed"):
        src_node = rec["src"]
        siblings = rec["siblings"]
        fuseable = rec["fuseable"]
        if len(fuseable) < 2:
            _record_decline(siblings, protected_reason, functional=False)
            continue
        parsed: list[dict[str, Any]] = []
        decline_reason: str | None = None
        for sib in fuseable:
            if sib.op == "call_module":
                info, err = _module_linear_descriptor(modules[str(sib.target)], sib)
            else:
                info, err = _parse_functional_linear(gm, sib)
            if err is not None or info is None:
                decline_reason = f"{err or 'unsupported weight form'} (node {sib.name})"
                break
            parsed.append(info)
        if decline_reason is None:
            decline_reason = _validate_sibling_group(parsed)
        if decline_reason is not None:
            _record_decline(fuseable, decline_reason, functional=False)
            continue

        for sub_fuseable, sub_splits, sub_weights, sub_biases, sub_labels in _select_bias_subgroups(
            fuseable,
            [int(info["weight"].shape[0]) for info in parsed],
            [info["weight"] for info in parsed],
            [info["bias"] for info in parsed],
            [str(s.target) if s.op == "call_module" else s.name for s in fuseable],
        ):
            key = next_rewrite_key(gm, "horizontal_fusion", "sibling_linear_fusion")
            if skip_rewrites and key in skip_rewrites:
                continue
            _emit_fusion(
                src_node,
                sub_fuseable,
                key=key,
                in_f=int(parsed[0]["weight"].shape[1]),
                split_sizes=sub_splits,
                weights=sub_weights,
                biases=sub_biases,
                dtype=parsed[0]["weight"].dtype,
                device=parsed[0]["weight"].device,
                labels=sub_labels,
                phrase="parallel Linear projections",
            )

    if fused_any:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
    return events


def fuse_horizontal_convs(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    protected_module_patterns: Sequence[str] = (),
    *,
    _warn: bool = True,
) -> list[RewriteEvent]:
    """Fuse 2+ sibling ``nn.Conv1d``/``nn.Conv2d`` ops sharing input and geometry (MKT-1706)."""
    if _warn:
        warn_legacy_pass_deprecated("fuse_horizontal_convs")
    events: list[RewriteEvent] = []
    fused_any = False
    modules = dict(gm.named_modules())
    existing_names = set(modules)
    fuse_idx = 0
    replacements: dict[fx.Node, fx.Node] = {}
    fused_cache: dict[tuple[Any, ...], str] = {}

    def _resolve(node: fx.Node) -> fx.Node:
        seen: set[fx.Node] = set()
        while node in replacements and node not in seen:
            seen.add(node)
            node = replacements[node]
        return node

    groups: dict[tuple[Any, ...], list[tuple[fx.Node, nn.Conv1d | nn.Conv2d]]] = defaultdict(list)
    for node in list(gm.graph.nodes):
        if (
            node.op != "call_module"
            or len(node.args) != 1
            or not isinstance(node.args[0], fx.Node)
            or node.kwargs
        ):
            continue
        mod = modules.get(str(node.target))
        if type(mod) not in (nn.Conv1d, nn.Conv2d):
            continue
        assert isinstance(mod, (nn.Conv1d, nn.Conv2d))
        if mod.groups != 1 or mod.weight.is_meta or mod.weight.is_sparse:
            continue
        if any(d <= 0 for d in mod.weight.shape) or not torch.isfinite(mod.weight).all():
            continue
        if mod.bias is not None and (
            mod.bias.dtype != mod.weight.dtype
            or mod.bias.device != mod.weight.device
            or _bias_problem(mod.bias, mod.weight) is not None
        ):
            continue
        if _sibling_is_protected(node, protected_module_patterns):
            continue
        sig = (
            node.args[0],
            type(mod),
            mod.in_channels,
            mod.kernel_size,
            mod.stride,
            mod.padding,
            mod.dilation,
            mod.padding_mode,
            mod.groups,
            mod.weight.dtype,
            mod.weight.device,
        )
        groups[sig].append((node, mod))

    for sig, candidates in groups.items():
        # Deduplicate siblings sharing the same underlying weight tensor.
        seen_weights: set[int] = set()
        fuseable: list[tuple[fx.Node, nn.Conv1d | nn.Conv2d]] = []
        for node, mod in candidates:
            wid = id(mod.weight)
            if wid in seen_weights:
                continue
            seen_weights.add(wid)
            fuseable.append((node, mod))
        if len(fuseable) < 2:
            continue

        key = next_rewrite_key(gm, "horizontal_fusion", "sibling_conv_fusion")
        if skip_rewrites and key in skip_rewrites:
            continue

        src_node, conv_cls, in_ch, k_sz, stride, padding, dilation, pad_mode, _, dtype, device = sig
        mods = [m for _, m in fuseable]
        sib_nodes = [n for n, _ in fuseable]
        split_sizes = [int(m.out_channels) for m in mods]
        total_out = sum(split_sizes)
        has_bias = any(m.bias is not None for m in mods)
        cache_key = (
            conv_cls,
            tuple(id(m.weight) for m in mods),
            tuple(id(m.bias) if m.bias is not None else None for m in mods),
        )
        if cache_key in fused_cache:
            fused_name = fused_cache[cache_key]
        else:
            fused_conv = conv_cls(
                in_channels=in_ch,
                out_channels=total_out,
                kernel_size=k_sz,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=1,
                bias=has_bias,
                padding_mode=pad_mode,
                device=device,
                dtype=dtype,
            )
            with torch.no_grad():
                fused_conv.weight.copy_(torch.cat([m.weight.detach() for m in mods], dim=0))
                if has_bias and fused_conv.bias is not None:
                    bias_parts = [
                        m.bias.detach()
                        if m.bias is not None
                        else torch.zeros(int(m.out_channels), dtype=dtype, device=device)
                        for m in mods
                    ]
                    fused_conv.bias.copy_(torch.cat(bias_parts, dim=0))
            req_grad = any(m.weight.requires_grad for m in mods)
            fused_conv.weight.requires_grad_(req_grad)
            if fused_conv.bias is not None:
                fused_conv.bias.requires_grad_(
                    any(m.bias is not None and m.bias.requires_grad for m in mods)
                )
            fused_conv.eval()

            while f"fused_horizontal_conv_{fuse_idx}" in existing_names or hasattr(
                gm, f"fused_horizontal_conv_{fuse_idx}"
            ):
                fuse_idx += 1
            fused_name = f"fused_horizontal_conv_{fuse_idx}"
            existing_names.add(fused_name)
            gm.add_submodule(fused_name, fused_conv)
            fused_cache[cache_key] = fused_name

        carried = tuple(
            lineage
            for lineage in (s.meta.get("markat_lineage") for s in sib_nodes)
            if lineage is not None
        )
        with gm.graph.inserting_before(sib_nodes[0]):
            fused_call = gm.graph.call_module(fused_name, (_resolve(src_node),))
            split_call = gm.graph.call_function(torch.split, (fused_call, split_sizes), {"dim": 1})
            for idx, sib in enumerate(sib_nodes):
                chunk_node = gm.graph.call_function(operator.getitem, (split_call, idx))
                chunk_node.meta.update(sib.meta)
                sib.replace_all_uses_with(chunk_node)
                replacements[sib] = chunk_node

        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="sibling_conv_fusion",
                description=(
                    f"Fused {len(sib_nodes)} {conv_cls.__name__} siblings -> "
                    f"{fused_name} ({in_ch} -> {total_out})"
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
    *,
    _warn: bool = True,
) -> list[RewriteEvent]:
    """Remove identity slices/casts/dropouts and deduplicate common pure subexpressions."""
    if _warn:
        warn_legacy_pass_deprecated("eliminate_identities_and_cse")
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
            if node.op == "get_attr" and isinstance(node.target, str) and not node.args and not node.kwargs:
                if any(
                    getattr(u.target, "__name__", str(u.target)).endswith("_")
                    or u.target is operator.setitem
                    for u in node.users
                ):
                    continue
                expr_key: tuple[Any, ...] = ("get_attr", node.target)
                existing = seen_exprs.get(expr_key)
                if existing is not None and existing is not node:
                    _replaced(node, existing)
                    node.replace_all_uses_with(existing)
                    cse_count += 1
                else:
                    seen_exprs[expr_key] = node
                continue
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


_CAT_TARGETS = (torch.cat, torch.ops.aten.cat.default)
_SIN_TARGETS = (torch.sin, torch.ops.aten.sin.default)
_COS_TARGETS = (torch.cos, torch.ops.aten.cos.default)
_PE_MUL_TARGETS = (operator.mul, torch.mul, torch.ops.aten.mul.Tensor)


def _parse_trig_term(node: fx.Node) -> tuple[fx.Node, float, float] | None:
    """Extract ``(base_node, freq_scale, phase_offset)`` from a single-user sin/cos term."""
    if len(node.users) != 1 or node.kwargs or len(node.args) != 1:
        return None
    if node.op == "call_function" and node.target in _SIN_TARGETS:
        phase = 0.0
    elif node.op == "call_function" and node.target in _COS_TARGETS:
        phase = math.pi / 2.0
    elif node.op == "call_method" and node.target in ("sin", "cos"):
        phase = 0.0 if node.target == "sin" else math.pi / 2.0
    else:
        return None

    arg = node.args[0]
    if not isinstance(arg, fx.Node):
        return None
    if (
        (arg.op == "call_function" and arg.target in _PE_MUL_TARGETS)
        or (arg.op == "call_method" and arg.target == "mul")
    ) and not arg.kwargs and len(arg.args) == 2:
        lhs, rhs = arg.args
        if isinstance(lhs, fx.Node) and isinstance(rhs, (int, float)) and not isinstance(rhs, bool):
            k = float(rhs)
            return (lhs, k, phase) if math.isfinite(k) else None
        if isinstance(rhs, fx.Node) and isinstance(lhs, (int, float)) and not isinstance(lhs, bool):
            k = float(lhs)
            return (rhs, k, phase) if math.isfinite(k) else None
        return None
    return arg, 1.0, phase


def _pe_shape_and_dtype(node: fx.Node) -> tuple[tuple[int, ...] | None, torch.dtype | None]:
    """Resolve concrete shape and floating-point dtype for ``node``."""
    shape = node.meta.get("markat_shape")
    if shape is None:
        tmeta = node.meta.get("tensor_meta")
        shape = getattr(tmeta, "shape", None) if tmeta is not None else None
        if shape is None:
            val = node.meta.get("val")
            shape = val.shape if isinstance(val, torch.Tensor) else None
    concrete: tuple[int, ...] | None = None
    if isinstance(shape, (tuple, list)) and len(shape) >= 1:
        if all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            concrete = tuple(int(d) for d in shape)

    dtype = node.meta.get("markat_dtype")
    if not isinstance(dtype, torch.dtype):
        tmeta = node.meta.get("tensor_meta")
        dtype = getattr(tmeta, "dtype", None) if tmeta is not None else None
        if not isinstance(dtype, torch.dtype):
            val = node.meta.get("val")
            dtype = val.dtype if isinstance(val, torch.Tensor) else None
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        dtype = None
    return concrete, dtype


def vectorize_sinusoidal_pe(
    gm: fx.GraphModule,
    skip_rewrites: set[str] | None = None,
    *,
    _warn: bool = True,
) -> list[RewriteEvent]:
    """Fuse ``cat((sin(k_i * x), cos(k_i * x), ...), dim=-1)`` into one phase-shifted ``sin`` (MKT-1715)."""
    if _warn:
        warn_legacy_pass_deprecated("vectorize_sinusoidal_pe")
    events: list[RewriteEvent] = []
    buf_idx = 0
    changed = False

    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target not in _CAT_TARGETS:
            continue
        if not node.args or not isinstance(node.args[0], (tuple, list)):
            continue
        terms = list(node.args[0])
        if len(terms) < 2 or not all(isinstance(t, fx.Node) for t in terms):
            continue
        if len(node.args) == 2 and not node.kwargs:
            dim = node.args[1]
        elif len(node.args) == 1 and set(node.kwargs) <= {"dim"}:
            dim = node.kwargs.get("dim", 0)
        else:
            continue
        if isinstance(dim, bool) or not isinstance(dim, int):
            continue

        parsed = [_parse_trig_term(t) for t in terms]
        if any(p is None for p in parsed):
            continue
        triples = [p for p in parsed if p is not None]
        base = triples[0][0]
        if any(b is not base for b, _, _ in triples[1:]):
            continue

        x_shape, dtype = _pe_shape_and_dtype(base)
        if x_shape is None or dtype is None:
            continue
        if dim != -1 and dim != len(x_shape) - 1:
            continue

        key = next_rewrite_key(gm, "horizontal_fusion", "vectorize_sinusoidal_pe")
        if skip_rewrites and key in skip_rewrites:
            continue

        freqs = [f for _, f, _ in triples]
        phases = [p for _, _, p in triples]
        n_terms = len(triples)
        has_freq = any(f != 1.0 for f in freqs)
        has_phase = any(p != 0.0 for p in phases)

        with gm.graph.inserting_before(node):
            cur = gm.graph.call_function(torch.unsqueeze, (base, -2))
            if has_freq:
                while hasattr(gm, f"_pe_freqs_{buf_idx}"):
                    buf_idx += 1
                f_name = f"_pe_freqs_{buf_idx}"
                buf_idx += 1
                gm.register_buffer(
                    f_name, torch.tensor(freqs, dtype=dtype).view(n_terms, 1)
                )
                cur = gm.graph.call_function(
                    torch.mul, (cur, gm.graph.get_attr(f_name))
                )
            if has_phase:
                while hasattr(gm, f"_pe_phases_{buf_idx}"):
                    buf_idx += 1
                p_name = f"_pe_phases_{buf_idx}"
                buf_idx += 1
                gm.register_buffer(
                    p_name, torch.tensor(phases, dtype=dtype).view(n_terms, 1)
                )
                cur = gm.graph.call_function(
                    torch.add, (cur, gm.graph.get_attr(p_name))
                )
            cur = gm.graph.call_function(torch.sin, (cur,))
            out = gm.graph.call_function(torch.flatten, (cur, -2))
            out.meta.update(node.meta)
            node.replace_all_uses_with(out)

        changed = True
        events.append(
            RewriteEvent(
                phase="horizontal_fusion",
                rule_name="vectorize_sinusoidal_pe",
                description=(
                    f"Vectorized {n_terms} sinusoidal PE trig terms on {base.name} "
                    f"into batched phase-shifted sin"
                ),
                rewrite_id=key,
                target_nodes=(out.name,),
            )
        )

    if changed:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return events


_TRANSPOSE_TARGETS = (torch.transpose, torch.ops.aten.transpose.int)
_FLATTEN_TARGETS = (torch.flatten, torch.ops.aten.flatten.using_ints)
_RESHAPE_TARGETS = (
    torch.reshape,
    torch.ops.aten.reshape.default,
    torch.ops.aten.view.default,
)


def _is_transpose_1_2(node: fx.Node) -> bool:
    """True when *node* swaps dims 1 and 2 on a 3D tensor."""
    if not (
        (node.op == "call_function" and node.target in _TRANSPOSE_TARGETS)
        or (node.op == "call_method" and node.target == "transpose")
    ):
        return False
    if len(node.args) != 3 or node.kwargs or not isinstance(node.args[0], fx.Node):
        return False
    d0, d1 = node.args[1], node.args[2]
    if any(isinstance(d, bool) or not isinstance(d, int) for d in (d0, d1)):
        return False
    norm = {d + 3 if d < 0 else d for d in (d0, d1)}
    return norm == {1, 2}


def _is_flatten_2_3(node: fx.Node) -> bool:
    """True when *node* flattens dims 2..3 on a 4D tensor."""
    if not (
        (node.op == "call_function" and node.target in _FLATTEN_TARGETS)
        or (node.op == "call_method" and node.target == "flatten")
    ):
        return False
    if not node.args or not isinstance(node.args[0], fx.Node) or len(node.args) > 3:
        return False
    if set(node.kwargs) - {"start_dim", "end_dim"}:
        return False
    start_dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("start_dim", 0)
    end_dim = node.args[2] if len(node.args) > 2 else node.kwargs.get("end_dim", -1)
    if isinstance(start_dim, bool) or not isinstance(start_dim, int):
        return False
    if isinstance(end_dim, bool) or not isinstance(end_dim, int):
        return False
    return start_dim == 2 and end_dim in (3, -1)


def _is_reshape_or_view(node: fx.Node) -> bool:
    """True when *node* is a reshape/view call with a tensor first argument."""
    return bool(
        node.args
        and isinstance(node.args[0], fx.Node)
        and (
            (node.op == "call_function" and node.target in _RESHAPE_TARGETS)
            or (node.op == "call_method" and node.target in ("reshape", "view"))
        )
    )


def _extract_linear_weights(
    node: fx.Node,
    modules: dict[str, nn.Module],
    gm: fx.GraphModule,
) -> tuple[fx.Node, torch.Tensor, torch.Tensor | None] | None:
    """Extract ``(input_node, weight, bias)`` from an ``nn.Linear`` or ``F.linear`` node."""
    if node.op == "call_module":
        mod = modules.get(str(node.target))
        if (
            type(mod) is not nn.Linear
            or len(node.args) != 1
            or not isinstance(node.args[0], fx.Node)
            or node.kwargs
        ):
            return None
        if mod._forward_hooks or mod._forward_pre_hooks or mod._backward_hooks:
            return None
        return (node.args[0], mod.weight, mod.bias)

    if node.op == "call_function" and node.target in _LINEAR_FUNCTION_TARGETS:
        if len(node.args) < 2 or len(node.args) > 3 or not isinstance(node.args[0], fx.Node):
            return None
        if set(node.kwargs) - {"bias"} or (len(node.args) == 3 and "bias" in node.kwargs):
            return None
        w_arg = node.args[1]
        b_arg = node.args[2] if len(node.args) == 3 else node.kwargs.get("bias")
        if not isinstance(w_arg, fx.Node) or w_arg.op != "get_attr":
            return None
        w = resolve_attr(gm, str(w_arg.target))
        if not isinstance(w, torch.Tensor) or w.ndim != 2:
            return None
        b: torch.Tensor | None = None
        if b_arg is not None:
            if not isinstance(b_arg, fx.Node) or b_arg.op != "get_attr":
                return None
            b_val = resolve_attr(gm, str(b_arg.target))
            if not isinstance(b_val, torch.Tensor) or b_val.ndim != 1 or b_val.shape[0] != w.shape[0]:
                return None
            b = b_val
        return (node.args[0], w, b)
    return None


def lower_4d_linear_to_conv1x1(
    gm: fx.GraphModule,
    *,
    skip_rewrites: set[str] | None = None,
    protected_module_patterns: Sequence[str] = (),
    _warn: bool = True,
) -> list[RewriteEvent]:
    """Lower 4D ``flatten(2)->transpose(1,2)->Linear->transpose(1,2)->reshape`` chains to ``Conv2d(k=1)``.

    Preserves exact contraction FLOPs and parameter count while eliminating four
    layout/transpose nodes per matched block. Every structural, shape, dtype,
    device, and module-protection guard must hold; mismatches leave the chain
    unchanged.
    """
    if _warn:
        warn_legacy_pass_deprecated("lower_4d_linear_to_conv1x1")
    events: list[RewriteEvent] = []
    modules = dict(gm.named_modules())
    existing_names = set(modules)
    conv_idx = 0
    lowered_any = False

    for reshape_node in list(gm.graph.nodes):
        if not _is_reshape_or_view(reshape_node):
            continue
        t_out_node = reshape_node.args[0]
        if not isinstance(t_out_node, fx.Node) or len(t_out_node.users) != 1:
            continue
        if not _is_transpose_1_2(t_out_node):
            continue

        linear_node = t_out_node.args[0]
        if not isinstance(linear_node, fx.Node) or len(linear_node.users) != 1:
            continue
        if _sibling_is_protected(linear_node, protected_module_patterns):
            continue
        extracted = _extract_linear_weights(linear_node, modules, gm)
        if extracted is None:
            continue
        t_in_node, weight, bias = extracted
        if len(t_in_node.users) != 1 or not _is_transpose_1_2(t_in_node):
            continue

        flatten_node = t_in_node.args[0]
        if not isinstance(flatten_node, fx.Node) or len(flatten_node.users) != 1:
            continue
        if not _is_flatten_2_3(flatten_node):
            continue

        x_node = flatten_node.args[0]
        if not isinstance(x_node, fx.Node):
            continue

        x_shape_raw, x_dtype = extract_node_shape_dtype(x_node)
        x_shape = concrete_shape(x_shape_raw)
        out_shape = concrete_shape(extract_node_shape_dtype(reshape_node)[0])
        flat_shape = concrete_shape(extract_node_shape_dtype(flatten_node)[0])
        t_in_shape = concrete_shape(extract_node_shape_dtype(t_in_node)[0])
        lin_shape = concrete_shape(extract_node_shape_dtype(linear_node)[0])
        t_out_shape = concrete_shape(extract_node_shape_dtype(t_out_node)[0])

        c_out, c_in = int(weight.shape[0]), int(weight.shape[1])
        if (
            x_shape is None
            or len(x_shape) != 4
            or any(d <= 0 for d in x_shape)
            or x_shape[1] != c_in
        ):
            continue
        bsz, _, height, width = x_shape
        hw = height * width
        if (
            flat_shape != (bsz, c_in, hw)
            or t_in_shape != (bsz, hw, c_in)
            or lin_shape != (bsz, hw, c_out)
            or t_out_shape != (bsz, c_out, hw)
            or out_shape != (bsz, c_out, height, width)
        ):
            continue
        if not isinstance(x_dtype, torch.dtype) or x_dtype != weight.dtype:
            continue
        if bias is not None and (bias.dtype != weight.dtype or bias.device != weight.device):
            continue

        rewrite_id = next_rewrite_key(gm, "algebraic", "linear_4d_to_conv1x1")
        if skip_rewrites and rewrite_id in skip_rewrites:
            continue

        while f"conv1x1_{conv_idx}" in existing_names:
            conv_idx += 1
        conv_name = f"conv1x1_{conv_idx}"
        conv_idx += 1
        existing_names.add(conv_name)

        conv = nn.Conv2d(c_in, c_out, kernel_size=1, bias=(bias is not None)).to(
            device=weight.device, dtype=weight.dtype
        )
        with torch.no_grad():
            conv.weight.copy_(weight.detach().reshape(c_out, c_in, 1, 1))
            if bias is not None and conv.bias is not None:
                conv.bias.copy_(bias.detach())
        gm.add_submodule(conv_name, conv)

        with gm.graph.inserting_before(reshape_node):
            conv_node = gm.graph.call_module(conv_name, (x_node,))
            conv_node.meta["markat_shape"] = out_shape
            conv_node.meta["markat_dtype"] = x_dtype
            lineage = linear_node.meta.get("markat_lineage")
            if lineage is not None:
                conv_node.meta["markat_lineage"] = lineage

        reshape_node.replace_all_uses_with(conv_node)
        for dead in (reshape_node, t_out_node, linear_node, t_in_node, flatten_node):
            if not dead.users:
                gm.graph.erase_node(dead)

        lowered_any = True
        events.append(
            RewriteEvent(
                phase="algebraic",
                rule_name="linear_4d_to_conv1x1",
                description=(
                    f"Lowered 4D flatten-transpose-Linear-transpose-reshape chain "
                    f"({c_in}->{c_out}, {height}x{width}) to 1x1 Conv2d {conv_name!r}"
                ),
                rewrite_id=rewrite_id,
                target_nodes=(
                    flatten_node.name,
                    t_in_node.name,
                    linear_node.name,
                    t_out_node.name,
                    reshape_node.name,
                    conv_node.name,
                ),
                carried_lineage=(lineage,) if lineage is not None else (),
            )
        )

    if lowered_any:
        gm.graph.eliminate_dead_code()
        _cleanup_unused_submodules_and_buffers(gm)
        gm.graph.lint()
        gm.recompile()
    return events
