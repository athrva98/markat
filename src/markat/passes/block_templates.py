# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Isomorphic block-template hashing and hierarchical equality saturation (MKT-204).

Repeated Transformer / ConvNeXt / ResNet stacks (``blocks.0`` ... ``blocks.L-1``)
are structurally identical up to parameter tensor identities. Saturating each
block separately pays the e-graph matching cost ``L`` times, and saturating the
whole graph in one island pays a large graph-wide matching cost.

This module detects block instances from the module-scope boundaries recorded by
FX (``node.meta['nn_module_stack']``), hashes each instance with a
Weisfeiler-Lehman refinement that abstracts parameter identities while matching
op types, shapes, dtypes, and attributes exactly, saturates *one* representative
per unique template, and remaps the winning rewrite recipe onto every
isomorphic instance.

Design invariants
-----------------
* **Deterministic.** Every hash is a SHA-256 over sorted, normalised strings, so
  the result does not depend on ``PYTHONHASHSEED``, dict insertion order, or
  graph construction order.
* **Identity abstraction, shape exactness.** ``get_attr`` parameters and module
  weights contribute only shape/dtype/semantic configuration, never values or
  qualified names. Any shape, dtype, attribute, or target difference produces a
  different template.
* **Isomorphism is verified, not assumed.** The WL digest is only a bucket key;
  a deterministic backtracking isomorphism check proves the partition before a
  recipe is instantiated, so WL-equivalent non-isomorphic graphs never share a
  rewrite. Boundary output position is part of the structural label, so the
  bijection must map output ``i`` to output ``i``; an alignment that swaps two
  structurally identical outputs is rejected rather than silently written to
  the wrong consumer.
* **Correctness guard.** The whole-model candidate for a template bucket is
  evaluated on the effective verification inputs (explicit
  ``verification_batches``, or one batch built from ``example_inputs`` when the
  caller supplies no separate set) before it is adopted. A failed verification,
  a structurally invalid candidate, a recipe that cannot be remapped faithfully,
  or an instance that cannot be instantiated falls back to deterministic
  per-block saturation. Only a pass invoked with no observed inputs at all
  skips the numerical comparison; the structural guards remain.
* **No change is not a failure, but no added op is not no change.** When the
  representative's saturation leaves its output expression structurally
  identical (no op added, no value rewired), there is nothing to instantiate
  and every isomorphic instance is left untouched: a per-instance fallback
  would be an identity rewrite bought with a whole-graph saturation. A winning
  rewrite may, however, be a pure *rewiring* whose sink is a pre-existing node
  or boundary port and adds no op (``-(-y) -> y``, a reshape/transpose
  involution, ``mul_one``). That case is extracted as a zero-step
  ``RewriteRecipe`` and remapped; treating it as "no rewrite" silently dropped
  the rewrite.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
import copy
import hashlib
import re
import time
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.backends.profiles import TargetBackendProfile
from markat.config import AlgebraicConfig, HardwareProfile
from markat.cost_model import extract_node_shape_dtype
from markat.diagnostics.provenance import ALLOCATOR_META, next_rewrite_key
from markat.egraph.pass_runner import (
    _batch_norm_spelling,
    _cleanup_unused_submodules_and_buffers,
    _conv_spelling,
    _conv3d_spelling,
    _conv_transpose2d_spelling,
    _is_whole_block_node,
    _layer_norm_spelling,
    _sdpa_spelling,
    resynthesize_linear_modules,
    run_egraph_simplification,
)
from markat.ir.ops_registry import lookup_op
from markat.report import RewriteEvent

__all__ = [
    "BlockInstance",
    "BlockTemplateGroup",
    "HierarchicalStats",
    "RewriteRecipe",
    "choice_group_id_for_signature",
    "discover_block_instances",
    "discover_block_templates",
    "run_hierarchical_egraph_simplification",
]

#: An unrolled module stack is a set of siblings whose names share a stem and
#: end in a decimal index (``blocks.0``, ``encoder_layer_3``, ``layer1.0``).
_NUMERIC_SUFFIX = re.compile(r"^(.*?)(0|[1-9][0-9]*)$")

#: A one-node "instance" is a leaf module, not a block: saturating it can never
#: produce a rewrite and grouping it would only add bookkeeping.
_MIN_INSTANCE_NODES = 2

#: Post-instantiation numerical guard. ``tests/test_end_to_end.py`` verifies
#: algebraic rewrites with ``atol=1e-5``; the relative term only absorbs
#: harmless float re-association inside a block.
_VERIFY_ATOL = 1e-5
_VERIFY_RTOL = 1e-4

#: Metadata key recording the provenance of a synthetic constant introduced by
#: ``markat.egraph.pass_runner`` while lifting a ``Linear`` module.
TEMPLATE_WEIGHT_META = "markat_template_weight"


@dataclass
class BlockInstance:
    """One module-scope block subgraph and its boundary values."""

    scope: str
    order: int
    nodes: tuple[fx.Node, ...]
    boundary_inputs: tuple[fx.Node, ...]
    boundary_outputs: tuple[fx.Node, ...]


def choice_group_id_for_signature(signature: str) -> str:
    """Return the deterministic choice-group identifier for a template signature."""
    digest = hashlib.sha256(f"mkt_choice_group:{signature}".encode("utf-8")).hexdigest()
    return f"cg_{digest[:16]}"


@dataclass
class BlockTemplateGroup:
    """All instances that share one structural template."""

    signature: str
    instances: list[BlockInstance] = field(default_factory=list)

    @property
    def representative(self) -> BlockInstance:
        return self.instances[0]

    @property
    def choice_group_id(self) -> str:
        """Deterministic choice-group identifier shared by all instances."""
        return choice_group_id_for_signature(self.signature)


@dataclass
class HierarchicalStats:
    """Measured counters and timings for the hierarchical saturation pass.

    The acceptance benchmark in ``tests/test_block_templates.py`` asserts the
    sub-linear scaling from these counters and timers.
    """

    templates: int = 0
    instances: int = 0
    saturated_templates: int = 0
    instantiated_instances: int = 0
    unverified_instances: int = 0
    fallback_templates: int = 0
    fallback_instances: int = 0
    residual_events: int = 0
    #: MKT-1341 exact e-graph cost counters aggregated over every
    #: ``run_egraph_simplification`` invocation this pass makes (residual,
    #: representative, fallback, and template-disabled whole-graph calls).
    #: ``*_total`` sums the per-call value; ``*_max`` is the largest single
    #: call, so one huge saturation is distinguishable from many small ones.
    egraph_calls: int = 0
    egraph_iterations: int = 0
    egraph_nodes_scanned: int = 0
    egraph_lifted_nodes: int = 0
    egraph_eclasses_total: int = 0
    egraph_eclasses_max: int = 0
    egraph_enodes_total: int = 0
    egraph_enodes_max: int = 0
    egraph_triggered_rules: int = 0
    #: Whole-graph ``copy.deepcopy(gm.graph)`` clones made for per-bucket
    #: instantiation candidates, and the graph size each clone copied.
    deepcopy_graphs: int = 0
    deepcopy_graph_nodes: int = 0
    #: Wall-clock duration of the whole hierarchical pass: discovery, residual
    #: saturation, representative saturation, instantiation, verification, and
    #: final resynthesis. Emission, verification, and materialisation are
    #: ``Omega(L)`` by definition, so this quantity is compared against the
    #: naive whole-graph pass (it must stay below it), not against a
    #: single-block saturation. ``saturation_seconds`` is the sub-linear term.
    phase_seconds: float = 0.0
    #: Time spent saturating the representative of each unique template. This is
    #: the quantity that must stay below ``2 *`` the single-block saturation
    #: time regardless of ``L``.
    saturation_seconds: float = 0.0
    residual_seconds: float = 0.0
    instantiation_seconds: float = 0.0

    def egraph_counters(self) -> dict[str, int]:
        """Exact e-graph/deepcopy counters for report attribution (MKT-1341)."""
        return {
            "egraph_calls": self.egraph_calls,
            "egraph_iterations": self.egraph_iterations,
            "egraph_nodes_scanned": self.egraph_nodes_scanned,
            "egraph_lifted_nodes": self.egraph_lifted_nodes,
            "egraph_eclasses_total": self.egraph_eclasses_total,
            "egraph_eclasses_max": self.egraph_eclasses_max,
            "egraph_enodes_total": self.egraph_enodes_total,
            "egraph_enodes_max": self.egraph_enodes_max,
            "egraph_triggered_rules": self.egraph_triggered_rules,
            "deepcopy_graphs": self.deepcopy_graphs,
            "deepcopy_graph_nodes": self.deepcopy_graph_nodes,
            "saturated_templates": self.saturated_templates,
            "instantiated_instances": self.instantiated_instances,
            "fallback_instances": self.fallback_instances,
        }


def _accumulate_egraph_stats(stats: HierarchicalStats, counters: dict[str, int]) -> None:
    """Fold one ``run_egraph_simplification`` cost dict into ``stats`` (MKT-1341)."""
    stats.egraph_calls += counters.get("egraph_calls", 0)
    stats.egraph_iterations += counters.get("egraph_iterations", 0)
    stats.egraph_nodes_scanned += counters.get("egraph_nodes_scanned", 0)
    stats.egraph_lifted_nodes += counters.get("egraph_lifted_nodes", 0)
    stats.egraph_eclasses_total += counters.get("egraph_eclasses", 0)
    stats.egraph_eclasses_max = max(
        stats.egraph_eclasses_max, counters.get("egraph_eclasses", 0)
    )
    stats.egraph_enodes_total += counters.get("egraph_enodes", 0)
    stats.egraph_enodes_max = max(stats.egraph_enodes_max, counters.get("egraph_enodes", 0))
    stats.egraph_triggered_rules += counters.get("egraph_triggered_rules", 0)


# ---------------------------------------------------------------------------
# Module-scope discovery
# ---------------------------------------------------------------------------


def _module_stack(node: fx.Node) -> tuple[str, ...]:
    stack = node.meta.get("nn_module_stack")
    if isinstance(stack, dict):
        return tuple(str(key) for key in stack)
    return ()


def _scope_overlaps(left: str, right: str) -> bool:
    """True when one scope contains the other (ancestor or descendant)."""
    return (
        left == right
        or left.startswith(f"{right}.")
        or right.startswith(f"{left}.")
    )


def _scope_is_protected(scope: str, patterns: Sequence[str]) -> bool:
    lowered = scope.lower()
    return any(pattern.lower() in lowered for pattern in patterns)


def _instance_nodes(scope: str, by_scope: dict[str, list[fx.Node]]) -> list[fx.Node]:
    return by_scope.get(scope, [])


def _boundary(
    nodes: list[fx.Node],
) -> tuple[tuple[fx.Node, ...], tuple[fx.Node, ...]]:
    """Return ``(boundary_inputs, boundary_outputs)`` in graph order."""
    internal = set(nodes)
    inputs: dict[fx.Node, None] = {}
    for node in nodes:
        for source in node.all_input_nodes:
            if source not in internal:
                inputs[source] = None
    outputs = [
        node
        for node in nodes
        if any(user not in internal for user in node.users)
    ]
    return tuple(inputs), tuple(outputs)


def discover_block_instances(
    gm: fx.GraphModule,
    protected_module_patterns: Sequence[str] = (),
) -> list[BlockInstance]:
    """Return every unrolled module-stack instance, grouped by numeric sibling names.

    A candidate stack is a parent module with at least two numeric children that
    own graph nodes (``blocks.0``/``blocks.1``, ``layer1.0``/``layer1.1``,
    ``stages.0.blocks.0`` ...). Candidate stacks are accepted deepest first and
    never overlap, so a nested stack (ConvNeXt ``stages.*.blocks.*``) wins over
    its enclosing stage sequence. Protected scopes are never candidates.
    """
    by_scope: dict[str, list[fx.Node]] = defaultdict(list)
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        for scope in _module_stack(node):
            by_scope[scope].append(node)

    candidates: list[tuple[int, str, str, dict[int, str]]] = []
    grouped: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    for scope, nodes in by_scope.items():
        if len(dict.fromkeys(nodes)) < _MIN_INSTANCE_NODES:
            continue
        parent, _, leaf = scope.rpartition(".")
        match = _NUMERIC_SUFFIX.match(leaf)
        if match is None:
            continue
        grouped[(parent, match.group(1))][int(match.group(2))] = scope
    for (parent, stem), members in grouped.items():
        if len(members) < 2:
            continue
        depth = len(parent.split(".")) if parent else 0
        candidates.append((depth, parent, stem, members))

    accepted: list[tuple[int, str, str, dict[int, str]]] = []
    accepted_scopes: list[str] = []
    for depth, parent, stem, members in sorted(
        candidates, key=lambda item: (-item[0], item[1], item[2])
    ):
        scopes = list(members.values())
        if any(
            _scope_overlaps(scope, existing)
            for scope in scopes
            for existing in accepted_scopes
        ):
            continue
        accepted.append((depth, parent, stem, members))
        accepted_scopes.extend(scopes)

    instances: list[BlockInstance] = []
    for _depth, parent, stem, members in sorted(
        accepted, key=lambda item: (item[1], item[2], min(item[3]))
    ):
        for index in sorted(members):
            scope = members[index]
            # ``scope`` is a key of ``by_scope`` with at least
            # ``_MIN_INSTANCE_NODES`` nodes, so this is never empty.
            nodes = list(dict.fromkeys(_instance_nodes(scope, by_scope)))
            if _scope_is_protected(scope, protected_module_patterns) or any(
                node.op in ("call_module", "get_attr")
                and _scope_is_protected(str(node.target), protected_module_patterns)
                for node in nodes
            ):
                continue
            inputs, outputs = _boundary(nodes)
            instances.append(
                BlockInstance(
                    scope=scope,
                    order=index,
                    nodes=tuple(nodes),
                    boundary_inputs=inputs,
                    boundary_outputs=outputs,
                )
            )
    return instances


# ---------------------------------------------------------------------------
# Structural view and Weisfeiler-Lehman hashing
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class _Port:
    """An abstract boundary input value owned by one instance."""

    node: fx.Node
    index: int


def _target_key(target: Any) -> str:
    module = getattr(target, "__module__", None)
    qualname = getattr(target, "__qualname__", None)
    if qualname is not None:
        return f"{module}.{qualname}" if module else str(qualname)
    text = str(target)
    return re.sub(r" at 0x[0-9a-fA-F]+", "", text)


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, fx.Node):
        # A node nested inside a list/tuple/dict argument (``torch.cat([a, b])``)
        # is structural through ``_edge_map``. Its per-instance name must never
        # leak into the digest or isomorphic blocks hash differently.
        return ("node",)
    if value is None or isinstance(value, (bool, int, float, str)):
        return (type(value).__name__, value)
    if isinstance(value, torch.dtype):
        return ("dtype", str(value))
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), str(value.dtype))
    if isinstance(value, (tuple, list)):
        return ("seq", tuple(_normalize_scalar(item) for item in value))
    if isinstance(value, dict):
        return (
            "map",
            tuple(
                sorted((str(key), _normalize_scalar(item)) for key, item in value.items())
            ),
        )
    if callable(value):
        return ("callable", _target_key(value))
    return ("repr", re.sub(r" at 0x[0-9a-fA-F]+", "", repr(value)))


def _shape_key(shape: Any) -> Any:
    if shape is None:
        return None
    return tuple(int(dim) if isinstance(dim, int) else str(dim) for dim in shape)


def _module_signature(module: nn.Module | None) -> tuple[Any, ...]:
    """Semantic module signature with parameter values and names abstracted."""
    if module is None:
        return ("missing",)
    config: list[tuple[str, Any]] = []
    for name, value in vars(module).items():
        if name.startswith("_"):
            continue
        if isinstance(value, (nn.Module, nn.Parameter, torch.Tensor)):
            continue
        if callable(value):
            config.append((name, ("callable", _target_key(value))))
            continue
        config.append((name, _normalize_scalar(value)))
    parameters = tuple(
        sorted(
            (
                name,
                tuple(param.shape),
                str(param.dtype),
                bool(param.requires_grad),
            )
            for name, param in module.named_parameters(recurse=False)
        )
    )
    buffers = tuple(
        sorted(
            (name, tuple(buffer.shape), str(buffer.dtype))
            for name, buffer in module.named_buffers(recurse=False)
        )
    )
    return (
        _target_key(type(module)),
        tuple(sorted(config)),
        parameters,
        buffers,
    )


def _literal_payload(node: fx.Node) -> tuple[Any, ...]:
    """Non-node positional arguments and keyword arguments of a call."""
    positional: list[Any] = []
    for arg in node.args:
        if isinstance(arg, fx.Node):
            positional.append("<node>")
        else:
            positional.append(_normalize_scalar(arg))
    keywords = tuple(
        sorted(
            (
                str(key),
                "<node>" if isinstance(value, fx.Node) else _normalize_scalar(value),
            )
            for key, value in node.kwargs.items()
        )
    )
    return (tuple(positional), keywords)


def _is_assert_target(target: Any) -> bool:
    return target is getattr(torch, "_assert", None)


def _is_eval_stochastic_depth(node: fx.Node) -> bool:
    """True for a stochastic-depth call that is an identity in eval mode.

    ``torchvision`` schedules a different drop-path probability on every
    ConvNeXt block. In eval mode the op returns its input regardless of that
    probability, so the probability is instance configuration, not structure;
    keeping it in the hash would make every ConvNeXt block a different template.
    """
    if node.op != "call_function":
        return False
    key = _target_key(node.target)
    if not key.endswith("stochastic_depth.stochastic_depth"):
        return False
    training = node.kwargs.get("training")
    if training is None and len(node.args) >= 4:
        training = node.args[3]
    return training is False


def _node_label(node: fx.Node, modules: dict[str, nn.Module]) -> tuple[Any, ...]:
    shape, dtype = extract_node_shape_dtype(node)
    const = bool(node.meta.get("is_static_const", node.op == "get_attr"))
    domain = (_shape_key(shape), str(dtype) if dtype is not None else None, const)
    if node.op == "call_module":
        return ("call_module", _module_signature(modules.get(str(node.target))), domain)
    if node.op == "call_function":
        if _is_assert_target(node.target):
            # ``torch._assert`` only validates the condition; its message embeds
            # the traced Proxy's per-instance name and is not structural.
            return (
                "call_function",
                _target_key(node.target),
                tuple(
                    "<node>" if isinstance(arg, fx.Node) else _normalize_scalar(type(arg).__name__)
                    for arg in node.args
                ),
                (),
                domain,
            )
        if _is_eval_stochastic_depth(node):
            return (
                "call_function",
                _target_key(node.target),
                ("eval_identity", len(node.args)),
                domain,
            )
        return ("call_function", _target_key(node.target), _literal_payload(node), domain)
    if node.op == "call_method":
        return ("call_method", str(node.target), _literal_payload(node), domain)
    if node.op == "get_attr":
        # Parameter identity is deliberately absent: only shape/dtype/constness.
        return ("get_attr", domain)
    if node.op == "placeholder":
        return ("placeholder", domain)
    return (node.op, _target_key(node.target), _literal_payload(node), domain)


def _iter_node_args(value: Any, path: str) -> Iterable[tuple[str, fx.Node]]:
    if isinstance(value, fx.Node):
        yield path, value
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _iter_node_args(value[key], f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _iter_node_args(item, f"{path}.{index}")


def _edge_map(node: fx.Node) -> list[tuple[str, fx.Node]]:
    edges = list(_iter_node_args(node.args, "arg"))
    for key in sorted(node.kwargs, key=str):
        edges.extend(_iter_node_args(node.kwargs[key], f"kw:{key}"))
    return edges


@dataclass
class _InstanceView:
    instance: BlockInstance
    labels: dict[Any, tuple[Any, ...]]
    incoming: dict[Any, list[tuple[str, Any]]]
    outgoing: dict[Any, list[tuple[str, Any]]]
    ports: dict[fx.Node, _Port]
    order: tuple[Any, ...]
    colors: dict[Any, str] = field(default_factory=dict)
    digest: str = ""


def _build_view(instance: BlockInstance, modules: dict[str, nn.Module]) -> _InstanceView:
    internal = set(instance.nodes)
    ports = {
        node: _Port(node, index)
        for index, node in enumerate(instance.boundary_inputs)
    }
    ids: list[Any] = list(instance.nodes) + list(ports.values())
    output_index = {
        node: index for index, node in enumerate(instance.boundary_outputs)
    }
    labels: dict[Any, tuple[Any, ...]] = {}
    for node in instance.nodes:
        label = _node_label(node, modules)
        if node in output_index:
            # Boundary output position is structure, not bookkeeping: two
            # structurally identical outputs are otherwise interchangeable in
            # the digest and the isomorphism search, and instantiation assigns
            # recipe sinks to instance outputs by index. Tagging the position
            # forces the bijection to preserve it.
            label = label + (("boundary_output", output_index[node]),)
        labels[node] = label
    for port in ports.values():
        shape, dtype = extract_node_shape_dtype(port.node)
        labels[port] = (
            "external",
            _shape_key(shape),
            str(dtype) if dtype is not None else None,
        )

    incoming: dict[Any, list[tuple[str, Any]]] = {key: [] for key in ids}
    for node in instance.nodes:
        for position, child in _edge_map(node):
            # Every external operand of an instance node is a boundary input by
            # construction (``_boundary`` collects them from the same edges),
            # so a non-internal child always has a port.
            incoming[node].append(
                (position, child if child in internal else ports[child])
            )
    outgoing: dict[Any, list[tuple[str, Any]]] = {key: [] for key in ids}
    for node, edges in incoming.items():
        for position, child in edges:
            outgoing[child].append((position, node))
    return _InstanceView(
        instance=instance,
        labels=labels,
        incoming=incoming,
        outgoing=outgoing,
        ports=ports,
        order=tuple(ids),
    )


def _refine(view: _InstanceView) -> None:
    """Run Weisfeiler-Lehman rounds until the colour partition stabilises.

    Each round hashes a node's previous colour together with its sorted incoming
    and outgoing edges (argument position plus neighbour colour). Incoming edges
    preserve operand order (``sub(a, b)`` and ``sub(b, a)`` differ); outgoing
    edges make fan-out part of the structure. The loop stops when a round stops
    creating new colour classes, which is the standard WL stabilisation point.
    """
    colors = {
        key: hashlib.sha256(repr(label).encode("utf-8")).hexdigest()
        for key, label in view.labels.items()
    }
    previous_classes = len(set(colors.values()))
    for _ in range(len(view.order) + 1):  # pragma: no branch
        updated: dict[Any, str] = {}
        for key in view.order:
            incoming = sorted(
                (position, colors[neighbor])
                for position, neighbor in view.incoming[key]
            )
            outgoing = sorted(
                (position, colors[neighbor])
                for position, neighbor in view.outgoing[key]
            )
            payload = repr((colors[key], incoming, outgoing)).encode("utf-8")
            updated[key] = hashlib.sha256(payload).hexdigest()
        colors = updated
        classes = len(set(colors.values()))
        if classes == previous_classes:
            break
        previous_classes = classes
    view.colors = colors

    output_labels = []
    for index, node in enumerate(view.instance.boundary_outputs):
        shape, dtype = extract_node_shape_dtype(node)
        output_labels.append(
            (index, _shape_key(shape), str(dtype) if dtype is not None else None)
        )
    payload = repr(
        (sorted(colors.values()), tuple(output_labels))
    ).encode("utf-8")
    view.digest = hashlib.sha256(payload).hexdigest()


def _view_for(
    instance: BlockInstance,
    gm: fx.GraphModule,
    modules: dict[str, nn.Module] | None = None,
) -> _InstanceView:
    view = _build_view(
        instance, dict(gm.named_modules()) if modules is None else modules
    )
    _refine(view)
    return view


def _collect_views(
    gm: fx.GraphModule,
    protected_module_patterns: Sequence[str] = (),
) -> list[_InstanceView]:
    """Hash every discovered instance once, reusing one module-tree snapshot."""
    modules = dict(gm.named_modules())
    return [
        _view_for(instance, gm, modules)
        for instance in discover_block_instances(gm, protected_module_patterns)
    ]


def _group_views(views: Sequence[_InstanceView]) -> list[BlockTemplateGroup]:
    buckets: dict[str, list[_InstanceView]] = defaultdict(list)
    for view in views:
        buckets[view.digest].append(view)
    groups: list[BlockTemplateGroup] = []
    for digest in sorted(buckets):
        bucket = buckets[digest]
        subgroups: list[list[_InstanceView]] = []
        for view in bucket:
            for subgroup in subgroups:
                if _isomorphic(subgroup[0], view) is not None:
                    subgroup.append(view)
                    break
            else:
                subgroups.append([view])
        for index, subgroup in enumerate(subgroups):
            if len(subgroup) < 2:
                # A template needs at least two instances to amortise saturation;
                # a single block is left to the residual/per-block path.
                continue
            signature = digest if len(subgroups) == 1 else f"{digest}#{index}"
            group = BlockTemplateGroup(signature=signature)
            group.instances.extend(
                sorted(
                    (view.instance for view in subgroup),
                    key=lambda inst: (inst.order, inst.scope),
                )
            )
            groups.append(group)
    return groups


# ---------------------------------------------------------------------------
# Exact isomorphism between two views
# ---------------------------------------------------------------------------


def _isomorphic(
    left: _InstanceView, right: _InstanceView
) -> tuple[dict[Any, Any], dict[Any, Any]] | None:
    """Deterministic backtracking search for a structure-preserving bijection."""
    if left.digest != right.digest:
        return None
    left_histogram = sorted(left.colors.values())
    right_histogram = sorted(right.colors.values())
    if left_histogram != right_histogram:
        return None

    by_color: dict[str, list[Any]] = defaultdict(list)
    for key in right.order:
        by_color[right.colors[key]].append(key)

    order_index = {key: position for position, key in enumerate(left.order)}
    search_order = sorted(
        left.order,
        key=lambda key: (
            len(by_color[left.colors[key]]),
            -(len(left.incoming[key]) + len(left.outgoing[key])),
            order_index[key],
        ),
    )
    left_to_right: dict[Any, Any] = {}
    right_to_left: dict[Any, Any] = {}

    def _left_signature(edges: Iterable[tuple[str, Any]]) -> list[tuple[str, Any]]:
        # Only already-mapped neighbours are comparable. Every remaining edge is
        # checked when its other endpoint is assigned, so skipping unmapped ones
        # here cannot hide a mismatch. Both sides are expressed in right-side
        # identities so the signatures are directly comparable. The sort key is
        # the argument position together with the neighbour's structural
        # colour — never the identity itself: a value can fan out to several
        # consumers at one position (MKT-207), and the mapped identities
        # (``fx.Node`` on runtimes that give them no ordering, ``_Port``) must
        # never be compared with ``<``. The colour is a plain string shared by
        # corresponding nodes of isomorphic views, so same-position edges are
        # ordered identically on both sides regardless of construction order;
        # stable sorting keeps list order when position and colour both tie.
        # That tie fallback is a conservative false negative — the block is
        # left ungrouped and falls back to per-block saturation — never a
        # wrong bijection.
        keyed = sorted(
            (
                (position, neighbor, left_to_right[neighbor])
                for position, neighbor in edges
                if neighbor in left_to_right
            ),
            key=lambda entry: (entry[0], left.colors[entry[1]]),
        )
        return [(position, mapped) for position, _neighbor, mapped in keyed]

    def _right_signature(edges: Iterable[tuple[str, Any]]) -> list[tuple[str, Any]]:
        # See ``_left_signature``: position plus neighbour colour is the only
        # sort key (MKT-207).
        keyed = sorted(
            (
                (position, neighbor, left_to_right[right_to_left[neighbor]])
                for position, neighbor in edges
                if neighbor in right_to_left
            ),
            key=lambda entry: (entry[0], right.colors[entry[1]]),
        )
        return [(position, mapped) for position, _neighbor, mapped in keyed]

    def _consistent(left_key: Any, right_key: Any) -> bool:
        # Candidates are pre-filtered to the same colour class by ``by_color``.
        if len(left.incoming[left_key]) != len(right.incoming[right_key]):
            return False
        if len(left.outgoing[left_key]) != len(right.outgoing[right_key]):
            return False
        if _left_signature(left.incoming[left_key]) != _right_signature(
            right.incoming[right_key]
        ):
            return False
        if _left_signature(left.outgoing[left_key]) != _right_signature(
            right.outgoing[right_key]
        ):
            return False
        return True

    def _assign(left_key: Any, right_key: Any) -> bool:
        left_to_right[left_key] = right_key
        right_to_left[right_key] = left_key
        return True

    def _undo(left_key: Any, right_key: Any) -> None:
        left_to_right.pop(left_key, None)
        right_to_left.pop(right_key, None)

    def _search(cursor: int) -> bool:
        if cursor == len(search_order):
            return True
        left_key = search_order[cursor]
        for right_key in by_color[left.colors[left_key]]:
            if right_key in right_to_left:
                continue
            if not _consistent(left_key, right_key):
                continue
            _assign(left_key, right_key)
            if _search(cursor + 1):
                return True
            _undo(left_key, right_key)
        return False

    if not _search(0):
        return None
    return dict(left_to_right), dict(right_to_left)


def discover_block_templates(
    gm: fx.GraphModule,
    protected_module_patterns: Sequence[str] = (),
) -> list[BlockTemplateGroup]:
    """Partition discovered instances into exact structural templates.

    Instances are bucketed by the WL digest (which already encodes op types,
    targets, attributes, shapes, dtypes, boundary shapes, and parameter shapes),
    and each bucket is split further by an exact isomorphism check. Groups are
    returned in digest order; instances inside a group keep their numeric order.
    """
    return _group_views(_collect_views(gm, protected_module_patterns))


# ---------------------------------------------------------------------------
# Representative subgraph and rewrite recipe
# ---------------------------------------------------------------------------


@dataclass
class _LeafRef:
    kind: str  # "node" | "weight_t" | "bias" | "port"
    entity: Any


@dataclass
class _ScalarRef:
    value: Any


@dataclass
class _OpRef:
    index: int


@dataclass
class _RecipeStep:
    op: str
    target: Any
    args: Any
    kwargs: Any
    meta: dict[str, Any]


@dataclass
class RewriteRecipe:
    """The winning rewrite expressed over one representative's nodes."""

    steps: tuple[_RecipeStep, ...]
    sinks: Any


class _NoRewrite:
    """Marker for "the representative's saturation changed nothing at all".

    It is deliberately distinct from ``None``, which means the representative
    *did* rewrite but its recipe cannot be remapped faithfully (an
    unprovenanced constant, an unmapped origin). It is also distinct from a
    zero-step ``RewriteRecipe``: a pure rewiring adds no op but still changes
    the output expression and must be instantiated. Both no-op and
    unremappable results used to return ``None``, so a block where nothing
    could fire paid a whole-graph saturation per instance for no possible gain.
    """

    __slots__ = ()


#: Returned by ``_build_recipe`` when extraction added nothing to the
#: representative graph. See :class:`_NoRewrite`.
NO_REWRITE = _NoRewrite()


def _recipe_constant_meta(node: fx.Node) -> dict[str, Any]:
    return {
        key: copy.deepcopy(node.meta[key])
        for key in ("markat_shape", "markat_dtype", "is_static_const", "orig_module_name")
        if key in node.meta
    }


def _build_representative(
    gm: fx.GraphModule,
    instance: BlockInstance,
    view: _InstanceView,
) -> tuple[fx.GraphModule, dict[str, Any]]:
    """Clone one instance into an isolated ``GraphModule`` with boundary placeholders.

    Returns the clone and a ``name -> origin`` map where an origin is either an
    original template node (internal copy) or the representative view's
    ``_Port`` (boundary value). Reusing the view's port objects keeps the
    recipe and the isomorphism mapping keyed by the same identities.
    """
    graph = fx.Graph()
    origins: dict[str, Any] = {}
    placeholders: dict[fx.Node, fx.Node] = {}
    for index, source in enumerate(instance.boundary_inputs):
        placeholder = graph.placeholder(f"template_in_{index}")
        shape, dtype = extract_node_shape_dtype(source)
        placeholder.meta["markat_shape"] = shape
        placeholder.meta["markat_dtype"] = dtype
        # A boundary value's declared symbol intervals are read by
        # ``_collect_dim_bounds`` from node metadata; the clone's fresh
        # placeholder would otherwise lose the declaration for that input.
        for key in ("markat_dim_bounds", "markat_dynamic_dims"):
            if key in source.meta:
                placeholder.meta[key] = copy.deepcopy(source.meta[key])
        port = view.ports[source]
        placeholders[source] = placeholder
        origins[placeholder.name] = port

    internal = set(instance.nodes)

    def _map_input(arg: fx.Node) -> fx.Node:
        if arg in internal:
            return value_map[arg]
        return placeholders[arg]

    value_map: dict[fx.Node, fx.Node] = {}
    for node in instance.nodes:
        mapped = graph.node_copy(node, _map_input)
        value_map[node] = mapped
        origins[mapped.name] = node

    outputs = [value_map[node] for node in instance.boundary_outputs]
    graph.output(outputs[0] if len(outputs) == 1 else tuple(outputs))
    sub_gm = fx.GraphModule(gm, graph)
    sub_gm.eval()
    # ``fx.GraphModule`` starts with an empty ``meta`` dict: graph-level
    # metadata does not follow the root module. The cost-monotonicity gate
    # reads declared symbol intervals from ``gm.meta['markat_dim_bounds']``
    # (directly, through ``_collect_dim_bounds``, and indirectly through
    # ``DimBindings``), so without this copy the representative is priced with
    # undeclared-symbol defaults only, never samples the declared ``Dim``
    # endpoints, and can accept a rewrite that regresses at the extremes and
    # then remap it onto every instance.
    bounds = gm.meta.get("markat_dim_bounds")
    if bounds:
        sub_gm.meta["markat_dim_bounds"] = copy.deepcopy(bounds)
    # Saturation inside the representative must allocate rewrite keys from the
    # same deterministic counter as the real graph: bisect replay then sees the
    # same identifiers, so it can disable a rule that only fires inside a
    # template (the alternative, a fresh counter per clone, gives every
    # template group the identical key).
    allocator = gm.meta.get(ALLOCATOR_META)
    if allocator is not None:
        sub_gm.meta[ALLOCATOR_META] = allocator
    return sub_gm, origins


def _build_recipe(
    sub_gm: fx.GraphModule,
    pre_nodes: set[fx.Node],
    origins: dict[str, Any],
    originals: set[fx.Node],
    pre_sinks: Any,
) -> RewriteRecipe | _NoRewrite | None:
    """Extract the post-saturation expression DAG as a remappable recipe.

    Every survivor that existed before saturation is a leaf addressed by its
    representative origin; every op added by extraction is recorded as a step.
    A newly materialised ``get_attr`` without recorded weight provenance would
    bake one instance's values into every other instance, so such a recipe is
    rejected (``None``, deterministic per-block fallback) instead of silently
    copied.

    Extraction that adds no op can still change the graph: a winning rewrite
    may be a pure *rewiring* (``-(-y) -> y``, reshape/transpose involution)
    whose sink resolves to a pre-existing node or boundary port. Comparing the
    post-saturation sinks against ``pre_sinks`` (the pre-saturation output
    expression built through the same encoder) distinguishes the two cases:
    identical sinks return ``NO_REWRITE`` (nothing to instantiate), while a
    different value returns a zero-step ``RewriteRecipe`` that rewires every
    isomorphic instance's output. Treating a rewiring as ``NO_REWRITE`` silently
    dropped the rewrite.
    """
    steps: list[_RecipeStep] = []
    step_index: dict[fx.Node, int] = {}
    unsupported = False

    def _ref_key(ref: Any) -> Any:
        """Hashable identity key for one encoded operand reference.

        Recipe references are unhashable dataclasses keyed by node identity
        in the recipe lists; within one ``_build_recipe`` call every entity
        stays alive, so ``id`` is a sound identity key for signatures."""
        if isinstance(ref, _LeafRef):
            return ("leaf", ref.kind, id(ref.entity))
        if isinstance(ref, _ScalarRef):
            return ("scalar", repr(ref.value))
        return ("op", ref.index)

    def _whole_block_signature(value: fx.Node) -> Any:
        """Canonical (descriptor, encoded operands, attrs) of a whole-block
        call, spelling-independent (MKT-1391): both the aten and functional
        spellings canonicalise through the lift's own spelling helpers, so
        an emitted ``F.scaled_dot_product_attention`` step signatures equal
        to its aten original when (and only when) every operand encodes to
        the same leaf and the attrs match exactly."""
        # Callers gate on ``_is_whole_block_node``, so the descriptor is
        # one of the two whole-block names and never ``None`` here.
        descriptor = lookup_op(value)
        assert descriptor is not None
        if descriptor.name == "scaled_dot_product_attention":
            spelling = _sdpa_spelling(value)
            if spelling is None or len(value.args) < 3:
                return None
            mask_node, sdpa_attrs = spelling
            return (
                "sdpa",
                _ref_key(build(value.args[0])),
                _ref_key(build(value.args[1])),
                _ref_key(build(value.args[2])),
                _ref_key(build(mask_node)) if mask_node is not None else None,
                sdpa_attrs,
            )
        if descriptor.name == "conv1d_functional":
            spelling_c1 = _conv_spelling(value, 1)
            if spelling_c1 is None:
                return None
            x_node, w_node, b_node, c1_attrs = spelling_c1
            return (
                "conv1d",
                _ref_key(build(x_node)),
                _ref_key(build(w_node)),
                _ref_key(build(b_node)) if b_node is not None else None,
                c1_attrs,
            )
        if descriptor.name == "batch_norm_functional":
            spelling_bn = _batch_norm_spelling(value)
            if spelling_bn is None:
                return None
            x_node, w_node, b_node, rm_node, rv_node, bn_attrs = spelling_bn
            return (
                "batch_norm",
                _ref_key(build(x_node)),
                _ref_key(build(w_node)) if w_node is not None else None,
                _ref_key(build(b_node)) if b_node is not None else None,
                _ref_key(build(rm_node)) if rm_node is not None else None,
                _ref_key(build(rv_node)) if rv_node is not None else None,
                bn_attrs,
            )
        if descriptor.name == "conv3d_functional":
            spelling_c3 = _conv3d_spelling(value)
            if spelling_c3 is None:
                return None
            x_node, w_node, b_node, c3_attrs = spelling_c3
            return (
                "conv3d",
                _ref_key(build(x_node)),
                _ref_key(build(w_node)),
                _ref_key(build(b_node)) if b_node is not None else None,
                c3_attrs,
            )
        if descriptor.name == "conv_transpose2d_functional":
            spelling_tc = _conv_transpose2d_spelling(value)
            if spelling_tc is None:
                return None
            x_node, w_node, b_node, tc_attrs = spelling_tc
            return (
                "conv_transpose2d",
                _ref_key(build(x_node)),
                _ref_key(build(w_node)),
                _ref_key(build(b_node)) if b_node is not None else None,
                tc_attrs,
            )
        spelling = _layer_norm_spelling(value)
        if spelling is None:
            return None
        x_node, w_node, b_node, ln_attrs = spelling
        return (
            "layer_norm",
            _ref_key(build(x_node)),
            _ref_key(build(w_node)) if w_node is not None else None,
            _ref_key(build(b_node)) if b_node is not None else None,
            ln_attrs,
        )

    def build(value: Any) -> Any:
        nonlocal unsupported
        if isinstance(value, fx.Node):
            provenance = value.meta.get(TEMPLATE_WEIGHT_META)
            if provenance is not None:
                role, source_name = provenance
                source = origins.get(source_name, source_name)
                if not isinstance(source, fx.Node) or source not in originals:
                    unsupported = True
                    return _ScalarRef(None)
                return _LeafRef(role, source)
            if value in pre_nodes:
                origin = origins.get(value.name, value)
                if isinstance(origin, _Port):
                    return _LeafRef("port", origin)
                if origin not in originals:
                    unsupported = True
                    return _ScalarRef(None)
                return _LeafRef("node", origin)
            if value.op not in ("call_function", "call_method"):
                unsupported = True
                return _ScalarRef(None)
            if value in step_index:
                return _OpRef(step_index[value])
            if _is_whole_block_node(value):
                # MKT-1391: an emitted whole-block step whose canonical
                # operands match a pre-saturation original IS that
                # original -- encode it as a leaf so instantiation reuses
                # each instance's own SDPA/LayerNorm node instead of
                # inserting a duplicate step next to it. A step whose
                # operands changed (a cross-wall rewrite moved a layout
                # inside the kernel) has no matching original: reject the
                # recipe so the deterministic per-instance fallback lands
                # it on the real graph, where the splice erases the aten
                # original correctly. Encoding operands that produced
                # steps can never match an original (whose operands all
                # encode to leaves), so the step-count check is a guard,
                # not the discriminator.
                steps_before = len(steps)
                signature = _whole_block_signature(value)
                original = (
                    _whole_block_originals.get(signature)
                    if signature is not None and len(steps) == steps_before
                    else None
                )
                if original is None:
                    unsupported = True
                    return _ScalarRef(None)
                # The matched original is an internal call node, never a
                # boundary port, so its origin is the instance node.
                origin = origins.get(original.name, original)
                if origin not in originals:
                    unsupported = True
                    return _ScalarRef(None)
                return _LeafRef("node", origin)
            args = tuple(build(arg) for arg in value.args)
            kwargs = {key: build(item) for key, item in value.kwargs.items()}
            if unsupported:
                return _ScalarRef(None)
            step_index[value] = len(steps)
            steps.append(
                _RecipeStep(
                    op=value.op,
                    target=value.target,
                    args=args,
                    kwargs=kwargs,
                    meta=_recipe_constant_meta(value),
                )
            )
            return _OpRef(step_index[value])
        if isinstance(value, (tuple, list)):
            return type(value)(build(item) for item in value)
        if isinstance(value, dict):
            return {key: build(item) for key, item in value.items()}
        return _ScalarRef(value)

    # Canonical signatures of the representative's own whole-block
    # originals, first in graph order (MKT-1391). Encoding an original's
    # operands yields leaves only -- they are all pre-saturation nodes --
    # so this precompute adds no steps. Duplicate identical originals
    # share the first signature entry; values are identical by
    # construction, so mapping the emitted step to the first is sound
    # (a later duplicate in an instance may survive as dead weight, the
    # documented impure-aten limitation).
    _whole_block_originals: dict[Any, fx.Node] = {}
    for node in sub_gm.graph.nodes:
        if node in pre_nodes and _is_whole_block_node(node):
            signature = _whole_block_signature(node)
            if signature is not None and signature not in _whole_block_originals:
                _whole_block_originals[signature] = node

    output = next(node for node in sub_gm.graph.nodes if node.op == "output")
    sinks = build(output.args[0])
    if unsupported:
        return None
    if not steps:
        unchanged = build(pre_sinks)
        # ``pre_sinks`` is the pre-saturation output expression: every node it
        # references is a mapped pre node, so encoding it cannot discover an
        # unresolvable constant the post-saturation sinks did not already.
        assert not unsupported
        if unchanged == sinks:
            return NO_REWRITE
        return RewriteRecipe(steps=(), sinks=sinks)
    return RewriteRecipe(steps=tuple(steps), sinks=sinks)


def _saturate_representative(
    gm: fx.GraphModule,
    instance: BlockInstance,
    view: _InstanceView,
    config: AlgebraicConfig,
    hardware: HardwareProfile,
    skip_rewrites: set[str] | None = None,
    egraph_stats: dict[str, int] | None = None,
    target_backend: TargetBackendProfile | None = None,
    cost_surrogate: Any | None = None,
) -> tuple[RewriteRecipe | _NoRewrite | None, float, list[RewriteEvent]]:
    """Run equality saturation + DAG extraction exactly once for a template.

    ``skip_rewrites`` is threaded into the representative's saturation so a
    bisect replay can disable a rule inside a template, and the returned events
    are the representative's own rewrite records (same rule names and
    identifiers as a whole-graph run). Their ``target_nodes`` are dropped: they
    name survivor nodes of the discarded clone, so a real node that happens to
    share a name would be credited with a rewrite it never received. The
    instantiation event records the nodes that actually received the rewrite.
    """
    sub_gm, origins = _build_representative(gm, instance, view)
    pre_nodes = set(sub_gm.graph.nodes)
    pre_output = next(node for node in sub_gm.graph.nodes if node.op == "output")
    pre_sinks = pre_output.args[0]
    started = time.perf_counter()
    events = [
        replace(event, target_nodes=(), carried_lineage=())
        for event in run_egraph_simplification(
            sub_gm,
            config=config,
            hardware=hardware,
            skip_rewrites=skip_rewrites,
            resynthesize=False,
            cost_stats=egraph_stats,
            target_backend=target_backend,
            cost_surrogate=cost_surrogate,
        )
    ]
    elapsed = time.perf_counter() - started
    recipe = _build_recipe(
        sub_gm, pre_nodes, origins, set(instance.nodes), pre_sinks
    )
    return recipe, elapsed, events


# ---------------------------------------------------------------------------
# Recipe instantiation
# ---------------------------------------------------------------------------


def _iter_tensors(value: Any) -> Iterable[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _iter_tensors(value[key])
    elif isinstance(value, (tuple, list)):  # pragma: no branch - generator exit
        for item in value:
            yield from _iter_tensors(item)


def _outputs_match(reference: Any, candidate: Any) -> bool:
    expected = list(_iter_tensors(reference))
    actual = list(_iter_tensors(candidate))
    if len(expected) != len(actual):
        return False
    for ref_tensor, actual_tensor in zip(expected, actual):
        if ref_tensor.shape != actual_tensor.shape:
            return False
        if ref_tensor.is_floating_point():
            two_ulp = 2.0 * torch.finfo(ref_tensor.dtype).eps
            atol = max(_VERIFY_ATOL, two_ulp)
            rtol = max(_VERIFY_RTOL, two_ulp)
        else:
            atol = _VERIFY_ATOL
            rtol = _VERIFY_RTOL
        if not torch.allclose(ref_tensor, actual_tensor, atol=atol, rtol=rtol):
            return False
    return True


def _evaluate(gm: fx.GraphModule, batches: Sequence[tuple[Any, ...]]) -> Any | None:
    try:
        with torch.no_grad():
            return [gm(*batch) for batch in batches]
    except Exception:
        return None


def _verify_outputs(
    gm: fx.GraphModule,
    candidate: fx.GraphModule,
    batches: Sequence[tuple[Any, ...]] | None,
) -> bool:
    """Compare whole-model outputs on the effective verification batches.

    The caller resolves ``batches`` before calling: explicit
    ``verification_batches`` when supplied, otherwise one batch built from
    ``example_inputs``. Only when neither exists (a pass invoked with no
    observed inputs at all) is an empty sequence passed; in that mode the
    numerical guard is unavailable and the structural guards in the caller
    (exact template partition, shape guard, index-aligned isomorphism) are the
    entire contract. That no-input mode is documented, not a silent default.
    """
    if not batches:
        return True
    reference = _evaluate(gm, batches)
    if reference is None:
        return False
    simulated = _evaluate(candidate, batches)
    if simulated is None:
        return False
    return all(
        _outputs_match(ref, sim) for ref, sim in zip(reference, simulated)
    )


def _fresh_buffer_name(
    candidate: fx.GraphModule, kind: str, registered: Sequence[tuple[str, torch.Tensor]]
) -> str:
    """Allocate a buffer name unique across every template group in one graph.

    Existing buffers, registered names, *and* every other attribute are
    avoided: ``register_buffer`` raises when the name already belongs to a
    submodule or parameter, and the real graph adoption would then fail
    outside the instantiation ``try`` block. ``hasattr`` is the only check
    that covers modules, parameters, and buffers uniformly.
    """
    used = set(candidate._buffers) | {name for name, _ in registered}
    index = len(used)
    name = f"_mkt204_{kind}_{index}"
    while name in used or hasattr(candidate, name):
        index += 1
        name = f"_mkt204_{kind}_{index}"
    return name


def _insert_constant(candidate: fx.GraphModule, name: str) -> fx.Node:
    """Insert a ``get_attr`` constant after the placeholders, before any op."""
    graph = candidate.graph
    first = next(
        (node for node in graph.nodes if node.op != "placeholder"),
        next(iter(graph.nodes)),
    )
    with graph.inserting_before(first):
        node = graph.get_attr(name)
    return node


def _mapped_module_name(value: Any, mapping: dict[Any, Any]) -> str | None:
    """Return the instance module target behind a recipe weight/bias leaf."""
    if isinstance(value, _LeafRef):
        if value.kind not in ("weight_t", "bias"):
            return None
        mapped = mapping.get(value.entity)
        return str(mapped.target) if isinstance(mapped, fx.Node) else None
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            name = _mapped_module_name(value[key], mapping)
            if name is not None:
                return name
        return None
    if isinstance(value, (tuple, list)):
        for item in value:
            name = _mapped_module_name(item, mapping)
            if name is not None:
                return name
    return None


def _step_meta(step: _RecipeStep, mapping: dict[Any, Any]) -> dict[str, Any]:
    """Per-instance metadata for an emitted recipe step.

    The recipe records ``orig_module_name`` from the representative when the
    rewrite is extracted. Copying it verbatim would label every instance's op
    as the representative's module and break name-keyed consumers (protected
    module patterns, quantization maps). A step's weight/bias leaves are
    already mapped onto the target instance, so their mapped module target is
    the authoritative per-instance name.
    """
    meta = dict(step.meta)
    if "orig_module_name" in meta:
        for value in (*_walk_operands(step.args), *_walk_operands(step.kwargs)):
            name = _mapped_module_name(value, mapping)
            if name is not None:
                meta["orig_module_name"] = name
                break
    return meta


def _materialize_scalar(
    candidate: fx.GraphModule,
    value: Any,
    reference: fx.Node,
    registered: list[tuple[str, torch.Tensor]],
) -> fx.Node:
    name = _fresh_buffer_name(candidate, "scalar", registered)
    raw_shape = reference.meta.get("markat_shape") or ()
    # A symbolic dimension cannot size a concrete buffer. A scalar tensor is
    # valid for every shape, so the constant falls back to rank zero there.
    shape = tuple(raw_shape) if all(isinstance(d, int) for d in raw_shape) else ()
    dtype = reference.meta.get("markat_dtype") or torch.float32
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(dtype=dtype).clone()
    else:
        tensor = torch.full(shape, float(value), dtype=dtype)
    candidate.register_buffer(name, tensor)
    registered.append((name, tensor))
    node = _insert_constant(candidate, name)
    node.meta["markat_shape"] = tuple(tensor.shape)
    node.meta["markat_dtype"] = tensor.dtype
    node.meta["is_static_const"] = True
    return node


def _instantiate(
    gm: fx.GraphModule,
    candidate: fx.GraphModule,
    group: BlockTemplateGroup,
    recipe: RewriteRecipe,
    representative_view: _InstanceView,
    instance: BlockInstance,
    instance_view: _InstanceView,
    mapping: dict[Any, Any],
    registered: list[tuple[str, torch.Tensor]],
    pending: list[tuple[fx.Node, Any]],
) -> list[str]:
    """Remap one recipe onto one instance.

    Replacements are collected into ``pending`` instead of applied immediately:
    a later instance's boundary input is usually an earlier instance's boundary
    output, so every recipe must be emitted against the original graph and the
    replacements applied afterwards, in order.
    """
    graph = candidate.graph
    modules = dict(gm.named_modules())
    # The candidate's graph is a structural copy of ``gm.graph``: its nodes have
    # the same names but are different objects. Every resolved FX value is
    # translated into the candidate's node of that name.
    node_map = {node.name: node for node in graph.nodes}
    weight_buffers: dict[tuple[str, str], fx.Node] = {}
    emitted: dict[int, Any] = {}

    def resolve(ref: Any) -> Any:
        if isinstance(ref, _OpRef):
            return emit(ref.index)
        if isinstance(ref, _ScalarRef):
            return ref.value
        if isinstance(ref, _LeafRef):
            if ref.kind in ("port", "node"):
                target = (
                    mapping[ref.entity].node
                    if ref.kind == "port"
                    else mapping.get(ref.entity)
                )
                if not isinstance(target, fx.Node) or target.name not in node_map:
                    raise ValueError("recipe leaf is not mapped onto the instance")
                return node_map[target.name]
            module_node = mapping.get(ref.entity)
            if not isinstance(module_node, fx.Node):
                raise ValueError("recipe weight source is not mapped onto the instance")
            key = (str(module_node.target), ref.kind)
            if key in weight_buffers:
                return weight_buffers[key]
            module = modules[str(module_node.target)]
            if ref.kind == "weight_t":
                tensor = module.weight.detach().t().contiguous()
            else:
                assert module.bias is not None
                tensor = module.bias.detach().clone()
            name = _fresh_buffer_name(candidate, ref.kind, registered)
            candidate.register_buffer(name, tensor)
            registered.append((name, tensor))
            node = _insert_constant(candidate, name)
            node.meta["markat_shape"] = tuple(tensor.shape)
            node.meta["markat_dtype"] = tensor.dtype
            node.meta["is_static_const"] = True
            weight_buffers[key] = node
            return node
        raise TypeError(f"unknown recipe reference {ref!r}")

    def substitute(value: Any) -> Any:
        if isinstance(value, (_LeafRef, _ScalarRef, _OpRef)):
            return resolve(value)
        if isinstance(value, tuple):
            return tuple(substitute(item) for item in value)
        if isinstance(value, list):
            return [substitute(item) for item in value]
        if isinstance(value, dict):
            return {key: substitute(item) for key, item in value.items()}
        return value

    def emit(index: int) -> Any:
        if index in emitted:
            return emitted[index]
        step = recipe.steps[index]
        args = substitute(step.args)
        kwargs = substitute(step.kwargs)
        dependencies = [value for value in (*_walk_operands(args), *_walk_operands(kwargs)) if isinstance(value, fx.Node)]
        if dependencies:
            # The graph is edited in place by ``_insert_constant`` and by earlier
            # steps, so no cached position map can be authoritative. Read the
            # current order and anchor after the latest-defined dependency;
            # anchoring early (e.g. on a synthetic weight constant placed right
            # after the placeholders) would emit an op before its own operands
            # and make ``graph.lint()`` reject the graph.
            positions = {node: position for position, node in enumerate(graph.nodes)}
            anchor = max(dependencies, key=positions.__getitem__)
            context = graph.inserting_after(anchor)
        else:
            first = next(
                (node for node in graph.nodes if node.op != "placeholder"),
                next(iter(graph.nodes)),
            )
            context = graph.inserting_before(first)
        with context:
            if step.op == "call_function":
                new_node = graph.call_function(step.target, args, kwargs)
            else:
                new_node = graph.call_method(step.target, args, kwargs)
        new_node.meta.update(_step_meta(step, mapping))
        emitted[index] = new_node
        return new_node

    def _sink_value(ref: Any, output_index: int) -> Any:
        value = resolve(ref)
        if not isinstance(value, fx.Node):
            reference = instance.boundary_outputs[output_index]
            return _materialize_scalar(candidate, value, reference, registered)
        return value

    created: list[str] = []
    sinks = recipe.sinks
    if isinstance(sinks, (tuple, list)):
        assert len(sinks) == len(instance.boundary_outputs)
        values = [_sink_value(ref, i) for i, ref in enumerate(sinks)]
    else:
        assert len(instance.boundary_outputs) == 1
        values = [_sink_value(sinks, 0)]
    if not _boundary_outputs_aligned(
        mapping, representative_view.instance, instance
    ):
        raise ValueError("recipe boundary outputs are not aligned with the instance")
    for output, value in zip(instance.boundary_outputs, values):
        pending.append((node_map[output.name], value))
    created.extend(node.name for node in emitted.values())
    # A zero-step recipe materialises no op: its sink may be a pre-existing
    # internal node or a boundary port, which did not receive the rewrite and
    # must not be credited as its target. Only nodes absent from the candidate
    # snapshot (the materialised constants) are new here.
    created.extend(
        node.name
        for node in values
        if isinstance(node, fx.Node) and node.name not in node_map
    )
    return list(dict.fromkeys(created))


def _walk_operands(value: Any) -> Iterable[Any]:
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _walk_operands(item)
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _walk_operands(value[key])
    else:
        yield value


# ---------------------------------------------------------------------------
# Hierarchical orchestration
# ---------------------------------------------------------------------------


def _align_instances(
    left: _InstanceView, right: _InstanceView
) -> tuple[dict[Any, Any], dict[Any, Any]] | None:
    """Isomorphism used at instantiation time (patchable in tests)."""
    return _isomorphic(left, right)


def _boundary_outputs_aligned(
    mapping: dict[Any, Any],
    representative: BlockInstance,
    instance: BlockInstance,
) -> bool:
    """True when the isomap pairs each boundary output with the same index.

    ``_instantiate`` assigns recipe sinks to ``instance.boundary_outputs`` by
    index, so an alignment that swaps two outputs would silently write each
    value to the wrong consumer even though every node is mapped.
    """
    return len(representative.boundary_outputs) == len(
        instance.boundary_outputs
    ) and all(
        mapping.get(representative_node) is instance_node
        for representative_node, instance_node in zip(
            representative.boundary_outputs, instance.boundary_outputs
        )
    )


def _template_nodes(groups: Sequence[BlockTemplateGroup]) -> set[fx.Node]:
    return {node for group in groups for instance in group.instances for node in instance.nodes}


def _fallback_instances(
    gm: fx.GraphModule,
    scopes: Sequence[str],
    config: AlgebraicConfig,
    hardware: HardwareProfile,
    example_inputs: tuple[Any, ...] | None,
    dynamic_shapes: Any | None,
    skip_rewrites: set[str] | None,
    stats: HierarchicalStats,
    protected_module_patterns: Sequence[str],
    target_backend: TargetBackendProfile | None = None,
    cost_surrogate: Any | None = None,
) -> list[RewriteEvent]:
    """Deterministically saturate every failed template instance in one island.

    ``run_egraph_simplification`` is graph-wide in its metadata propagation,
    dead-code elimination, resynthesis, cleanup, lint, and recompile, even when
    ``restrict_nodes`` limits the lifted subgraph. Calling it once per instance
    therefore paid ``L`` whole-graph passes; this call lifts the *union* of the
    failed instances as a single restricted island, so the per-instance cost is
    the e-graph matching of one island instead of a whole-graph recompile per
    block. ``restrict_nodes`` keeps every node outside the union an opaque
    leaf, exactly as each per-instance call did.
    """
    current = {
        instance.scope: instance
        for instance in discover_block_instances(gm, protected_module_patterns)
    }
    resolved: list[BlockInstance] = []
    nodes: set[fx.Node] = set()
    for scope in scopes:
        instance = current.get(scope)
        if instance is None:
            continue
        resolved.append(instance)
        nodes.update(instance.nodes)
    if not resolved:
        return []
    fallback_stats: dict[str, int] = {}
    events = run_egraph_simplification(
        gm,
        config=config,
        hardware=hardware,
        example_inputs=example_inputs,
        dynamic_shapes=dynamic_shapes,
        skip_rewrites=skip_rewrites,
        restrict_nodes=nodes,
        cost_stats=fallback_stats,
        target_backend=target_backend,
        cost_surrogate=cost_surrogate,
        protected_module_patterns=protected_module_patterns,
    )
    _accumulate_egraph_stats(stats, fallback_stats)
    stats.fallback_instances += len(resolved)
    return events


def run_hierarchical_egraph_simplification(
    gm: fx.GraphModule,
    config: AlgebraicConfig,
    hardware: HardwareProfile,
    example_inputs: tuple[Any, ...] | None = None,
    dynamic_shapes: Any | None = None,
    skip_rewrites: set[str] | None = None,
    verification_batches: Sequence[tuple[Any, ...]] | None = None,
    protected_module_patterns: Sequence[str] = (),
    stats: HierarchicalStats | None = None,
    target_backend: TargetBackendProfile | None = None,
    skip_entry_metadata: bool = False,
    cost_surrogate: Any | None = None,
) -> list[RewriteEvent]:
    """Saturate one representative per block template and instantiate its recipe.

    When no repeated module stack exists (or ``enable_block_templates`` is
    off) this is exactly :func:`run_egraph_simplification`. Otherwise the
    non-template graph is saturated once as the residual island, each unique
    template is saturated once on an isolated representative, and the resulting
    rewrite is remapped onto every isomorphic instance whose shapes match.

    All exact-isomorphism subgroups of one WL bucket are instantiated into a
    single candidate and verified together, once per bucket, on
    ``verification_batches`` or (when that is absent) on ``example_inputs``.
    A failed verification discards the whole bucket and saturates its blocks
    in one restricted fallback island; instances that cannot be aligned,
    instantiated, or remapped join that same fallback. A template whose
    representative saturation left the output expression unchanged is skipped
    entirely: there is nothing to remap. A pure rewiring that adds no op is a
    zero-step recipe, not a no-op, and is instantiated onto every isomorphic
    instance. ``HierarchicalStats.phase_seconds`` records the whole-pass wall
    clock for the acceptance gate.

    ``example_inputs`` accepts the FX forward signature as a tuple or list and
    also a bare tensor, which is wrapped into a one-argument tuple. Without
    normalisation the truthiness check below would raise
    ``RuntimeError: Boolean value of Tensor ... is ambiguous``.
    """
    if isinstance(example_inputs, torch.Tensor):
        example_inputs = (example_inputs,)
    elif isinstance(example_inputs, list):
        example_inputs = tuple(example_inputs)
    telemetry = stats if stats is not None else HierarchicalStats()
    pass_started = time.perf_counter()
    if not config.enable_egraph:
        telemetry.phase_seconds = time.perf_counter() - pass_started
        return []
    if not config.enable_block_templates:
        eg_stats: dict[str, int] = {}
        result = run_egraph_simplification(
            gm,
            config=config,
            hardware=hardware,
            example_inputs=example_inputs,
            dynamic_shapes=dynamic_shapes,
            skip_rewrites=skip_rewrites,
            cost_stats=eg_stats,
            target_backend=target_backend,
            skip_entry_metadata=skip_entry_metadata,
            cost_surrogate=cost_surrogate,
            protected_module_patterns=protected_module_patterns,
        )
        _accumulate_egraph_stats(telemetry, eg_stats)
        telemetry.phase_seconds = time.perf_counter() - pass_started
        return result

    key = next_rewrite_key(gm, "algebraic_egraph", "block_template_saturation")
    if skip_rewrites and key in skip_rewrites:
        skip_stats: dict[str, int] = {}
        result = run_egraph_simplification(
            gm,
            config=config,
            hardware=hardware,
            example_inputs=example_inputs,
            dynamic_shapes=dynamic_shapes,
            skip_rewrites=skip_rewrites,
            cost_stats=skip_stats,
            target_backend=target_backend,
            skip_entry_metadata=skip_entry_metadata,
            cost_surrogate=cost_surrogate,
            protected_module_patterns=protected_module_patterns,
        )
        _accumulate_egraph_stats(telemetry, skip_stats)
        telemetry.phase_seconds = time.perf_counter() - pass_started
        return result

    # The default must not be the silent path. When the caller supplies no
    # verification batches but did provide example inputs, verify the
    # instantiated candidate on those inputs.
    effective_batches = verification_batches
    if not effective_batches and example_inputs:
        effective_batches = [tuple(example_inputs)]
    views = _collect_views(gm, protected_module_patterns)
    groups = _group_views(views)
    if not groups:
        residual_stats: dict[str, int] = {}
        result = run_egraph_simplification(
            gm,
            config=config,
            hardware=hardware,
            example_inputs=example_inputs,
            dynamic_shapes=dynamic_shapes,
            skip_rewrites=skip_rewrites,
            cost_stats=residual_stats,
            target_backend=target_backend,
            skip_entry_metadata=skip_entry_metadata,
            cost_surrogate=cost_surrogate,
            protected_module_patterns=protected_module_patterns,
        )
        _accumulate_egraph_stats(telemetry, residual_stats)
        telemetry.phase_seconds = time.perf_counter() - pass_started
        return result

    telemetry.templates = len(groups)
    telemetry.instances = sum(len(group.instances) for group in groups)
    events: list[RewriteEvent] = []

    # Residual graph: everything that is not part of a template instance is
    # saturated once, before recipes are instantiated. Template blocks are
    # opaque leaves here, so their nodes are never rewritten by this call.
    templated = _template_nodes(groups)
    residual = {node for node in gm.graph.nodes if node not in templated}
    if any(
        node.op in ("call_function", "call_method", "call_module")
        for node in residual
    ):
        started = time.perf_counter()
        residual_call_stats: dict[str, int] = {}
        residual_events = run_egraph_simplification(
            gm,
            config=config,
            hardware=hardware,
            example_inputs=example_inputs,
            dynamic_shapes=dynamic_shapes,
            skip_rewrites=skip_rewrites,
            restrict_nodes=residual,
            cost_stats=residual_call_stats,
            target_backend=target_backend,
            skip_entry_metadata=skip_entry_metadata,
            cost_surrogate=cost_surrogate,
            protected_module_patterns=protected_module_patterns,
        )
        _accumulate_egraph_stats(telemetry, residual_call_stats)
        telemetry.residual_seconds = time.perf_counter() - started
        telemetry.residual_events = len(residual_events)
        events.extend(residual_events)
        if residual_events:
            views = _collect_views(gm, protected_module_patterns)

    view_by_scope = {view.instance.scope: view for view in views}
    handled: set[str] = set()
    handled_scopes: set[str] = set()

    def _bucket_key(signature: str) -> str:
        # ``_group_views`` splits one WL digest bucket into exact-isomorphism
        # subgroups named ``<digest>#<i>``. Every subgroup of a bucket has the
        # same structural key and is verified together in one whole-model pass.
        return signature.split("#", 1)[0]

    def _refresh_views() -> None:
        nonlocal views, view_by_scope
        views = _collect_views(gm, protected_module_patterns)
        view_by_scope = {view.instance.scope: view for view in views}

    while True:
        pending_groups = [
            group
            for group in _group_views(views)
            if group.signature not in handled
            and not any(
                instance.scope in handled_scopes for instance in group.instances
            )
        ]
        if not pending_groups:
            break
        bucket_key = _bucket_key(pending_groups[0].signature)
        bucket = [
            group
            for group in pending_groups
            if _bucket_key(group.signature) == bucket_key
        ]
        for group in bucket:
            handled.add(group.signature)
            # A recipe leaves algebraic-free leaves (LayerNorm, embeddings) in
            # place under the block's module scope. Those survivors must not be
            # treated as a fresh, smaller template on the next discovery round.
            handled_scopes.update(
                instance.scope for instance in group.instances
            )
            telemetry.saturated_templates += 1

        # Saturate every distinct template in the bucket once.
        prepared: list[tuple[BlockTemplateGroup, RewriteRecipe, _InstanceView]] = []
        unremappable: list[BlockInstance] = []
        unremappable_groups: list[BlockTemplateGroup] = []
        representative_events: list[RewriteEvent] = []
        for group in bucket:
            representative = group.representative
            representative_view = view_by_scope[representative.scope]
            rep_stats: dict[str, int] = {}
            recipe, elapsed, rep_events = _saturate_representative(
                gm,
                representative,
                representative_view,
                config,
                hardware,
                skip_rewrites,
                egraph_stats=rep_stats,
                target_backend=target_backend,
                cost_surrogate=cost_surrogate,
            )
            _accumulate_egraph_stats(telemetry, rep_stats)
            telemetry.saturation_seconds += elapsed
            representative_events.extend(rep_events)
            if recipe is None:
                # The representative fired a rewrite but the result cannot be
                # remapped faithfully (an unprovenanced constant, an unmapped
                # origin). These blocks are re-saturated deterministically.
                unremappable.extend(group.instances)
                unremappable_groups.append(group)
            elif recipe is NO_REWRITE:
                # The representative's output expression is identical before
                # and after saturation (no op added, no value rewired), so
                # there is nothing to remap. Every instance in ``group`` is
                # exactly isomorphic to it and runs the same rule set,
                # configuration, hardware profile, symbolic shapes, and cost
                # model, so its saturation changes nothing either; a
                # per-instance fallback would be an identity rewrite bought
                # with a whole-graph saturation per block (measured 3.8x-19.4x
                # the pre-ticket pass on resnet18/50, convnext_tiny, vit_b_16,
                # with 0 of all instances instantiated). Leave the bucket
                # untouched. This branch is only for a genuinely unchanged
                # graph: a zero-step rewiring is a recipe and is prepared
                # above, never mistaken for a no-op.
                continue
            else:
                prepared.append((group, recipe, representative_view))

        started = time.perf_counter()
        registered: list[tuple[str, torch.Tensor]] = []
        created_by_group: dict[int, list[str]] = defaultdict(list)
        applied_by_group: dict[int, int] = defaultdict(int)
        skipped_by_group: dict[int, int] = defaultdict(int)
        lineage_by_group: dict[int, list[Any]] = defaultdict(list)
        applied: list[BlockInstance] = []
        skipped: list[BlockInstance] = []
        pending: list[tuple[fx.Node, Any]] = []
        candidate: fx.GraphModule | None = None
        if prepared:
            telemetry.deepcopy_graphs += 1
            telemetry.deepcopy_graph_nodes += len(gm.graph.nodes)
            candidate = fx.GraphModule(gm, copy.deepcopy(gm.graph))
            for prepared_index, (group, recipe, representative_view) in enumerate(
                prepared
            ):
                for instance in group.instances:
                    # ``group.instances`` came from ``_group_views(views)`` and
                    # ``view_by_scope`` maps exactly those views, so every scope
                    # is present.
                    instance_view = view_by_scope[instance.scope]
                    alignment = _align_instances(
                        representative_view, instance_view
                    )
                    if alignment is None or not _boundary_outputs_aligned(
                        alignment[0], representative_view.instance, instance
                    ):
                        skipped.append(instance)
                        skipped_by_group[prepared_index] += 1
                        continue
                    try:
                        created_by_group[prepared_index].extend(
                            _instantiate(
                                gm,
                                candidate,
                                group,
                                recipe,
                                representative_view,
                                instance,
                                instance_view,
                                alignment[0],
                                registered,
                                pending,
                            )
                        )
                    # ``RuntimeError`` covers an FX ``graph.lint()`` rejection;
                    # no instance may escape this boundary and abort the pass.
                    except (
                        AssertionError,
                        KeyError,
                        TypeError,
                        ValueError,
                        RuntimeError,
                    ):
                        skipped.append(instance)
                        skipped_by_group[prepared_index] += 1
                    else:
                        applied.append(instance)
                        applied_by_group[prepared_index] += 1
                        lineage_by_group[prepared_index].extend(
                            item
                            for item in (
                                node.meta.get("markat_lineage")
                                for node in instance.nodes
                            )
                            if item is not None
                        )

        linted = False
        if candidate is not None and applied:
            try:
                # A zero-step rewiring's sink is a boundary input, which in a
                # chained stack is the previous instance's boundary output.
                # That output is itself scheduled for replacement, so resolve
                # the value through the pending map before wiring: replacing
                # with the intermediate output would leave a chain of dead
                # producers alive and keep the very ops the rewrite removed.
                replacement = {output: value for output, value in pending}
                for output, value in pending:
                    seen: set[fx.Node] = set()
                    while isinstance(value, fx.Node) and value in replacement:
                        # A replacement cycle would mean the extraction mapped
                        # two outputs onto each other; treat it as an invalid
                        # candidate (the except below falls back) rather than
                        # looping forever.
                        assert value not in seen, "cyclic recipe replacement"
                        seen.add(value)
                        value = replacement[value]
                    for user in list(output.users):
                        user.replace_input_with(output, value)
                candidate.graph.eliminate_dead_code()
                candidate.graph.lint()
            except (
                AssertionError,
                KeyError,
                TypeError,
                ValueError,
                RuntimeError,
            ):
                # A structurally invalid candidate must never escape the pass;
                # discard it and use the deterministic per-block fallback.
                linted = False
            else:
                candidate.recompile()
                linted = True
        telemetry.instantiation_seconds += time.perf_counter() - started

        adopted = (
            bool(prepared)
            and linted
            and candidate is not None
            and bool(applied)
            and _verify_outputs(gm, candidate, effective_batches)
        )
        if adopted:
            before = sum(
                1
                for node in gm.graph.nodes
                if node.op in ("call_function", "call_method", "call_module")
            )
            gm.graph = candidate.graph
            for name, tensor in registered:
                gm.register_buffer(name, tensor.clone())
            gm.recompile()
            after = sum(
                1
                for node in gm.graph.nodes
                if node.op in ("call_function", "call_method", "call_module")
            )
            telemetry.instantiated_instances += len(applied)
            telemetry.unverified_instances += len(skipped)
            telemetry.fallback_templates += len(unremappable_groups)
            for prepared_index, (group, recipe, _view) in enumerate(prepared):
                events.append(
                    RewriteEvent(
                        phase="algebraic_egraph",
                        rule_name="block_template_instantiation",
                        description=(
                            f"Saturated structural template "
                            f"{group.signature[:12]} once and instantiated its "
                            f"rewrite recipe across "
                            f"{applied_by_group[prepared_index]} isomorphic "
                            f"instance(s) ({len(recipe.steps)} op step(s)); "
                            f"skipped {skipped_by_group[prepared_index]} "
                            "non-isomorphic instance(s)"
                        ),
                        nodes_before=before,
                        nodes_after=after,
                        rewrite_id=key,
                        target_nodes=tuple(
                            dict.fromkeys(created_by_group[prepared_index])
                        ),
                        carried_lineage=tuple(
                            lineage_by_group[prepared_index]
                        ),
                    )
                )
            events.extend(representative_events)
            # Per-block fallback remains only for recipes that exist but could
            # not be remapped and for skipped non-isomorphic instances. A
            # template whose representative fired no rewrite is in neither
            # list, by construction.
            fallback_instances = [*unremappable, *skipped]
            if fallback_instances:
                events.extend(
                    _fallback_instances(
                        gm,
                        list(
                            dict.fromkeys(
                                instance.scope for instance in fallback_instances
                            )
                        ),
                        config,
                        hardware,
                        example_inputs,
                        dynamic_shapes,
                        skip_rewrites,
                        telemetry,
                        protected_module_patterns,
                        target_backend=target_backend,
                        cost_surrogate=cost_surrogate,
                    )
                )
        elif prepared:
            # Correctness guard: the bucket's candidate failed lint or
            # post-instantiation verification, so every recipe in it is
            # discarded and those blocks fall back to one saturation each.
            # Conservative and deterministic by construction.
            fallback_instances = [
                instance
                for group, _recipe, _view in prepared
                for instance in group.instances
            ]
            fallback_instances.extend(unremappable)
            fallback_scopes = list(
                dict.fromkeys(instance.scope for instance in fallback_instances)
            )
            telemetry.fallback_templates += len(prepared) + len(unremappable_groups)
            telemetry.unverified_instances += len(skipped)
            events.extend(
                _fallback_instances(
                    gm,
                    fallback_scopes,
                    config,
                    hardware,
                    example_inputs,
                    dynamic_shapes,
                    skip_rewrites,
                    telemetry,
                    protected_module_patterns,
                    target_backend=target_backend,
                    cost_surrogate=cost_surrogate,
                )
            )
            events.append(
                RewriteEvent(
                    phase="algebraic_egraph",
                    rule_name="block_template_fallback",
                    description=(
                        f"Template bucket {bucket_key[:12]} failed lint or "
                        "post-instantiation verification; re-saturated "
                        f"{len(fallback_scopes)} block(s) in one restricted "
                        "fallback island"
                    ),
                    rewrite_id=key,
                )
            )
        else:
            # Every template in the bucket either fired no rewrite (skipped
            # above) or produced an unremappable recipe. Only the latter falls
            # back; there is no candidate to verify here.
            telemetry.fallback_templates += len(unremappable_groups)
            if unremappable:
                events.extend(
                    _fallback_instances(
                        gm,
                        list(
                            dict.fromkeys(
                                instance.scope for instance in unremappable
                            )
                        ),
                        config,
                        hardware,
                        example_inputs,
                        dynamic_shapes,
                        skip_rewrites,
                        telemetry,
                        protected_module_patterns,
                        target_backend=target_backend,
                    )
                )

        # Refresh only when an unhandled scope remains; the common single
        # template stack needs no second discovery round.
        if {view.instance.scope for view in views} - handled_scopes:
            _refresh_views()

    if any(event.rule_name == "block_template_instantiation" for event in events):
        # Restore the canonical Linear form that the per-graph pass produces;
        # instantiation itself only emits matmul/add so every instance's own
        # weight is used.
        resynthesize_linear_modules(gm)
        _cleanup_unused_submodules_and_buffers(gm)
        gm.recompile()
    telemetry.phase_seconds = time.perf_counter() - pass_started
    return events
