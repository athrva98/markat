# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Deterministic ``.ponnx`` -> standard ``.onnx`` materializer and lockfile replay."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import uuid
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnx import AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, helper, numpy_helper
from onnx.external_data_helper import load_external_data_for_model

from markat.egraph.core import ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx.external_data import (
    ExternalWeightStore,
    collect_external_locations,
    model_has_external_tensors,
    parse_external_data_info,
    stream_external_tensor_to_hash,
    tensor_proto_to_torch,
    validate_external_locations,
    write_model_external_streaming,
)
from markat.ponnx.schema import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    WEIGHT_RECIPES_PROP,
    WeightRecipe,
    WeightRecipeTable,
    read_weight_recipes,
    validate_ponnx,
)

#: Threshold (bytes) above which materialized protobufs spill to external data.
EXTERNAL_DATA_THRESHOLD_BYTES = int(1.8 * 1024**3)


def estimate_proto_bytes(model: ModelProto) -> int:
    """Estimate serialized ``ModelProto`` byte size without hitting protobuf's 2 GiB cap.

    In C++/upb protobuf, both ``SerializeToString()`` and ``ByteSize()`` raise
    ``EncodeError`` once a model crosses signed 32-bit ``INT_MAX`` (~2 GiB).
    Summing inline tensor payloads directly stays O(number of tensors) and safe.
    """

    def _tensor_bytes(t: TensorProto) -> int:
        if t.data_location == TensorProto.EXTERNAL:
            return 0
        if t.raw_data:
            return len(t.raw_data)
        return (
            len(t.float_data) * 4
            + len(t.int32_data) * 4
            + len(t.int64_data) * 8
            + len(t.double_data) * 8
            + len(t.uint64_data) * 8
            + sum(len(s) for s in t.string_data)
        )

    def _sparse_bytes(sp: Any) -> int:
        return _tensor_bytes(sp.values) + _tensor_bytes(sp.indices)

    def _node_bytes(node: Any) -> int:
        total = 0
        for attr in node.attribute:
            if attr.type == AttributeProto.TENSOR or attr.HasField("t"):
                total += _tensor_bytes(attr.t)
            for sub_t in attr.tensors:
                total += _tensor_bytes(sub_t)
            if attr.type == AttributeProto.SPARSE_TENSOR or attr.HasField("sparse_tensor"):
                total += _sparse_bytes(attr.sparse_tensor)
            for sp in attr.sparse_tensors:
                total += _sparse_bytes(sp)
            if attr.type == AttributeProto.GRAPH or attr.HasField("g"):
                total += _graph_bytes(attr.g)
            for sub_g in attr.graphs:
                total += _graph_bytes(sub_g)
        return total

    def _graph_bytes(g: GraphProto) -> int:
        total = sum(_tensor_bytes(init) for init in g.initializer)
        for si in g.sparse_initializer:
            total += _sparse_bytes(si)
        for node in g.node:
            total += _node_bytes(node)
        return total

    total = _graph_bytes(model.graph)
    for fn in model.functions:
        for node in fn.node:
            total += _node_bytes(node)
    return total


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_choice_map(mapping: Mapping[str, int], field_name: str) -> dict[str, int]:
    validated: dict[str, int] = {}
    for key, val in mapping.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{field_name} keys must be non-empty strings, got {key!r}")
        if not _is_strict_int(val) or val < 0:
            raise ValueError(f"{field_name}[{key!r}] must be a non-negative integer, got {val!r}")
        validated[key] = int(val)
    return validated


@dataclass(frozen=True)
class PonnXLockfile:
    """Deterministic choice lockfile (``.ponnx.lock.json``) for replay."""

    choices: dict[str, int] = field(default_factory=dict)
    ponnx_version: str = PONNX_VERSION
    site_overrides: dict[str, int] = field(default_factory=dict)
    hardware_fingerprint: str = ""
    measured_latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ponnx_version != PONNX_VERSION:
            raise ValueError(
                f"unsupported lockfile ponnx_version {self.ponnx_version!r}; expected {PONNX_VERSION!r}"
            )
        if not isinstance(self.choices, Mapping):
            raise ValueError("lockfile 'choices' must be a mapping")
        if not isinstance(self.site_overrides, Mapping):
            raise ValueError("lockfile 'site_overrides' must be a mapping")
        if not isinstance(self.hardware_fingerprint, str):
            raise ValueError("lockfile 'hardware_fingerprint' must be a string")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("lockfile 'metadata' must be a mapping")

        validated_choices = _validate_choice_map(self.choices, "choices")
        validated_overrides = _validate_choice_map(self.site_overrides, "site_overrides")
        object.__setattr__(self, "choices", validated_choices)
        object.__setattr__(self, "site_overrides", validated_overrides)
        object.__setattr__(self, "metadata", dict(self.metadata))

        if self.measured_latency_ms is not None:
            if isinstance(self.measured_latency_ms, bool) or not isinstance(
                self.measured_latency_ms, (int, float)
            ):
                raise ValueError("lockfile 'measured_latency_ms' must be a number or null")
            latency = float(self.measured_latency_ms)
            if not math.isfinite(latency) or latency < 0.0:
                raise ValueError("lockfile 'measured_latency_ms' must be finite and >= 0")
            object.__setattr__(self, "measured_latency_ms", latency)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this lockfile to a canonical JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "ponnx_version": self.ponnx_version,
            "choices": {k: self.choices[k] for k in sorted(self.choices)},
            "hardware_fingerprint": self.hardware_fingerprint,
            "measured_latency_ms": self.measured_latency_ms,
        }
        if self.site_overrides:
            out["site_overrides"] = {k: self.site_overrides[k] for k in sorted(self.site_overrides)}
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    def to_json(self) -> str:
        """Serialize this lockfile to a deterministic canonical JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n"

    @classmethod
    def from_dict(cls, data: Any) -> PonnXLockfile:
        """Deserialize and validate a :class:`PonnXLockfile` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("lockfile must be a JSON object")
        allowed_keys = {
            "ponnx_version",
            "choices",
            "site_overrides",
            "hardware_fingerprint",
            "measured_latency_ms",
            "metadata",
        }
        unknown = set(data.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"lockfile has unknown keys: {sorted(unknown)}")

        ponnx_version = data.get("ponnx_version", PONNX_VERSION)
        if not isinstance(ponnx_version, str):
            raise ValueError("lockfile 'ponnx_version' must be a string")
        choices = data.get("choices")
        if not isinstance(choices, Mapping):
            raise ValueError("lockfile 'choices' must be a JSON object")
        site_overrides = data.get("site_overrides", {})
        if not isinstance(site_overrides, Mapping):
            raise ValueError("lockfile 'site_overrides' must be a JSON object")
        hw = data.get("hardware_fingerprint", "")
        latency = data.get("measured_latency_ms")
        metadata = data.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("lockfile 'metadata' must be a JSON object")

        return cls(
            ponnx_version=ponnx_version,
            choices=dict(choices),
            site_overrides=dict(site_overrides),
            hardware_fingerprint=hw,
            measured_latency_ms=latency,
            metadata=dict(metadata),
        )

    @classmethod
    def from_json(cls, raw: str) -> PonnXLockfile:
        """Parse and validate a :class:`PonnXLockfile` from a JSON string."""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid lockfile JSON: {exc}") from exc
        return cls.from_dict(parsed)


def read_lockfile(path: str | Path) -> PonnXLockfile:
    """Read and validate a ``.ponnx.lock.json`` file from *path*."""
    file_path = Path(path)
    return PonnXLockfile.from_json(file_path.read_text(encoding="utf-8"))


def write_lockfile(lockfile: PonnXLockfile, path: str | Path) -> Path:
    """Write *lockfile* deterministically to *path* as canonical JSON."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(lockfile.to_json(), encoding="utf-8")
    return file_path


@dataclass(frozen=True)
class MaterializationReport:
    """Structured summary of a ``.ponnx`` -> ``.onnx`` materialization."""

    ponnx_version: str
    resolved_sites: dict[str, int]
    resolved_groups: dict[str, int]
    evaluated_recipes: tuple[str, ...]
    skipped_recipes: tuple[str, ...]
    pruned_initializers: tuple[str, ...]
    used_external_data: bool = False
    output_path: str | None = None


def _coerce_lockfile(
    choices_or_lockfile: PonnXLockfile | Mapping[str, int] | str | Path,
) -> PonnXLockfile:
    if isinstance(choices_or_lockfile, PonnXLockfile):
        return choices_or_lockfile
    if isinstance(choices_or_lockfile, (str, Path)):
        return read_lockfile(choices_or_lockfile)
    if isinstance(choices_or_lockfile, Mapping):
        return PonnXLockfile(choices=dict(choices_or_lockfile))
    raise TypeError(
        "choices_or_lockfile must be a PonnXLockfile, Mapping[str, int], str, or Path; "
        f"got {type(choices_or_lockfile).__name__}"
    )


def _get_attr_map(node: NodeProto) -> dict[str, AttributeProto]:
    return {attr.name: attr for attr in node.attribute}


def _allocate_unique_name(preferred: str, used: set[str]) -> str:
    if preferred not in used:
        used.add(preferred)
        return preferred
    idx = 1
    while f"{preferred}_{idx}" in used:
        idx += 1
    unique = f"{preferred}_{idx}"
    used.add(unique)
    return unique


def _collect_graph_names(graph: GraphProto) -> tuple[set[str], set[str]]:
    tensor_names: set[str] = set()
    node_names: set[str] = set()
    for vi in (*graph.input, *graph.output, *graph.value_info):
        if vi.name:
            tensor_names.add(vi.name)
    for init in graph.initializer:
        if init.name:
            tensor_names.add(init.name)
    for node in graph.node:
        if node.name:
            node_names.add(node.name)
        for name in (*node.input, *node.output):
            if name:
                tensor_names.add(name)
    return tensor_names, node_names


def _apply_tensor_rename_to_subgraph(graph: GraphProto, outer_rename: Mapping[str, str]) -> None:
    if not outer_rename:
        return
    bound: set[str] = {vi.name for vi in graph.input if vi.name}
    bound.update(init.name for init in graph.initializer if init.name)
    for node in graph.node:
        bound.update(out for out in node.output if out)

    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp and inp not in bound and inp in outer_rename:
                node.input[i] = outer_rename[inp]
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                _apply_tensor_rename_to_subgraph(attr.g, outer_rename)
            elif attr.type == AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    _apply_tensor_rename_to_subgraph(sub_g, outer_rename)


def _resolve_graph_choices(
    graph: GraphProto,
    lock: PonnXLockfile,
    resolved_sites: dict[str, int],
    resolved_groups: dict[str, int],
    *,
    src_graph: GraphProto | None = None,
) -> None:
    source_graph = src_graph if src_graph is not None else graph
    used_tensors, used_nodes = _collect_graph_names(source_graph)
    new_nodes: list[NodeProto] = []

    for node in source_graph.node:
        if node.domain == PONNX_DOMAIN and node.op_type == CHOICE_SITE_OP:
            attrs = _get_attr_map(node)
            site_id = attrs["site_id"].s.decode("utf-8")
            group_id = attrs["choice_group_id"].s.decode("utf-8")
            candidates = list(attrs["candidates"].graphs)

            if site_id in lock.site_overrides:
                choice_idx = lock.site_overrides[site_id]
            elif group_id in lock.choices:
                choice_idx = lock.choices[group_id]
            else:
                raise KeyError(
                    f"Missing choice for ChoiceSite {site_id!r} (choice_group_id={group_id!r})"
                )

            if choice_idx < 0 or choice_idx >= len(candidates):
                raise ValueError(
                    f"Choice index {choice_idx} out of range [0, {len(candidates)}) "
                    f"for ChoiceSite {site_id!r} (choice_group_id={group_id!r})"
                )

            resolved_sites[site_id] = choice_idx
            if site_id not in lock.site_overrides:
                resolved_groups[group_id] = choice_idx
            elif group_id in lock.choices:
                resolved_groups.setdefault(group_id, lock.choices[group_id])

            cand = GraphProto()
            cand.CopyFrom(candidates[choice_idx])
            _resolve_graph_choices(cand, lock, resolved_sites, resolved_groups)

            input_rename_map: dict[str, str] = {}
            output_rename_map: dict[str, str] = {}
            for g_in, ext_in in zip(cand.input, node.input):
                if g_in.name:
                    input_rename_map[g_in.name] = ext_in
            for g_out, ext_out in zip(cand.output, node.output):
                if g_out.name:
                    output_rename_map[g_out.name] = ext_out

            for init in cand.initializer:
                new_init = TensorProto()
                new_init.CopyFrom(init)
                target_init_name = _allocate_unique_name(f"{site_id}__{init.name}", used_tensors)
                input_rename_map[init.name] = target_init_name
                new_init.name = target_init_name
                graph.initializer.append(new_init)

            cand_output_names = {vi.name for vi in cand.output if vi.name}
            for inner_node in cand.node:
                for out in inner_node.output:
                    if out and out not in cand_output_names and out not in output_rename_map:
                        unique_out = _allocate_unique_name(f"{site_id}__{out}", used_tensors)
                        input_rename_map[out] = unique_out
                        output_rename_map[out] = unique_out

            produced_outputs: set[str] = set()
            produced_local_names: set[str] = set()
            for idx, inner_node in enumerate(cand.node):
                cloned = NodeProto()
                cloned.CopyFrom(inner_node)
                cloned.name = _allocate_unique_name(
                    f"{site_id}__{inner_node.name or f'node_{idx}'}", used_nodes
                )
                for i, inp in enumerate(cloned.input):
                    if not inp:
                        continue
                    if inp in produced_local_names and inp in output_rename_map:
                        cloned.input[i] = output_rename_map[inp]
                    elif inp in input_rename_map:
                        cloned.input[i] = input_rename_map[inp]
                effective_sub_map = {
                    **input_rename_map,
                    **{k: v for k, v in output_rename_map.items() if k in produced_local_names},
                }
                for i, out in enumerate(cloned.output):
                    if out:
                        produced_local_names.add(out)
                        if out in output_rename_map:
                            cloned.output[i] = output_rename_map[out]
                for out in cloned.output:
                    if out:
                        produced_outputs.add(out)
                for attr in cloned.attribute:
                    if attr.type == AttributeProto.GRAPH:
                        _apply_tensor_rename_to_subgraph(attr.g, effective_sub_map)
                    elif attr.type == AttributeProto.GRAPHS:
                        for sub_g in attr.graphs:
                            _apply_tensor_rename_to_subgraph(sub_g, effective_sub_map)
                new_nodes.append(cloned)

            for g_in, ext_in in zip(cand.input, node.input):
                for g_out, ext_out in zip(cand.output, node.output):
                    if g_out.name == g_in.name and ext_out not in produced_outputs:
                        id_name = _allocate_unique_name(f"{site_id}__identity", used_nodes)
                        new_nodes.append(helper.make_node("Identity", [ext_in], [ext_out], name=id_name))
                        produced_outputs.add(ext_out)
        else:
            cloned = NodeProto()
            cloned.CopyFrom(node)
            for attr in cloned.attribute:
                if attr.type == AttributeProto.GRAPH:
                    _resolve_graph_choices(attr.g, lock, resolved_sites, resolved_groups)
                elif attr.type == AttributeProto.GRAPHS:
                    for sub_g in attr.graphs:
                        _resolve_graph_choices(sub_g, lock, resolved_sites, resolved_groups)
            new_nodes.append(cloned)

    del graph.node[:]
    graph.node.extend(new_nodes)


def _collect_referenced_tensors(graph: GraphProto, out: set[str]) -> None:
    for vi in graph.output:
        if vi.name:
            out.add(vi.name)
    for node in graph.node:
        for inp in node.input:
            if inp:
                out.add(inp)
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                _collect_referenced_tensors(attr.g, out)
            elif attr.type == AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    _collect_referenced_tensors(sub_g, out)


def _tensor_proto_to_torch(tp: TensorProto) -> torch.Tensor:
    if tp.data_type == TensorProto.BFLOAT16:
        raw = bytes(tp.raw_data)
        if raw:
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone()
        else:
            t = torch.from_numpy(
                np.array(numpy_helper.to_array(tp), dtype=np.float32, copy=True)
            ).to(torch.bfloat16)
        return t.reshape(tuple(int(d) for d in tp.dims))
    return torch.from_numpy(np.array(numpy_helper.to_array(tp), copy=True))


def _extract_base_weights(graph: GraphProto) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for init in graph.initializer:
        if init.name:
            weights[init.name] = _tensor_proto_to_torch(init)
    for node in graph.node:
        if node.op_type == "Constant" and node.domain in ("", "ai.onnx") and node.output:
            for attr in node.attribute:
                if attr.name == "value" and attr.type == AttributeProto.TENSOR:
                    weights[node.output[0]] = _tensor_proto_to_torch(attr.t)
                    break
    return weights


def _evaluate_recipe_entry(
    target_name: str,
    table: WeightRecipeTable,
    evaluator: WeightRecipeEvaluator,
    memo: dict[str, torch.Tensor],
    name_to_id: dict[str, int],
    *,
    visiting: set[str] | None = None,
) -> torch.Tensor:
    if target_name in memo:
        return memo[target_name]

    active = visiting if visiting is not None else set()
    if target_name in active:
        raise ValueError(f"Cyclic weight recipe dependency detected for {target_name!r}")
    active.add(target_name)
    try:
        recipe: WeightRecipe = table.recipes[target_name]

        def _resolve_input(inp_name: str) -> torch.Tensor:
            if inp_name in memo:
                return memo[inp_name]
            if inp_name in table.recipes:
                return _evaluate_recipe_entry(
                    inp_name, table, evaluator, memo, name_to_id, visiting=active
                )
            return evaluator.evaluate_node(
                ENode(op="w_ref", args=(), attrs=(inp_name,)),
                lambda _: torch.empty(0),
            )

        def _get_id(name: str) -> int:
            if name not in name_to_id:
                name_to_id[name] = len(name_to_id) + 1
            return name_to_id[name]

        op = recipe.op
        params = recipe.params

        if op == "w_ref":
            result = _resolve_input(recipe.inputs[0])
        elif op == "w_cast_fp16":
            result = _resolve_input(recipe.inputs[0]).to(torch.float16)
        elif op == "w_cast_bf16":
            result = _resolve_input(recipe.inputs[0]).to(torch.bfloat16)
        elif op == "w_neg":
            result = -_resolve_input(recipe.inputs[0])
        elif op == "w_matmul":
            a = _resolve_input(recipe.inputs[0])
            b = _resolve_input(recipe.inputs[1])
            result = torch.matmul(a, b.to(dtype=a.dtype, device=a.device))
        elif op in ("w_add", "w_sub", "w_mul", "w_div"):
            a = _resolve_input(recipe.inputs[0])
            b = _resolve_input(recipe.inputs[1])
            if op == "w_add":
                result = a + b
            elif op == "w_sub":
                result = a - b
            elif op == "w_mul":
                result = a * b
            else:
                result = a / b
        else:
            child_tensors = [_resolve_input(inp) for inp in recipe.inputs]
            if op == "w_scale" and "axis" in params and len(child_tensors) == 2:
                w, s = child_tensors
                if s.ndim == 1 and w.ndim > 1:
                    axis = int(params["axis"])
                    axis = axis + w.ndim if axis < 0 else axis
                    if axis < 0 or axis >= w.ndim:
                        raise ValueError(
                            f"w_scale axis {params['axis']} out of bounds for rank {w.ndim}"
                        )
                    if s.shape[0] != w.shape[axis]:
                        raise ValueError(
                            f"w_scale scale length {s.shape[0]} does not match "
                            f"weight axis {axis} size {w.shape[axis]}"
                        )
                    view_shape = [1] * w.ndim
                    view_shape[axis] = s.shape[0]
                    child_tensors[1] = s.reshape(view_shape)

            child_ids = tuple(_get_id(inp) for inp in recipe.inputs)
            if op == "w_cat":
                attrs: tuple[Any, ...] = (int(params.get("axis", 0)),)
            elif op == "w_fold_bn":
                attrs = (
                    float(params.get("eps", 1e-5)),
                    int(params.get("channel_axis", 0)),
                )
            elif op in ("w_svd_u", "w_svd_v"):
                attrs = (int(params["rank"]),)
            elif op == "w_reshape":
                attrs = (tuple(int(d) for d in params["shape"]),)
            elif op == "w_transpose":
                perm = params.get("perm")
                attrs = (tuple(int(d) for d in perm),) if perm is not None else ()
            elif op in ("w_quant_int8", "w_quant_int8_scale"):
                attrs = (
                    int(params.get("axis", 0)),
                    bool(params.get("qdq_safe", True)),
                )
            elif op == "w_dw_slice":
                attrs = (
                    int(params["m_idx"]),
                    int(params["mult"]),
                )
            elif op == "w_conv_add_identity":
                attrs = (int(params["groups"]),)
            else:
                attrs = ()

            id_to_tensor = dict(zip(child_ids, child_tensors))
            enode = ENode(op=op, args=child_ids, attrs=attrs)
            result = evaluator.evaluate_node(enode, lambda cid: id_to_tensor[cid])

        memo[target_name] = result
        return result
    finally:
        active.remove(target_name)


def _rewrite_op_in_model(
    model: ModelProto,
    op_type: str,
    build_nodes: Any,
) -> int:
    """Replace single-input/single-output ``op_type`` nodes across graph, subgraphs, and functions."""
    replaced = 0

    def _collect_names(nodes: Sequence[NodeProto], used: set[str]) -> None:
        for n in nodes:
            for nm in n.input:
                if nm:
                    used.add(nm)
            for nm in n.output:
                if nm:
                    used.add(nm)

    def _rewrite_node_list(nodes: Any, used: set[str]) -> int:
        local = 0
        new_nodes: list[NodeProto] = []
        for node in nodes:
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH:
                    local += _rewrite_graph(attr.g)
                elif attr.type == AttributeProto.GRAPHS:
                    for sub_g in attr.graphs:
                        local += _rewrite_graph(sub_g)
            if (
                node.op_type == op_type
                and node.domain in ("", "ai.onnx")
                and len(node.input) == 1
                and len(node.output) == 1
            ):
                new_nodes.extend(build_nodes(node, used))
                local += 1
            else:
                new_nodes.append(node)
        if local > 0:
            del nodes[:]
            nodes.extend(new_nodes)
        return local

    def _rewrite_graph(graph: GraphProto) -> int:
        used: set[str] = set()
        for vi in (*graph.input, *graph.output, *graph.value_info):
            if vi.name:
                used.add(vi.name)
        for init in graph.initializer:
            if init.name:
                used.add(init.name)
        _collect_names(graph.node, used)
        return _rewrite_node_list(graph.node, used)

    replaced += _rewrite_graph(model.graph)
    for fn in model.functions:
        used_fn: set[str] = set(fn.input) | set(fn.output)
        _collect_names(fn.node, used_fn)
        replaced += _rewrite_node_list(fn.node, used_fn)
    return replaced


def _lower_isnan_to_not_equal(model: ModelProto) -> int:
    """Lower ``IsNaN(x)`` to IEEE-754 identical ``Not(Equal(x, x))``.

    OpenVINO EP does not register ``IsNaN`` and falls back to CPU EP;
    ``Not(Equal(x, x))`` is bit-for-bit identical for all float dtypes and
    executes natively across OpenVINO, CUDA, TensorRT, MLAS, and JAX/XLA.
    """

    def _build(node: NodeProto, used: set[str]) -> list[NodeProto]:
        x_name = node.input[0]
        y_name = node.output[0]
        stem = node.name or y_name
        eq_out = _allocate_unique_name(f"{stem}_isnan_eq", used)
        eq_node = helper.make_node(
            "Equal",
            [x_name, x_name],
            [eq_out],
            name=_allocate_unique_name(f"{stem}_eq", used),
        )
        not_node = helper.make_node(
            "Not",
            [eq_out],
            [y_name],
            name=_allocate_unique_name(f"{stem}_not", used),
        )
        return [eq_node, not_node]

    return _rewrite_op_in_model(model, "IsNaN", _build)


def _lower_mish_to_softplus_tanh(model: ModelProto) -> int:
    """Lower ``Mish(x)`` to ``Mul(x, Tanh(Softplus(x)))``.

    OpenVINO EP leaves several ``Mish`` subgraphs on the default CPU EP (triggering
    ``disable_cpu_ep_fallback="1"`` failures on e.g. ``diffusion_pusht_unet``).
    Called strictly for OpenVINO EP session preparation so non-OpenVINO backends
    retain native fused ``Mish`` kernels.
    """

    def _build(node: NodeProto, used: set[str]) -> list[NodeProto]:
        x_name = node.input[0]
        y_name = node.output[0]
        stem = node.name or y_name
        sp_out = _allocate_unique_name(f"{stem}_mish_sp", used)
        th_out = _allocate_unique_name(f"{stem}_mish_th", used)
        sp_node = helper.make_node(
            "Softplus",
            [x_name],
            [sp_out],
            name=_allocate_unique_name(f"{stem}_sp", used),
        )
        th_node = helper.make_node(
            "Tanh",
            [sp_out],
            [th_out],
            name=_allocate_unique_name(f"{stem}_th", used),
        )
        mul_node = helper.make_node(
            "Mul",
            [x_name, th_out],
            [y_name],
            name=_allocate_unique_name(f"{stem}_mul", used),
        )
        return [sp_node, th_node, mul_node]

    return _rewrite_op_in_model(model, "Mish", _build)


def _model_contains_op(model: ModelProto, op_type: str) -> bool:
    """Return True if ``op_type`` appears anywhere in ``model`` (subgraphs/functions included)."""

    def _scan(nodes: Sequence[NodeProto]) -> bool:
        for node in nodes:
            if node.op_type == op_type and node.domain in ("", "ai.onnx"):
                return True
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH and _scan(attr.g.node):
                    return True
                if attr.type == AttributeProto.GRAPHS and any(_scan(sg.node) for sg in attr.graphs):
                    return True
        return False

    if _scan(model.graph.node):
        return True
    return any(_scan(fn.node) for fn in model.functions)


def _upgrade_opset_for_fp16_relu(model: ModelProto) -> bool:
    """Upgrade default opset 18 -> 19 when the model contains FP16 tensors and ``Relu``.

    Under default opset 18, ORT CPU inlines FP16 ``Relu`` (version 14) as
    ``_inlfunc_Relu_Zero`` (``Max``), inserting extra ``ReorderInput``/``ReorderOutput``
    nodes and breaking ``Conv+Relu`` Nchwc fusion. Bumping to opset 19 keeps
    ``Conv+Relu`` fused on ORT CPU while remaining backward-compatible across EPs.
    """
    default_imps = [imp for imp in model.opset_import if imp.domain in ("", "ai.onnx")]
    if not any(imp.version == 18 for imp in default_imps):
        return False
    if not _model_contains_op(model, "Relu"):
        return False

    def _has_fp16_graph(graph: GraphProto) -> bool:
        for vi in (*graph.input, *graph.output, *graph.value_info):
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
                return True
        for init in graph.initializer:
            if init.data_type == TensorProto.FLOAT16:
                return True
        for node in graph.node:
            if node.op_type == "Cast" and node.domain in ("", "ai.onnx"):
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                        return True
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH and _has_fp16_graph(attr.g):
                    return True
                if attr.type == AttributeProto.GRAPHS and any(_has_fp16_graph(sg) for sg in attr.graphs):
                    return True
        return False

    has_fp16 = _has_fp16_graph(model.graph)
    if not has_fp16:
        for fn in model.functions:
            for node in fn.node:
                if node.op_type == "Cast" and node.domain in ("", "ai.onnx"):
                    if any(attr.name == "to" and attr.i == TensorProto.FLOAT16 for attr in node.attribute):
                        has_fp16 = True
                        break
            if has_fp16:
                break
    if not has_fp16:
        return False

    for imp in default_imps:
        if imp.version == 18:
            imp.version = 19
    return True


def _materialize_winning_recipes(
    model: ModelProto,
    referenced_tensors: set[str],
    *,
    table: WeightRecipeTable | None = None,
    base_weights: Mapping[str, torch.Tensor] | None = None,
    weight_store: ExternalWeightStore | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if table is None:
        table = read_weight_recipes(model)
    if table is None or not table.recipes:
        return (), ()

    needed: set[str] = set()
    stack = [name for name in referenced_tensors if name in table.recipes]
    while stack:
        cur = stack.pop()
        if cur in needed:
            continue
        needed.add(cur)
        for dep in table.recipes[cur].inputs:
            if dep in table.recipes and dep not in needed:
                stack.append(dep)

    evaluated = sorted(needed)
    skipped = sorted(set(table.recipes.keys()) - needed)

    if evaluated:
        if weight_store is not None:
            for name in evaluated:
                model.graph.initializer.append(
                    weight_store.evaluate_recipe_to_proto(name, table)
                )
        else:
            resolved_base_weights = (
                dict(base_weights)
                if base_weights is not None
                else _extract_base_weights(model.graph)
            )
            evaluator = WeightRecipeEvaluator(resolved_base_weights)
            memo: dict[str, torch.Tensor] = {}
            name_to_id: dict[str, int] = {}
            for name in evaluated:
                tensor = _evaluate_recipe_entry(name, table, evaluator, memo, name_to_id)
                if tensor.dtype == torch.bfloat16:
                    raw = tensor.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
                    tp = onnx.helper.make_tensor(
                        name,
                        onnx.TensorProto.BFLOAT16,
                        list(tensor.shape),
                        raw,
                        raw=True,
                    )
                    model.graph.initializer.append(tp)
                else:
                    np_arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
                    model.graph.initializer.append(numpy_helper.from_array(np_arr, name=name))

    return tuple(evaluated), tuple(skipped)


def _strip_ponnx_metadata_and_opsets(model: ModelProto) -> None:
    kept_opsets = [imp for imp in model.opset_import if imp.domain != PONNX_DOMAIN]
    del model.opset_import[:]
    model.opset_import.extend(kept_opsets)

    kept_props = [
        prop
        for prop in model.metadata_props
        if prop.key not in (WEIGHT_RECIPES_PROP, PONNX_VERSION_PROP)
    ]
    del model.metadata_props[:]
    model.metadata_props.extend(kept_props)


def _prune_dead_initializers(graph: GraphProto, referenced: set[str]) -> tuple[str, ...]:
    kept: list[TensorProto] = []
    pruned: list[str] = []
    for init in graph.initializer:
        if init.name in referenced:
            kept.append(init)
        else:
            pruned.append(init.name)
    del graph.initializer[:]
    graph.initializer.extend(kept)
    return tuple(sorted(pruned))


_has_external_tensors = model_has_external_tensors


def _shallow_copy_ponnx_without_nodes(ponnx: ModelProto) -> ModelProto:
    """Copy model metadata, IO, and initializers without copying ChoiceSite candidate graphs."""
    model = ModelProto()
    for field_name in (
        "ir_version",
        "producer_name",
        "producer_version",
        "domain",
        "model_version",
        "doc_string",
    ):
        if ponnx.HasField(field_name):
            setattr(model, field_name, getattr(ponnx, field_name))
    model.opset_import.extend(ponnx.opset_import)
    model.metadata_props.extend(ponnx.metadata_props)
    model.functions.extend(ponnx.functions)
    src_g = ponnx.graph
    dst_g = model.graph
    for field_name in ("name", "doc_string"):
        if src_g.HasField(field_name):
            setattr(dst_g, field_name, getattr(src_g, field_name))
    dst_g.input.extend(src_g.input)
    dst_g.output.extend(src_g.output)
    dst_g.value_info.extend(src_g.value_info)
    dst_g.initializer.extend(src_g.initializer)
    dst_g.sparse_initializer.extend(src_g.sparse_initializer)
    dst_g.quantization_annotation.extend(src_g.quantization_annotation)
    return model


def _read_ponnx_version(model: ModelProto) -> str:
    for prop in model.metadata_props:
        if prop.key == PONNX_VERSION_PROP and prop.value:
            return prop.value
    return PONNX_VERSION


_CAST_PUSH_THROUGH_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Relu",
        "LeakyRelu",
        "Elu",
        "Silu",
        "Gelu",
        "Sigmoid",
        "Tanh",
        "HardSigmoid",
        "HardSwish",
        "Clip",
        "AveragePool",
        "MaxPool",
        "GlobalAveragePool",
        "Concat",
        "Div",
        "Reshape",
        "Resize",
        "Softmax",
        "Transpose",
        "Flatten",
        "Squeeze",
        "Unsqueeze",
        "Slice",
        "Pad",
        "Identity",
        "Split",
        "Gather",
        "Expand",
        "Tile",
        "Where",
        "Neg",
        "Abs",
        "Sqrt",
        "Reciprocal",
        "Pow",
        "ConstantOfShape",
        "GatherND",
        "GatherElements",
        "ScatterND",
        "ScatterElements",
        "ReduceMax",
        "ReduceMin",
    }
)
_ALL_FLOAT_INPUT_OPS: frozenset[str] = frozenset({"Add", "Sub", "Mul", "Div", "Concat"})
_DTYPE_AGNOSTIC_CONSUMERS: frozenset[str] = frozenset({"Shape", "Size"})
_MULTI_OUTPUT_PUSH_OPS: frozenset[str] = frozenset({"Split"})
_LOSSLESS_ROUNDTRIP_DTYPES: frozenset[int] = frozenset(
    {onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16}
)
_ALL_MATCH_DTYPE_OPS: frozenset[str] = _ALL_FLOAT_INPUT_OPS | frozenset(
    {
        "MatMul",
        "Gemm",
        "Conv",
        "ConvTranspose",
        "LayerNormalization",
        "GroupNormalization",
        "InstanceNormalization",
        "BatchNormalization",
        "Pow",
        "Clip",
    }
)
_INT64_OUT_OPS: frozenset[str] = frozenset({"Shape", "Size", "NonZero"})
_BOOL_OUT_OPS: frozenset[str] = frozenset(
    {"Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Not", "And", "Or", "Xor"}
)


def _fp32_tensor_overflows_fp16(
    src_tensor: onnx.TensorProto,
    *,
    base_dir: Path | None = None,
    weight_store: ExternalWeightStore | None = None,
) -> bool:
    """Return ``True`` if any finite element in *src_tensor* exceeds FP16 max."""
    fp16_max = float(np.finfo(np.float16).max)
    if src_tensor.data_location == TensorProto.EXTERNAL:
        effective_base = base_dir
        if (
            weight_store is not None
            and src_tensor.name
            and weight_store.is_derived(src_tensor.name)
            and weight_store.derived_path is not None
        ):
            effective_base = weight_store.derived_path.parent
        elif effective_base is None and weight_store is not None:
            effective_base = weight_store.base_dir
        if effective_base is None:
            return False
        t = tensor_proto_to_torch(src_tensor, base_dir=effective_base)
        if not t.is_floating_point():
            return False
        finite = t[torch.isfinite(t)]
        return bool(finite.numel() > 0 and (finite.abs() > fp16_max).any().item())
    arr = np.asarray(numpy_helper.to_array(src_tensor))
    if not np.issubdtype(arr.dtype, np.floating):
        return False
    finite_arr = arr[np.isfinite(arr)]
    return bool(finite_arr.size > 0 and np.any(np.abs(finite_arr) > fp16_max))


def _resolve_external_base_dir(
    src_tensor: onnx.TensorProto,
    base_dir: Path | None,
    weight_store: ExternalWeightStore | None,
) -> Path | None:
    """Resolve base directory for an external tensor with strict precedence.

    1. ``weight_store.derived_path.parent`` when *src_tensor* is derived in *weight_store*.
    2. Explicit per-location entry ``weight_store._base_dirs[loc]`` when present.
    3. Caller's explicit *base_dir* when non-``None``.
    4. ``weight_store.base_dir`` only when *base_dir* is ``None``.
    """
    if weight_store is not None:
        if (
            src_tensor.name
            and weight_store.is_derived(src_tensor.name)
            and weight_store.derived_path is not None
        ):
            return weight_store.derived_path.parent
        if weight_store._base_dirs:
            info = parse_external_data_info(src_tensor)
            if info is not None and info[0] in weight_store._base_dirs:
                return weight_store._base_dirs[info[0]]
    if base_dir is not None:
        return base_dir
    if weight_store is not None:
        return weight_store.base_dir
    return None


def _make_cast_initializer(
    src_init: onnx.TensorProto,
    new_name: str,
    prec_tag: str,
    target_dtype: int,
    *,
    base_dir: Path | None = None,
    weight_store: ExternalWeightStore | None = None,
    keep_external_data: bool = False,
) -> onnx.TensorProto:
    """Create a cast clone of a FLOAT initializer without mutating the source."""
    torch_dtype = torch.float16 if prec_tag == "fp16" else torch.bfloat16
    if src_init.data_location == TensorProto.EXTERNAL:
        if keep_external_data and weight_store is None:
            raise ValueError(
                f"Cannot inline-cast external tensor {src_init.name!r} when "
                "keep_external_data=True and derived_weight_store is None"
            )
        effective_base = _resolve_external_base_dir(src_init, base_dir, weight_store)
        cast_t = tensor_proto_to_torch(src_init, base_dir=effective_base)
        if (
            target_dtype == onnx.TensorProto.FLOAT16
            and cast_t.is_floating_point()
        ):
            finite = cast_t[torch.isfinite(cast_t)]
            if finite.numel() > 0 and bool((finite.abs() > float(np.finfo(np.float16).max)).any().item()):
                raise ValueError(
                    f"Cannot downcast FP32 tensor {src_init.name!r} to FP16 without finite-to-infinite overflow"
                )
        cast_t = cast_t.to(torch_dtype)
    else:
        arr = np.array(numpy_helper.to_array(src_init), copy=True)
        if target_dtype == onnx.TensorProto.FLOAT16 and np.issubdtype(arr.dtype, np.floating):
            finite_arr = arr[np.isfinite(arr)]
            if finite_arr.size > 0 and bool(np.any(np.abs(finite_arr) > float(np.finfo(np.float16).max))):
                raise ValueError(
                    f"Cannot downcast FP32 tensor {src_init.name!r} to FP16 without finite-to-infinite overflow"
                )
        cast_t = torch.from_numpy(arr).to(torch_dtype)
    if weight_store is not None:
        return weight_store.store_derived(new_name, cast_t)
    if target_dtype == onnx.TensorProto.BFLOAT16:
        raw = cast_t.view(torch.uint16).numpy().tobytes()
        return onnx.helper.make_tensor(
            new_name,
            onnx.TensorProto.BFLOAT16,
            dims=list(cast_t.shape),
            vals=raw,
            raw=True,
        )
    return numpy_helper.from_array(cast_t.numpy(), name=new_name)


def _make_cast_value_tensor(
    src_tensor: onnx.TensorProto | None,
    prec_tag: str,
    target_dtype: int,
    *,
    base_dir: Path | None = None,
    weight_store: ExternalWeightStore | None = None,
    keep_external_data: bool = False,
) -> onnx.TensorProto:
    """Create a cast clone of a Constant/ConstantOfShape ``value`` tensor attribute."""
    if src_tensor is None:
        torch_dtype = torch.float16 if prec_tag == "fp16" else torch.bfloat16
        cast_t = torch.zeros(1, dtype=torch_dtype)
        if target_dtype == onnx.TensorProto.BFLOAT16:
            return onnx.helper.make_tensor(
                "",
                onnx.TensorProto.BFLOAT16,
                dims=[1],
                vals=cast_t.view(torch.uint16).numpy().tobytes(),
                raw=True,
            )
        return numpy_helper.from_array(cast_t.numpy(), name="")
    ext_store = weight_store if src_tensor.data_location == TensorProto.EXTERNAL else None
    hasher = hashlib.sha256()
    hasher.update(f"{prec_tag}:{int(target_dtype)}:{int(src_tensor.data_type)}:".encode("utf-8"))
    hasher.update(json.dumps([int(d) for d in src_tensor.dims]).encode("utf-8"))
    if src_tensor.data_location == TensorProto.EXTERNAL:
        effective_base = _resolve_external_base_dir(src_tensor, base_dir, weight_store)
        hashed = False
        if effective_base is not None:
            content_hasher = hashlib.sha256()
            hashed = stream_external_tensor_to_hash(content_hasher, src_tensor, effective_base)
            if hashed:
                hasher.update(b":ext_content:")
                hasher.update(content_hasher.digest())
        if not hashed:
            ext_items = sorted((e.key, e.value) for e in src_tensor.external_data)
            hasher.update(b":ext:")
            hasher.update(json.dumps(ext_items, separators=(",", ":")).encode("utf-8"))
    else:
        hasher.update(b":inline:")
        if src_tensor.raw_data:
            hasher.update(bytes(src_tensor.raw_data))
        else:
            hasher.update(np.ascontiguousarray(numpy_helper.to_array(src_tensor)).tobytes())
    cast_name = f"__const_cast_{prec_tag}_{hasher.hexdigest()[:16]}"
    if weight_store is not None and weight_store.has(cast_name):
        return weight_store.get_proto(cast_name)
    return _make_cast_initializer(
        src_tensor,
        cast_name,
        prec_tag,
        target_dtype,
        base_dir=base_dir,
        weight_store=ext_store,
        keep_external_data=keep_external_data,
    )


def _float_data_indices(node: onnx.NodeProto) -> list[int]:
    """Return input indices carrying float data (excluding shapes, indices, conditions)."""
    op = node.op_type
    if op in _ALL_FLOAT_INPUT_OPS or op == "Pow":
        return [i for i, inp in enumerate(node.input) if inp]
    if op == "Where":
        return [i for i in (1, 2) if i < len(node.input) and node.input[i]]
    if op in ("ScatterND", "ScatterElements"):
        return [i for i in (0, 2) if i < len(node.input) and node.input[i]]
    if op == "Pad":
        indices = [0] if node.input and node.input[0] else []
        if len(node.input) >= 3 and node.input[2]:
            indices.append(2)
        return indices
    if op == "Clip":
        return [i for i in (0, 1, 2) if i < len(node.input) and node.input[i]]
    if op == "ConstantOfShape":
        return []
    return [0] if node.input and node.input[0] else []


def _dtype_check_inputs(node: onnx.NodeProto) -> list[str]:
    """Return tensor names that must share dtype for precision-preserving propagation."""
    if node.op_type in _ALL_MATCH_DTYPE_OPS:
        return [inp for inp in node.input if inp]
    if node.op_type in ("Pad", "Where", "ScatterND", "ScatterElements"):
        return [node.input[i] for i in _float_data_indices(node)]
    return [node.input[0]] if node.input and node.input[0] else []


def _fp32_constant_value(node: onnx.NodeProto) -> onnx.TensorProto | None:
    """Return the FLOAT ``value`` TensorProto of a ``Constant`` node, or ``None``."""
    if node.op_type != "Constant" or len(node.output) != 1 or not node.output[0]:
        return None
    for attr in node.attribute:
        if (
            attr.name == "value"
            and attr.type == AttributeProto.TENSOR
            and attr.t.data_type == onnx.TensorProto.FLOAT
        ):
            return attr.t
    return None


def _constant_of_shape_fp32_value(node: onnx.NodeProto) -> tuple[bool, onnx.TensorProto | None]:
    """Return ``(is_fp32, value_tensor_or_none)`` for a ``ConstantOfShape`` node."""
    if node.op_type != "ConstantOfShape" or len(node.output) != 1 or not node.output[0]:
        return False, None
    for attr in node.attribute:
        if attr.name == "value":
            if (
                attr.type == AttributeProto.TENSOR
                and attr.t.data_type == onnx.TensorProto.FLOAT
            ):
                return True, attr.t
            return False, None
    return True, None


_PRECISION_PRESERVING_OPS: frozenset[str] = _CAST_PUSH_THROUGH_OPS | frozenset(
    {
        "Conv",
        "ConvTranspose",
        "Gemm",
        "MatMul",
        "BatchNormalization",
        "LayerNormalization",
        "GroupNormalization",
        "InstanceNormalization",
        "ReduceMean",
        "ReduceSum",
        "ReduceMax",
        "ReduceMin",
        "ReduceProd",
        "Erf",
        "Sin",
        "Cos",
        "Exp",
        "Log",
        "Softmax",
        "GatherND",
        "GatherElements",
        "ScatterND",
        "ScatterElements",
    }
)


def _eliminate_redundant_cast_pairs(
    graph: onnx.GraphProto,
    *,
    base_dir: Path | None = None,
    weight_store: ExternalWeightStore | None = None,
    keep_external_data: bool = False,
) -> int:
    """Bypass redundant ``Cast`` pairs, push reduced precision across neutral ops, and prune dead casts."""
    if not graph.node:
        return 0

    def _cast_to(node: onnx.NodeProto) -> int | None:
        if node.op_type != "Cast":
            return None
        for attr in node.attribute:
            if attr.name == "to":
                return int(attr.i)
        return None

    low_prec_tensors: dict[str, tuple[str, int]] = {}

    def _prec_of_exit_cast(node: onnx.NodeProto) -> tuple[str, int] | None:
        if _cast_to(node) != onnx.TensorProto.FLOAT or len(node.input) != 1 or len(node.output) != 1:
            return None
        inp_prec = low_prec_tensors.get(node.input[0])
        if node.name.endswith("_exit_cast_fp16_to_fp32"):
            return inp_prec if inp_prec == ("fp16", onnx.TensorProto.FLOAT16) else None
        if node.name.endswith("_exit_cast_bf16_to_fp32"):
            return inp_prec if inp_prec == ("bf16", onnx.TensorProto.BFLOAT16) else None
        return inp_prec

    def _is_matching_entry_cast(
        node: onnx.NodeProto,
        prec_tag: str,
        expected_to: int,
        graph_outputs: set[str],
    ) -> bool:
        return (
            _cast_to(node) == expected_to
            and len(node.input) == 1
            and len(node.output) == 1
            and node.output[0] not in graph_outputs
            and node.name.endswith(f"_entry_cast_fp32_to_{prec_tag}")
        )

    def _resolve(name: str, remap: dict[str, str]) -> str:
        seen: set[str] = set()
        while name in remap and name not in seen:
            seen.add(name)
            name = remap[name]
        return name

    def _is_castable_fp32_source(
        inp_name: str,
        producer_by_out: dict[str, onnx.NodeProto],
        prec_tag: str | None = None,
    ) -> bool:
        p = producer_by_out.get(inp_name)
        if p is None:
            src_init = init_by_name.get(inp_name)
            if src_init is None or src_init.data_type != onnx.TensorProto.FLOAT:
                return False
            if prec_tag == "fp16" and _fp32_tensor_overflows_fp16(
                src_init, base_dir=base_dir, weight_store=weight_store
            ):
                return False
            return True
        const_val = _fp32_constant_value(p)
        if const_val is not None:
            if prec_tag == "fp16" and _fp32_tensor_overflows_fp16(
                const_val, base_dir=base_dir, weight_store=weight_store
            ):
                return False
            return True
        is_cos_fp32, cos_val = _constant_of_shape_fp32_value(p)
        if not is_cos_fp32:
            return False
        if (
            prec_tag == "fp16"
            and cos_val is not None
            and _fp32_tensor_overflows_fp16(cos_val, base_dir=base_dir, weight_store=weight_store)
        ):
            return False
        return True

    def _get_or_clone_fp32_source(
        inp_name: str,
        prec_tag: str,
        expected_to: int,
        producer_by_out: dict[str, onnx.NodeProto],
        clone_after_node: dict[int, list[onnx.NodeProto]],
    ) -> str:
        cache_key = (inp_name, prec_tag)
        cached = cast_init_cache.get(cache_key)
        if cached is not None:
            return cached
        cast_name = _allocate_unique_name(f"{inp_name}_cast_{prec_tag}", used_tensor_names)
        p = producer_by_out.get(inp_name)
        if p is None:
            new_init = _make_cast_initializer(
                init_by_name[inp_name],
                cast_name,
                prec_tag,
                expected_to,
                base_dir=base_dir,
                weight_store=weight_store,
                keep_external_data=keep_external_data,
            )
            graph.initializer.append(new_init)
            init_by_name[cast_name] = new_init
        else:
            const_val = _fp32_constant_value(p)
            clone_node_name = _allocate_unique_name(
                f"{p.name or 'const'}_cast_{prec_tag}", used_node_names
            )
            if const_val is not None:
                cast_t = _make_cast_value_tensor(
                    const_val,
                    prec_tag,
                    expected_to,
                    base_dir=base_dir,
                    weight_store=weight_store,
                    keep_external_data=keep_external_data,
                )
                clone = onnx.helper.make_node(
                    "Constant",
                    [],
                    [cast_name],
                    name=clone_node_name,
                    value=cast_t,
                )
            else:
                _, cos_val = _constant_of_shape_fp32_value(p)
                cast_t = _make_cast_value_tensor(
                    cos_val,
                    prec_tag,
                    expected_to,
                    base_dir=base_dir,
                    weight_store=weight_store,
                    keep_external_data=keep_external_data,
                )
                clone = onnx.helper.make_node(
                    "ConstantOfShape",
                    list(p.input),
                    [cast_name],
                    name=clone_node_name,
                    value=cast_t,
                )
            clone_after_node.setdefault(id(p), []).append(clone)
        cast_init_cache[cache_key] = cast_name
        return cast_name

    def _infer_known_dtypes() -> dict[str, int]:
        known: dict[str, int] = {}
        for init in graph.initializer:
            known[init.name] = init.data_type
        for vi in graph.input:
            et = vi.type.tensor_type.elem_type
            if et != onnx.TensorProto.UNDEFINED:
                known[vi.name] = et
        for node in graph.node:
            to = _cast_to(node)
            if to is not None and node.output and node.output[0]:
                known[node.output[0]] = to
            elif node.op_type == "Constant" and node.output and node.output[0]:
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == AttributeProto.TENSOR:
                        known[node.output[0]] = attr.t.data_type
                        break
            elif node.op_type == "ConstantOfShape" and node.output and node.output[0]:
                dt = onnx.TensorProto.FLOAT
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == AttributeProto.TENSOR:
                        dt = attr.t.data_type
                        break
                known[node.output[0]] = dt
            elif node.op_type in _INT64_OUT_OPS and node.output and node.output[0]:
                known[node.output[0]] = onnx.TensorProto.INT64
            elif node.op_type in _BOOL_OUT_OPS and node.output and node.output[0]:
                known[node.output[0]] = onnx.TensorProto.BOOL
            elif node.op_type in _PRECISION_PRESERVING_OPS and node.input and node.output:
                check_inps = _dtype_check_inputs(node)
                dts = [known.get(inp) for inp in check_inps]
                if dts and dts[0] is not None and all(d == dts[0] for d in dts):
                    for out in node.output:
                        if out:
                            known[out] = dts[0]
        return known

    graph_outputs = {vi.name for vi in graph.output}
    total_removed = 0
    used_tensor_names, used_node_names = _collect_graph_names(graph)

    init_by_name = {init.name: init for init in graph.initializer}
    cast_init_cache: dict[tuple[str, str], str] = {}
    converged = False
    for _round in range(32):
        producer_by_out: dict[str, onnx.NodeProto] = {}
        consumers_by_tensor: dict[str, list[onnx.NodeProto]] = {}
        for node in graph.node:
            for out in node.output:
                if out:
                    producer_by_out[out] = node
            for inp in node.input:
                if inp:
                    consumers_by_tensor.setdefault(inp, []).append(node)

        # Infer low-precision tensor dtypes so unnamed internal Cast(low->fp32)
        # nodes (e.g. from per-node precision candidates) are recognized too.
        low_prec_tensors.clear()
        for init in graph.initializer:
            if init.data_type == onnx.TensorProto.FLOAT16:
                low_prec_tensors[init.name] = ("fp16", onnx.TensorProto.FLOAT16)
            elif init.data_type == onnx.TensorProto.BFLOAT16:
                low_prec_tensors[init.name] = ("bf16", onnx.TensorProto.BFLOAT16)
        for vi in graph.input:
            et = vi.type.tensor_type.elem_type
            if et == onnx.TensorProto.FLOAT16:
                low_prec_tensors[vi.name] = ("fp16", onnx.TensorProto.FLOAT16)
            elif et == onnx.TensorProto.BFLOAT16:
                low_prec_tensors[vi.name] = ("bf16", onnx.TensorProto.BFLOAT16)
        for node in graph.node:
            to = _cast_to(node)
            if to == onnx.TensorProto.FLOAT16 and node.output:
                low_prec_tensors[node.output[0]] = ("fp16", onnx.TensorProto.FLOAT16)
            elif to == onnx.TensorProto.BFLOAT16 and node.output:
                low_prec_tensors[node.output[0]] = ("bf16", onnx.TensorProto.BFLOAT16)
            elif node.op_type in ("Constant", "ConstantOfShape") and node.output:
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == AttributeProto.TENSOR:
                        if attr.t.data_type == onnx.TensorProto.FLOAT16:
                            low_prec_tensors[node.output[0]] = ("fp16", onnx.TensorProto.FLOAT16)
                        elif attr.t.data_type == onnx.TensorProto.BFLOAT16:
                            low_prec_tensors[node.output[0]] = ("bf16", onnx.TensorProto.BFLOAT16)
                        break
            elif node.op_type in _PRECISION_PRESERVING_OPS and node.input and node.output:
                check_inps = _dtype_check_inputs(node)
                p_infos = [low_prec_tensors.get(inp) for inp in check_inps]
                p_info = (
                    p_infos[0]
                    if p_infos
                    and p_infos[0] is not None
                    and all(pi == p_infos[0] for pi in p_infos)
                    else None
                )
                if p_info is not None:
                    for out in node.output:
                        if out:
                            low_prec_tensors[out] = p_info

        remap: dict[str, str] = {}
        drop_ids: set[int] = set()
        clone_after_node: dict[int, list[onnx.NodeProto]] = {}

        # Pass A: Direct exit->entry Cast cancellation (including fanout and shape queries).
        for prod in graph.node:
            exit_info = _prec_of_exit_cast(prod)
            if exit_info is None:
                continue
            prec_tag, expected_to = exit_info
            mid = prod.output[0]
            if mid in graph_outputs:
                continue
            consumers = consumers_by_tensor.get(mid, [])
            real_consumers = [c for c in consumers if c.op_type not in _DTYPE_AGNOSTIC_CONSUMERS]
            if not real_consumers:
                continue
            if not all(
                _is_matching_entry_cast(c, prec_tag, expected_to, graph_outputs)
                or (
                    _cast_to(c) == expected_to
                    and len(c.input) == 1
                    and len(c.output) == 1
                    and c.output[0] not in graph_outputs
                )
                for c in real_consumers
            ):
                continue
            src = prod.input[0]
            drop_ids.add(id(prod))
            remap[mid] = src
            for c in real_consumers:
                remap[c.output[0]] = src
                drop_ids.add(id(c))

        # Pass B: Pull reduced precision across arbitrary multi-hop DAGs of
        # precision-neutral ops sandwiched between matching exit and entry Cast nodes.
        def _is_entry_like(c: onnx.NodeProto, prec_tag: str, expected_to: int) -> bool:
            return id(c) not in drop_ids and (
                _is_matching_entry_cast(c, prec_tag, expected_to, graph_outputs)
                or (
                    _cast_to(c) == expected_to
                    and len(c.input) == 1
                    and len(c.output) == 1
                    and c.output[0] not in graph_outputs
                )
            )

        def _is_push_candidate(node: onnx.NodeProto) -> bool:
            if id(node) in drop_ids or node.op_type not in _CAST_PUSH_THROUGH_OPS:
                return False
            if node.op_type == "ConstantOfShape":
                return False
            outs = [o for o in node.output if o]
            if not outs or any(o in graph_outputs for o in outs):
                return False
            if len(outs) != 1 and node.op_type not in _MULTI_OUTPUT_PUSH_OPS:
                return False
            if node.op_type == "Where":
                return len(node.input) >= 3 and bool(node.input[1]) and bool(node.input[2])
            if node.op_type in ("ScatterND", "ScatterElements"):
                return len(node.input) >= 3 and bool(node.input[0]) and bool(node.input[2])
            return bool(node.input and node.input[0])

        # Forward pass: find candidate nodes whose float inputs are all sourced
        # from matching exit Casts (or promoted candidates / FP32 constants).
        avail_prec: dict[int, tuple[str, int]] = {}
        avail_has_act: set[int] = set()
        for _ in range(len(graph.node) + 1):
            changed = False
            for node in graph.node:
                nid = id(node)
                if nid in avail_prec or not _is_push_candidate(node):
                    continue
                data_idxs = _float_data_indices(node)
                if not data_idxs:
                    continue
                prec_pair: tuple[str, int] | None = None
                has_act = False
                castable_inps: list[str] = []
                ok = True
                for di in data_idxs:
                    inp_name = node.input[di]
                    if _is_castable_fp32_source(inp_name, producer_by_out):
                        castable_inps.append(inp_name)
                        continue
                    p = producer_by_out.get(inp_name)
                    if p is None or id(p) in drop_ids:
                        ok = False
                        break
                    p_info = _prec_of_exit_cast(p) or avail_prec.get(id(p))
                    if p_info is None:
                        ok = False
                        break
                    if prec_pair is None:
                        prec_pair = p_info
                    elif prec_pair != p_info:
                        ok = False
                        break
                    has_act = True
                if ok and prec_pair is not None and any(
                    not _is_castable_fp32_source(ci, producer_by_out, prec_pair[0])
                    for ci in castable_inps
                ):
                    ok = False
                if ok and prec_pair is not None and has_act:
                    avail_prec[nid] = prec_pair
                    avail_has_act.add(nid)
                    changed = True
            if not changed:
                break

        # Seed standalone float ConstantOfShape nodes whose non-shape-query
        # consumers are all matching entry casts of a single reduced precision.
        for node in graph.node:
            nid = id(node)
            if nid in drop_ids or nid in avail_prec:
                continue
            is_cos_fp32, _ = _constant_of_shape_fp32_value(node)
            if not is_cos_fp32 or node.output[0] in graph_outputs:
                continue
            real_c = [
                c
                for c in consumers_by_tensor.get(node.output[0], [])
                if c.op_type not in _DTYPE_AGNOSTIC_CONSUMERS
            ]
            if not real_c:
                continue
            first_to = _cast_to(real_c[0])
            if first_to == onnx.TensorProto.FLOAT16:
                pair = ("fp16", onnx.TensorProto.FLOAT16)
            elif first_to == onnx.TensorProto.BFLOAT16:
                pair = ("bf16", onnx.TensorProto.BFLOAT16)
            else:
                continue
            if all(_is_entry_like(c, pair[0], pair[1]) for c in real_c):
                avail_prec[nid] = pair
                avail_has_act.add(nid)

        # Backward + forward closure pruning: keep a candidate only if every
        # non-shape-query consumer across all non-empty outputs is a matching
        # entry Cast or surviving candidate AND every non-constant float data
        # input comes from a matching exit Cast or surviving candidate.
        live_nodes: set[int] = set(avail_has_act)
        while live_nodes:
            to_drop: set[int] = set()
            for node in graph.node:
                nid = id(node)
                if nid not in live_nodes:
                    continue
                prec_tag, expected_to = avail_prec[nid]
                real_consumers = [
                    c
                    for out in node.output
                    if out
                    for c in consumers_by_tensor.get(out, [])
                    if c.op_type not in _DTYPE_AGNOSTIC_CONSUMERS
                ]
                if not real_consumers or not all(
                    _is_entry_like(c, prec_tag, expected_to)
                    or (id(c) in live_nodes and avail_prec.get(id(c)) == (prec_tag, expected_to))
                    for c in real_consumers
                ):
                    to_drop.add(nid)
                    continue
                for di in _float_data_indices(node):
                    inp_name = node.input[di]
                    if _is_castable_fp32_source(inp_name, producer_by_out, prec_tag):
                        continue
                    p = producer_by_out.get(inp_name)
                    if p is None:
                        to_drop.add(nid)
                        break
                    if _prec_of_exit_cast(p) == (prec_tag, expected_to):
                        continue
                    if id(p) in live_nodes and avail_prec.get(id(p)) == (prec_tag, expected_to):
                        continue
                    to_drop.add(nid)
                    break
            if not to_drop:
                break
            live_nodes -= to_drop

        rewired_any = False
        for node in graph.node:
            nid = id(node)
            if nid not in live_nodes:
                continue
            prec_tag, expected_to = avail_prec[nid]
            if node.op_type == "ConstantOfShape":
                _, cos_val = _constant_of_shape_fp32_value(node)
                cast_t = _make_cast_value_tensor(
                    cos_val,
                    prec_tag,
                    expected_to,
                    base_dir=base_dir,
                    weight_store=weight_store,
                    keep_external_data=keep_external_data,
                )
                kept_attrs = [a for a in node.attribute if a.name != "value"]
                del node.attribute[:]
                node.attribute.extend(kept_attrs)
                node.attribute.append(onnx.helper.make_attribute("value", cast_t))
            else:
                for di in _float_data_indices(node):
                    inp_name = node.input[di]
                    p = producer_by_out.get(inp_name)
                    if p is not None and _prec_of_exit_cast(p) is not None:
                        node.input[di] = p.input[0]
                    elif _is_castable_fp32_source(inp_name, producer_by_out, prec_tag):
                        node.input[di] = _get_or_clone_fp32_source(
                            inp_name,
                            prec_tag,
                            expected_to,
                            producer_by_out,
                            clone_after_node,
                        )
            for out_name in node.output:
                if not out_name:
                    continue
                for c in consumers_by_tensor.get(out_name, []):
                    if _is_entry_like(c, prec_tag, expected_to):
                        remap[c.output[0]] = out_name
                        drop_ids.add(id(c))
            rewired_any = True

        # Redirect dtype-agnostic Shape/Size consumers past exit Casts when no
        # other consumer remains, then drop any dead exit Cast.
        for node in graph.node:
            if id(node) in drop_ids:
                continue
            if _prec_of_exit_cast(node) is not None and node.output[0] not in graph_outputs:
                out_name = node.output[0]
                remaining = [
                    c
                    for c in consumers_by_tensor.get(out_name, [])
                    if id(c) not in drop_ids and c.op_type not in _DTYPE_AGNOSTIC_CONSUMERS
                ]
                if not remaining:
                    remap[out_name] = node.input[0]
                    drop_ids.add(id(node))

        # Pass C: Identity Cast elimination, lossless round-trip collapse
        # (fp16->fp32->fp16, bf16->fp32->bf16), and dead Cast/Constant pruning.
        if not drop_ids and not rewired_any:
            known_dtype = _infer_known_dtypes()
            for node in graph.node:
                if node.op_type != "Cast" or len(node.input) != 1 or len(node.output) != 1:
                    continue
                to = _cast_to(node)
                src, out = node.input[0], node.output[0]
                if to is None or out in graph_outputs:
                    continue
                if known_dtype.get(src) == to:
                    remap[out] = src
                    drop_ids.add(id(node))
                    continue
                if to in _LOSSLESS_ROUNDTRIP_DTYPES:
                    prod = producer_by_out.get(src)
                    if (
                        prod is not None
                        and id(prod) not in drop_ids
                        and prod.op_type == "Cast"
                        and len(prod.input) == 1
                        and len(prod.output) == 1
                        and _cast_to(prod) == onnx.TensorProto.FLOAT
                        and known_dtype.get(prod.input[0]) == to
                    ):
                        remap[out] = prod.input[0]
                        drop_ids.add(id(node))

            # Prune dead Cast / Constant / ConstantOfShape nodes (redirecting Shape/Size past Cast).
            while True:
                live_real_consumed: set[str] = set()
                live_all_consumed: set[str] = set()
                for node in graph.node:
                    if id(node) in drop_ids:
                        continue
                    is_shape_q = node.op_type in _DTYPE_AGNOSTIC_CONSUMERS
                    for inp in node.input:
                        if inp:
                            resolved_inp = _resolve(inp, remap)
                            live_all_consumed.add(resolved_inp)
                            if not is_shape_q:
                                live_real_consumed.add(resolved_inp)
                pruned_any = False
                for node in graph.node:
                    if id(node) in drop_ids or len(node.output) != 1 or not node.output[0]:
                        continue
                    out = node.output[0]
                    if out in graph_outputs:
                        continue
                    if node.op_type == "Cast" and out not in live_real_consumed:
                        if len(node.input) == 1:
                            remap[out] = node.input[0]
                        drop_ids.add(id(node))
                        pruned_any = True
                    elif (
                        node.op_type in ("Constant", "ConstantOfShape")
                        and out not in live_all_consumed
                    ):
                        drop_ids.add(id(node))
                        pruned_any = True
                if not pruned_any:
                    break

        if not drop_ids and not rewired_any:
            converged = True
            break

        new_nodes: list[onnx.NodeProto] = []
        for node in graph.node:
            if id(node) in drop_ids:
                continue
            for i, inp in enumerate(node.input):
                if inp in remap:
                    node.input[i] = _resolve(inp, remap)
            new_nodes.append(node)
            clones = clone_after_node.get(id(node))
            if clones:
                new_nodes.extend(clones)
        del graph.node[:]
        graph.node.extend(new_nodes)
        total_removed += len(drop_ids)

    if not converged:
        warnings.warn(
            "_eliminate_redundant_cast_pairs reached the 32-round cap without converging",
            RuntimeWarning,
            stacklevel=2,
        )
    return total_removed


def materialize_onnx(
    ponnx: ModelProto | str | Path,
    choices_or_lockfile: PonnXLockfile | Mapping[str, int] | str | Path,
    *,
    base_dir: str | Path | None = None,
    check_model: bool = True,
    validate_input: bool = True,
    recipe_table: WeightRecipeTable | None = None,
    base_weights: Mapping[str, torch.Tensor] | None = None,
    output_path: str | Path | None = None,
    external_data: bool | None = None,
    external_data_threshold_bytes: int = EXTERNAL_DATA_THRESHOLD_BYTES,
    keep_external_data: bool = False,
    derived_weight_store: ExternalWeightStore | None = None,
) -> tuple[ModelProto, MaterializationReport]:
    """Deterministically materialize a ``.ponnx`` model into a standard ``.onnx`` model.

    Args:
        ponnx: An in-memory ``ModelProto`` or path to a ``.ponnx`` file.
        choices_or_lockfile: A :class:`PonnXLockfile`, a mapping of
            ``choice_group_id -> candidate_index``, or a path to a
            ``.ponnx.lock.json`` file.
        base_dir: Optional directory for resolving relative ``.ponnx.data``
            external tensor paths when *ponnx* is an in-memory ``ModelProto``.
        check_model: When ``True`` (default), validate the materialized model
            with ``onnx.checker.check_model``.
        validate_input: When ``True`` (default), validate *ponnx* with
            :func:`validate_ponnx` before materialization. Callers that already
            validated the same ``ModelProto`` (e.g. Stage-2 search loops) can
            pass ``False`` to avoid redundant validation.
        recipe_table: Optional pre-parsed :class:`WeightRecipeTable` to avoid
            re-parsing JSON metadata on repeated materializations.
        base_weights: Optional pre-extracted base weight tensor map to avoid
            re-converting ``graph.initializer`` tensors on repeated calls.
        keep_external_data: When ``True``, leave disk-backed external tensor
            descriptors unloaded for zero-copy low-RAM materialization.
        derived_weight_store: Optional :class:`ExternalWeightStore` used to
            persist derived recipe weights to a shared sidecar on disk.

    Returns:
        ``(materialized_model, report)`` where *materialized_model* is a
        standard ONNX ``ModelProto`` stripped of ``ai.markat.choice`` ops,
        ``markat.weight_recipes`` metadata, and dead initializers.
    """
    if validate_input:
        report_val = validate_ponnx(ponnx, raise_on_error=True, base_dir=base_dir)
        ponnx_version = report_val.ponnx_version
    else:
        ponnx_version = PONNX_VERSION
    lock = _coerce_lockfile(choices_or_lockfile)

    src_graph: GraphProto | None = None
    if isinstance(ponnx, (str, Path)):
        ponnx_path = Path(ponnx)
        model = onnx.load(str(ponnx_path), load_external_data=False)
        resolved_dir: Path | None = Path(base_dir) if base_dir is not None else ponnx_path.parent
        ext_check_model: ModelProto = model
    else:
        model = _shallow_copy_ponnx_without_nodes(ponnx)
        src_graph = ponnx.graph
        resolved_dir = Path(base_dir) if base_dir is not None else None
        ext_check_model = ponnx

    if not validate_input:
        ponnx_version = _read_ponnx_version(model)

    if keep_external_data and external_data is False:
        raise ValueError("keep_external_data=True conflicts with external_data=False")

    has_ext = model_has_external_tensors(ext_check_model)
    if has_ext:
        if resolved_dir is None:
            raise ValueError(
                "Model contains external tensor data; pass 'base_dir' or a file path to materialize_onnx"
            )
        validate_external_locations(model, resolved_dir)
        if src_graph is not None:
            validate_external_locations(src_graph, resolved_dir)
        if not keep_external_data:
            if src_graph is not None:
                # External tensors may live inside selected candidate subgraphs;
                # resolve choices first when loading from an in-memory ModelProto
                # only if outer initializers aren't the sole external tensors.
                del model.graph.node[:]
                model.graph.node.extend(src_graph.node)
                src_graph = None
            validate_external_locations(model, resolved_dir)
            load_external_data_for_model(model, str(resolved_dir))

    resolved_sites: dict[str, int] = {}
    resolved_groups: dict[str, int] = {}
    _resolve_graph_choices(
        model.graph, lock, resolved_sites, resolved_groups, src_graph=src_graph
    )

    referenced: set[str] = set()
    _collect_referenced_tensors(model.graph, referenced)

    if keep_external_data and derived_weight_store is None:
        active_table = recipe_table if recipe_table is not None else read_weight_recipes(model)
        if active_table is not None and any(name in active_table.recipes for name in referenced):
            raise ValueError(
                "keep_external_data=True requires 'derived_weight_store' when winning choices reference weight recipes"
            )

    evaluated_recipes, skipped_recipes = _materialize_winning_recipes(
        model,
        referenced,
        table=recipe_table,
        base_weights=base_weights,
        weight_store=derived_weight_store if keep_external_data else None,
    )
    _strip_ponnx_metadata_and_opsets(model)
    _eliminate_redundant_cast_pairs(
        model.graph,
        base_dir=resolved_dir,
        weight_store=derived_weight_store if keep_external_data else None,
        keep_external_data=keep_external_data,
    )
    _lower_isnan_to_not_equal(model)
    _upgrade_opset_for_fp16_relu(model)

    final_referenced: set[str] = set()
    _collect_referenced_tensors(model.graph, final_referenced)
    pruned_initializers = _prune_dead_initializers(model.graph, final_referenced)

    if model.ir_version == 0 or model.ir_version > 10:
        model.ir_version = 10

    source_dirs_map: dict[str, Path] = {}
    if derived_weight_store is not None:
        derived_loc = (
            derived_weight_store.derived_location
            if derived_weight_store.derived_path is not None
            else None
        )
        derived_parent = (
            derived_weight_store.derived_path.parent
            if derived_weight_store.derived_path is not None
            else None
        )
        for loc in collect_external_locations(model):
            if derived_loc is not None and derived_parent is not None and loc == derived_loc:
                source_dirs_map[loc] = derived_parent
            elif loc in derived_weight_store._base_dirs:
                source_dirs_map[loc] = derived_weight_store._base_dirs[loc]
            elif resolved_dir is not None:
                source_dirs_map[loc] = resolved_dir

    used_external_data = False
    saved_output_path: str | None = None
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        saved_output_path = str(out_p)
        byte_size = estimate_proto_bytes(model)
        if keep_external_data and external_data is not True:
            model_ext = model_has_external_tensors(model)
            if model_ext and (
                (resolved_dir is not None and out_p.parent.resolve() != resolved_dir.resolve())
                or any(d.resolve() != out_p.parent.resolve() for d in source_dirs_map.values())
            ):
                write_model_external_streaming(
                    model,
                    out_p,
                    source_dir=resolved_dir,
                    source_dirs=source_dirs_map or None,
                )
            else:
                onnx.save_model(model, str(out_p))
            used_external_data = model_has_external_tensors(model)
            if check_model:
                onnx.checker.check_model(str(out_p))
        else:
            use_ext = (
                external_data is True
                or (external_data is None and byte_size >= external_data_threshold_bytes)
            )
            if use_ext:
                data_path = out_p.parent / f"{out_p.name}.data"
                if keep_external_data or has_ext:
                    write_model_external_streaming(
                        model,
                        out_p,
                        source_dir=resolved_dir,
                        source_dirs=source_dirs_map or None,
                    )
                else:
                    if data_path.exists():
                        data_path.unlink()
                    onnx.save_model(
                        model,
                        str(out_p),
                        save_as_external_data=True,
                        all_tensors_to_one_file=True,
                        location=f"{out_p.name}.data",
                        size_threshold=1024,
                    )
                used_external_data = True
                if check_model:
                    onnx.checker.check_model(str(out_p))
            else:
                onnx.save_model(model, str(out_p))
                if check_model:
                    onnx.checker.check_model(model)
    elif check_model:
        if keep_external_data and model_has_external_tensors(model):
            used_external_data = True
            if (
                resolved_dir is not None
                and resolved_dir.is_dir()
                and all(d.resolve() == resolved_dir.resolve() for d in source_dirs_map.values())
            ):
                tmp_check = resolved_dir / f".markat_check_{uuid.uuid4().hex}.onnx"
                try:
                    onnx.save_model(model, str(tmp_check))
                    onnx.checker.check_model(str(tmp_check))
                finally:
                    tmp_check.unlink(missing_ok=True)
            else:
                with tempfile.TemporaryDirectory(prefix="markat_check_") as tmpdir:
                    tmp_onnx = Path(tmpdir) / "model.onnx"
                    write_model_external_streaming(
                        model,
                        tmp_onnx,
                        source_dir=resolved_dir,
                        source_dirs=source_dirs_map or None,
                    )
                    onnx.checker.check_model(str(tmp_onnx))
        elif estimate_proto_bytes(model) >= external_data_threshold_bytes:
            # Validate via streaming external-data sidecar so protobuf's 2 GiB
            # in-memory limit never blocks check_model and callers keep raw_data.
            with tempfile.TemporaryDirectory(prefix="markat_check_") as tmpdir:
                tmp_onnx = Path(tmpdir) / "model.onnx"
                write_model_external_streaming(
                    model,
                    tmp_onnx,
                    source_dir=resolved_dir,
                    source_dirs=source_dirs_map or None,
                )
                onnx.checker.check_model(str(tmp_onnx))
            used_external_data = True
        else:
            onnx.checker.check_model(model)

    mat_report = MaterializationReport(
        ponnx_version=ponnx_version,
        resolved_sites=resolved_sites,
        resolved_groups=resolved_groups,
        evaluated_recipes=evaluated_recipes,
        skipped_recipes=skipped_recipes,
        pruned_initializers=pruned_initializers,
        used_external_data=used_external_data,
        output_path=saved_output_path,
    )
    return model, mat_report
