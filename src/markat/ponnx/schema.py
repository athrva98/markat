# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Formal ``.ponnx`` wire specification, weight recipe schema, and validator.

A ``.ponnx`` artifact is a standard ONNX ``ModelProto`` (optionally backed by
an external ``.ponnx.data`` sidecar using ONNX external tensor storage) that
embeds pruned e-graph choices via ``ai.markat.choice::ChoiceSite`` nodes and
parameter derivation metadata via ``metadata_props["markat.weight_recipes"]``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.protobuf.message import DecodeError
import onnx
from onnx import AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto, helper

PONNX_DOMAIN = "ai.markat.choice"
PONNX_OPSET_VERSION = 1
PONNX_VERSION = "1.0"
CHOICE_SITE_OP = "ChoiceSite"
WEIGHT_RECIPES_PROP = "markat.weight_recipes"
PONNX_VERSION_PROP = "markat.ponnx_version"

WEIGHT_RECIPE_OPS: frozenset[str] = frozenset(
    {
        "w_ref",
        "w_cat",
        "w_scale",
        "w_bias_shift",
        "w_fold_bn",
        "w_svd_u",
        "w_svd_v",
        "w_block_diag",
        "w_reshape",
        "w_transpose",
        "w_matmul",
        "w_add",
        "w_sub",
        "w_mul",
        "w_div",
        "w_neg",
        "w_cast_fp16",
        "w_cast_bf16",
        "w_quant_int8",
        "w_quant_int8_scale",
        "w_dw_slice",
        "w_conv_pad_sum",
        "w_conv_add_identity",
    }
)

_MIN_RECIPE_INPUTS: dict[str, int] = {
    "w_ref": 1,
    "w_cat": 1,
    "w_scale": 2,
    "w_bias_shift": 2,
    "w_fold_bn": 3,
    "w_svd_u": 1,
    "w_svd_v": 1,
    "w_block_diag": 1,
    "w_reshape": 1,
    "w_transpose": 1,
    "w_matmul": 2,
    "w_add": 2,
    "w_sub": 2,
    "w_mul": 2,
    "w_div": 2,
    "w_neg": 1,
    "w_cast_fp16": 1,
    "w_cast_bf16": 1,
    "w_quant_int8": 1,
    "w_quant_int8_scale": 1,
    "w_dw_slice": 1,
    "w_conv_pad_sum": 2,
    "w_conv_add_identity": 1,
}

_EXACT_RECIPE_INPUTS: dict[str, int] = {
    "w_ref": 1,
    "w_scale": 2,
    "w_bias_shift": 2,
    "w_fold_bn": 3,
    "w_reshape": 1,
    "w_transpose": 1,
    "w_matmul": 2,
    "w_cast_fp16": 1,
    "w_cast_bf16": 1,
    "w_quant_int8": 1,
    "w_quant_int8_scale": 1,
    "w_dw_slice": 1,
    "w_conv_pad_sum": 2,
    "w_conv_add_identity": 1,
}


@dataclass(frozen=True)
class ValidationIssue:
    """A single structural or semantic violation found in a ``.ponnx`` model."""

    code: str
    message: str
    location: str = ""

    def format(self) -> str:
        """Return a human-readable single-line representation."""
        if self.location:
            return f"[{self.code}] ({self.location}) {self.message}"
        return f"[{self.code}] {self.message}"


class PonnXValidationError(ValueError):
    """Raised when ``validate_ponnx`` detects one or more schema violations."""

    def __init__(self, issues: Sequence[ValidationIssue]) -> None:
        self.issues: tuple[ValidationIssue, ...] = tuple(issues)
        summary = "; ".join(issue.format() for issue in self.issues)
        super().__init__(f".ponnx validation failed with {len(self.issues)} issue(s): {summary}")


@dataclass(frozen=True)
class ValidationReport:
    """Structured result returned by :func:`validate_ponnx`."""

    valid: bool
    ponnx_version: str
    choice_site_count: int
    weight_recipe_count: int
    external_tensor_count: int
    issues: tuple[ValidationIssue, ...] = ()


@dataclass(frozen=True)
class WeightRecipe:
    """A single derived-weight recipe entry in ``WeightRecipeTable``."""

    op: str
    inputs: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_recipe_fields(self.op, self.inputs, self.params)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this recipe to a canonical JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "op": self.op,
            "inputs": list(self.inputs),
        }
        if self.params:
            out["params"] = dict(self.params)
        return out

    @classmethod
    def from_dict(cls, data: Any) -> WeightRecipe:
        """Deserialize and validate a :class:`WeightRecipe` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("weight recipe entry must be a JSON object")
        allowed_keys = {"op", "inputs", "params"}
        unknown = set(data.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"weight recipe has unknown keys: {sorted(unknown)}")
        op = data.get("op")
        raw_inputs = data.get("inputs")
        raw_params = data.get("params", {})
        if not isinstance(op, str):
            raise ValueError("weight recipe 'op' must be a string")
        if not isinstance(raw_inputs, list) or not all(isinstance(x, str) for x in raw_inputs):
            raise ValueError("weight recipe 'inputs' must be a list of strings")
        if not isinstance(raw_params, Mapping):
            raise ValueError("weight recipe 'params' must be a JSON object")
        return cls(op=op, inputs=tuple(raw_inputs), params=dict(raw_params))


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_recipe_fields(op: str, inputs: tuple[str, ...], params: dict[str, Any]) -> None:
    if op not in WEIGHT_RECIPE_OPS:
        raise ValueError(f"unsupported weight recipe op {op!r}; expected one of {sorted(WEIGHT_RECIPE_OPS)}")
    if not inputs or any(not inp for inp in inputs):
        raise ValueError(f"weight recipe {op!r} requires non-empty input names")
    exact = _EXACT_RECIPE_INPUTS.get(op)
    if exact is not None and len(inputs) != exact:
        raise ValueError(f"weight recipe {op!r} requires exactly {exact} input(s), got {len(inputs)}")
    min_inputs = _MIN_RECIPE_INPUTS[op]
    if len(inputs) < min_inputs:
        raise ValueError(f"weight recipe {op!r} requires at least {min_inputs} input(s), got {len(inputs)}")

    if op == "w_reshape":
        shape = params.get("shape")
        if not isinstance(shape, list) or not shape or not all(_is_strict_int(d) and d >= -1 for d in shape):
            raise ValueError("w_reshape requires params['shape'] as a non-empty list of ints >= -1")
        if shape.count(-1) > 1:
            raise ValueError("w_reshape params['shape'] may contain at most one -1 dimension")
    elif op == "w_transpose":
        perm = params.get("perm")
        if perm is not None and (
            not isinstance(perm, list) or not perm or not all(_is_strict_int(d) and d >= 0 for d in perm)
        ):
            raise ValueError("w_transpose params['perm'] must be a non-empty list of non-negative ints")
    elif op == "w_cat" and "axis" in params:
        if not _is_strict_int(params["axis"]):
            raise ValueError("w_cat params['axis'] must be an integer")
    elif op in ("w_svd_u", "w_svd_v"):
        rank = params.get("rank")
        if not _is_strict_int(rank) or rank <= 0:
            raise ValueError(f"{op} requires params['rank'] as a positive integer")
    elif op in ("w_quant_int8", "w_quant_int8_scale"):
        if "axis" in params and not _is_strict_int(params["axis"]):
            raise ValueError(f"{op} params['axis'] must be an integer")
        if "qdq_safe" in params and not isinstance(params["qdq_safe"], bool):
            raise ValueError(f"{op} params['qdq_safe'] must be a bool")


@dataclass(frozen=True)
class WeightRecipeTable:
    """Canonical ``markat.weight_recipes`` table mapping tensor names to recipes."""

    recipes: dict[str, WeightRecipe] = field(default_factory=dict)
    version: str = PONNX_VERSION

    def __post_init__(self) -> None:
        if self.version != PONNX_VERSION:
            raise ValueError(f"unsupported WeightRecipeTable version {self.version!r}; expected {PONNX_VERSION!r}")
        for name, recipe in self.recipes.items():
            if not isinstance(name, str) or not name:
                raise ValueError("weight recipe target name must be a non-empty string")
            if not isinstance(recipe, WeightRecipe):
                raise ValueError(f"weight recipe for {name!r} must be a WeightRecipe instance")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a canonical JSON-compatible dictionary."""
        return {
            "version": self.version,
            "recipes": {name: self.recipes[name].to_dict() for name in sorted(self.recipes)},
        }

    def to_json(self) -> str:
        """Serialize to a deterministic canonical JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Any) -> WeightRecipeTable:
        """Deserialize and validate a :class:`WeightRecipeTable` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("weight recipe table must be a JSON object")
        allowed_keys = {"version", "recipes"}
        unknown = set(data.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"weight recipe table has unknown keys: {sorted(unknown)}")
        version = data.get("version")
        if not isinstance(version, str):
            raise ValueError("weight recipe table 'version' must be a string")
        raw_recipes = data.get("recipes")
        if not isinstance(raw_recipes, Mapping):
            raise ValueError("weight recipe table 'recipes' must be a JSON object")
        recipes: dict[str, WeightRecipe] = {}
        for target_name, entry in raw_recipes.items():
            if not isinstance(target_name, str) or not target_name:
                raise ValueError("weight recipe target name must be a non-empty string")
            recipes[target_name] = WeightRecipe.from_dict(entry)
        return cls(recipes=recipes, version=version)

    @classmethod
    def from_json(cls, raw: str) -> WeightRecipeTable:
        """Parse and validate a :class:`WeightRecipeTable` from a JSON string."""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid weight recipe JSON: {exc}") from exc
        return cls.from_dict(parsed)


def make_choice_site_node(
    site_id: str,
    choice_group_id: str,
    candidates: Sequence[GraphProto],
    candidate_meta: Sequence[Mapping[str, Any] | str],
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str = "",
) -> NodeProto:
    """Construct an ``ai.markat.choice::ChoiceSite`` ONNX node."""
    meta_strings = [
        json.dumps(dict(item), sort_keys=True, separators=(",", ":")) if isinstance(item, Mapping) else item
        for item in candidate_meta
    ]
    return helper.make_node(
        CHOICE_SITE_OP,
        inputs=list(inputs),
        outputs=list(outputs),
        name=name or site_id,
        domain=PONNX_DOMAIN,
        site_id=site_id,
        choice_group_id=choice_group_id,
        candidates=list(candidates),
        candidate_meta_json=meta_strings,
    )


def _set_metadata_prop(model: ModelProto, key: str, value: str) -> None:
    for entry in model.metadata_props:
        if entry.key == key:
            entry.value = value
            return
    entry = model.metadata_props.add()
    entry.key = key
    entry.value = value


def attach_weight_recipes(model: ModelProto, table: WeightRecipeTable) -> None:
    """Attach canonical ``markat.weight_recipes`` and version metadata to *model*."""
    _set_metadata_prop(model, PONNX_VERSION_PROP, table.version)
    _set_metadata_prop(model, WEIGHT_RECIPES_PROP, table.to_json())


def read_weight_recipes(model: ModelProto) -> WeightRecipeTable | None:
    """Read and parse ``markat.weight_recipes`` from *model*, or return ``None``."""
    for entry in model.metadata_props:
        if entry.key == WEIGHT_RECIPES_PROP:
            return WeightRecipeTable.from_json(entry.value)
    return None


@dataclass
class _ValidationState:
    issues: list[ValidationIssue] = field(default_factory=list)
    seen_site_ids: set[str] = field(default_factory=set)
    choice_site_count: int = 0
    weight_recipe_count: int = 0
    external_tensor_count: int = 0
    ponnx_version: str = PONNX_VERSION

    def add(self, code: str, message: str, location: str = "") -> None:
        self.issues.append(ValidationIssue(code=code, message=message, location=location))


def _load_model(
    proto_or_path: ModelProto | str | Path,
    base_dir: str | Path | None,
    state: _ValidationState,
) -> tuple[ModelProto | None, Path | None]:
    if isinstance(proto_or_path, ModelProto):
        resolved_dir = Path(base_dir) if base_dir is not None else None
        return proto_or_path, resolved_dir
    if isinstance(proto_or_path, (str, Path)):
        path = Path(proto_or_path)
        if not path.is_file():
            state.add("FILE_NOT_FOUND", f".ponnx file does not exist: {path}", str(path))
            return None, None
        try:
            model = onnx.load(str(path), load_external_data=False)
        except (OSError, ValueError, DecodeError) as exc:
            state.add("INVALID_PROTO", f"failed to load ONNX ModelProto: {exc}", str(path))
            return None, None
        resolved_dir = Path(base_dir) if base_dir is not None else path.parent
        return model, resolved_dir
    state.add("INVALID_INPUT", f"expected ModelProto, str, or Path; got {type(proto_or_path).__name__}")
    return None, None


def _parse_metadata_props(model: ModelProto, state: _ValidationState) -> dict[str, str]:
    props: dict[str, str] = {}
    for entry in model.metadata_props:
        if entry.key in props:
            state.add("DUPLICATE_METADATA_KEY", f"duplicate metadata_props key {entry.key!r}", "model.metadata_props")
        props[entry.key] = entry.value
    if PONNX_VERSION_PROP in props:
        state.ponnx_version = props[PONNX_VERSION_PROP]
        if props[PONNX_VERSION_PROP] != PONNX_VERSION:
            state.add(
                "UNSUPPORTED_VERSION",
                f"unsupported {PONNX_VERSION_PROP} {props[PONNX_VERSION_PROP]!r}; expected {PONNX_VERSION!r}",
                "model.metadata_props",
            )
    return props


def _collect_known_initializers(graph: GraphProto) -> set[str]:
    names = {init.name for init in graph.initializer if init.name}
    for node in graph.node:
        if node.op_type == "Constant" and node.domain in ("", "ai.onnx"):
            for out in node.output:
                if out:
                    names.add(out)
    return names


def _detect_recipe_cycles(table: WeightRecipeTable, state: _ValidationState) -> None:
    # 0 = unvisited, 1 = visiting, 2 = visited
    color: dict[str, int] = {}

    def dfs(node: str, trail: list[str]) -> None:
        color[node] = 1
        trail.append(node)
        recipe = table.recipes[node]
        for dep in recipe.inputs:
            if dep not in table.recipes:
                continue
            dep_color = color.get(dep, 0)
            if dep_color == 1:
                cycle_start = trail.index(dep)
                cycle = " -> ".join([*trail[cycle_start:], dep])
                state.add("WEIGHT_RECIPE_CYCLE", f"cyclic weight recipe dependency: {cycle}", f"weight_recipes:{node}")
            elif dep_color == 0:
                dfs(dep, trail)
        trail.pop()
        color[node] = 2

    for name in sorted(table.recipes):
        if color.get(name, 0) == 0:
            dfs(name, [])


def _validate_weight_recipes(
    model: ModelProto,
    props: dict[str, str],
    state: _ValidationState,
) -> WeightRecipeTable | None:
    if WEIGHT_RECIPES_PROP not in props:
        return None
    try:
        table = WeightRecipeTable.from_json(props[WEIGHT_RECIPES_PROP])
    except ValueError as exc:
        state.add("INVALID_WEIGHT_RECIPE_TABLE", str(exc), f"model.metadata_props[{WEIGHT_RECIPES_PROP!r}]")
        return None

    state.weight_recipe_count = len(table.recipes)
    known_inits = _collect_known_initializers(model.graph)

    for target_name in sorted(table.recipes):
        recipe = table.recipes[target_name]
        if target_name in known_inits:
            state.add(
                "DUPLICATE_WEIGHT_DEFINITION",
                f"weight recipe {target_name!r} collides with an existing initializer",
                f"weight_recipes:{target_name}",
            )
        for inp in recipe.inputs:
            if inp not in known_inits and inp not in table.recipes:
                state.add(
                    "DANGLING_WEIGHT_RECIPE",
                    f"weight recipe {target_name!r} references missing source weight {inp!r}",
                    f"weight_recipes:{target_name}",
                )

    _detect_recipe_cycles(table, state)
    return table


def _validate_external_tensor(
    tensor: TensorProto,
    base_dir: Path | None,
    location: str,
    state: _ValidationState,
) -> None:
    if tensor.data_location != TensorProto.EXTERNAL:
        return
    from markat.ponnx.external_data import (
        UnsafeExternalDataPathError,
        _resolve_external_path,
        parse_external_data_info,
    )

    state.external_tensor_count += 1
    try:
        info = parse_external_data_info(tensor)
    except UnsafeExternalDataPathError as exc:
        state.add("INVALID_EXTERNAL_DATA_PATH", str(exc), location)
        return
    except ValueError as exc:
        state.add("INVALID_EXTERNAL_DATA", str(exc), location)
        return
    if info is None:
        return
    rel_loc, offset, length = info

    if base_dir is not None:
        try:
            full_path = _resolve_external_path(base_dir, rel_loc)
        except ValueError as exc:
            state.add("INVALID_EXTERNAL_DATA_PATH", str(exc), location)
            return
        if not full_path.is_file():
            state.add(
                "MISSING_EXTERNAL_DATA_FILE",
                f"external data file not found for tensor {tensor.name!r}: {full_path}",
                location,
            )
            return
        file_size = full_path.stat().st_size
        end = offset + (length if length is not None else 0)
        if offset > file_size or end > file_size:
            state.add(
                "EXTERNAL_DATA_OUT_OF_BOUNDS",
                f"external tensor {tensor.name!r} range [{offset}, {end}) exceeds file size {file_size}",
                location,
            )


def _check_graph_dag(graph: GraphProto, graph_loc: str, state: _ValidationState) -> None:
    producers: dict[str, int] = {}
    for idx, node in enumerate(graph.node):
        for out in node.output:
            if not out:
                continue
            if out in producers:
                state.add("DUPLICATE_OUTPUT", f"tensor {out!r} produced by multiple nodes", graph_loc)
            else:
                producers[out] = idx

    # Build adjacency list: consumer -> set of producer indices
    deps: list[list[int]] = [[] for _ in graph.node]
    for idx, node in enumerate(graph.node):
        for inp in node.input:
            if inp and inp in producers:
                deps[idx].append(producers[inp])

    color = [0] * len(graph.node)

    def dfs(u: int) -> bool:
        color[u] = 1
        for v in deps[u]:
            if color[v] == 1:
                return True
            if color[v] == 0 and dfs(v):
                return True
        color[u] = 2
        return False

    for i in range(len(graph.node)):
        if color[i] == 0 and dfs(i):
            state.add("GRAPH_CYCLE", "cyclic node dependency detected in graph", graph_loc)
            break


def _compare_value_info(
    base_vi: ValueInfoProto,
    cand_vi: ValueInfoProto,
    kind: str,
    index: int,
    cand_idx: int,
    node_loc: str,
    state: _ValidationState,
) -> None:
    base_which = base_vi.type.WhichOneof("value")
    cand_which = cand_vi.type.WhichOneof("value")
    if base_which != cand_which:
        state.add(
            f"{kind}_TYPE_MISMATCH",
            f"candidate[{cand_idx}] {kind.lower()}[{index}] type kind {cand_which!r} != baseline {base_which!r}",
            node_loc,
        )
        return
    if base_which is None:
        return
    if base_which != "tensor_type":
        if cand_vi.type.SerializeToString() != base_vi.type.SerializeToString():
            state.add(
                f"{kind}_TYPE_MISMATCH",
                f"candidate[{cand_idx}] {kind.lower()}[{index}] type differs from baseline",
                node_loc,
            )
        return

    b_tensor = base_vi.type.tensor_type
    c_tensor = cand_vi.type.tensor_type
    if c_tensor.elem_type != b_tensor.elem_type:
        state.add(
            f"{kind}_TYPE_MISMATCH",
            f"candidate[{cand_idx}] {kind.lower()}[{index}] elem_type {c_tensor.elem_type} != baseline {b_tensor.elem_type}",
            node_loc,
        )
        return

    if b_tensor.HasField("shape") != c_tensor.HasField("shape"):
        state.add(
            f"{kind}_SHAPE_MISMATCH",
            f"candidate[{cand_idx}] {kind.lower()}[{index}] shape presence differs from baseline",
            node_loc,
        )
        return
    if not b_tensor.HasField("shape"):
        return

    b_dims = b_tensor.shape.dim
    c_dims = c_tensor.shape.dim
    if len(b_dims) != len(c_dims):
        state.add(
            f"{kind}_SHAPE_MISMATCH",
            f"candidate[{cand_idx}] {kind.lower()}[{index}] rank {len(c_dims)} != baseline rank {len(b_dims)}",
            node_loc,
        )
        return
    for dim_i, (bd, cd) in enumerate(zip(b_dims, c_dims)):
        b_key = (bd.WhichOneof("value"), bd.dim_value, bd.dim_param)
        c_key = (cd.WhichOneof("value"), cd.dim_value, cd.dim_param)
        if b_key != c_key:
            state.add(
                f"{kind}_SHAPE_MISMATCH",
                f"candidate[{cand_idx}] {kind.lower()}[{index}] dim[{dim_i}] differs from baseline",
                node_loc,
            )
            return


def _decode_utf8(raw: bytes, attr_name: str, node_loc: str, state: _ValidationState) -> str | None:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        state.add("MALFORMED_ATTRIBUTE", f"attribute {attr_name!r} is not valid UTF-8", node_loc)
        return None


def _validate_choice_site(
    node: NodeProto,
    node_loc: str,
    base_dir: Path | None,
    state: _ValidationState,
) -> None:
    state.choice_site_count += 1
    if node.domain != PONNX_DOMAIN:
        state.add(
            "WRONG_OP_DOMAIN",
            f"ChoiceSite node must use domain {PONNX_DOMAIN!r}, got {node.domain!r}",
            node_loc,
        )

    attrs: dict[str, AttributeProto] = {}
    for attr in node.attribute:
        if attr.name in attrs:
            state.add("DUPLICATE_ATTRIBUTE", f"duplicate attribute {attr.name!r}", node_loc)
        attrs[attr.name] = attr

    required = {
        "site_id": AttributeProto.STRING,
        "choice_group_id": AttributeProto.STRING,
        "candidates": AttributeProto.GRAPHS,
        "candidate_meta_json": AttributeProto.STRINGS,
    }
    missing = [name for name in required if name not in attrs]
    for name in missing:
        state.add("MALFORMED_ATTRIBUTE", f"missing required ChoiceSite attribute {name!r}", node_loc)
    if missing:
        return

    for name, expected_type in required.items():
        if attrs[name].type != expected_type:
            state.add(
                "MALFORMED_ATTRIBUTE",
                f"attribute {name!r} has wrong type {attrs[name].type}, expected {expected_type}",
                node_loc,
            )
            return

    site_id = _decode_utf8(attrs["site_id"].s, "site_id", node_loc, state)
    group_id = _decode_utf8(attrs["choice_group_id"].s, "choice_group_id", node_loc, state)
    if site_id is not None:
        if not site_id:
            state.add("MALFORMED_ATTRIBUTE", "attribute 'site_id' must be non-empty", node_loc)
        elif site_id in state.seen_site_ids:
            state.add("DUPLICATE_SITE_ID", f"duplicate site_id {site_id!r}", node_loc)
        else:
            state.seen_site_ids.add(site_id)
    if group_id is not None and not group_id:
        state.add("MALFORMED_ATTRIBUTE", "attribute 'choice_group_id' must be non-empty", node_loc)

    candidates = list(attrs["candidates"].graphs)
    meta_raw_list = list(attrs["candidate_meta_json"].strings)
    if not candidates:
        state.add("MISSING_BASELINE", "ChoiceSite 'candidates' must be non-empty (candidates[0] = baseline)", node_loc)
        return
    if len(candidates) < 2:
        state.add(
            "INSUFFICIENT_CANDIDATES",
            f"ChoiceSite 'candidates' must contain at least 2 graphs, got {len(candidates)}",
            node_loc,
        )
    if len(meta_raw_list) != len(candidates):
        state.add(
            "MALFORMED_ATTRIBUTE",
            f"candidate_meta_json length ({len(meta_raw_list)}) != candidates length ({len(candidates)})",
            node_loc,
        )
    for idx, raw_meta in enumerate(meta_raw_list):
        decoded = _decode_utf8(raw_meta, f"candidate_meta_json[{idx}]", node_loc, state)
        if decoded is None:
            continue
        try:
            parsed_meta = json.loads(decoded)
        except json.JSONDecodeError as exc:
            state.add("MALFORMED_ATTRIBUTE", f"candidate_meta_json[{idx}] is invalid JSON: {exc}", node_loc)
            continue
        if not isinstance(parsed_meta, dict):
            state.add("MALFORMED_ATTRIBUTE", f"candidate_meta_json[{idx}] must be a JSON object", node_loc)

    baseline = candidates[0]
    if len(baseline.input) != len(node.input):
        state.add(
            "INPUT_ARITY_MISMATCH",
            f"baseline input count ({len(baseline.input)}) != ChoiceSite node input count ({len(node.input)})",
            node_loc,
        )
    if len(baseline.output) != len(node.output):
        state.add(
            "OUTPUT_ARITY_MISMATCH",
            f"baseline output count ({len(baseline.output)}) != ChoiceSite node output count ({len(node.output)})",
            node_loc,
        )

    for cand_idx, cand in enumerate(candidates[1:], start=1):
        if len(cand.input) != len(baseline.input):
            state.add(
                "INPUT_ARITY_MISMATCH",
                f"candidate[{cand_idx}] input count ({len(cand.input)}) != baseline ({len(baseline.input)})",
                node_loc,
            )
        else:
            for inp_idx, (b_vi, c_vi) in enumerate(zip(baseline.input, cand.input)):
                _compare_value_info(b_vi, c_vi, "INPUT", inp_idx, cand_idx, node_loc, state)

        if len(cand.output) != len(baseline.output):
            state.add(
                "OUTPUT_ARITY_MISMATCH",
                f"candidate[{cand_idx}] output count ({len(cand.output)}) != baseline ({len(baseline.output)})",
                node_loc,
            )
        else:
            for out_idx, (b_vi, c_vi) in enumerate(zip(baseline.output, cand.output)):
                _compare_value_info(b_vi, c_vi, "OUTPUT", out_idx, cand_idx, node_loc, state)

    for cand_idx, cand in enumerate(candidates):
        _validate_graph(cand, f"{node_loc}.candidates[{cand_idx}]", base_dir, state)


def _validate_sparse_tensor(
    sp: Any,
    base_dir: Path | None,
    location: str,
    state: _ValidationState,
) -> None:
    _validate_external_tensor(sp.values, base_dir, f"{location}.values", state)
    _validate_external_tensor(sp.indices, base_dir, f"{location}.indices", state)


def _validate_attribute(
    attr: AttributeProto,
    attr_loc: str,
    base_dir: Path | None,
    state: _ValidationState,
) -> None:
    if attr.type == AttributeProto.TENSOR:
        _validate_external_tensor(attr.t, base_dir, attr_loc, state)
    elif attr.type == AttributeProto.TENSORS:
        for t_idx, t in enumerate(attr.tensors):
            _validate_external_tensor(t, base_dir, f"{attr_loc}[{t_idx}]", state)
    elif attr.type == AttributeProto.SPARSE_TENSOR:
        _validate_sparse_tensor(attr.sparse_tensor, base_dir, attr_loc, state)
    elif attr.type == AttributeProto.SPARSE_TENSORS:
        for s_idx, sp in enumerate(attr.sparse_tensors):
            _validate_sparse_tensor(sp, base_dir, f"{attr_loc}[{s_idx}]", state)
    elif attr.type == AttributeProto.GRAPH:
        _validate_graph(attr.g, attr_loc, base_dir, state)
    elif attr.type == AttributeProto.GRAPHS:
        for g_idx, sub_g in enumerate(attr.graphs):
            _validate_graph(sub_g, f"{attr_loc}[{g_idx}]", base_dir, state)


def _validate_node_attributes(
    node: NodeProto,
    node_loc: str,
    base_dir: Path | None,
    state: _ValidationState,
) -> None:
    for attr in node.attribute:
        _validate_attribute(attr, f"{node_loc}.{attr.name}", base_dir, state)


def _validate_graph(
    graph: GraphProto,
    graph_loc: str,
    base_dir: Path | None,
    state: _ValidationState,
) -> None:
    _check_graph_dag(graph, graph_loc, state)

    for init in graph.initializer:
        _validate_external_tensor(init, base_dir, f"{graph_loc}.initializer[{init.name!r}]", state)
    for si_idx, si in enumerate(graph.sparse_initializer):
        si_label = si.values.name or f"#{si_idx}"
        _validate_sparse_tensor(si, base_dir, f"{graph_loc}.sparse_initializer[{si_label!r}]", state)

    for idx, node in enumerate(graph.node):
        node_label = node.name or f"#{idx}"
        node_loc = f"{graph_loc}.node[{node_label}]"
        if node.domain == PONNX_DOMAIN and node.op_type != CHOICE_SITE_OP:
            state.add("UNKNOWN_CHOICE_OP", f"unknown op {node.op_type!r} in domain {PONNX_DOMAIN!r}", node_loc)
            continue
        if node.domain == PONNX_DOMAIN or node.op_type == CHOICE_SITE_OP:
            _validate_choice_site(node, node_loc, base_dir, state)
            continue

        _validate_node_attributes(node, node_loc, base_dir, state)


def _validate_opset_imports(model: ModelProto, state: _ValidationState) -> None:
    if state.choice_site_count == 0:
        return
    matched = [imp for imp in model.opset_import if imp.domain == PONNX_DOMAIN]
    if not matched:
        state.add(
            "MISSING_OPSET",
            f"model contains ChoiceSite nodes but opset_import lacks domain {PONNX_DOMAIN!r}",
            "model.opset_import",
        )
        return
    if any(imp.version != PONNX_OPSET_VERSION for imp in matched):
        state.add(
            "INVALID_OPSET",
            f"opset_import for {PONNX_DOMAIN!r} must be version {PONNX_OPSET_VERSION}",
            "model.opset_import",
        )


def validate_ponnx(
    proto_or_path: ModelProto | str | Path,
    *,
    raise_on_error: bool = True,
    base_dir: str | Path | None = None,
) -> ValidationReport:
    """Validate a ``.ponnx`` ``ModelProto`` or file path against the specification.

    Args:
        proto_or_path: An in-memory ONNX ``ModelProto`` or a path to a ``.ponnx`` file.
        raise_on_error: When ``True`` (default), raise :class:`PonnXValidationError`
            if any violation is detected. When ``False``, return a
            :class:`ValidationReport` with ``valid=False`` and populated ``issues``.
        base_dir: Optional directory used to resolve relative ``.ponnx.data``
            external tensor paths when validating an in-memory ``ModelProto``.

    Returns:
        A :class:`ValidationReport` summarizing the validated model.
    """
    state = _ValidationState()
    model, resolved_dir = _load_model(proto_or_path, base_dir, state)
    if model is not None:
        props = _parse_metadata_props(model, state)
        _validate_weight_recipes(model, props, state)
        _validate_graph(model.graph, "graph", resolved_dir, state)
        for fn_idx, fn in enumerate(model.functions):
            fn_label = fn.name or f"#{fn_idx}"
            if hasattr(fn, "attribute_proto"):
                for a_idx, attr in enumerate(fn.attribute_proto):
                    attr_label = attr.name or f"#{a_idx}"
                    _validate_attribute(
                        attr,
                        f"functions[{fn_label}].attribute_proto[{attr_label}]",
                        resolved_dir,
                        state,
                    )
            for n_idx, node in enumerate(fn.node):
                n_label = node.name or f"#{n_idx}"
                _validate_node_attributes(
                    node,
                    f"functions[{fn_label}].node[{n_label}]",
                    resolved_dir,
                    state,
                )
        _validate_opset_imports(model, state)

    report = ValidationReport(
        valid=len(state.issues) == 0,
        ponnx_version=state.ponnx_version,
        choice_site_count=state.choice_site_count,
        weight_recipe_count=state.weight_recipe_count,
        external_tensor_count=state.external_tensor_count,
        issues=tuple(state.issues),
    )
    if raise_on_error and not report.valid:
        raise PonnXValidationError(report.issues)
    return report
