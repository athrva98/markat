# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 isolated choice-group extraction and Successive Halving screener."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
import onnx
from onnx import AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto, helper, numpy_helper
import torch

from markat.benchmark.oracle import LatencyStats, RuntimeOracle, _is_ep_execution_error, compare_latencies
from markat.egraph.core import ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx.external_data import (
    DiskBackedWorkspace,
    ExternalWeightStore,
    model_has_external_tensors,
)
from markat.ponnx.schema import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    WeightRecipe,
    WeightRecipeTable,
    read_weight_recipes,
)

_ONNX_DTYPE_TO_NP: dict[int, np.dtype[Any]] = {
    TensorProto.FLOAT: np.dtype(np.float32),
    TensorProto.FLOAT16: np.dtype(np.float16),
    TensorProto.DOUBLE: np.dtype(np.float64),
    TensorProto.INT8: np.dtype(np.int8),
    TensorProto.UINT8: np.dtype(np.uint8),
    TensorProto.INT16: np.dtype(np.int16),
    TensorProto.UINT16: np.dtype(np.uint16),
    TensorProto.INT32: np.dtype(np.int32),
    TensorProto.UINT32: np.dtype(np.uint32),
    TensorProto.INT64: np.dtype(np.int64),
    TensorProto.UINT64: np.dtype(np.uint64),
    TensorProto.BOOL: np.dtype(np.bool_),
}


@dataclass(frozen=True)
class Stage1ScreeningResult:
    """Result of Stage-1 isolated choice-group screening."""

    winner_choices: dict[str, int]
    rankings: dict[str, list[int]]
    relative_latency_shares: dict[str, float]
    candidate_stats: dict[str, dict[int, LatencyStats]] = field(default_factory=dict)
    early_stopped: dict[str, dict[int, int]] = field(default_factory=dict)
    rounds_run: dict[str, int] = field(default_factory=dict)
    dropped_candidates: dict[str, dict[int, str]] = field(default_factory=dict)


def _to_torch_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    if isinstance(value, TensorProto):
        arr = np.array(numpy_helper.to_array(value), copy=True)
        return torch.from_numpy(np.ascontiguousarray(arr))
    raise TypeError(f"Unsupported weight tensor type: {type(value).__name__}")


def _to_tensor_proto(name: str, value: Any) -> TensorProto:
    if isinstance(value, TensorProto):
        copied = TensorProto()
        copied.CopyFrom(value)
        copied.name = name
        return copied
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bfloat16:
            raw = value.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
            return onnx.helper.make_tensor(
                name, TensorProto.BFLOAT16, list(value.shape), raw, raw=True
            )
        arr = value.detach().cpu().numpy()
        return numpy_helper.from_array(arr, name=name)
    if isinstance(value, np.ndarray):
        if str(value.dtype) == "bfloat16":
            arr_c = np.ascontiguousarray(value)
            raw = arr_c.view(np.uint16).tobytes()
            return onnx.helper.make_tensor(
                name, TensorProto.BFLOAT16, list(arr_c.shape), raw, raw=True
            )
        return numpy_helper.from_array(value, name=name)
    raise TypeError(f"Unsupported weight tensor type: {type(value).__name__}")


def _build_base_weight_store(
    ponnx_model: ModelProto,
    base_weights: Mapping[str, Any] | None,
) -> tuple[dict[str, torch.Tensor], dict[str, TensorProto]]:
    torch_store: dict[str, torch.Tensor] = {}
    proto_store: dict[str, TensorProto] = {}

    for init in ponnx_model.graph.initializer:
        if init.name and init.data_location != TensorProto.EXTERNAL:
            proto_store[init.name] = init
            torch_store[init.name] = _to_torch_tensor(init)

    if base_weights is not None:
        for name, value in base_weights.items():
            torch_store[name] = _to_torch_tensor(value)
            proto_store[name] = _to_tensor_proto(name, value)

    return torch_store, proto_store


def _recipe_to_enode_and_inputs(
    recipe: WeightRecipe,
    tensors: list[torch.Tensor],
) -> tuple[ENode, list[torch.Tensor]]:
    op = recipe.op
    arg_ids = tuple(range(len(tensors)))
    if op == "w_cat":
        attrs: tuple[Any, ...] = (int(recipe.params.get("axis", 0)),)
    elif op == "w_fold_bn":
        attrs = (float(recipe.params.get("eps", 1e-5)),)
    elif op in ("w_svd_u", "w_svd_v"):
        attrs = (int(recipe.params["rank"]),)
    elif op == "w_reshape":
        attrs = (tuple(int(d) for d in recipe.params["shape"]),)
    elif op == "w_transpose":
        perm = recipe.params.get("perm")
        attrs = (tuple(int(d) for d in perm),) if perm is not None else ()
    elif op in ("w_quant_int8", "w_quant_int8_scale"):
        attrs = (
            int(recipe.params.get("axis", 0)),
            bool(recipe.params.get("qdq_safe", True)),
        )
    elif op == "w_dw_slice":
        attrs = (
            int(recipe.params["m_idx"]),
            int(recipe.params["mult"]),
        )
    elif op == "w_conv_add_identity":
        attrs = (int(recipe.params["groups"]),)
    elif op == "w_scale" and "axis" in recipe.params and len(tensors) == 2:
        w, s = tensors
        axis = int(recipe.params["axis"])
        if axis < 0:
            axis += w.ndim
        if s.ndim == 1 and w.ndim > 1 and 0 <= axis < w.ndim - 1:
            shape = [1] * w.ndim
            shape[axis] = -1
            tensors = [w, s.reshape(*shape)]
        attrs = ()
    else:
        attrs = ()
    return ENode(op=op, args=arg_ids, attrs=attrs), tensors


def _materialize_weight(
    name: str,
    recipe_table: WeightRecipeTable | None,
    torch_store: dict[str, torch.Tensor],
    proto_store: dict[str, TensorProto],
    evaluator: WeightRecipeEvaluator,
    cache: dict[str, TensorProto],
    visiting: set[str],
) -> TensorProto:
    if name in cache:
        return cache[name]

    if recipe_table is not None and name in recipe_table.recipes:
        if name in visiting:
            raise ValueError(f"Cyclic weight recipe dependency detected for {name!r}")
        visiting.add(name)
        try:
            recipe = recipe_table.recipes[name]
            if recipe.op == "w_ref":
                src_name = recipe.inputs[0]
                if src_name in recipe_table.recipes:
                    src_proto = _materialize_weight(
                        src_name,
                        recipe_table,
                        torch_store,
                        proto_store,
                        evaluator,
                        cache,
                        visiting,
                    )
                    tensor = _to_torch_tensor(src_proto)
                else:
                    node = ENode(op="w_ref", args=(), attrs=(src_name,))
                    tensor = evaluator.evaluate_node(
                        node, lambda _: torch.empty(0)
                    )
            else:
                dep_tensors: list[torch.Tensor] = []
                for inp_name in recipe.inputs:
                    dep_proto = _materialize_weight(
                        inp_name,
                        recipe_table,
                        torch_store,
                        proto_store,
                        evaluator,
                        cache,
                        visiting,
                    )
                    dep_tensors.append(_to_torch_tensor(dep_proto))
                node, adjusted = _recipe_to_enode_and_inputs(recipe, dep_tensors)
                tensor = evaluator.evaluate_node(node, lambda idx: adjusted[idx])
            proto = _to_tensor_proto(name, tensor)
            cache[name] = proto
            return proto
        finally:
            visiting.remove(name)

    if name in proto_store:
        cache[name] = proto_store[name]
        return proto_store[name]

    raise KeyError(f"Unknown base weight or weight recipe: {name!r}")


def _collect_boundary_value_infos(ponnx_model: ModelProto) -> dict[str, ValueInfoProto]:
    info_map: dict[str, ValueInfoProto] = {}
    for vi in (
        list(ponnx_model.graph.input)
        + list(ponnx_model.graph.output)
        + list(ponnx_model.graph.value_info)
    ):
        if vi.name and vi.name not in info_map:
            info_map[vi.name] = vi
    return info_map


def _apply_boundary_type(
    cand_vi: ValueInfoProto,
    outer_name: str,
    boundary_infos: Mapping[str, ValueInfoProto],
) -> ValueInfoProto:
    out_vi = ValueInfoProto()
    out_vi.CopyFrom(cand_vi)
    has_type = out_vi.type.HasField("tensor_type")
    has_shape = has_type and out_vi.type.tensor_type.HasField("shape")
    if (not has_type or not has_shape) and outer_name in boundary_infos:
        outer_vi = boundary_infos[outer_name]
        if outer_vi.type.HasField("tensor_type"):
            out_vi.type.CopyFrom(outer_vi.type)
    return out_vi


def _parse_choice_site_node(node: NodeProto) -> tuple[str, list[GraphProto]]:
    attrs: dict[str, AttributeProto] = {attr.name: attr for attr in node.attribute}
    if "choice_group_id" not in attrs or "candidates" not in attrs:
        raise ValueError(
            f"ChoiceSite node {node.name!r} missing required 'choice_group_id' or 'candidates' attribute"
        )
    group_id = attrs["choice_group_id"].s.decode("utf-8")
    if not group_id:
        raise ValueError(f"ChoiceSite node {node.name!r} has empty 'choice_group_id'")
    candidates = list(attrs["candidates"].graphs)
    if not candidates:
        raise ValueError(
            f"ChoiceSite node {node.name!r} (group {group_id!r}) has no candidate graphs"
        )
    return group_id, candidates


def _standard_opset_imports(ponnx_model: ModelProto) -> list[onnx.OperatorSetIdProto]:
    opsets: list[onnx.OperatorSetIdProto] = []
    has_default_domain = False
    for imp in ponnx_model.opset_import:
        if imp.domain == PONNX_DOMAIN:
            continue
        copied = onnx.OperatorSetIdProto()
        copied.CopyFrom(imp)
        opsets.append(copied)
        if imp.domain in ("", "ai.onnx"):
            has_default_domain = True
    if not has_default_domain:
        opsets.insert(0, helper.make_opsetid("", 19))
    return opsets


def _collect_external_weight_names(cand_graph: GraphProto) -> list[str]:
    defined: set[str] = {vi.name for vi in cand_graph.input if vi.name}
    defined.update(init.name for init in cand_graph.initializer if init.name)
    for node in cand_graph.node:
        for out in node.output:
            if out:
                defined.add(out)

    needed: list[str] = []
    seen: set[str] = set()
    for node in cand_graph.node:
        for inp in node.input:
            if inp and inp not in defined and inp not in seen:
                seen.add(inp)
                needed.append(inp)
    return needed


def _combine_group_candidate_graphs(
    group_id: str,
    cand_idx: int,
    sites: Sequence[tuple[NodeProto, GraphProto]],
    boundary_infos: Mapping[str, ValueInfoProto],
    external_weight_names_per_site: Sequence[set[str]],
) -> tuple[GraphProto, list[str]]:
    if len(sites) == 1:
        choice_node, cand = sites[0]
        inputs = [
            _apply_boundary_type(
                vi,
                choice_node.input[i] if i < len(choice_node.input) else "",
                boundary_infos,
            )
            for i, vi in enumerate(cand.input)
        ]
        outputs = [
            _apply_boundary_type(
                vi,
                choice_node.output[i] if i < len(choice_node.output) else "",
                boundary_infos,
            )
            for i, vi in enumerate(cand.output)
        ]
        graph = helper.make_graph(
            list(cand.node),
            f"{group_id}_cand_{cand_idx}",
            inputs,
            outputs,
            initializer=list(cand.initializer),
        )
        return graph, _collect_external_weight_names(graph)

    combined_nodes: list[NodeProto] = []
    combined_inputs: list[ValueInfoProto] = []
    combined_outputs: list[ValueInfoProto] = []
    combined_inits: list[TensorProto] = []
    needed_external: list[str] = []
    seen_external: set[str] = set()

    for site_idx, (choice_node, cand) in enumerate(sites):
        prefix = f"s{site_idx}_"
        ext_names = external_weight_names_per_site[site_idx]
        for w_name in _collect_external_weight_names(cand):
            if w_name not in seen_external:
                seen_external.add(w_name)
                needed_external.append(w_name)

        def _rename(t_name: str, _prefix: str = prefix, _ext: set[str] = ext_names) -> str:
            if not t_name or t_name in _ext:
                return t_name
            return f"{_prefix}{t_name}"

        for i, vi in enumerate(cand.input):
            outer_name = choice_node.input[i] if i < len(choice_node.input) else ""
            patched = _apply_boundary_type(vi, outer_name, boundary_infos)
            patched.name = _rename(patched.name)
            combined_inputs.append(patched)

        for i, vi in enumerate(cand.output):
            outer_name = choice_node.output[i] if i < len(choice_node.output) else ""
            patched = _apply_boundary_type(vi, outer_name, boundary_infos)
            patched.name = _rename(patched.name)
            combined_outputs.append(patched)

        for init in cand.initializer:
            copied_init = TensorProto()
            copied_init.CopyFrom(init)
            copied_init.name = _rename(init.name)
            combined_inits.append(copied_init)

        for node in cand.node:
            copied_node = NodeProto()
            copied_node.CopyFrom(node)
            copied_node.name = f"{prefix}{node.name}" if node.name else ""
            copied_node.input[:] = [_rename(inp) for inp in node.input]
            copied_node.output[:] = [_rename(out) for out in node.output]
            combined_nodes.append(copied_node)

    graph = helper.make_graph(
        combined_nodes,
        f"{group_id}_cand_{cand_idx}",
        combined_inputs,
        combined_outputs,
        initializer=combined_inits,
    )
    return graph, needed_external


def _extract_single_group_candidates(
    group_id: str,
    sites_with_cands: Sequence[tuple[NodeProto, list[GraphProto]]],
    boundary_infos: Mapping[str, ValueInfoProto],
    opsets: list[onnx.OperatorSetIdProto],
    ir_ver: int,
    recipe_table: WeightRecipeTable | None,
    *,
    external_store: ExternalWeightStore | None = None,
    torch_store: dict[str, torch.Tensor] | None = None,
    proto_store: dict[str, TensorProto] | None = None,
    evaluator: WeightRecipeEvaluator | None = None,
    materialized_cache: dict[str, TensorProto] | None = None,
) -> list[ModelProto]:
    num_cands = len(sites_with_cands[0][1])
    for site_node, cands in sites_with_cands[1:]:
        if len(cands) != num_cands:
            raise ValueError(
                f"Choice group {group_id!r} has mismatched candidate counts: "
                f"{num_cands} vs {len(cands)} at site {site_node.name!r}"
            )

    group_models: list[ModelProto] = []
    for cand_idx in range(num_cands):
        site_pairs = [(site_node, cands[cand_idx]) for site_node, cands in sites_with_cands]
        ext_sets = [set(_collect_external_weight_names(cand)) for _, cand in site_pairs]
        cand_graph, needed_weights = _combine_group_candidate_graphs(
            group_id, cand_idx, site_pairs, boundary_infos, ext_sets
        )

        existing_init_names = {init.name for init in cand_graph.initializer}
        for w_name in needed_weights:
            if w_name in existing_init_names:
                continue
            if external_store is not None:
                if recipe_table is not None and w_name in recipe_table.recipes:
                    w_proto = external_store.evaluate_recipe_to_proto(w_name, recipe_table)
                else:
                    w_proto = external_store.get_proto(w_name)
            else:
                assert torch_store is not None
                assert proto_store is not None
                assert evaluator is not None
                assert materialized_cache is not None
                w_proto = _materialize_weight(
                    w_name,
                    recipe_table,
                    torch_store,
                    proto_store,
                    evaluator,
                    materialized_cache,
                    set(),
                )
            cand_graph.initializer.append(w_proto)
            existing_init_names.add(w_name)

        group_models.append(
            helper.make_model(cand_graph, opset_imports=opsets, ir_version=ir_ver)
        )
    return group_models


def _group_choice_sites(
    ponnx_model: ModelProto,
) -> dict[str, list[tuple[NodeProto, list[GraphProto]]]]:
    grouped_sites: dict[str, list[tuple[NodeProto, list[GraphProto]]]] = {}
    for node in ponnx_model.graph.node:
        if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN:
            group_id, cands = _parse_choice_site_node(node)
            grouped_sites.setdefault(group_id, []).append((node, cands))
    return grouped_sites


def extract_choice_group_candidates(
    ponnx_model: ModelProto,
    base_weights: Mapping[str, Any] | None = None,
    *,
    base_dir: Path | str | None = None,
    external_weight_store: ExternalWeightStore | None = None,
) -> dict[str, list[ModelProto]]:
    """Extract standalone standard ONNX ``ModelProto`` subgraphs per choice group.

    For each unique ``choice_group_id`` in *ponnx_model*, extracts its
    ``0..K-1`` candidate subgraphs using recorded boundary shapes/dtypes and
    materializing only the ``WeightRecipeTable`` entries referenced by each
    candidate.
    """
    grouped_sites = _group_choice_sites(ponnx_model)
    if not grouped_sites:
        return {}

    recipe_table = read_weight_recipes(ponnx_model)
    boundary_infos = _collect_boundary_value_infos(ponnx_model)
    opsets = _standard_opset_imports(ponnx_model)
    ir_ver = ponnx_model.ir_version if 0 < ponnx_model.ir_version <= 10 else 10

    use_external = external_weight_store is not None or model_has_external_tensors(ponnx_model)
    external_store: ExternalWeightStore | None = None
    torch_store: dict[str, torch.Tensor] | None = None
    proto_store: dict[str, TensorProto] | None = None
    evaluator: WeightRecipeEvaluator | None = None
    materialized_cache: dict[str, TensorProto] | None = None

    if use_external:
        resolved_dir = Path(base_dir) if base_dir is not None else None
        external_store = (
            external_weight_store
            if external_weight_store is not None
            else ExternalWeightStore(
                ponnx_model.graph,
                base_dir=resolved_dir,
                base_weights=base_weights,
            )
        )
    else:
        torch_store, proto_store = _build_base_weight_store(ponnx_model, base_weights)
        evaluator = WeightRecipeEvaluator(torch_store)
        materialized_cache = {}

    extracted: dict[str, list[ModelProto]] = {}
    for group_id, sites_with_cands in grouped_sites.items():
        extracted[group_id] = _extract_single_group_candidates(
            group_id,
            sites_with_cands,
            boundary_infos,
            opsets,
            ir_ver,
            recipe_table,
            external_store=external_store,
            torch_store=torch_store,
            proto_store=proto_store,
            evaluator=evaluator,
            materialized_cache=materialized_cache,
        )

    return extracted


def _synthesize_from_value_info(
    vi: ValueInfoProto,
    rng: np.random.Generator,
) -> np.ndarray[Any, Any]:
    elem_type = TensorProto.FLOAT
    shape: list[int] = [1]
    if vi.type.HasField("tensor_type"):
        tt = vi.type.tensor_type
        if tt.elem_type:
            elem_type = tt.elem_type
        if tt.HasField("shape"):
            shape = [
                int(dim.dim_value) if dim.HasField("dim_value") and dim.dim_value > 0 else 1
                for dim in tt.shape.dim
            ]
    if elem_type == TensorProto.BFLOAT16:
        try:
            import ml_dtypes
        except ImportError as exc:
            raise ValueError(
                f"Cannot synthesize bfloat16 input {vi.name!r}: ml_dtypes is required"
            ) from exc
        return rng.standard_normal(size=shape).astype(ml_dtypes.bfloat16)
    np_dtype = _ONNX_DTYPE_TO_NP.get(elem_type, np.dtype(np.float32))
    if np.issubdtype(np_dtype, np.floating):
        return rng.standard_normal(size=shape).astype(np_dtype)
    if np_dtype == np.dtype(np.bool_):
        return (rng.integers(0, 2, size=shape) == 1)
    return rng.integers(1, 4, size=shape, dtype=np_dtype)


def _materialize_spec_or_array(
    value: Any,
    rng: np.random.Generator,
) -> Any:
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], Sequence)
        and not isinstance(value[0], (str, bytes))
    ):
        raw_shape, raw_dtype = value
        shape = [int(d) if int(d) > 0 else 1 for d in raw_shape]
        np_dtype = np.dtype(raw_dtype)
        if str(np_dtype) == "bfloat16" or np.issubdtype(np_dtype, np.floating):
            return rng.standard_normal(size=shape).astype(np_dtype)
        if np_dtype == np.dtype(np.bool_):
            return (rng.integers(0, 2, size=shape) == 1)
        return rng.integers(1, 4, size=shape, dtype=np_dtype)
    return value


def _resolve_candidate_feed(
    group_id: str,
    cand_model: ModelProto,
    input_specs_or_feeds: Any,
    seed: int,
) -> Any:
    rng = np.random.default_rng(seed)
    if callable(input_specs_or_feeds):
        return input_specs_or_feeds(cand_model)
    if input_specs_or_feeds is None:
        return {
            vi.name: _synthesize_from_value_info(vi, rng)
            for vi in cand_model.graph.input
        }
    if isinstance(input_specs_or_feeds, Mapping):
        if group_id in input_specs_or_feeds:
            return _resolve_candidate_feed(
                group_id, cand_model, input_specs_or_feeds[group_id], seed
            )
        inp_names = [vi.name for vi in cand_model.graph.input]
        if all(name in input_specs_or_feeds for name in inp_names):
            return {
                name: _materialize_spec_or_array(input_specs_or_feeds[name], rng)
                for name in inp_names
            }
        if len(inp_names) == len(input_specs_or_feeds):
            return {
                name: _materialize_spec_or_array(val, rng)
                for name, val in zip(inp_names, input_specs_or_feeds.values())
            }
        raise KeyError(
            f"Input feed mapping for group {group_id!r} missing required inputs {inp_names}"
        )
    if isinstance(input_specs_or_feeds, (np.ndarray, torch.Tensor)):
        return (input_specs_or_feeds,)
    if isinstance(input_specs_or_feeds, Sequence) and not isinstance(
        input_specs_or_feeds, (str, bytes)
    ):
        return tuple(_materialize_spec_or_array(v, rng) for v in input_specs_or_feeds)
    return input_specs_or_feeds


def screen_choice_groups(
    ponnx_model: ModelProto,
    oracle: RuntimeOracle,
    input_specs_or_feeds: Any,
    *,
    base_weights: Mapping[str, Any] | None = None,
    initial_iters: int = 5,
    max_iters: int = 40,
    halving_factor: int = 2,
    warmup_iters: int = 2,
    alpha: float = 0.05,
    seed: int = 0,
    candidates_by_group: Mapping[str, Sequence[ModelProto]] | None = None,
    candidate_indices_by_group: Mapping[str, Sequence[int]] | None = None,
    warm_start_priors: Any | None = None,
    base_dir: Path | str | None = None,
    external_weight_store: ExternalWeightStore | None = None,
    disk_workspace: DiskBackedWorkspace | None = None,
    allow_unscreened_groups: bool = False,
    time_budget_s: float | None = None,
    _clock: Callable[[], float] = time.monotonic,
) -> Stage1ScreeningResult:
    """Screen each choice group in *ponnx_model* via Successive Halving.

    In each round, all active candidates are benchmarked with *oracle* for the
    current iteration budget. Any candidate whose ``ci_low_ms`` strictly
    exceeds the current leader's ``ci_high_ms`` (confirmed via
    :func:`~markat.benchmark.oracle.compare_latencies`) is early-stopped.
    Surviving candidates advance to the next halving round up to ``max_iters``.
    """
    if isinstance(initial_iters, bool) or not isinstance(initial_iters, int) or initial_iters < 1:
        raise ValueError(f"initial_iters must be an integer >= 1, got {initial_iters!r}")
    if isinstance(max_iters, bool) or not isinstance(max_iters, int) or max_iters < initial_iters:
        raise ValueError(
            f"max_iters ({max_iters!r}) must be an integer >= initial_iters ({initial_iters!r})"
        )
    if isinstance(halving_factor, bool) or not isinstance(halving_factor, int) or halving_factor < 2:
        raise ValueError(f"halving_factor must be an integer >= 2, got {halving_factor!r}")
    if isinstance(warmup_iters, bool) or not isinstance(warmup_iters, int) or warmup_iters < 0:
        raise ValueError(f"warmup_iters must be an integer >= 0, got {warmup_iters!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if time_budget_s is not None and (
        isinstance(time_budget_s, bool)
        or not isinstance(time_budget_s, (int, float))
        or not math.isfinite(float(time_budget_s))
        or float(time_budget_s) <= 0.0
    ):
        raise ValueError(
            f"time_budget_s must be a finite positive number or None, got {time_budget_s!r}"
        )
    deadline: float | None = (
        float(_clock()) + float(time_budget_s) if time_budget_s is not None else None
    )

    def _budget_expired() -> bool:
        return deadline is not None and float(_clock()) >= deadline

    streaming_disk = disk_workspace is not None and candidates_by_group is None
    if streaming_disk:
        assert disk_workspace is not None
        grouped_sites = _group_choice_sites(ponnx_model)
        if not grouped_sites:
            return Stage1ScreeningResult(
                winner_choices={},
                rankings={},
                relative_latency_shares={},
            )
        recipe_table = read_weight_recipes(ponnx_model)
        boundary_infos = _collect_boundary_value_infos(ponnx_model)
        opsets = _standard_opset_imports(ponnx_model)
        ir_ver = ponnx_model.ir_version if 0 < ponnx_model.ir_version <= 10 else 10
        ext_store = (
            external_weight_store
            if external_weight_store is not None
            else disk_workspace.create_weight_store(ponnx_model, base_weights=base_weights)
        )
        group_ids = list(grouped_sites.keys())
        resolved_candidates: Mapping[str, Sequence[ModelProto]] = {}
    else:
        resolved_candidates = (
            candidates_by_group
            if candidates_by_group is not None
            else extract_choice_group_candidates(
                ponnx_model,
                base_weights,
                base_dir=base_dir,
                external_weight_store=external_weight_store,
            )
        )
        if not resolved_candidates:
            return Stage1ScreeningResult(
                winner_choices={},
                rankings={},
                relative_latency_shares={},
            )
        group_ids = list(resolved_candidates.keys())

    winner_choices: dict[str, int] = {}
    rankings: dict[str, list[int]] = {}
    candidate_stats: dict[str, dict[int, LatencyStats]] = {}
    early_stopped: dict[str, dict[int, int]] = {}
    rounds_run: dict[str, int] = {}
    dropped_candidates: dict[str, dict[int, str]] = {}

    for group_id in group_ids:
        temp_paths: list[Path] = []
        try:
            if _budget_expired():
                if streaming_disk:
                    sites_with_cands = grouped_sites[group_id]
                    num_skip_cands = len(sites_with_cands[0][1]) if sites_with_cands else 0
                    pool_skip = (
                        list(candidate_indices_by_group[group_id])
                        if candidate_indices_by_group is not None and group_id in candidate_indices_by_group
                        else list(range(num_skip_cands))
                    )
                else:
                    pool_skip = (
                        list(candidate_indices_by_group[group_id])
                        if candidate_indices_by_group is not None and group_id in candidate_indices_by_group
                        else list(range(len(resolved_candidates[group_id])))
                    )
                warnings.warn(
                    f"Stage-1 time budget expired before screening group {group_id!r}; "
                    f"keeping unscreened candidate indices {pool_skip}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                rankings[group_id] = pool_skip
                winner_choices[group_id] = pool_skip[0] if pool_skip else 0
                candidate_stats[group_id] = {}
                early_stopped[group_id] = {}
                rounds_run[group_id] = 0
                continue
            if streaming_disk:
                assert disk_workspace is not None
                cand_models: Sequence[ModelProto] = _extract_single_group_candidates(
                    group_id,
                    grouped_sites[group_id],
                    boundary_infos,
                    opsets,
                    ir_ver,
                    recipe_table,
                    external_store=ext_store,
                )
                oracle_targets: list[ModelProto | Path] = []
                for cand_idx, cand_model in enumerate(cand_models):
                    p = disk_workspace.write_model_skeleton(
                        cand_model, label=f"s1_{group_id}_c{cand_idx}"
                    )
                    temp_paths.append(p)
                    oracle_targets.append(p)
            else:
                cand_models = resolved_candidates[group_id]
                oracle_targets = list(cand_models)

            num_cands = len(cand_models)
            if candidate_indices_by_group is not None and group_id in candidate_indices_by_group:
                raw_indices = candidate_indices_by_group[group_id]
                active: list[int] = []
                seen_idx: set[int] = set()
                for raw_idx in raw_indices:
                    idx = int(raw_idx)
                    if idx < 0 or idx >= num_cands:
                        raise ValueError(
                            f"candidate_indices_by_group[{group_id!r}] index {idx} out of range [0, {num_cands})"
                        )
                    if idx not in seen_idx:
                        seen_idx.add(idx)
                        active.append(idx)
                if not active:
                    raise ValueError(
                        f"candidate_indices_by_group[{group_id!r}] must contain at least one candidate index"
                    )
                evaluated_pool = list(active)
            else:
                active = list(range(num_cands))
                evaluated_pool = list(active)
            if len(active) <= 1:
                rankings[group_id] = list(active)
                winner_choices[group_id] = active[0] if active else 0
                candidate_stats[group_id] = {}
                early_stopped[group_id] = {}
                rounds_run[group_id] = 0
                continue
            if warm_start_priors is not None:
                prior_order = getattr(warm_start_priors, "rankings", {}).get(group_id)
                if prior_order:
                    allowed_set = set(active)
                    valid_prior = [idx for idx in prior_order if idx in allowed_set]
                    seen_prior = set(valid_prior)
                    active = valid_prior + [idx for idx in active if idx not in seen_prior]
            stats_map: dict[int, LatencyStats] = {}
            round_reached: dict[int, int] = {i: 0 for i in evaluated_pool}
            stopped_at: dict[int, int] = {}
            feeds = {
                cand_idx: _resolve_candidate_feed(
                    group_id, cand_models[cand_idx], input_specs_or_feeds, seed
                )
                for cand_idx in evaluated_pool
            }

            iters = initial_iters
            num_rounds = 0
            group_unscreened = False
            while active:
                if _budget_expired():
                    if num_rounds == 0:
                        group_unscreened = True
                    break
                num_rounds += 1
                prev_stats = dict(stats_map)
                prev_reached = dict(round_reached)
                prev_stopped = dict(stopped_at)
                prev_dropped = dict(dropped_candidates.get(group_id, {}))
                eval_order = list(active)
                if len(eval_order) > 1:
                    round_rng = np.random.default_rng(seed + num_rounds * 1009)
                    round_rng.shuffle(eval_order)
                failed_in_round: list[int] = []
                for cand_idx in eval_order:
                    try:
                        stats_map[cand_idx] = oracle.benchmark(
                            oracle_targets[cand_idx],
                            feeds[cand_idx],
                            warmup_iters=warmup_iters,
                            timed_iters=iters,
                        )
                    except Exception as exc:
                        if cand_idx == 0 and allow_unscreened_groups and _is_ep_execution_error(exc):
                            reason = f"{type(exc).__name__}: {exc}"
                            dropped_candidates[group_id] = {**prev_dropped, 0: reason}
                            warnings.warn(
                                f"Stage-1 baseline candidate 0 failed for group {group_id!r} "
                                f"on round {num_rounds} ({reason})",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            if num_rounds == 1:
                                group_unscreened = True
                                stopped_at.clear()
                                break
                            # Round >= 2: roll back aborted partial round so completed prior round stands intact.
                            stats_map = prev_stats
                            round_reached = prev_reached
                            stopped_at = prev_stopped
                            num_rounds -= 1
                            break
                        if cand_idx == 0 or not _is_ep_execution_error(exc):
                            raise
                        reason = f"{type(exc).__name__}: {exc}"
                        dropped_candidates.setdefault(group_id, {})[cand_idx] = reason
                        warnings.warn(
                            f"Stage-1 dropping candidate {cand_idx} for group {group_id!r} "
                            f"({reason})",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        failed_in_round.append(cand_idx)
                        stopped_at[cand_idx] = 0
                        continue
                    round_reached[cand_idx] = num_rounds

                if group_unscreened or (cand_idx == 0 and 0 in dropped_candidates.get(group_id, {})):
                    break

                if failed_in_round:
                    failed_set = set(failed_in_round)
                    active = [idx for idx in active if idx not in failed_set]
                    evaluated_pool = [idx for idx in evaluated_pool if idx not in failed_set]
                    for fidx in failed_in_round:
                        round_reached.pop(fidx, None)
                    if not active:
                        break

                ranked_active = sorted(
                    active,
                    key=lambda idx: (
                        stats_map[idx].mean_ms,
                        stats_map[idx].p50_ms,
                        idx,
                    ),
                )
                if len(ranked_active) == 1:
                    break

                leader = ranked_active[0]
                leader_stats = stats_map[leader]
                survivors: list[int] = [leader]
                for cand_idx in ranked_active[1:]:
                    cand_stats = stats_map[cand_idx]
                    comp = compare_latencies(
                        leader_stats, cand_stats, alpha=alpha, seed=seed
                    )
                    if cand_stats.ci_low_ms > leader_stats.ci_high_ms and comp.diff_ms > 0.0:
                        stopped_at[cand_idx] = iters
                    else:
                        survivors.append(cand_idx)

                if len(survivors) <= 1 or iters >= max_iters:
                    break

                if len(survivors) > 2:
                    keep_count = max(2, math.ceil(len(survivors) / halving_factor))
                    active = survivors[:keep_count]
                else:
                    active = survivors
                iters = min(max_iters, iters * halving_factor)

            if group_unscreened:
                rankings[group_id] = list(evaluated_pool)
                winner_choices[group_id] = 0
                candidate_stats[group_id] = {}
                early_stopped[group_id] = stopped_at
                rounds_run[group_id] = 0
            else:
                full_ranking = sorted(
                    evaluated_pool,
                    key=lambda idx: (
                        -round_reached[idx],
                        stats_map[idx].mean_ms,
                        stats_map[idx].p50_ms,
                        idx,
                    ),
                )
                rankings[group_id] = full_ranking
                winner_choices[group_id] = full_ranking[0]
                candidate_stats[group_id] = stats_map
                early_stopped[group_id] = stopped_at
                rounds_run[group_id] = num_rounds
        finally:
            if disk_workspace is not None:
                for p in temp_paths:
                    disk_workspace.remove_file(p)

    winner_means: dict[str, float] = {}
    for group_id in group_ids:
        win_stats = candidate_stats[group_id].get(winner_choices[group_id])
        winner_means[group_id] = win_stats.mean_ms if win_stats is not None else 0.0
    total_mean = sum(winner_means.values())
    if total_mean > 0.0:
        relative_latency_shares = {
            group_id: mean_ms / total_mean
            for group_id, mean_ms in winner_means.items()
        }
    else:
        equal_share = 1.0 / len(group_ids)
        relative_latency_shares = {
            group_id: equal_share for group_id in group_ids
        }

    return Stage1ScreeningResult(
        winner_choices=winner_choices,
        rankings=rankings,
        relative_latency_shares=relative_latency_shares,
        candidate_stats=candidate_stats,
        early_stopped=early_stopped,
        rounds_run=rounds_run,
        dropped_candidates=dropped_candidates,
    )
