# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Import an existing ONNX model into a validated ``.ponnx`` ChoiceGraph.

Enables direct ChoiceGraph precision/auto-tuning on pre-exported production
ONNX graphs (e.g. autonomous-vehicle ML planners and prediction networks)
without requiring original PyTorch model code.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import warnings

import onnx
from onnx import AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfoProto, helper
import torch

from markat.ponnx.exporter import (
    _PRECISION_UNSAFE_OPS,
    _build_whole_site_precision_candidate,
)
from markat.ponnx.external_data import (
    model_has_external_tensors,
    tensor_proto_to_torch,
    write_model_external_streaming,
)
from markat.ponnx.materializer import (
    EXTERNAL_DATA_THRESHOLD_BYTES,
    estimate_proto_bytes,
)
from markat.ponnx.schema import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PONNX_VERSION,
    ValidationReport,
    WeightRecipe,
    WeightRecipeTable,
    attach_weight_recipes,
    make_choice_site_node,
    validate_ponnx,
)

__all__ = [
    "import_onnx_to_ponnx",
]

_ONNX_TO_TORCH_DTYPE: dict[int, torch.dtype] = {
    TensorProto.FLOAT: torch.float32,
    TensorProto.FLOAT16: torch.float16,
    TensorProto.BFLOAT16: torch.bfloat16,
    TensorProto.DOUBLE: torch.float64,
    TensorProto.INT64: torch.int64,
    TensorProto.INT32: torch.int32,
    TensorProto.INT16: torch.int16,
    TensorProto.INT8: torch.int8,
    TensorProto.UINT8: torch.uint8,
    TensorProto.BOOL: torch.bool,
}


def _tensor_proto_to_torch(tp: TensorProto, base_dir: Path | None = None) -> torch.Tensor | None:
    if tp.data_type not in _ONNX_TO_TORCH_DTYPE:
        return None
    try:
        return tensor_proto_to_torch(tp, base_dir=base_dir)
    except (ValueError, OSError, RuntimeError) as exc:
        warnings.warn(
            f"Skipping initializer {tp.name!r} during ONNX import: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _collect_value_info_map(graph: GraphProto) -> dict[str, ValueInfoProto]:
    vi_map: dict[str, ValueInfoProto] = {}
    for vi in (*graph.input, *graph.value_info, *graph.output):
        if vi.name and vi.name not in vi_map:
            vi_map[vi.name] = vi
    return vi_map


def _value_info_for_tensor(
    name: str,
    vi_map: dict[str, ValueInfoProto],
    init_by_name: dict[str, TensorProto],
) -> ValueInfoProto:
    if name in vi_map:
        cp = ValueInfoProto()
        cp.CopyFrom(vi_map[name])
        return cp
    if name in init_by_name:
        init = init_by_name[name]
        return helper.make_tensor_value_info(name, init.data_type, list(init.dims))
    return helper.make_tensor_value_info(name, TensorProto.UNDEFINED, None)


def _is_standard_onnx_domain(domain: str) -> bool:
    return domain in ("", "ai.onnx", "ai.onnx.ml")


def _lower_trivial_custom_ops(graph: GraphProto) -> None:
    """Rewrite known zero-semantic custom ops to standard ONNX equivalents in place."""
    for node in graph.node:
        if node.domain == "org.tinygrad" and node.op_type == "Contiguous":
            node.domain = ""
            node.op_type = "Identity"
            del node.attribute[:]


def _partition_onnx_nodes(
    nodes: Sequence[NodeProto],
    *,
    max_chunk_nodes: int | None = None,
) -> list[list[NodeProto]]:
    """Partition topologically ordered ONNX nodes into contiguous precision-safe chunks.

    Nodes in ``_PRECISION_UNSAFE_OPS`` (control flow, existing Q/DQ) and custom
    non-standard domain ops (e.g. TensorRT plugins like ``DeformableAggregationPlugin``)
    are isolated in singleton chunks so surrounding compute stages remain eligible
    for FP16/BF16 or weight-only INT8 QDQ candidates. When *max_chunk_nodes* is
    positive, long safe spans are split into bounded stages so ChoiceGraph can
    auto-tune precision per stage instead of forcing one global decision.
    """
    chunks: list[list[NodeProto]] = []
    cur: list[NodeProto] = []
    for node in nodes:
        if node.op_type in _PRECISION_UNSAFE_OPS or not _is_standard_onnx_domain(node.domain):
            if cur:
                chunks.append(cur)
                cur = []
            chunks.append([node])
        else:
            cur.append(node)
            if max_chunk_nodes is not None and max_chunk_nodes > 0 and len(cur) >= max_chunk_nodes:
                chunks.append(cur)
                cur = []
    if cur:
        chunks.append(cur)
    return chunks


def _collect_subgraph_free_inputs(
    sub_graph: GraphProto,
    out_order: list[str],
    seen: set[str],
) -> None:
    """Recursively collect names referenced inside *sub_graph* that are bound outside it."""
    local_defs: set[str] = {vi.name for vi in sub_graph.input if vi.name}
    local_defs.update(init.name for init in sub_graph.initializer if init.name)
    for si in sub_graph.sparse_initializer:
        if si.values.name:
            local_defs.add(si.values.name)
        if si.indices.name:
            local_defs.add(si.indices.name)
    for node in sub_graph.node:
        for inp in node.input:
            if inp and inp not in local_defs and inp not in seen:
                seen.add(inp)
                out_order.append(inp)
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                nested: list[str] = []
                _collect_subgraph_free_inputs(attr.g, nested, set())
                for name in nested:
                    if name not in local_defs and name not in seen:
                        seen.add(name)
                        out_order.append(name)
            elif attr.type == AttributeProto.GRAPHS:
                for nested_g in attr.graphs:
                    nested = []
                    _collect_subgraph_free_inputs(nested_g, nested, set())
                    for name in nested:
                        if name not in local_defs and name not in seen:
                            seen.add(name)
                            out_order.append(name)
        for out in node.output:
            if out:
                local_defs.add(out)


def _build_chunk_graph(
    chunk: Sequence[NodeProto],
    *,
    site_id: str,
    vi_map: dict[str, ValueInfoProto],
    init_by_name: dict[str, TensorProto],
    outer_outputs: set[str],
    all_consumers: dict[str, int],
) -> tuple[GraphProto, list[str], list[str]]:
    internal_defs: set[str] = set()
    chunk_inputs_ordered: list[str] = []
    seen_in: set[str] = set()
    act_input_names: list[str] = []
    seen_act: set[str] = set()

    for node in chunk:
        refs = list(node.input)
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                _collect_subgraph_free_inputs(attr.g, refs, set())
            elif attr.type == AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    _collect_subgraph_free_inputs(sub_g, refs, set())
        for inp in refs:
            if not inp or inp in internal_defs:
                continue
            if inp not in seen_in:
                seen_in.add(inp)
                chunk_inputs_ordered.append(inp)
            if inp not in init_by_name and inp not in seen_act:
                seen_act.add(inp)
                act_input_names.append(inp)
        for out in node.output:
            if out:
                internal_defs.add(out)

    internal_uses: dict[str, int] = {}
    for node in chunk:
        node_refs = list(node.input)
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                _collect_subgraph_free_inputs(attr.g, node_refs, set())
            elif attr.type == AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    _collect_subgraph_free_inputs(sub_g, node_refs, set())
        for inp in dict.fromkeys(r for r in node_refs if r):
            internal_uses[inp] = internal_uses.get(inp, 0) + 1

    output_names: list[str] = []
    seen_out: set[str] = set()
    for node in chunk:
        for out in node.output:
            if not out or out in seen_out:
                continue
            ext_used = out in outer_outputs or all_consumers.get(out, 0) > internal_uses.get(out, 0)
            if ext_used:
                seen_out.add(out)
                output_names.append(out)

    # Candidate subgraphs expose only activation inputs (matching ChoiceSite.input);
    # base initializers and WeightRecipes stay in outer scope without duplication.
    graph_inputs = [_value_info_for_tensor(n, vi_map, init_by_name) for n in act_input_names]
    graph_outputs = [_value_info_for_tensor(n, vi_map, init_by_name) for n in output_names]
    graph = helper.make_graph(
        nodes=list(chunk),
        name=f"{site_id}_c0_graph",
        inputs=graph_inputs,
        outputs=graph_outputs,
        initializer=[],
    )
    return graph, act_input_names, output_names


def import_onnx_to_ponnx(
    onnx_model: ModelProto | str | Path,
    *,
    precision_choices: Sequence[str] = ("fp16",),
    output_path: str | Path | None = None,
    base_dir: str | Path | None = None,
    validate: bool = True,
    max_chunk_nodes: int | None = 64,
) -> tuple[ModelProto, ValidationReport | None]:
    """Wrap an existing ONNX model into a ``.ponnx`` ChoiceGraph with zero weight duplication.

    Initializers remain stored once in the outer ``graph.initializer``. Each
    contiguous precision-safe chunk becomes an ``ai.markat.choice::ChoiceSite``
    whose ``candidates[0]`` is the original subgraph and whose remaining
    candidates apply each requested precision mode (e.g. ``"fp16"``,
    ``"bf16"``, ``"int8_qdq"``).
    """
    resolved_base_dir: Path | None = Path(base_dir) if base_dir is not None else None
    if isinstance(onnx_model, (str, Path)):
        src_path = Path(onnx_model)
        if resolved_base_dir is None:
            resolved_base_dir = src_path.parent
        src = onnx.load(str(src_path), load_external_data=False)
    elif isinstance(onnx_model, ModelProto):
        src = ModelProto()
        src.CopyFrom(onnx_model)
    else:
        raise TypeError(f"Expected onnx.ModelProto or path, got {type(onnx_model).__name__}")

    if model_has_external_tensors(src) and resolved_base_dir is None:
        raise ValueError(
            "Model contains external tensor data; pass 'base_dir' or a file path to import_onnx_to_ponnx"
        )

    _lower_trivial_custom_ops(src.graph)
    try:
        src = onnx.shape_inference.infer_shapes(src)
    except (onnx.shape_inference.InferenceError, ValueError, RuntimeError) as exc:
        warnings.warn(
            f"ONNX shape inference failed during import; proceeding with existing type info: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )

    src_graph = src.graph
    init_by_name: dict[str, TensorProto] = {init.name: init for init in src_graph.initializer if init.name}
    sparse_init_names: set[str] = set()
    for si in src_graph.sparse_initializer:
        if si.values.name:
            sparse_init_names.add(si.values.name)
            init_by_name.setdefault(si.values.name, si.values)
        if si.indices.name:
            sparse_init_names.add(si.indices.name)
            init_by_name.setdefault(si.indices.name, si.indices)
    base_weights: dict[str, torch.Tensor] = {}
    for name, tp in init_by_name.items():
        if name in sparse_init_names:
            continue
        t = _tensor_proto_to_torch(tp, base_dir=resolved_base_dir)
        if t is not None:
            base_weights[name] = t

    vi_map = _collect_value_info_map(src_graph)
    outer_outputs = {vi.name for vi in src_graph.output if vi.name}
    all_consumers: dict[str, int] = {}
    for node in src_graph.node:
        refs = list(node.input)
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                _collect_subgraph_free_inputs(attr.g, refs, set())
            elif attr.type == AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    _collect_subgraph_free_inputs(sub_g, refs, set())
        for inp in dict.fromkeys(r for r in refs if r):
            all_consumers[inp] = all_consumers.get(inp, 0) + 1

    chunks = _partition_onnx_nodes(list(src_graph.node), max_chunk_nodes=max_chunk_nodes)
    recipe_table: dict[str, WeightRecipe] = {}
    outer_nodes: list[NodeProto] = []
    choice_site_count = 0

    for idx, chunk in enumerate(chunks):
        site_id = f"onnx_site_{idx:04d}"
        base_graph, act_input_names, output_names = _build_chunk_graph(
            chunk,
            site_id=site_id,
            vi_map=vi_map,
            init_by_name=init_by_name,
            outer_outputs=outer_outputs,
            all_consumers=all_consumers,
        )
        candidates: list[GraphProto] = [base_graph]
        candidate_meta: list[dict[str, object]] = [{"is_baseline": True, "precision": "fp32"}]

        chunk_refs: list[str] = []
        for n in chunk:
            chunk_refs.extend(n.input)
            for attr in n.attribute:
                if attr.type == AttributeProto.GRAPH:
                    _collect_subgraph_free_inputs(attr.g, chunk_refs, set())
                elif attr.type == AttributeProto.GRAPHS:
                    for sub_g in attr.graphs:
                        _collect_subgraph_free_inputs(sub_g, chunk_refs, set())
        uses_sparse_init = any(ref in sparse_init_names for ref in chunk_refs)

        if (
            output_names
            and not uses_sparse_init
            and not any(
                n.op_type in _PRECISION_UNSAFE_OPS or not _is_standard_onnx_domain(n.domain)
                for n in chunk
            )
        ):
            site_recipes: dict[str, WeightRecipe] = {}
            weight_names_set = set(init_by_name.keys())
            for prec in precision_choices:
                if prec == "fp32":
                    continue
                c_idx = len(candidates)
                cand = _build_whole_site_precision_candidate(
                    base_graph,
                    precision=prec,
                    base_weights=base_weights,
                    recipe_table=recipe_table,
                    site_recipes=site_recipes,
                    site_id=site_id,
                    cand_idx=c_idx,
                    act_input_names=act_input_names,
                    weight_names_set=weight_names_set,
                )
                if cand is not None:
                    candidates.append(cand)
                    candidate_meta.append({"is_baseline": False, "precision": prec})

        if len(candidates) >= 2:
            choice_site_count += 1
            outer_nodes.append(
                make_choice_site_node(
                    site_id=site_id,
                    choice_group_id=f"cg_{site_id}",
                    candidates=candidates,
                    candidate_meta=candidate_meta,
                    inputs=act_input_names,
                    outputs=output_names,
                )
            )
        else:
            outer_nodes.extend(chunk)

    outer_graph = helper.make_graph(
        nodes=outer_nodes,
        name=src_graph.name or "markat_imported_onnx",
        inputs=list(src_graph.input),
        outputs=list(src_graph.output),
        initializer=list(src_graph.initializer),
        value_info=list(src_graph.value_info),
        sparse_initializer=list(src_graph.sparse_initializer),
        doc_string=src_graph.doc_string,
    )

    opset_imports = list(src.opset_import)
    if not any(op.domain == "" for op in opset_imports):
        opset_imports.append(helper.make_opsetid("", 17))
    if choice_site_count > 0 and not any(op.domain == PONNX_DOMAIN for op in opset_imports):
        opset_imports.append(helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION))

    model_kwargs: dict[str, object] = {
        "producer_name": "markat",
        "producer_version": PONNX_VERSION,
        "opset_imports": opset_imports,
        "doc_string": src.doc_string,
        "functions": list(src.functions),
    }
    if src.ir_version:
        model_kwargs["ir_version"] = src.ir_version
    ponnx_model = helper.make_model(outer_graph, **model_kwargs)
    if src.metadata_props:
        ponnx_model.metadata_props.extend(src.metadata_props)
    attach_weight_recipes(ponnx_model, WeightRecipeTable(recipes=recipe_table, version=PONNX_VERSION))

    val_base_dir = resolved_base_dir
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if (
            model_has_external_tensors(ponnx_model)
            or estimate_proto_bytes(ponnx_model) >= EXTERNAL_DATA_THRESHOLD_BYTES
        ):
            write_model_external_streaming(ponnx_model, out_p, source_dir=resolved_base_dir)
            ponnx_model = onnx.load(str(out_p), load_external_data=False)
        else:
            onnx.save_model(ponnx_model, str(out_p))
        val_base_dir = out_p.parent

    report = validate_ponnx(ponnx_model, raise_on_error=True, base_dir=val_base_dir) if validate else None
    return ponnx_model, report
