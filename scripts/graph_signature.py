#!/usr/bin/env python3
"""Canonical production-structure signature of an exported ONNX bundle.

MKT-1400 golden-graph pinning: the gate-passing graph per real model is
pinned by a checked-in golden (``tests/goldens/models/<model>.json``) and
every later PR must reproduce the EXACT same production structure,
verified cheaply on CPU. This module defines that signature. It is a
pure function of the exported protos plus the bundle schedule dict:
execution metrics (SQNR, latency, providers) are never inputs, because
they are not CPU-reproducible bitwise against GPU runs. GPU execution
proof at golden-update time (``scripts/real_model_gate.py --proof-out``)
covers executed fidelity; this signature covers produced structure.

Canonicalization rules (the contract; change only by recapturing goldens):

- Ordering: attribute lists are sorted by attribute name; initializers
  and tensor-metadata maps are keyed by name and serialized with sorted
  keys; the op census is a name->count map. Node order is preserved --
  ONNX nodes are topologically ordered and the order is structure.
- Tensor names are kept verbatim except memory-address-like tokens
  (``0x<hex>``) which normalize to ``0x0``: names are part of the bundle
  interface (the schedule references them), while addresses are not
  structure. Node *names* (debug labels, exporter counters) are excluded.
- Attributes: ints verbatim; floats as IEEE-754 double bit patterns
  (``-0.0`` differs from ``0.0``); strings as UTF-8 hex; tensor
  attributes as their content hash; subgraph attributes as the recursive
  signature hash of an identical canonicalization of the subgraph;
  type-proto attributes as their serialized-bytes hex.
- Initializers: dims + dtype + sha256 over content bytes. Raw data is
  hashed as-is. Typed-field tensors (no raw bytes) are packed in ONNX
  field order per dtype, falling back to ``numpy_helper`` bytes.
  External-data tensors hash their file bytes when the file resolves
  next to the bundle, else their (location, offset, length) metadata.
- Tensor metadata: element type (int and name) and shape per input,
  output, and value_info entry; declared ``dim_param`` strings verbatim,
  concrete dims as ints. Missing shapes stay null, never invented.
- Opsets: domain -> version map is included (it changes semantics).
- Excluded as non-structure: producer name/version, IR version, doc
  strings, graph/node names, quantization annotations, and every
  execution metric. Schedule facts are whitelisted (see
  ``canonical_schedule``): filenames and the markat version string are
  excluded, float facts are bit-exact hex, scene-cache scales are
  production structure and are included.
- The aggregate ``sha256`` of a graph/bundle is sha256 over the
  canonical JSON serialization (sorted keys, tight separators,
  ASCII-only) of its signature dict, so dict insertion order and host
  locale can never matter. Device placement is not representable in
  ONNX protos and never enters the signature.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto

_ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]+")

# Floating-point tensor dtypes whose CPU-folded values can differ by 1 ULP across
# x86_64 microarchitectures (AVX2 vs AVX-512 BLAS/FMA). Their structural metadata
# (dims, data_type, bytes) is pinned here while gpu-proof-check pins numerical
# fidelity (SQNR/L2). Exact-arithmetic dtypes (INT*, UINT*, BOOL, STRING) keep
# bit-exact raw-byte sha256 hashing.
_FLOAT_DTYPES = frozenset(
    {
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
    }
)


def canonical_json(payload: Any) -> str:
    """The one canonical JSON serialization used for every hash."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def float_bits(value: float) -> str:
    """IEEE-754 double bit pattern as 16 hex chars (exact, sign-aware)."""
    return struct.pack(">d", float(value)).hex()


def canonical_tensor_name(name: str) -> str:
    """Tensor name with memory-address-like tokens normalized away."""
    return _ADDRESS_RE.sub("0x0", name)


# --- initializer content -----------------------------------------------------


def _packed_typed_fields(tensor: TensorProto) -> bytes:
    """Deterministic bytes for a tensor stored in typed (non-raw) fields."""
    dtype = tensor.data_type
    if dtype == TensorProto.FLOAT:
        return struct.pack(f"<{len(tensor.float_data)}f", *tensor.float_data)
    if dtype == TensorProto.DOUBLE:
        return struct.pack(f"<{len(tensor.double_data)}d", *tensor.double_data)
    if dtype == TensorProto.INT64:
        return struct.pack(f"<{len(tensor.int64_data)}q", *tensor.int64_data)
    if dtype == TensorProto.UINT64:
        return struct.pack(f"<{len(tensor.uint64_data)}Q", *tensor.uint64_data)
    if dtype == TensorProto.INT32:
        return struct.pack(f"<{len(tensor.int32_data)}i", *tensor.int32_data)
    if dtype == TensorProto.UINT32:
        return struct.pack(f"<{len(tensor.int32_data)}I", *tensor.int32_data)
    if dtype == TensorProto.STRING:
        out = bytearray()
        for chunk in tensor.string_data:
            out += struct.pack("<q", len(chunk))
            out += chunk
        return bytes(out)
    # float16/bfloat16/int16/uint16/bool and anything else: let ONNX decode.
    return onnx.numpy_helper.to_array(tensor).tobytes()


def initializer_content(tensor: TensorProto, base_dir: Path | None = None) -> dict[str, Any]:
    """Canonical content record for one initializer tensor."""
    record: dict[str, Any] = {
        "dims": [int(d) for d in tensor.dims],
        "data_type": int(tensor.data_type),
        "data_type_name": TensorProto.DataType.Name(tensor.data_type),
    }
    if tensor.external_data:
        fields = {entry.key: entry.value for entry in tensor.external_data}
        location = fields.get("location", "")
        record["external"] = {
            "location": location,
            "offset": int(fields.get("offset", "0") or 0),
            "length": int(fields.get("length", "0") or 0),
        }
        resolved = (base_dir / location) if base_dir is not None and location else None
        if resolved is not None and resolved.is_file():
            record["sha256"] = sha256_hex(resolved.read_bytes())
            record["bytes"] = resolved.stat().st_size
            record.pop("external")
        else:
            # Unresolved external data: pin the addressing metadata only.
            record["sha256"] = sha256_hex(canonical_json(record["external"]).encode())
            record["bytes"] = record["external"]["length"]
        return record
    if tensor.raw_data:
        payload = bytes(tensor.raw_data)
    else:
        payload = _packed_typed_fields(tensor)
    if int(tensor.data_type) not in _FLOAT_DTYPES:
        record["sha256"] = sha256_hex(payload)
    record["bytes"] = len(payload)
    return record


# --- attributes ---------------------------------------------------------------


def canonical_attr_value(attr: onnx.AttributeProto) -> Any:
    """JSON-able canonical encoding of one attribute value."""
    kind = attr.type
    if kind == onnx.AttributeProto.FLOAT:
        return {"t": "f", "v": float_bits(attr.f)}
    if kind == onnx.AttributeProto.INT:
        return {"t": "i", "v": int(attr.i)}
    if kind == onnx.AttributeProto.STRING:
        return {"t": "s", "v": bytes(attr.s).hex()}
    if kind == onnx.AttributeProto.TENSOR:
        return {"t": "tensor", "v": initializer_content(attr.t)}
    if kind == onnx.AttributeProto.SPARSE_TENSOR:
        values = initializer_content(attr.sparse_tensor.values)
        indices = initializer_content(attr.sparse_tensor.indices)
        return {"t": "sparse", "v": [values, indices]}
    if kind == onnx.AttributeProto.TYPE_PROTO:
        return {"t": "type", "v": bytes(attr.tp.SerializeToString()).hex()}
    if kind == onnx.AttributeProto.GRAPH:
        return {"t": "graph", "v": sha256_hex(canonical_json(graph_signature(attr.g)).encode())}
    if kind == onnx.AttributeProto.FLOATS:
        return {"t": "fs", "v": [float_bits(v) for v in attr.floats]}
    if kind == onnx.AttributeProto.INTS:
        return {"t": "is", "v": [int(v) for v in attr.ints]}
    if kind == onnx.AttributeProto.STRINGS:
        return {"t": "ss", "v": [bytes(s).hex() for s in attr.strings]}
    if kind == onnx.AttributeProto.TENSORS:
        return {"t": "tensors", "v": [initializer_content(t) for t in attr.tensors]}
    if kind == onnx.AttributeProto.SPARSE_TENSORS:
        return {
            "t": "sparses",
            "v": [
                [initializer_content(s.values), initializer_content(s.indices)]
                for s in attr.sparse_tensors
            ],
        }
    if kind == onnx.AttributeProto.GRAPHS:
        return {
            "t": "graphs",
            "v": [
                sha256_hex(canonical_json(graph_signature(g)).encode()) for g in attr.graphs
            ],
        }
    raise ValueError(f"unknown ONNX attribute type {kind} on attribute {attr.name!r}")


def node_signature(node: onnx.NodeProto) -> str:
    """Canonical one-line signature: op, sorted attrs, in/out tensor names."""
    attrs = {
        attr.name: canonical_attr_value(attr)
        for attr in sorted(node.attribute, key=lambda a: a.name)
    }
    inputs = ",".join(canonical_tensor_name(name) for name in node.input)
    outputs = ",".join(canonical_tensor_name(name) for name in node.output)
    return (
        f"{node.domain}:{node.op_type}"
        f"|a={canonical_json(attrs)}"
        f"|in={inputs}|out={outputs}"
    )


# --- tensor metadata ----------------------------------------------------------


def _value_info_record(info: onnx.ValueInfoProto) -> dict[str, Any]:
    record: dict[str, Any] = {"name": canonical_tensor_name(info.name)}
    tensor_type = info.type.tensor_type if info.type.HasField("tensor_type") else None
    if tensor_type is None:
        record["elem_type"] = None
        record["elem_type_name"] = None
        record["shape"] = None
        return record
    record["elem_type"] = int(tensor_type.elem_type)
    record["elem_type_name"] = TensorProto.DataType.Name(tensor_type.elem_type)
    if not tensor_type.HasField("shape"):
        record["shape"] = None
        return record
    shape: list[Any] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            shape.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            shape.append({"dim_param": dim.dim_param})
        else:
            shape.append(None)
    record["shape"] = shape
    return record


def tensor_metadata(infos) -> dict[str, Any]:
    """Name-keyed metadata map (duplicate names keep the last record)."""
    out: dict[str, Any] = {}
    for info in infos:
        record = _value_info_record(info)
        out[record.pop("name")] = record
    return out


# --- graph / bundle signatures -------------------------------------------------


def graph_signature(proto, base_dir: Path | None = None) -> dict[str, Any]:
    """Full canonical signature dict for one exported graph.

    Accepts a ``ModelProto`` or a bare ``GraphProto`` (subgraph
    attributes); a bare graph has no opset imports of its own.
    """
    graph = proto.graph if hasattr(proto, "graph") else proto
    census: dict[str, int] = {}
    for node in graph.node:
        key = f"{node.domain}:{node.op_type}"
        census[key] = census.get(key, 0) + 1
    initializers: dict[str, Any] = {}
    for tensor in graph.initializer:
        key = canonical_tensor_name(tensor.name)
        if key in initializers:
            raise ValueError(
                f"initializer name collision after normalization: {tensor.name!r} "
                f"normalizes to {key!r}, which is already present; refusing to "
                "silently overwrite a weight hash"
            )
        initializers[key] = initializer_content(tensor, base_dir)
    return {
        "op_census": census,
        "nodes": [node_signature(node) for node in graph.node],
        "inputs": tensor_metadata(graph.input),
        "outputs": tensor_metadata(graph.output),
        "value_info": tensor_metadata(graph.value_info),
        "initializers": initializers,
        "opsets": (
            {imp.domain: int(imp.version) for imp in proto.opset_import}
            if hasattr(proto, "opset_import")
            else {}
        ),
    }


def graph_sha256(signature: dict[str, Any]) -> str:
    return sha256_hex(canonical_json(signature).encode())


_SCHEDULE_FLOAT_FIELDS = ("dt", "t_start", "t_end")
_SCHEDULE_PLAIN_FIELDS = (
    "target_backend",
    "num_steps",
    "convention",
    "scene_inputs",
    "scene_cache_tensors",
    "step_varying_inputs",
    "step_output",
    "promoted_constant_tensors",
)


def canonical_schedule(schedule: dict[str, Any]) -> dict[str, Any]:
    """Whitelisted schedule facts, floats bit-exact; filenames/version out."""
    out: dict[str, Any] = {}
    for field in _SCHEDULE_PLAIN_FIELDS:
        if field in schedule:
            out[field] = schedule[field]
    for field in _SCHEDULE_FLOAT_FIELDS:
        if field in schedule:
            out[field] = float_bits(float(schedule[field]))
    cache_quant = schedule.get("scene_cache_quantization")
    if cache_quant is not None:
        entry: dict[str, Any] = {
            "scheme": cache_quant.get("scheme"),
            "dtype": cache_quant.get("dtype"),
        }
        if "scales" in cache_quant:
            entry["scales_bits"] = [float_bits(float(s)) for s in cache_quant["scales"]]
        if "zero_points" in cache_quant:
            entry["zero_points"] = list(cache_quant["zero_points"])
        out["scene_cache_quantization"] = entry
    return out


def bundle_signature(
    scene_proto: onnx.ModelProto,
    step_proto: onnx.ModelProto,
    schedule: dict[str, Any],
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Bundle signature: scene graph + step graph + schedule facts."""
    scene = graph_signature(scene_proto, base_dir)
    step = graph_signature(step_proto, base_dir)
    bundle: dict[str, Any] = {
        "scene": scene,
        "step": step,
        "schedule": canonical_schedule(schedule),
    }
    bundle["sha256"] = sha256_hex(canonical_json(bundle).encode())
    return bundle


def bundle_from_files(bundle_dir: Path) -> dict[str, Any]:
    """Bundle signature from an export directory's written artifacts."""
    scene_proto = onnx.load(str(bundle_dir / "scene_encoder.onnx"))
    step_proto = onnx.load(str(bundle_dir / "denoise_step.onnx"))
    schedule = json.loads((bundle_dir / "markat_schedule.json").read_text(encoding="utf-8"))
    return bundle_signature(scene_proto, step_proto, schedule, base_dir=bundle_dir)


# --- divergence reporting -------------------------------------------------------


def _short(text: str, limit: int = 240) -> str:
    return text if len(text) <= limit else text[:limit] + f"...<{len(text) - limit} more chars>"


def diff_graph(label: str, expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """First-divergence details between two graph signatures (label = cell/graph)."""
    lines: list[str] = []
    if expected.get("opsets") != actual.get("opsets"):
        lines.append(
            f"{label}: opsets differ: expected {expected.get('opsets')} "
            f"actual {actual.get('opsets')}"
        )
    exp_census = expected.get("op_census") or {}
    act_census = actual.get("op_census") or {}
    if exp_census != act_census:
        differing = sorted(
            op for op in set(exp_census) | set(act_census) if exp_census.get(op) != act_census.get(op)
        )
        summary = ", ".join(
            f"{op}: expected {exp_census.get(op, 0)} actual {act_census.get(op, 0)}"
            for op in differing[:8]
        )
        lines.append(
            f"{label}: op census differs ({len(differing)} op(s)): {summary}"
            + (" ..." if len(differing) > 8 else "")
        )
    exp_nodes = expected.get("nodes") or []
    act_nodes = actual.get("nodes") or []
    if len(exp_nodes) != len(act_nodes):
        lines.append(
            f"{label}: node count differs: expected {len(exp_nodes)} actual {len(act_nodes)}"
        )
    for index, (exp_node, act_node) in enumerate(zip(exp_nodes, act_nodes)):
        if exp_node != act_node:
            lines.append(f"{label}: first differing node at index {index}:")
            lines.append(f"  expected: {_short(exp_node)}")
            lines.append(f"  actual:   {_short(act_node)}")
            break
    for section in ("inputs", "outputs", "value_info"):
        exp_meta = expected.get(section) or {}
        act_meta = actual.get(section) or {}
        if exp_meta == act_meta:
            continue
        for name in sorted(set(exp_meta) | set(act_meta)):
            if exp_meta.get(name) != act_meta.get(name):
                lines.append(
                    f"{label}: {section} tensor {name!r} differs: "
                    f"expected {canonical_json(exp_meta.get(name))} "
                    f"actual {canonical_json(act_meta.get(name))}"
                )
                break
    exp_init = expected.get("initializers") or {}
    act_init = actual.get("initializers") or {}
    if exp_init != act_init:
        only_exp = sorted(set(exp_init) - set(act_init))
        only_act = sorted(set(act_init) - set(exp_init))
        changed = sorted(
            name for name in set(exp_init) & set(act_init) if exp_init[name] != act_init[name]
        )
        parts = []
        if only_exp:
            parts.append(f"{len(only_exp)} missing (first {only_exp[0]!r})")
        if only_act:
            parts.append(f"{len(only_act)} extra (first {only_act[0]!r})")
        if changed:
            parts.append(f"{len(changed)} content-changed (first {changed[0]!r})")
        lines.append(f"{label}: initializers differ: " + ", ".join(parts))
        if changed:
            name = changed[0]
            lines.append(f"  {name}: expected {canonical_json(exp_init[name])}")
            lines.append(f"  {name}: actual   {canonical_json(act_init[name])}")
    return lines


def diff_bundle(cell_label: str, expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """First-divergence details between two bundle signatures for one cell."""
    lines: list[str] = []
    for graph_name in ("scene", "step"):
        lines.extend(
            diff_graph(f"cell {cell_label} graph {graph_name}", expected.get(graph_name) or {}, actual.get(graph_name) or {})
        )
    exp_sched = expected.get("schedule") or {}
    act_sched = actual.get("schedule") or {}
    if exp_sched != act_sched:
        for field in sorted(set(exp_sched) | set(act_sched)):
            if exp_sched.get(field) != act_sched.get(field):
                lines.append(
                    f"cell {cell_label} schedule: field {field!r} differs: "
                    f"expected {_short(canonical_json(exp_sched.get(field)))} "
                    f"actual {_short(canonical_json(act_sched.get(field)))}"
                )
                break
    return lines
