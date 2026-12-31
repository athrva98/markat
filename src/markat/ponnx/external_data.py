# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy disk-backed external-data helpers for low-RAM ``.ponnx`` workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import hashlib
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile
from typing import Any
import uuid
import warnings

import numpy as np
from onnx import (
    AttributeProto,
    FunctionProto,
    GraphProto,
    ModelProto,
    NodeProto,
    SparseTensorProto,
    TensorProto,
    numpy_helper,
)
import torch

from markat.egraph.core import ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx.schema import WeightRecipe, WeightRecipeTable

#: Threshold (bytes) above which ``resolve_ponnx`` automatically switches to
#: disk-backed external-data execution so 135M+ models stay bounded in RAM.
DISK_BACKED_WEIGHT_THRESHOLD_BYTES = 128 * 1024 * 1024

#: Chunk size used when streaming external-data copies or SHA-256 digests.
_STREAM_CHUNK_BYTES = 4 * 1024 * 1024

#: Minimum inline tensor attribute payload (bytes) spilled to external storage.
_INLINE_SPILL_MIN_BYTES = 1024

#: Control/shape tensor dtypes kept inline when small so ORT shape inference succeeds.
_SMALL_INLINE_CONTROL_DTYPES = frozenset(
    {TensorProto.INT64, TensorProto.INT32, TensorProto.BOOL}
)


def _keep_initializer_inline(t: TensorProto) -> bool:
    """Return ``True`` for small INT64/INT32/BOOL shape/control initializers."""
    if t.data_type not in _SMALL_INLINE_CONTROL_DTYPES:
        return False
    info = parse_external_data_info(t)
    if info is not None:
        return info[2] is not None and info[2] < _INLINE_SPILL_MIN_BYTES
    return _inline_tensor_payload_bytes(t) < _INLINE_SPILL_MIN_BYTES

_TORCH_TO_ONNX_DTYPE: dict[torch.dtype, int] = {
    torch.float32: TensorProto.FLOAT,
    torch.float16: TensorProto.FLOAT16,
    torch.bfloat16: TensorProto.BFLOAT16,
    torch.float64: TensorProto.DOUBLE,
    torch.int64: TensorProto.INT64,
    torch.int32: TensorProto.INT32,
    torch.int16: TensorProto.INT16,
    torch.int8: TensorProto.INT8,
    torch.uint8: TensorProto.UINT8,
    torch.bool: TensorProto.BOOL,
}

_ONNX_TO_TORCH_DTYPE: dict[int, torch.dtype] = {
    onnx_dt: torch_dt for torch_dt, onnx_dt in _TORCH_TO_ONNX_DTYPE.items()
}


_WIN_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class UnsafeExternalDataPathError(ValueError):
    """Raised when an external tensor location attempts path traversal or escapes ``base_dir``."""


def _resolve_external_path(base_dir: Path, location: str) -> Path:
    """Resolve *location* beneath *base_dir* and reject symlink/path escapes."""
    resolved_base = base_dir.resolve()
    candidate = (base_dir / location).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise UnsafeExternalDataPathError(
            f"External tensor location {location!r} escapes base directory {resolved_base}"
        ) from exc
    return candidate


def parse_external_data_info(tensor: TensorProto) -> tuple[str, int, int | None] | None:
    """Return ``(location, offset, length)`` for an external ``TensorProto``, or ``None``.

    Raises:
        ValueError: If the external-data metadata is missing ``location``, uses
            an unsafe absolute/drive-relative/traversal path, or contains invalid
            offsets/lengths.
    """
    if tensor.data_location != TensorProto.EXTERNAL:
        return None
    kv = {entry.key: entry.value for entry in tensor.external_data}
    location = kv.get("location", "")
    if not location:
        raise ValueError(f"External tensor {tensor.name!r} is missing 'location'")
    rel_path = Path(location)
    win_path = PureWindowsPath(location)
    if (
        location.startswith(("/", "\\"))
        or bool(_WIN_DRIVE_PREFIX_RE.match(location))
        or bool(win_path.drive)
        or rel_path.is_absolute()
        or ".." in rel_path.parts
        or ".." in win_path.parts
    ):
        raise UnsafeExternalDataPathError(
            f"External tensor {tensor.name!r} has unsafe location {location!r}"
        )
    offset = 0
    if "offset" in kv:
        try:
            offset = int(kv["offset"])
        except ValueError as exc:
            raise ValueError(
                f"External tensor {tensor.name!r} has non-integer offset {kv['offset']!r}"
            ) from exc
        if offset < 0:
            raise ValueError(f"External tensor {tensor.name!r} has negative offset {offset}")
    length: int | None = None
    if "length" in kv:
        try:
            length = int(kv["length"])
        except ValueError as exc:
            raise ValueError(
                f"External tensor {tensor.name!r} has non-integer length {kv['length']!r}"
            ) from exc
        if length < 0:
            raise ValueError(f"External tensor {tensor.name!r} has negative length {length}")
    return location, offset, length


def make_external_tensor_proto(
    name: str,
    data_type: int,
    dims: Sequence[int],
    location: str,
    offset: int,
    length: int,
) -> TensorProto:
    """Construct a lightweight ``TensorProto.EXTERNAL`` descriptor with zero payload bytes."""
    tp = TensorProto()
    tp.name = name
    tp.data_type = int(data_type)
    tp.dims.extend(int(d) for d in dims)
    tp.data_location = TensorProto.EXTERNAL
    for key, val in (
        ("location", location),
        ("offset", str(offset)),
        ("length", str(length)),
    ):
        entry = tp.external_data.add()
        entry.key = key
        entry.value = val
    return tp


def torch_tensor_to_raw_bytes(tensor: torch.Tensor) -> tuple[int, tuple[int, ...], bytes]:
    """Serialize a single ``torch.Tensor`` into ``(onnx_dtype, dims, raw_bytes)``."""
    cpu_t = tensor.detach().cpu().contiguous()
    dims = tuple(int(d) for d in cpu_t.shape)
    if cpu_t.dtype == torch.bfloat16:
        return TensorProto.BFLOAT16, dims, cpu_t.view(torch.uint16).numpy().tobytes()
    onnx_dtype = _TORCH_TO_ONNX_DTYPE.get(cpu_t.dtype)
    if onnx_dtype is None:
        raise ValueError(f"Unsupported torch dtype for external tensor export: {cpu_t.dtype}")
    return onnx_dtype, dims, np.ascontiguousarray(cpu_t.numpy()).tobytes()


def torch_tensor_to_proto(name: str, tensor: torch.Tensor) -> TensorProto:
    """Convert a ``torch.Tensor`` to an inline ``TensorProto`` (preserving ``bfloat16``)."""
    cpu_t = tensor.detach().cpu().contiguous()
    if cpu_t.dtype == torch.bfloat16:
        raw = cpu_t.view(torch.uint16).numpy().tobytes()
        tp = TensorProto()
        tp.name = name
        tp.data_type = TensorProto.BFLOAT16
        tp.dims.extend(int(d) for d in cpu_t.shape)
        tp.raw_data = raw
        return tp
    return numpy_helper.from_array(np.ascontiguousarray(cpu_t.numpy()), name=name)


def tensor_proto_to_torch(tp: TensorProto, base_dir: Path | None = None) -> torch.Tensor:
    """Decode an inline or disk-backed external ``TensorProto`` into a ``torch.Tensor``.

    External slices are read via ``seek`` + ``bytearray`` + ``readinto`` so no
    persistent file lock is held on Windows and no redundant tensor copy is kept
    beyond the returned tensor itself.
    """
    info = parse_external_data_info(tp)
    if info is not None:
        if base_dir is None:
            raise ValueError(
                f"Cannot read external tensor {tp.name!r} without a base_dir"
            )
        location, offset, length = info
        full_path = _resolve_external_path(base_dir, location)
        torch_dtype = _ONNX_TO_TORCH_DTYPE.get(tp.data_type)
        if torch_dtype is None:
            raise ValueError(
                f"Unsupported ONNX data_type {tp.data_type} for external tensor {tp.name!r}"
            )
        dims = tuple(int(d) for d in tp.dims)
        with full_path.open("rb") as handle:
            handle.seek(offset)
            if length is None:
                raw_bytes = handle.read()
                buf = bytearray(raw_bytes)
            else:
                buf = bytearray(length)
                view = memoryview(buf)
                read_total = 0
                while read_total < length:
                    n = handle.readinto(view[read_total:])
                    if n == 0:
                        raise ValueError(
                            f"External tensor {tp.name!r} truncated in {full_path}: "
                            f"expected {length} bytes at offset {offset}, got {read_total}"
                        )
                    read_total += n
        if len(buf) == 0:
            return torch.empty(dims, dtype=torch_dtype)
        return torch.frombuffer(buf, dtype=torch_dtype).reshape(dims)

    if tp.data_type == TensorProto.BFLOAT16:
        raw = bytes(tp.raw_data)
        if raw:
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone()
        elif tp.int32_data:
            bits = np.asarray(tp.int32_data, dtype=np.uint16).copy()
            t = torch.from_numpy(bits).view(torch.bfloat16)
        else:
            t = torch.from_numpy(
                np.array(numpy_helper.to_array(tp), dtype=np.float32, copy=True)
            ).to(torch.bfloat16)
        return t.reshape(tuple(int(d) for d in tp.dims))
    return torch.from_numpy(np.array(numpy_helper.to_array(tp), copy=True))


def write_torch_weights_external(
    weights: Mapping[str, torch.Tensor],
    ext_path: Path,
) -> list[TensorProto]:
    """Stream *weights* one tensor at a time to *ext_path* and return descriptors."""
    ext_path.parent.mkdir(parents=True, exist_ok=True)
    descriptors: list[TensorProto] = []
    offset = 0
    with ext_path.open("wb") as handle:
        for name in sorted(weights):
            onnx_dtype, dims, raw = torch_tensor_to_raw_bytes(weights[name])
            handle.write(raw)
            length = len(raw)
            descriptors.append(
                make_external_tensor_proto(
                    name=name,
                    data_type=onnx_dtype,
                    dims=dims,
                    location=ext_path.name,
                    offset=offset,
                    length=length,
                )
            )
            offset += length
    return descriptors


def _inline_tensor_payload_bytes(t: TensorProto) -> int:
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


def _should_spill_inline_tensor(t: TensorProto) -> bool:
    return (
        t.data_location == TensorProto.EXTERNAL
        or _inline_tensor_payload_bytes(t) >= _INLINE_SPILL_MIN_BYTES
    )


def _tensor_proto_raw_bytes(tp: TensorProto) -> bytes:
    if tp.HasField("raw_data"):
        return bytes(tp.raw_data)
    return np.ascontiguousarray(numpy_helper.to_array(tp)).tobytes()


def stream_external_tensor_to_hash(
    hasher: Any,
    tp: TensorProto,
    base_dir: Path,
) -> bool:
    """Update *hasher* with external tensor payload bytes in chunks.

    Returns ``True`` if the sidecar file was read and hashed, ``False`` if the
    metadata was absent or the file does not exist under *base_dir*.
    """
    info = parse_external_data_info(tp)
    if info is None:
        return False
    location, offset, length = info
    full_path = _resolve_external_path(base_dir, location)
    if not full_path.is_file():
        return False
    with full_path.open("rb") as handle:
        handle.seek(offset)
        remaining = length
        while True:
            read_size = _STREAM_CHUNK_BYTES if remaining is None else min(_STREAM_CHUNK_BYTES, remaining)
            if read_size == 0:
                break
            chunk = handle.read(read_size)
            if not chunk:
                break
            hasher.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return True


def model_has_external_tensors(model_or_graph: ModelProto | GraphProto) -> bool:
    """Return ``True`` if any initializer, sparse initializer, function, or nested attribute uses external storage."""

    def _tensor_ext(t: TensorProto) -> bool:
        return t.data_location == TensorProto.EXTERNAL

    def _sparse_ext(sp: Any) -> bool:
        return _tensor_ext(sp.values) or _tensor_ext(sp.indices)

    def _attr_ext(attr: AttributeProto) -> bool:
        if attr.type == AttributeProto.TENSOR and _tensor_ext(attr.t):
            return True
        if attr.type == AttributeProto.TENSORS and any(_tensor_ext(t) for t in attr.tensors):
            return True
        if attr.type == AttributeProto.SPARSE_TENSOR and _sparse_ext(attr.sparse_tensor):
            return True
        if attr.type == AttributeProto.SPARSE_TENSORS and any(
            _sparse_ext(sp) for sp in attr.sparse_tensors
        ):
            return True
        if attr.type == AttributeProto.GRAPH and model_has_external_tensors(attr.g):
            return True
        if attr.type == AttributeProto.GRAPHS and any(
            model_has_external_tensors(sub_g) for sub_g in attr.graphs
        ):
            return True
        return False

    def _node_ext(node: Any) -> bool:
        return any(_attr_ext(attr) for attr in node.attribute)

    if isinstance(model_or_graph, ModelProto):
        for fn in model_or_graph.functions:
            if hasattr(fn, "attribute_proto") and any(_attr_ext(a) for a in fn.attribute_proto):
                return True
            if any(_node_ext(n) for n in fn.node):
                return True
        graph = model_or_graph.graph
    else:
        graph = model_or_graph
    if any(_tensor_ext(init) for init in graph.initializer):
        return True
    if any(_sparse_ext(si) for si in graph.sparse_initializer):
        return True
    return any(_node_ext(node) for node in graph.node)


def collect_external_locations(graph_or_model: GraphProto | ModelProto) -> list[str]:
    """Return sorted unique relative external-data filenames referenced by *graph_or_model*."""
    locations: set[str] = set()

    def _visit_tensor(t: TensorProto) -> None:
        info = parse_external_data_info(t)
        if info is not None:
            locations.add(info[0])

    def _visit_sparse(sp: Any) -> None:
        _visit_tensor(sp.values)
        _visit_tensor(sp.indices)

    def _visit_attr(attr: AttributeProto) -> None:
        if attr.type == AttributeProto.TENSOR:
            _visit_tensor(attr.t)
        elif attr.type == AttributeProto.TENSORS:
            for sub_t in attr.tensors:
                _visit_tensor(sub_t)
        elif attr.type == AttributeProto.SPARSE_TENSOR:
            _visit_sparse(attr.sparse_tensor)
        elif attr.type == AttributeProto.SPARSE_TENSORS:
            for sp in attr.sparse_tensors:
                _visit_sparse(sp)
        elif attr.type == AttributeProto.GRAPH:
            _visit_graph(attr.g)
        elif attr.type == AttributeProto.GRAPHS:
            for sub_g in attr.graphs:
                _visit_graph(sub_g)

    def _visit_node(node: Any) -> None:
        for attr in node.attribute:
            _visit_attr(attr)

    def _visit_graph(g: GraphProto) -> None:
        for init in g.initializer:
            _visit_tensor(init)
        for si in g.sparse_initializer:
            _visit_sparse(si)
        for node in g.node:
            _visit_node(node)

    if isinstance(graph_or_model, ModelProto):
        _visit_graph(graph_or_model.graph)
        for fn in graph_or_model.functions:
            if hasattr(fn, "attribute_proto"):
                for attr in fn.attribute_proto:
                    _visit_attr(attr)
            for node in fn.node:
                _visit_node(node)
    else:
        _visit_graph(graph_or_model)
    return sorted(locations)


def validate_external_locations(
    model_or_graph: ModelProto | GraphProto,
    base_dir: Path,
) -> list[str]:
    """Validate every external tensor descriptor under *base_dir* and reject path escapes."""
    locations = collect_external_locations(model_or_graph)
    for loc in locations:
        _resolve_external_path(base_dir, loc)
    return locations


def model_total_weight_bytes(model: ModelProto, base_dir: Path | None = None) -> int:
    """Estimate total inline + external tensor payload bytes without loading external data."""

    def _tensor_bytes(t: TensorProto) -> int:
        info = parse_external_data_info(t)
        if info is not None:
            location, offset, length = info
            if length is not None:
                return length
            if base_dir is not None:
                full = _resolve_external_path(base_dir, location)
                if full.is_file():
                    return max(0, full.stat().st_size - offset)
            return 0
        return _inline_tensor_payload_bytes(t)

    def _sparse_bytes(sp: Any) -> int:
        return _tensor_bytes(sp.values) + _tensor_bytes(sp.indices)

    def _attr_bytes(attr: AttributeProto) -> int:
        if attr.type == AttributeProto.TENSOR:
            return _tensor_bytes(attr.t)
        if attr.type == AttributeProto.TENSORS:
            return sum(_tensor_bytes(sub_t) for sub_t in attr.tensors)
        if attr.type == AttributeProto.SPARSE_TENSOR:
            return _sparse_bytes(attr.sparse_tensor)
        if attr.type == AttributeProto.SPARSE_TENSORS:
            return sum(_sparse_bytes(sp) for sp in attr.sparse_tensors)
        if attr.type == AttributeProto.GRAPH:
            return _graph_bytes(attr.g)
        if attr.type == AttributeProto.GRAPHS:
            return sum(_graph_bytes(sub_g) for sub_g in attr.graphs)
        return 0

    def _node_bytes(node: Any) -> int:
        return sum(_attr_bytes(attr) for attr in node.attribute)

    def _graph_bytes(g: GraphProto) -> int:
        total = sum(_tensor_bytes(init) for init in g.initializer)
        for si in g.sparse_initializer:
            total += _sparse_bytes(si)
        for node in g.node:
            total += _node_bytes(node)
        return total

    total = _graph_bytes(model.graph)
    for fn in model.functions:
        if hasattr(fn, "attribute_proto"):
            total += sum(_attr_bytes(attr) for attr in fn.attribute_proto)
        for node in fn.node:
            total += _node_bytes(node)
    return total


def write_model_external_streaming(
    model: ModelProto,
    output_path: Path,
    *,
    source_dir: Path | None = None,
    source_dirs: Mapping[str, Path] | None = None,
) -> Path:
    """Save *model* to *output_path* with one self-contained ``.data`` sidecar.

    Streams every initializer, sparse initializer, ``Constant`` tensor attribute,
    and nested subgraph initializer one tensor at a time (copying external slices
    in 4 MiB chunks directly between files) so multi-GB models are never
    duplicated in RAM.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_name = f"{output_path.name}.data"
    data_path = output_path.parent / data_name
    tmp_data_path = output_path.parent / f".{data_name}.{uuid.uuid4().hex}.tmp"

    out_proto = ModelProto()
    for field_name in (
        "ir_version",
        "producer_name",
        "producer_version",
        "domain",
        "model_version",
        "doc_string",
    ):
        if model.HasField(field_name):
            setattr(out_proto, field_name, getattr(model, field_name))
    out_proto.opset_import.extend(model.opset_import)
    out_proto.metadata_props.extend(model.metadata_props)
    if hasattr(model, "training_info") and model.training_info:
        out_proto.training_info.extend(model.training_info)
    if hasattr(model, "configuration") and model.configuration:
        out_proto.configuration.extend(model.configuration)
    out_proto.functions.extend(model.functions)
    out_proto.graph.CopyFrom(model.graph)

    offset = 0

    def _stream_tensor(tensor: TensorProto, out_f: Any) -> TensorProto:
        nonlocal offset
        info = parse_external_data_info(tensor)
        if info is not None:
            src_loc, src_off, src_len = info
            loc_base = (
                source_dirs.get(src_loc, source_dir)
                if source_dirs is not None
                else source_dir
            )
            if loc_base is None:
                raise ValueError(
                    f"Cannot stream external tensor {tensor.name!r} without source_dir"
                )
            src_path = _resolve_external_path(loc_base, src_loc)
            written = 0
            with src_path.open("rb") as src_f:
                src_f.seek(src_off)
                remaining = src_len
                while True:
                    to_read = (
                        _STREAM_CHUNK_BYTES
                        if remaining is None
                        else min(_STREAM_CHUNK_BYTES, remaining)
                    )
                    if to_read == 0:
                        break
                    chunk = src_f.read(to_read)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    written += len(chunk)
                    if remaining is not None:
                        remaining -= len(chunk)
            desc = make_external_tensor_proto(
                name=tensor.name,
                data_type=tensor.data_type,
                dims=list(tensor.dims),
                location=data_name,
                offset=offset,
                length=written,
            )
            offset += written
            return desc
        raw = _tensor_proto_raw_bytes(tensor)
        out_f.write(raw)
        length = len(raw)
        desc = make_external_tensor_proto(
            name=tensor.name,
            data_type=tensor.data_type,
            dims=list(tensor.dims),
            location=data_name,
            offset=offset,
            length=length,
        )
        offset += length
        return desc

    def _rewrite_sparse(sp: Any, out_f: Any) -> None:
        if _should_spill_inline_tensor(sp.values):
            sp.values.CopyFrom(_stream_tensor(sp.values, out_f))
        if _should_spill_inline_tensor(sp.indices):
            sp.indices.CopyFrom(_stream_tensor(sp.indices, out_f))

    def _rewrite_attr(attr: AttributeProto, out_f: Any) -> None:
        if attr.type == AttributeProto.TENSOR and _should_spill_inline_tensor(attr.t):
            attr.t.CopyFrom(_stream_tensor(attr.t, out_f))
        elif attr.type == AttributeProto.TENSORS:
            for idx, sub_t in enumerate(attr.tensors):
                if _should_spill_inline_tensor(sub_t):
                    attr.tensors[idx].CopyFrom(_stream_tensor(sub_t, out_f))
        elif attr.type == AttributeProto.SPARSE_TENSOR:
            _rewrite_sparse(attr.sparse_tensor, out_f)
        elif attr.type == AttributeProto.SPARSE_TENSORS:
            for sp in attr.sparse_tensors:
                _rewrite_sparse(sp, out_f)
        elif attr.type == AttributeProto.GRAPH:
            _rewrite_graph(attr.g, out_f)
        elif attr.type == AttributeProto.GRAPHS:
            for sub_g in attr.graphs:
                _rewrite_graph(sub_g, out_f)

    def _rewrite_node(node: Any, out_f: Any) -> None:
        for attr in node.attribute:
            _rewrite_attr(attr, out_f)

    def _read_external_inline(tensor: TensorProto) -> TensorProto:
        info = parse_external_data_info(tensor)
        if info is None:
            cp = TensorProto()
            cp.CopyFrom(tensor)
            return cp
        src_loc, src_off, src_len = info
        loc_base = (
            source_dirs.get(src_loc, source_dir)
            if source_dirs is not None
            else source_dir
        )
        if loc_base is None:
            raise ValueError(
                f"Cannot inline external tensor {tensor.name!r} without source_dir"
            )
        src_path = _resolve_external_path(loc_base, src_loc)
        with src_path.open("rb") as src_f:
            src_f.seek(src_off)
            raw = src_f.read() if src_len is None else src_f.read(src_len)
        if src_len is not None and len(raw) != src_len:
            raise ValueError(
                f"Short read for external tensor {tensor.name!r} from {src_path}: "
                f"expected {src_len} bytes at offset {src_off}, got {len(raw)}"
            )
        inline_tp = TensorProto()
        inline_tp.name = tensor.name
        inline_tp.data_type = tensor.data_type
        inline_tp.dims.extend(list(tensor.dims))
        inline_tp.raw_data = raw
        return inline_tp

    def _rewrite_graph(g: GraphProto, out_f: Any) -> None:
        new_inits = [
            _read_external_inline(init)
            if _keep_initializer_inline(init)
            else _stream_tensor(init, out_f)
            for init in g.initializer
        ]
        del g.initializer[:]
        g.initializer.extend(new_inits)
        for si in g.sparse_initializer:
            if si.values.data_location == TensorProto.EXTERNAL or _inline_tensor_payload_bytes(si.values) > 0:
                si.values.CopyFrom(_stream_tensor(si.values, out_f))
            if si.indices.data_location == TensorProto.EXTERNAL or _inline_tensor_payload_bytes(si.indices) > 0:
                si.indices.CopyFrom(_stream_tensor(si.indices, out_f))
        for node in g.node:
            _rewrite_node(node, out_f)

    try:
        with tmp_data_path.open("wb") as out_f:
            _rewrite_graph(out_proto.graph, out_f)
            for fn in out_proto.functions:
                if hasattr(fn, "attribute_proto"):
                    for attr in fn.attribute_proto:
                        _rewrite_attr(attr, out_f)
                for node in fn.node:
                    _rewrite_node(node, out_f)
        tmp_data_path.replace(data_path)
    except Exception:
        tmp_data_path.unlink(missing_ok=True)
        raise

    import onnx

    onnx.save_model(out_proto, str(output_path))
    return data_path


class ExternalWeightStore:
    """Lazy, low-RAM base-weight and derived-recipe store backed by disk sidecars.

    Base weights remain as lightweight ``TensorProto.EXTERNAL`` descriptors when
    already stored on disk. Derived recipe weights are evaluated on demand,
    appended once to ``derived_path`` (when provided), and cached solely as
    descriptors so full FP32/FP16 weight sets never reside together in RAM.
    """

    def __init__(
        self,
        graph: GraphProto,
        *,
        base_dir: Path | None = None,
        base_dirs: Mapping[str, Path] | None = None,
        base_weights: Mapping[str, Any] | None = None,
        derived_path: Path | None = None,
    ) -> None:
        self.base_dir = base_dir
        self._base_dirs: dict[str, Path] = dict(base_dirs) if base_dirs is not None else {}
        self.derived_path = derived_path
        self._derived_offset = (
            derived_path.stat().st_size if derived_path is not None and derived_path.is_file() else 0
        )
        self._proto_store: dict[str, TensorProto] = {}
        self._torch_overrides: dict[str, torch.Tensor] = {}
        self._derived_protos: dict[str, TensorProto] = {}
        self._derived_names: set[str] = set()
        self._evaluator = WeightRecipeEvaluator({})

        for init in graph.initializer:
            if init.name:
                self._proto_store[init.name] = init
        for node in graph.node:
            if node.op_type == "Constant" and node.domain in ("", "ai.onnx") and node.output:
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == AttributeProto.TENSOR:
                        self._proto_store.setdefault(node.output[0], attr.t)
                        break

        if base_weights is not None:
            for name, value in base_weights.items():
                if isinstance(value, torch.Tensor):
                    self._torch_overrides[name] = value
                    self._proto_store[name] = torch_tensor_to_proto(name, value)
                elif isinstance(value, np.ndarray):
                    t = torch.from_numpy(np.ascontiguousarray(value))
                    self._torch_overrides[name] = t
                    self._proto_store[name] = numpy_helper.from_array(value, name=name)
                elif isinstance(value, TensorProto):
                    copied = TensorProto()
                    copied.CopyFrom(value)
                    copied.name = name
                    self._proto_store[name] = copied
                    self._torch_overrides[name] = tensor_proto_to_torch(copied, base_dir=base_dir)
                else:
                    raise TypeError(f"Unsupported weight tensor type: {type(value).__name__}")

    @property
    def derived_location(self) -> str | None:
        """Relative filename of the append-only derived sidecar, if configured."""
        return self.derived_path.name if self.derived_path is not None else None

    def has(self, name: str) -> bool:
        """Return ``True`` if *name* is known as a base weight or cached derived tensor."""
        return name in self._derived_protos or name in self._proto_store

    def is_derived(self, name: str) -> bool:
        """Return ``True`` if *name* was persisted via :meth:`store_derived`."""
        return name in self._derived_names

    def get_proto(self, name: str) -> TensorProto:
        """Return the ``TensorProto`` (lightweight descriptor when external) for *name*."""
        if name in self._derived_protos:
            return self._derived_protos[name]
        if name in self._proto_store:
            return self._proto_store[name]
        raise KeyError(f"Unknown base weight or derived tensor: {name!r}")

    def _base_dir_for_proto(self, tp: TensorProto) -> Path | None:
        if self._base_dirs:
            info = parse_external_data_info(tp)
            if info is not None and info[0] in self._base_dirs:
                return self._base_dirs[info[0]]
        return self.base_dir

    def get_torch(self, name: str) -> torch.Tensor:
        """Load *name* as a ``torch.Tensor`` on demand without caching full-model copies."""
        if name in self._derived_protos:
            derived_dir = self.derived_path.parent if self.derived_path is not None else self.base_dir
            return tensor_proto_to_torch(self._derived_protos[name], base_dir=derived_dir)
        if name in self._torch_overrides:
            return self._torch_overrides[name]
        if name in self._proto_store:
            proto = self._proto_store[name]
            return tensor_proto_to_torch(proto, base_dir=self._base_dir_for_proto(proto))
        raise KeyError(f"Unknown base weight or derived tensor: {name!r}")

    def store_derived(self, name: str, tensor: torch.Tensor) -> TensorProto:
        """Persist a derived tensor to disk (when configured) and cache its descriptor."""
        if not name:
            raise ValueError("Derived tensor name must be non-empty")
        if self.derived_path is not None:
            onnx_dtype, dims, raw = torch_tensor_to_raw_bytes(tensor)
            self.derived_path.parent.mkdir(parents=True, exist_ok=True)
            actual_size = self.derived_path.stat().st_size if self.derived_path.is_file() else 0
            if self._derived_offset != actual_size:
                warnings.warn(
                    f"Derived sidecar offset mismatch for {self.derived_path}: "
                    f"tracked {self._derived_offset} != file size {actual_size}; resyncing to EOF",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._derived_offset = actual_size
            offset = self._derived_offset
            with self.derived_path.open("ab") as handle:
                handle.write(raw)
                handle.flush()
            length = len(raw)
            self._derived_offset += length
            desc = make_external_tensor_proto(
                name=name,
                data_type=onnx_dtype,
                dims=dims,
                location=self.derived_path.name,
                offset=offset,
                length=length,
            )
            self._derived_protos[name] = desc
            self._derived_names.add(name)
            return desc

        proto = torch_tensor_to_proto(name, tensor)
        self._derived_protos[name] = proto
        self._derived_names.add(name)
        return proto

    def evaluate_recipe_tensor(
        self,
        name: str,
        table: WeightRecipeTable,
        *,
        visiting: set[str] | None = None,
    ) -> torch.Tensor:
        """Evaluate a recipe entry on demand without retaining unrelated tensors in RAM."""
        if name in self._derived_protos:
            derived_dir = self.derived_path.parent if self.derived_path is not None else self.base_dir
            return tensor_proto_to_torch(self._derived_protos[name], base_dir=derived_dir)
        if name not in table.recipes:
            return self.get_torch(name)

        active = visiting if visiting is not None else set()
        if name in active:
            raise ValueError(f"Cyclic weight recipe dependency detected for {name!r}")
        active.add(name)
        try:
            recipe: WeightRecipe = table.recipes[name]
            op = recipe.op
            params = recipe.params

            if op == "w_ref":
                result = self.evaluate_recipe_tensor(recipe.inputs[0], table, visiting=active)
            elif op == "w_cast_fp16":
                result = self.evaluate_recipe_tensor(recipe.inputs[0], table, visiting=active).to(
                    torch.float16
                )
            elif op == "w_cast_bf16":
                result = self.evaluate_recipe_tensor(recipe.inputs[0], table, visiting=active).to(
                    torch.bfloat16
                )
            elif op == "w_neg":
                result = -self.evaluate_recipe_tensor(recipe.inputs[0], table, visiting=active)
            elif op == "w_matmul":
                a = self.evaluate_recipe_tensor(recipe.inputs[0], table, visiting=active)
                b = self.evaluate_recipe_tensor(recipe.inputs[1], table, visiting=active)
                result = torch.matmul(a, b.to(dtype=a.dtype, device=a.device))
            elif op in ("w_add", "w_sub", "w_mul", "w_div"):
                a = self.evaluate_recipe_tensor(recipe.inputs[0], table, visiting=active)
                b = self.evaluate_recipe_tensor(recipe.inputs[1], table, visiting=active)
                if op == "w_add":
                    result = a + b
                elif op == "w_sub":
                    result = a - b
                elif op == "w_mul":
                    result = a * b
                else:
                    result = a / b
            else:
                child_tensors = [
                    self.evaluate_recipe_tensor(inp, table, visiting=active)
                    for inp in recipe.inputs
                ]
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
                child_ids = tuple(range(len(child_tensors)))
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
                enode = ENode(op=op, args=child_ids, attrs=attrs)
                result = self._evaluator.evaluate_node(enode, lambda idx: child_tensors[idx])
            return result
        finally:
            active.remove(name)

    def evaluate_recipe_to_proto(
        self,
        name: str,
        table: WeightRecipeTable,
    ) -> TensorProto:
        """Evaluate *name* from *table*, persist it once, and return its descriptor."""
        if name in self._derived_protos:
            return self._derived_protos[name]
        if name not in table.recipes:
            return self.get_proto(name)
        tensor = self.evaluate_recipe_tensor(name, table)
        return self.store_derived(name, tensor)


class DiskBackedWorkspace:
    """Always-isolated ephemeral temporary workspace for low-RAM resolution.

    Creates a private ``TemporaryDirectory`` for candidate ``.onnx`` skeletons
    and the shared derived-recipe sidecar so the source model directory is never
    mutated. Any external sidecars referenced by the input model are copied once
    into the isolated workspace when not already present there.
    """

    def __init__(self, base_dir: Path | None = None) -> None:
        self._source_dir = Path(base_dir) if base_dir is not None else None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._prefix = f".markat_resolve_{uuid.uuid4().hex}_"
        self._owned_files: list[Path] = []
        self._counter = 0
        self.work_dir: Path
        self.derived_path: Path
        self._open()

    def _open(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory(
            prefix="markat_resolve_",
            ignore_cleanup_errors=True,
        )
        self.work_dir = Path(self._temp_dir.name)
        self.derived_path = self.work_dir / f"{self._prefix}recipes.data"
        self.derived_path.write_bytes(b"")
        self._owned_files.append(self.derived_path)

    def _next_path(self, label: str, suffix: str = ".onnx") -> Path:
        self._counter += 1
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label)
        path = self.work_dir / f"{self._prefix}{self._counter}_{safe}{suffix}"
        self._owned_files.append(path)
        return path

    def spill_inline_model(self, model: ModelProto) -> ModelProto:
        """Stream inline initializers of *model* once into a workspace sidecar.

        If *model* already stores weights externally in ``self.work_dir``, it is
        returned untouched. If its external sidecars reside in a read-only
        ``_source_dir`` distinct from ``self.work_dir``, each referenced sidecar
        is copied once into ``self.work_dir``.
        """
        if model_has_external_tensors(model):
            for loc in collect_external_locations(model):
                dst = _resolve_external_path(self.work_dir, loc)
                if dst.is_file():
                    continue
                if self._source_dir is None or self.work_dir == self._source_dir:
                    raise FileNotFoundError(
                        f"Missing external data sidecar {loc!r} in workspace {self.work_dir}"
                    )
                src = _resolve_external_path(self._source_dir, loc)
                if not src.is_file():
                    raise FileNotFoundError(
                        f"Missing external data sidecar for spill: {src}"
                    )
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                self._owned_files.append(dst)
            return model

        base_data = self._next_path("base", ".ponnx.data")
        offset = 0

        def _spill_tensor(tensor: TensorProto, handle: Any) -> TensorProto:
            nonlocal offset
            raw = _tensor_proto_raw_bytes(tensor)
            handle.write(raw)
            length = len(raw)
            desc = make_external_tensor_proto(
                name=tensor.name,
                data_type=tensor.data_type,
                dims=list(tensor.dims),
                location=base_data.name,
                offset=offset,
                length=length,
            )
            offset += length
            return desc

        def _copy_sparse_spilled(
            src_sp: SparseTensorProto,
            dst_sp: SparseTensorProto,
            handle: Any,
            *,
            always_spill_nonempty: bool = False,
        ) -> None:
            dst_sp.dims.extend(src_sp.dims)
            if (
                _should_spill_inline_tensor(src_sp.values)
                or (always_spill_nonempty and _inline_tensor_payload_bytes(src_sp.values) > 0)
            ):
                dst_sp.values.CopyFrom(_spill_tensor(src_sp.values, handle))
            else:
                dst_sp.values.CopyFrom(src_sp.values)
            if (
                _should_spill_inline_tensor(src_sp.indices)
                or (always_spill_nonempty and _inline_tensor_payload_bytes(src_sp.indices) > 0)
            ):
                dst_sp.indices.CopyFrom(_spill_tensor(src_sp.indices, handle))
            else:
                dst_sp.indices.CopyFrom(src_sp.indices)

        def _copy_attr_meta(src_attr: AttributeProto, dst_attr: AttributeProto) -> None:
            if src_attr.name:
                dst_attr.name = src_attr.name
            dst_attr.type = src_attr.type
            if src_attr.doc_string:
                dst_attr.doc_string = src_attr.doc_string
            if src_attr.ref_attr_name:
                dst_attr.ref_attr_name = src_attr.ref_attr_name

        def _copy_attr_spilled(attr: AttributeProto, dst_attrs: Any, handle: Any) -> None:
            if attr.type == AttributeProto.TENSOR:
                dst_attr = dst_attrs.add()
                _copy_attr_meta(attr, dst_attr)
                if _should_spill_inline_tensor(attr.t):
                    dst_attr.t.CopyFrom(_spill_tensor(attr.t, handle))
                else:
                    dst_attr.t.CopyFrom(attr.t)
            elif attr.type == AttributeProto.TENSORS:
                dst_attr = dst_attrs.add()
                _copy_attr_meta(attr, dst_attr)
                for sub_t in attr.tensors:
                    if _should_spill_inline_tensor(sub_t):
                        dst_attr.tensors.add().CopyFrom(_spill_tensor(sub_t, handle))
                    else:
                        dst_attr.tensors.add().CopyFrom(sub_t)
            elif attr.type == AttributeProto.SPARSE_TENSOR:
                dst_attr = dst_attrs.add()
                _copy_attr_meta(attr, dst_attr)
                _copy_sparse_spilled(attr.sparse_tensor, dst_attr.sparse_tensor, handle)
            elif attr.type == AttributeProto.SPARSE_TENSORS:
                dst_attr = dst_attrs.add()
                _copy_attr_meta(attr, dst_attr)
                for sp in attr.sparse_tensors:
                    _copy_sparse_spilled(sp, dst_attr.sparse_tensors.add(), handle)
            elif attr.type == AttributeProto.GRAPH:
                dst_attr = dst_attrs.add()
                _copy_attr_meta(attr, dst_attr)
                _copy_graph_spilled(attr.g, dst_attr.g, handle)
            elif attr.type == AttributeProto.GRAPHS:
                dst_attr = dst_attrs.add()
                _copy_attr_meta(attr, dst_attr)
                for sub_g in attr.graphs:
                    _copy_graph_spilled(sub_g, dst_attr.graphs.add(), handle)
            else:
                dst_attrs.add().CopyFrom(attr)

        def _copy_node_spilled(src_node: NodeProto, dst_node: NodeProto, handle: Any) -> None:
            dst_node.input.extend(src_node.input)
            dst_node.output.extend(src_node.output)
            if src_node.name:
                dst_node.name = src_node.name
            if src_node.op_type:
                dst_node.op_type = src_node.op_type
            if src_node.domain:
                dst_node.domain = src_node.domain
            if src_node.doc_string:
                dst_node.doc_string = src_node.doc_string
            if hasattr(src_node, "overload") and src_node.overload:
                dst_node.overload = src_node.overload
            if hasattr(src_node, "metadata_props") and src_node.metadata_props:
                dst_node.metadata_props.extend(src_node.metadata_props)
            if hasattr(src_node, "device_configurations") and src_node.device_configurations:
                dst_node.device_configurations.extend(src_node.device_configurations)
            for attr in src_node.attribute:
                _copy_attr_spilled(attr, dst_node.attribute, handle)

        def _copy_graph_spilled(src_g: GraphProto, dst_g: GraphProto, handle: Any) -> None:
            if src_g.name:
                dst_g.name = src_g.name
            if src_g.doc_string:
                dst_g.doc_string = src_g.doc_string
            dst_g.input.extend(src_g.input)
            dst_g.output.extend(src_g.output)
            dst_g.value_info.extend(src_g.value_info)
            dst_g.quantization_annotation.extend(src_g.quantization_annotation)
            if hasattr(src_g, "metadata_props") and src_g.metadata_props:
                dst_g.metadata_props.extend(src_g.metadata_props)
            for init in src_g.initializer:
                if _keep_initializer_inline(init) and init.data_location != TensorProto.EXTERNAL:
                    dst_g.initializer.add().CopyFrom(init)
                else:
                    dst_g.initializer.add().CopyFrom(_spill_tensor(init, handle))
            for si in src_g.sparse_initializer:
                _copy_sparse_spilled(
                    si, dst_g.sparse_initializer.add(), handle, always_spill_nonempty=True
                )
            for src_node in src_g.node:
                _copy_node_spilled(src_node, dst_g.node.add(), handle)

        def _copy_function_spilled(src_fn: FunctionProto, dst_fn: FunctionProto, handle: Any) -> None:
            if src_fn.name:
                dst_fn.name = src_fn.name
            if src_fn.domain:
                dst_fn.domain = src_fn.domain
            if src_fn.doc_string:
                dst_fn.doc_string = src_fn.doc_string
            dst_fn.input.extend(src_fn.input)
            dst_fn.output.extend(src_fn.output)
            dst_fn.attribute.extend(src_fn.attribute)
            dst_fn.opset_import.extend(src_fn.opset_import)
            if hasattr(src_fn, "attribute_proto") and src_fn.attribute_proto:
                for attr in src_fn.attribute_proto:
                    _copy_attr_spilled(attr, dst_fn.attribute_proto, handle)
            if hasattr(src_fn, "value_info") and src_fn.value_info:
                dst_fn.value_info.extend(src_fn.value_info)
            if hasattr(src_fn, "metadata_props") and src_fn.metadata_props:
                dst_fn.metadata_props.extend(src_fn.metadata_props)
            if hasattr(src_fn, "overload") and src_fn.overload:
                dst_fn.overload = src_fn.overload
            for src_node in src_fn.node:
                _copy_node_spilled(src_node, dst_fn.node.add(), handle)

        skeleton = ModelProto()
        for field_name in (
            "ir_version",
            "producer_name",
            "producer_version",
            "domain",
            "model_version",
            "doc_string",
        ):
            if model.HasField(field_name):
                setattr(skeleton, field_name, getattr(model, field_name))
        skeleton.opset_import.extend(model.opset_import)
        skeleton.metadata_props.extend(model.metadata_props)
        if hasattr(model, "training_info") and model.training_info:
            skeleton.training_info.extend(model.training_info)
        if hasattr(model, "configuration") and model.configuration:
            skeleton.configuration.extend(model.configuration)
        with base_data.open("wb") as handle:
            _copy_graph_spilled(model.graph, skeleton.graph, handle)
            for src_fn in model.functions:
                _copy_function_spilled(src_fn, skeleton.functions.add(), handle)
        return skeleton

    def allocate_candidate_path(self, label: str = "cand") -> Path:
        """Reserve a unique ephemeral ``.onnx`` path inside this workspace."""
        return self._next_path(label, ".onnx")

    def write_model_skeleton(self, model: ModelProto, label: str = "cand") -> Path:
        """Save an external-data ``ModelProto`` skeleton into this workspace."""
        import onnx

        path = self._next_path(label, ".onnx")
        onnx.save_model(model, str(path))
        return path

    def remove_file(self, path: Path) -> None:
        """Remove an ephemeral candidate file immediately after evaluation."""
        if path in self._owned_files:
            self._owned_files.remove(path)
        gc.collect()
        path.unlink(missing_ok=True)

    def create_weight_store(
        self,
        model: ModelProto,
        *,
        base_weights: Mapping[str, Any] | None = None,
    ) -> ExternalWeightStore:
        """Create an :class:`ExternalWeightStore` bound to this workspace."""
        ext_locs = collect_external_locations(model)
        base_dirs: dict[str, Path] = {}
        for loc in ext_locs:
            work_candidate = _resolve_external_path(self.work_dir, loc)
            if work_candidate.is_file():
                base_dirs[loc] = self.work_dir
            elif self._source_dir is not None:
                src_candidate = _resolve_external_path(self._source_dir, loc)
                if src_candidate.is_file():
                    base_dirs[loc] = self._source_dir
        store_base_dir = (
            self._source_dir
            if (
                self._source_dir is not None
                and ext_locs
                and any(base_dirs.get(loc) == self._source_dir for loc in ext_locs)
                and not any(base_dirs.get(loc) == self.work_dir for loc in ext_locs)
            )
            else self.work_dir
        )
        return ExternalWeightStore(
            model.graph,
            base_dir=store_base_dir,
            base_dirs=base_dirs or None,
            base_weights=base_weights,
            derived_path=self.derived_path,
        )

    def close(self) -> None:
        """Delete all ephemeral workspace files and release Windows mmap locks."""
        gc.collect()
        for path in reversed(self._owned_files):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                warnings.warn(
                    f"Failed to remove temporary workspace file {path}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        self._owned_files.clear()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> DiskBackedWorkspace:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
