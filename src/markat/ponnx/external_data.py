# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy disk-backed external-data helpers for low-RAM ``.ponnx`` workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import hashlib
from pathlib import Path
import shutil
import tempfile
from typing import Any
import uuid

import numpy as np
from onnx import AttributeProto, GraphProto, ModelProto, TensorProto, numpy_helper
import torch

from markat.egraph.core import ENode
from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx.schema import WeightRecipe, WeightRecipeTable

#: Threshold (bytes) above which ``resolve_ponnx`` automatically switches to
#: disk-backed external-data execution so 135M+ models stay bounded in RAM.
DISK_BACKED_WEIGHT_THRESHOLD_BYTES = 128 * 1024 * 1024

#: Chunk size used when streaming external-data copies or SHA-256 digests.
_STREAM_CHUNK_BYTES = 4 * 1024 * 1024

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


def parse_external_data_info(tensor: TensorProto) -> tuple[str, int, int | None] | None:
    """Return ``(location, offset, length)`` for an external ``TensorProto``, or ``None``.

    Raises:
        ValueError: If the external-data metadata is missing ``location``, uses
            an unsafe absolute/traversal path, or contains invalid offsets/lengths.
    """
    if tensor.data_location != TensorProto.EXTERNAL:
        return None
    kv = {entry.key: entry.value for entry in tensor.external_data}
    location = kv.get("location", "")
    if not location:
        raise ValueError(f"External tensor {tensor.name!r} is missing 'location'")
    rel_path = Path(location)
    if (
        location.startswith(("/", "\\"))
        or rel_path.is_absolute()
        or ".." in rel_path.parts
    ):
        raise ValueError(f"External tensor {tensor.name!r} has unsafe location {location!r}")
    offset = 0
    if "offset" in kv:
        offset = int(kv["offset"])
        if offset < 0:
            raise ValueError(f"External tensor {tensor.name!r} has negative offset {offset}")
    length: int | None = None
    if "length" in kv:
        length = int(kv["length"])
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
        full_path = base_dir / location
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
    full_path = base_dir / location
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
    """Return ``True`` if any initializer or nested attribute uses external storage."""
    graph = model_or_graph.graph if isinstance(model_or_graph, ModelProto) else model_or_graph
    if any(init.data_location == TensorProto.EXTERNAL for init in graph.initializer):
        return True
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == AttributeProto.TENSOR and attr.t.data_location == TensorProto.EXTERNAL:
                return True
            if attr.type == AttributeProto.TENSORS and any(
                t.data_location == TensorProto.EXTERNAL for t in attr.tensors
            ):
                return True
            if attr.type == AttributeProto.GRAPH and model_has_external_tensors(attr.g):
                return True
            if attr.type == AttributeProto.GRAPHS and any(
                model_has_external_tensors(sub_g) for sub_g in attr.graphs
            ):
                return True
    return False


def collect_external_locations(graph: GraphProto) -> list[str]:
    """Return sorted unique relative external-data filenames referenced by *graph*."""
    locations: set[str] = set()

    def _visit_tensor(t: TensorProto) -> None:
        info = parse_external_data_info(t)
        if info is not None:
            locations.add(info[0])

    def _visit_graph(g: GraphProto) -> None:
        for init in g.initializer:
            _visit_tensor(init)
        for node in g.node:
            for attr in node.attribute:
                if attr.type == AttributeProto.TENSOR:
                    _visit_tensor(attr.t)
                elif attr.type == AttributeProto.TENSORS:
                    for sub_t in attr.tensors:
                        _visit_tensor(sub_t)
                elif attr.type == AttributeProto.GRAPH:
                    _visit_graph(attr.g)
                elif attr.type == AttributeProto.GRAPHS:
                    for sub_g in attr.graphs:
                        _visit_graph(sub_g)

    _visit_graph(graph)
    return sorted(locations)


def model_total_weight_bytes(model: ModelProto, base_dir: Path | None = None) -> int:
    """Estimate total inline + external tensor payload bytes without loading external data."""

    def _tensor_bytes(t: TensorProto) -> int:
        info = parse_external_data_info(t)
        if info is not None:
            location, offset, length = info
            if length is not None:
                return length
            if base_dir is not None:
                full = base_dir / location
                if full.is_file():
                    return max(0, full.stat().st_size - offset)
            return 0
        return _inline_tensor_payload_bytes(t)

    def _graph_bytes(g: GraphProto) -> int:
        total = sum(_tensor_bytes(init) for init in g.initializer)
        for node in g.node:
            for attr in node.attribute:
                if attr.HasField("t"):
                    total += _tensor_bytes(attr.t)
                for sub_t in attr.tensors:
                    total += _tensor_bytes(sub_t)
                if attr.HasField("g"):
                    total += _graph_bytes(attr.g)
                for sub_g in attr.graphs:
                    total += _graph_bytes(sub_g)
        return total

    return _graph_bytes(model.graph)


def write_model_external_streaming(
    model: ModelProto,
    output_path: Path,
    *,
    source_dir: Path | None = None,
) -> Path:
    """Save *model* to *output_path* with one self-contained ``.data`` sidecar.

    Streams every initializer one tensor at a time (copying external slices in
    4 MiB chunks directly between files) so multi-GB models are never duplicated
    in RAM.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_name = f"{output_path.name}.data"
    data_path = output_path.parent / data_name
    tmp_data_path = output_path.parent / f".{data_name}.{uuid.uuid4().hex}.tmp"

    new_initializers: list[TensorProto] = []
    offset = 0
    try:
        with tmp_data_path.open("wb") as out_f:
            for init in model.graph.initializer:
                info = parse_external_data_info(init)
                if info is not None:
                    if source_dir is None:
                        raise ValueError(
                            f"Cannot stream external tensor {init.name!r} without source_dir"
                        )
                    src_loc, src_off, src_len = info
                    src_path = source_dir / src_loc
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
                    new_initializers.append(
                        make_external_tensor_proto(
                            name=init.name,
                            data_type=init.data_type,
                            dims=list(init.dims),
                            location=data_name,
                            offset=offset,
                            length=written,
                        )
                    )
                    offset += written
                else:
                    raw = _tensor_proto_raw_bytes(init)
                    out_f.write(raw)
                    length = len(raw)
                    new_initializers.append(
                        make_external_tensor_proto(
                            name=init.name,
                            data_type=init.data_type,
                            dims=list(init.dims),
                            location=data_name,
                            offset=offset,
                            length=length,
                        )
                    )
                    offset += length

        tmp_data_path.replace(data_path)
    except Exception:
        tmp_data_path.unlink(missing_ok=True)
        raise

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
    out_proto.functions.extend(model.functions)
    out_proto.graph.CopyFrom(model.graph)
    del out_proto.graph.initializer[:]
    out_proto.graph.initializer.extend(new_initializers)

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
        base_weights: Mapping[str, Any] | None = None,
        derived_path: Path | None = None,
    ) -> None:
        self.base_dir = base_dir
        self.derived_path = derived_path
        self._derived_offset = (
            derived_path.stat().st_size if derived_path is not None and derived_path.is_file() else 0
        )
        self._proto_store: dict[str, TensorProto] = {}
        self._torch_overrides: dict[str, torch.Tensor] = {}
        self._derived_protos: dict[str, TensorProto] = {}
        self._derived_names: set[str] = set()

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

    def get_torch(self, name: str) -> torch.Tensor:
        """Load *name* as a ``torch.Tensor`` on demand without caching full-model copies."""
        if name in self._derived_protos:
            derived_dir = self.derived_path.parent if self.derived_path is not None else self.base_dir
            return tensor_proto_to_torch(self._derived_protos[name], base_dir=derived_dir)
        if name in self._torch_overrides:
            return self._torch_overrides[name]
        if name in self._proto_store:
            return tensor_proto_to_torch(self._proto_store[name], base_dir=self.base_dir)
        raise KeyError(f"Unknown base weight or derived tensor: {name!r}")

    def store_derived(self, name: str, tensor: torch.Tensor) -> TensorProto:
        """Persist a derived tensor to disk (when configured) and cache its descriptor."""
        if self.derived_path is not None:
            onnx_dtype, dims, raw = torch_tensor_to_raw_bytes(tensor)
            self.derived_path.parent.mkdir(parents=True, exist_ok=True)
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
                        view_shape = [1] * w.ndim
                        view_shape[axis] = s.shape[0]
                        child_tensors[1] = s.reshape(view_shape)
                child_ids = tuple(range(len(child_tensors)))
                if op == "w_cat":
                    attrs: tuple[Any, ...] = (int(params.get("axis", 0)),)
                elif op == "w_fold_bn":
                    attrs = (float(params.get("eps", 1e-5)),)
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
                else:
                    attrs = ()
                enode = ENode(op=op, args=child_ids, attrs=attrs)
                evaluator = WeightRecipeEvaluator({})
                result = evaluator.evaluate_node(enode, lambda idx: child_tensors[idx])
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
    """Ephemeral same-directory (or temp-directory) workspace for zero-copy resolution.

    When the source `.ponnx` model already references external sidecar files in a
    writable directory, candidate `.onnx` skeletons and the shared derived-recipe
    sidecar are placed in that same directory using a unique private prefix so
    ONNX Runtime and ``onnx.checker.check_model`` resolve base weights with zero
    copying and zero hardlinks (which ONNX 1.24 rejects). If ``base_dir`` is
    ``None`` or read-only, a private ``TemporaryDirectory`` is used instead.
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
        if self._source_dir is not None and self._source_dir.is_dir():
            probe = self._source_dir / f"{self._prefix}recipes.data"
            try:
                probe.write_bytes(b"")
            except OSError:
                self._temp_dir = tempfile.TemporaryDirectory(
                    prefix="markat_resolve_",
                    ignore_cleanup_errors=True,
                )
                self.work_dir = Path(self._temp_dir.name)
                self.derived_path = self.work_dir / f"{self._prefix}recipes.data"
                self.derived_path.write_bytes(b"")
                self._owned_files.append(self.derived_path)
            else:
                self.work_dir = self._source_dir
                self.derived_path = probe
                self._owned_files.append(probe)
        else:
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
            if self._source_dir is not None and self.work_dir != self._source_dir:
                for loc in collect_external_locations(model.graph):
                    src = self._source_dir / loc
                    dst = self.work_dir / loc
                    if src.is_file() and not dst.exists():
                        shutil.copyfile(src, dst)
                        self._owned_files.append(dst)
            return model

        base_data = self._next_path("base", ".ponnx.data")
        new_inits: list[TensorProto] = []
        offset = 0
        with base_data.open("wb") as handle:
            for init in model.graph.initializer:
                raw = _tensor_proto_raw_bytes(init)
                handle.write(raw)
                length = len(raw)
                new_inits.append(
                    make_external_tensor_proto(
                        name=init.name,
                        data_type=init.data_type,
                        dims=list(init.dims),
                        location=base_data.name,
                        offset=offset,
                        length=length,
                    )
                )
                offset += length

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
        skeleton.functions.extend(model.functions)
        src_g = model.graph
        dst_g = skeleton.graph
        for field_name in ("name", "doc_string"):
            if src_g.HasField(field_name):
                setattr(dst_g, field_name, getattr(src_g, field_name))
        dst_g.node.extend(src_g.node)
        dst_g.input.extend(src_g.input)
        dst_g.output.extend(src_g.output)
        dst_g.value_info.extend(src_g.value_info)
        dst_g.sparse_initializer.extend(src_g.sparse_initializer)
        dst_g.quantization_annotation.extend(src_g.quantization_annotation)
        dst_g.initializer.extend(new_inits)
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
        return ExternalWeightStore(
            model.graph,
            base_dir=self.work_dir,
            base_weights=base_weights,
            derived_path=self.derived_path,
        )

    def close(self) -> None:
        """Delete all ephemeral workspace files and release Windows mmap locks."""
        gc.collect()
        for path in reversed(self._owned_files):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue
        self._owned_files.clear()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> DiskBackedWorkspace:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
