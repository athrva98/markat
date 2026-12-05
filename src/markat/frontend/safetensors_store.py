# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Stream safetensors shards into a metadata-initialized module.

The intended entry point is :func:`ingest_from_safetensors`, which fills a
module built on the ``meta`` device (or one with equally sized placeholder
tensors) and hands it to :func:`markat.frontend.ingest.ingest_model`. Only the
destination tensors are live at once: each shard is memory-mapped with
``safetensors.safe_open`` and copied into its parameter/buffer in bounded
blocks, so a multi-gigabyte checkpoint never materializes a second full state
dict.

Tied parameters are handled by object identity. A name group that shares one
tensor is filled once from its canonical (lexicographically first) key; if the
other names are also present in the checkpoint their mapped bytes are compared
against the filled tensor.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.frontend.ingest import ingest_model

# One streaming block. Large enough to amortize per-slice overhead, small
# enough that a single source block cannot dominate peak resident memory.
_BLOCK_BYTES = 4 * 1024 * 1024

_MISSING_SAFETENSORS = (
    "safetensors ingestion requires the 'safetensors' package. "
    "Install it with `pip install safetensors>=0.4.0`."
)


def _build_dtype_map() -> dict[str, torch.dtype]:
    """Map safetensors dtype codes to torch dtypes available in this build."""
    names = {
        "F64": "float64",
        "F32": "float32",
        "F16": "float16",
        "BF16": "bfloat16",
        "I64": "int64",
        "I32": "int32",
        "I16": "int16",
        "I8": "int8",
        "U8": "uint8",
        "BOOL": "bool",
        "F8_E4M3": "float8_e4m3fn",
        "F8_E4M3FNUZ": "float8_e4m3fnuz",
        "F8_E5M2": "float8_e5m2",
        "F8_E5M2FNUZ": "float8_e5m2fnuz",
        "C64": "complex64",
        "U64": "uint64",
        "U32": "uint32",
        "U16": "uint16",
    }
    return {
        code: getattr(torch, attribute)
        for code, attribute in names.items()
        if hasattr(torch, attribute)
    }


_DTYPE_BY_CODE = _build_dtype_map()


def _load_safetensors() -> Any:
    """Import safetensors lazily so ``import markat`` works without it."""
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(_MISSING_SAFETENSORS) from exc
    return safe_open


def _resolve_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(paths, (str, os.PathLike)):
        return [Path(paths)]
    resolved = [Path(path) for path in paths]
    if not resolved:
        raise ValueError("materialize_from_safetensors requires at least one shard path")
    return resolved


def _stream_device(device: str | torch.device) -> int | str:
    resolved = torch.device(device)
    if resolved.type == "meta":
        raise ValueError("safetensors tensors cannot be streamed onto the meta device")
    if resolved.type == "cuda":
        return resolved.index if resolved.index is not None else 0
    return resolved.type


def _target_entries(
    model: nn.Module,
) -> dict[str, tuple[torch.Tensor, nn.Module, str, bool]]:
    """Enumerate persistent state slots: parameters and persistent buffers.

    Non-persistent buffers are excluded because ``state_dict`` never writes them
    to safetensors and strict loading must not require them.
    """
    entries: dict[str, tuple[torch.Tensor, nn.Module, str, bool]] = {}
    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for attribute, parameter in module._parameters.items():
            if parameter is None:
                continue
            entries[f"{prefix}{attribute}"] = (parameter, module, attribute, True)
        non_persistent = module._non_persistent_buffers_set
        for attribute, buffer in module._buffers.items():
            if buffer is None or attribute in non_persistent:
                continue
            entries[f"{prefix}{attribute}"] = (buffer, module, attribute, False)
    return entries


def _read_metadata(
    paths: list[Path],
) -> tuple[dict[str, Path], dict[str, tuple[tuple[int, ...], str]]]:
    """Build the union key -> shard map and record shapes/dtypes without loading."""
    safe_open = _load_safetensors()
    key_to_shard: dict[str, Path] = {}
    specs: dict[str, tuple[tuple[int, ...], str]] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"safetensors shard does not exist: {path}")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in key_to_shard:
                    raise ValueError(
                        f"tensor key {key!r} appears in both {key_to_shard[key]} and {path}"
                    )
                spec = handle.get_slice(key)
                specs[key] = (tuple(int(dim) for dim in spec.get_shape()), spec.get_dtype())
                key_to_shard[key] = path
    return key_to_shard, specs


def _group_tied(
    entries: dict[str, tuple[torch.Tensor, nn.Module, str, bool]],
) -> tuple[dict[int, list[str]], dict[str, int]]:
    groups: dict[int, list[str]] = {}
    name_to_group: dict[str, int] = {}
    for name, (tensor, _owner, _attribute, _is_parameter) in entries.items():
        group_id = id(tensor)
        groups.setdefault(group_id, []).append(name)
        name_to_group[name] = group_id
    for names in groups.values():
        names.sort()
    return groups, name_to_group


def _validate(
    entries: dict[str, tuple[torch.Tensor, nn.Module, str, bool]],
    groups: dict[int, list[str]],
    key_to_shard: dict[str, Path],
    specs: dict[str, tuple[tuple[int, ...], str]],
    strict: bool,
) -> None:
    present = set(key_to_shard)
    expected = set(entries)

    missing: list[str] = []
    for names in groups.values():
        if not any(name in present for name in names):
            missing.extend(names)
    extra = sorted(present - expected)

    if strict and (missing or extra):
        problems = []
        if missing:
            problems.append(f"missing keys: {', '.join(sorted(missing))}")
        if extra:
            problems.append(f"unexpected keys: {', '.join(extra)}")
        raise ValueError("strict safetensors load failed (" + "; ".join(problems) + ")")

    for key in sorted(present & expected):
        tensor = entries[key][0]
        shape, dtype_code = specs[key]
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"safetensors shape mismatch for {key!r}: "
                f"expected {tuple(tensor.shape)}, found {shape}"
            )
        expected_dtype = _DTYPE_BY_CODE.get(dtype_code)
        if expected_dtype is None:
            raise ValueError(
                f"safetensors dtype {dtype_code!r} for {key!r} is not supported by this torch build"
            )
        if tensor.dtype != expected_dtype:
            raise ValueError(
                f"safetensors dtype mismatch for {key!r}: "
                f"expected {tensor.dtype}, found {expected_dtype}"
            )


def _rows_per_block(target: torch.Tensor) -> int:
    row_bytes = target.element_size() * max(1, int(target[0].numel()))
    return max(1, _BLOCK_BYTES // row_bytes)


def _copy_streamed(handle: Any, key: str, target: torch.Tensor) -> None:
    """Copy one mapped tensor into ``target`` in bounded row blocks."""
    if target.numel() == 0:
        return
    if target.dim() == 0:
        with torch.no_grad():
            target.copy_(handle.get_tensor(key))
        return
    rows = _rows_per_block(target)
    if target.shape[0] <= rows:
        with torch.no_grad():
            target.copy_(handle.get_tensor(key))
        return
    sliced = handle.get_slice(key)
    for start in range(0, target.shape[0], rows):
        end = min(start + rows, target.shape[0])
        with torch.no_grad():
            target[start:end].copy_(sliced[start:end])


def _streamed_equal(handle: Any, key: str, target: torch.Tensor) -> bool:
    """Compare mapped bytes against ``target`` in bounded blocks."""
    if target.numel() == 0:
        return True
    if target.dim() == 0:
        return bool(torch.equal(target.detach(), handle.get_tensor(key)))
    rows = _rows_per_block(target)
    if target.shape[0] <= rows:
        return bool(torch.equal(target.detach(), handle.get_tensor(key)))
    sliced = handle.get_slice(key)
    for start in range(0, target.shape[0], rows):
        end = min(start + rows, target.shape[0])
        # ``.to`` is a no-op when the streamed tensor is already on the target
        # device, so this also covers a stream device that differs from the
        # destination.
        other = sliced[start:end].to(target.device)
        if not torch.equal(target[start:end].detach(), other):
            return False
    return True


def materialize_from_safetensors(
    model: nn.Module,
    paths: str | Path | Sequence[str | Path],
    *,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Fill ``model``'s parameters and persistent buffers from safetensors shards.

    ``model`` may be built on the ``meta`` device (empty tensors with the final
    shapes/dtypes) or be a regular module whose tensors are equally sized
    placeholders. Meta slots are replaced with freshly allocated tensors on
    ``device``; placeholder slots are overwritten in place. Tied parameters stay
    tied: one shared tensor is assigned to every name in the group.

    Validation happens before any slot is touched, so a ``strict`` key mismatch,
    shape mismatch, or dtype mismatch leaves ``model`` unchanged. Note that a
    successful materialization mutates ``model`` in place.

    ``strict=True`` requires every parameter and persistent buffer to be present
    in the shards and rejects unknown keys. ``strict=False`` loads whatever is
    present and leaves the remaining slots as they were. Non-persistent buffers
    are never expected.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(
            "materialize_from_safetensors expects an nn.Module, "
            f"got {type(model).__name__}"
        )
    resolved_paths = _resolve_paths(paths)
    stream_device = _stream_device(device)
    target_device = torch.device(device)

    entries = _target_entries(model)
    _assert_no_mixed_meta(entries)
    groups, name_to_group = _group_tied(entries)
    key_to_shard, specs = _read_metadata(resolved_paths)
    _validate(entries, groups, key_to_shard, specs, strict)

    present = set(key_to_shard)
    canonical: dict[int, str] = {}
    for group_id, names in groups.items():
        available = [name for name in names if name in present]
        if available:
            canonical[group_id] = available[0]

    # Replace meta slots once per tied group and share the same new tensor.
    for group_id, canonical_key in canonical.items():
        names = groups[group_id]
        if not entries[canonical_key][0].is_meta:
            continue
        shape, dtype_code = specs[canonical_key]
        dtype = _DTYPE_BY_CODE[dtype_code]
        requires_grad = entries[canonical_key][0].requires_grad
        base = torch.empty(shape, dtype=dtype, device=target_device)
        parameter_value = nn.Parameter(base, requires_grad=requires_grad)
        buffer_value = base.detach()
        for name in names:
            _tensor, owner, attribute, is_parameter = entries[name]
            value = parameter_value if is_parameter else buffer_value
            _set_slot(owner, attribute, is_parameter, value)
            entries[name] = (value, owner, attribute, is_parameter)

    # Copy every canonical key in bounded blocks, one shard open at a time.
    safe_open = _load_safetensors()
    _copy_canonical_keys(
        entries, canonical, key_to_shard, stream_device, safe_open
    )

    # Tied aliases that are also present must match the canonical bytes.
    aliases = [
        name
        for name in present
        if name in name_to_group
        and canonical.get(name_to_group[name]) not in (None, name)
    ]
    _verify_aliases(
        entries, name_to_group, canonical, key_to_shard, aliases, stream_device, safe_open
    )
    return model


def _assert_no_mixed_meta(
    entries: dict[str, tuple[torch.Tensor, nn.Module, str, bool]],
) -> None:
    meta = [name for name, (tensor, *_rest) in entries.items() if tensor.is_meta]
    if not meta:
        return
    if len(meta) == len(entries):
        return
    raise ValueError(
        "materialize_from_safetensors requires every parameter/buffer to be "
        f"materialized or none; found meta slots: {', '.join(sorted(meta))}"
    )


def _set_slot(owner: nn.Module, attribute: str, is_parameter: bool, value: torch.Tensor) -> None:
    if is_parameter:
        owner._parameters[attribute] = value  # type: ignore[assignment]
    else:
        owner._buffers[attribute] = value


def _copy_canonical_keys(
    entries: dict[str, tuple[torch.Tensor, nn.Module, str, bool]],
    canonical: dict[int, str],
    key_to_shard: dict[str, Path],
    stream_device: int | str,
    safe_open: Any,
) -> None:
    by_shard: dict[Path, list[str]] = {}
    for group_id, key in canonical.items():
        by_shard.setdefault(key_to_shard[key], []).append(key)
    for path in sorted(by_shard, key=str):
        with safe_open(str(path), framework="pt", device=stream_device) as handle:
            for key in sorted(by_shard[path]):
                _copy_streamed(handle, key, entries[key][0])


def _verify_aliases(
    entries: dict[str, tuple[torch.Tensor, nn.Module, str, bool]],
    name_to_group: dict[str, int],
    canonical: dict[int, str],
    key_to_shard: dict[str, Path],
    aliases: list[str],
    stream_device: int | str,
    safe_open: Any,
) -> None:
    for alias in sorted(aliases):
        group_id = name_to_group[alias]
        canonical_key = canonical[group_id]
        path = key_to_shard[alias]
        target = entries[canonical_key][0]
        with safe_open(str(path), framework="pt", device=stream_device) as handle:
            if not _streamed_equal(handle, alias, target):
                raise ValueError(
                    f"tied parameter {alias!r} does not match canonical key "
                    f"{canonical_key!r}"
                )


def ingest_from_safetensors(
    model: nn.Module,
    paths: str | Path | Sequence[str | Path],
    *,
    example_inputs: tuple[Any, ...] | None = None,
    frontend: str = "auto",
    device: str | torch.device = "cpu",
    strict: bool = True,
    dynamic_shapes: Any | None = None,
) -> fx.GraphModule:
    """Materialize ``model`` from safetensors shards and ingest it into FX."""
    materialized = materialize_from_safetensors(
        model, paths, device=device, strict=strict
    )
    return ingest_model(
        materialized,
        example_inputs=example_inputs,
        frontend=frontend,
        dynamic_shapes=dynamic_shapes,
    )
