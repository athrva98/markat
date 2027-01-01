#!/usr/bin/env python3
# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Mandatory Release Model Registry Gate & Multi-Backend Proof Verifier.

Drives full real-weight verification across every runnable model listed in
``benchmarks/registry_manifest.yaml`` with zero backend emulation and zero
regressions:

* ``--mode export``: exports portable ``.ponnx`` + ``_feed.npz`` artifacts.
* ``--mode local``: resolves and verifies native local EPs (``cuda``,
  ``openvino``, ``cpu``) with ``fallback_to_cpu=False`` and strict provider
  activation assertions.
* ``--mode colab``: dispatches shard runs via ``google-colab-cli``
  (``colab usage`` -> ``colab new`` -> ``colab upload`` -> ``colab exec`` ->
  ``colab download`` -> guaranteed ``colab stop`` in ``finally:``).
* ``--mode merge``: merges shard JSON files into
  ``benchmarks/release_registry_proof.json``.
* ``--mode render-docs``: renders a deterministic Markdown table between
  ``<!-- RELEASE_REGISTRY_START -->`` and ``<!-- RELEASE_REGISTRY_END -->``
  markers in ``docs/model_registry.md`` (or writes to ``--out`` / stdout).
* ``--verify-proof <path>``: strictly validates a
  ``markat-release-registry-proof/v1`` JSON proof against the manifest.

Manifest loading and proof verification require only the Python standard
library so CI's stdlib-only ``policy`` job can enforce this gate directly.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = ROOT / "benchmarks" / "registry_manifest.yaml"
DEFAULT_PROOF_PATH = ROOT / "benchmarks" / "release_registry_proof.json"
DEFAULT_DOCS_PATH = ROOT / "docs" / "model_registry.md"

PROOF_SCHEMA = "markat-release-registry-proof/v1"
MANIFEST_SCHEMA = "markat-registry-manifest/v1"
VALID_BACKENDS: frozenset[str] = frozenset({"cuda", "trt", "openvino", "cpu", "tpu"})
VALID_COLAB_GPUS: tuple[str, ...] = ("T4", "L4", "G4", "A100", "H100")
VALID_COLAB_TPUS: tuple[str, ...] = ("v5e1", "v6e1")
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")

EXACT_NATIVE_EPS: dict[str, str] = {
    "cuda": "CUDAExecutionProvider",
    "trt": "TensorrtExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "cpu": "CPUExecutionProvider",
}
TPU_EP_PREFIX = "TPU:"

DOCS_START_MARKER = "<!-- RELEASE_REGISTRY_START -->"
DOCS_END_MARKER = "<!-- RELEASE_REGISTRY_END -->"

REQUIRED_MODEL_FIELDS: tuple[str, ...] = (
    "key",
    "repo",
    "domain",
    "loader",
    "input_shape",
    "min_sqnr_db",
    "min_cosine",
    "required_backends",
    "colab_gpu",
    "notes",
)

BACKEND_TO_ORACLE_PRESET: dict[str, str] = {
    "cuda": "gpu_cuda",
    "trt": "gpu_trt",
    "openvino": "cpu_openvino",
    "cpu": "cpu_mlas",
    "tpu": "tpu_xla",
}


class ReleaseProofValidationError(ValueError):
    """Raised when a registry manifest or release proof fails validation."""


def _parse_scalar(raw: str) -> Any:
    """Parse a scalar YAML value (string, int, float, bool, null)."""
    text = raw.strip()
    if not text:
        return ""
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        if text.startswith('"'):
            return text[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        return text[1:-1].replace("''", "'")
    lower = text.lower()
    if lower in ("true", "yes"):
        return True
    if lower in ("false", "no"):
        return False
    if lower in ("null", "~"):
        return None
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", text):
        return float(text)
    return text


def _strip_yaml_comment(line: str) -> str:
    """Strip inline ``#`` comments outside single/double quoted strings."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_yaml_value(raw: str) -> Any:
    """Parse a scalar or inline flow list ``[a, b, c]``."""
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        items: list[Any] = []
        buf: list[str] = []
        in_single = False
        in_double = False
        for ch in inner:
            if ch == "'" and not in_double:
                in_single = not in_single
                buf.append(ch)
            elif ch == '"' and not in_single:
                in_double = not in_double
                buf.append(ch)
            elif ch == "," and not in_single and not in_double:
                items.append(_parse_scalar("".join(buf)))
                buf = []
            else:
                buf.append(ch)
        items.append(_parse_scalar("".join(buf)))
        return items
    return _parse_scalar(text)


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Strict stdlib YAML subset parser for ``registry_manifest.yaml``."""
    root: dict[str, Any] = {}
    current_section: str | None = None
    current_item: dict[str, Any] | None = None

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        leading_ws = cleaned[: len(cleaned) - len(cleaned.lstrip(" \t"))]
        if "\t" in leading_ws:
            raise ReleaseProofValidationError(
                f"Manifest line {lineno}: tab indentation is not permitted"
            )
        indent = len(leading_ws)
        stripped = cleaned.strip()

        if indent == 0:
            current_item = None
            if ":" not in stripped:
                raise ReleaseProofValidationError(
                    f"Manifest line {lineno}: expected top-level mapping key, got {stripped!r}"
                )
            key, rest = stripped.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if not key:
                raise ReleaseProofValidationError(f"Manifest line {lineno}: empty key")
            if rest:
                root[key] = _parse_yaml_value(rest)
                current_section = None
            else:
                root[key] = []
                current_section = key
            continue

        if current_section is None or not isinstance(root.get(current_section), list):
            raise ReleaseProofValidationError(
                f"Manifest line {lineno}: unexpected indented line {stripped!r}"
            )

        if indent == 2 and stripped.startswith("- "):
            item_rest = stripped[2:].strip()
            if ":" not in item_rest:
                raise ReleaseProofValidationError(
                    f"Manifest line {lineno}: expected mapping entry after '- '"
                )
            k, v = item_rest.split(":", 1)
            current_item = {k.strip(): _parse_yaml_value(v)}
            root[current_section].append(current_item)
            continue

        if indent == 4 and current_item is not None and ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            if not k:
                raise ReleaseProofValidationError(f"Manifest line {lineno}: empty field key")
            current_item[k] = _parse_yaml_value(v)
            continue

        raise ReleaseProofValidationError(
            f"Manifest line {lineno}: unsupported YAML syntax {stripped!r}"
        )

    return root


def _load_yaml_document(text: str) -> Any:
    """Parse YAML via PyYAML when installed, else use the strict stdlib parser."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        return _parse_simple_yaml(text)
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ReleaseProofValidationError(f"Invalid YAML in manifest: {exc}") from None


def _is_real_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def manifest_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of the canonical LF manifest bytes."""
    if not path.is_file():
        raise ReleaseProofValidationError(f"Manifest file not found: {path}")
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load and strictly validate ``benchmarks/registry_manifest.yaml``."""
    if not path.is_file():
        raise ReleaseProofValidationError(f"Manifest file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReleaseProofValidationError(f"Failed to read manifest {path}: {exc}") from None

    data = _load_yaml_document(text)
    if not isinstance(data, Mapping):
        raise ReleaseProofValidationError("Manifest root must be a YAML mapping")

    schema = data.get("schema")
    if schema != MANIFEST_SCHEMA:
        raise ReleaseProofValidationError(
            f"Invalid or missing manifest schema {schema!r}; expected {MANIFEST_SCHEMA!r}"
        )

    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ReleaseProofValidationError("Manifest 'models' must be a non-empty list")

    seen_keys: set[str] = set()
    validated_models: list[dict[str, Any]] = []
    for idx, entry in enumerate(models):
        if not isinstance(entry, Mapping):
            raise ReleaseProofValidationError(f"models[{idx}] must be a mapping")
        for field in REQUIRED_MODEL_FIELDS:
            if field not in entry:
                raise ReleaseProofValidationError(
                    f"models[{idx}] missing required field {field!r}"
                )

        key = entry["key"]
        if not isinstance(key, str) or not key.strip():
            raise ReleaseProofValidationError(f"models[{idx}].key must be a non-empty string")
        if key in seen_keys:
            raise ReleaseProofValidationError(f"Duplicate model key {key!r} in manifest")
        seen_keys.add(key)

        for str_field in ("repo", "domain", "loader", "notes"):
            val = entry[str_field]
            if not isinstance(val, str) or not val.strip():
                raise ReleaseProofValidationError(
                    f"models[{idx}] ({key}).{str_field} must be a non-empty string"
                )

        shape = entry["input_shape"]
        if (
            not isinstance(shape, list)
            or not shape
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
        ):
            raise ReleaseProofValidationError(
                f"models[{idx}] ({key}).input_shape must be a non-empty list of positive ints"
            )

        min_sqnr = entry["min_sqnr_db"]
        if not _is_real_number(min_sqnr):
            raise ReleaseProofValidationError(
                f"models[{idx}] ({key}).min_sqnr_db must be a finite number, got {min_sqnr!r}"
            )

        min_cos = entry["min_cosine"]
        if not _is_real_number(min_cos) or not (-1.0 <= float(min_cos) <= 1.0):
            raise ReleaseProofValidationError(
                f"models[{idx}] ({key}).min_cosine must be a finite number in [-1, 1], got {min_cos!r}"
            )

        req_backends = entry["required_backends"]
        if not isinstance(req_backends, list) or not req_backends:
            raise ReleaseProofValidationError(
                f"models[{idx}] ({key}).required_backends must be a non-empty list"
            )
        seen_be: set[str] = set()
        for be in req_backends:
            if not isinstance(be, str) or be not in VALID_BACKENDS:
                raise ReleaseProofValidationError(
                    f"models[{idx}] ({key}).required_backends contains invalid backend {be!r}; "
                    f"expected subset of {sorted(VALID_BACKENDS)}"
                )
            if be in seen_be:
                raise ReleaseProofValidationError(
                    f"models[{idx}] ({key}).required_backends contains duplicate backend {be!r}"
                )
            seen_be.add(be)

        colab_gpu = entry["colab_gpu"]
        if not isinstance(colab_gpu, str) or colab_gpu not in VALID_COLAB_GPUS:
            raise ReleaseProofValidationError(
                f"models[{idx}] ({key}).colab_gpu must be one of {VALID_COLAB_GPUS}, got {colab_gpu!r}"
            )

        validated_models.append(
            {
                "key": key,
                "repo": entry["repo"],
                "domain": entry["domain"],
                "loader": entry["loader"],
                "input_shape": list(shape),
                "min_sqnr_db": float(min_sqnr),
                "min_cosine": float(min_cos),
                "required_backends": list(req_backends),
                "colab_gpu": colab_gpu,
                "notes": entry["notes"],
            }
        )

    raw_blockers = data.get("excluded_known_blockers", [])
    if not isinstance(raw_blockers, list):
        raise ReleaseProofValidationError(
            "Manifest 'excluded_known_blockers' must be a list"
        )
    seen_blocker_keys: set[str] = set()
    validated_blockers: list[dict[str, str]] = []
    for idx, blocker in enumerate(raw_blockers):
        if not isinstance(blocker, Mapping):
            raise ReleaseProofValidationError(
                f"excluded_known_blockers[{idx}] must be a mapping"
            )
        for field in ("key", "repo", "domain", "blocker_type", "reason"):
            val = blocker.get(field)
            if not isinstance(val, str) or not val.strip():
                raise ReleaseProofValidationError(
                    f"excluded_known_blockers[{idx}].{field} must be a non-empty string"
                )
        blocker_key = blocker["key"]
        if blocker_key in seen_blocker_keys:
            raise ReleaseProofValidationError(
                f"Duplicate excluded_known_blockers key {blocker_key!r} in manifest"
            )
        seen_blocker_keys.add(blocker_key)
        validated_blockers.append(
            {
                "key": blocker_key,
                "repo": blocker["repo"],
                "domain": blocker["domain"],
                "blocker_type": blocker["blocker_type"],
                "reason": blocker["reason"],
            }
        )

    return {
        "schema": schema,
        "models": validated_models,
        "excluded_known_blockers": validated_blockers,
    }


def _ep_matches_backend(backend: str, eps_active: Sequence[str]) -> bool:
    if not eps_active:
        return False
    if backend == "tpu":
        return (
            eps_active[0].startswith(TPU_EP_PREFIX)
            and "CPUExecutionProvider" not in eps_active
        )
    expected = EXACT_NATIVE_EPS.get(backend)
    if expected is None:
        return False
    # ORT unconditionally appends CPUExecutionProvider to get_providers() on real
    # non-CPU sessions; enforce that the requested native EP is active FIRST.
    return eps_active[0] == expected


def verify_release_registry_proof(
    proof_path_or_dict: Path | str | Mapping[str, Any],
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    expected_version: str | None = None,
    expected_sha: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Strictly validate a ``markat-release-registry-proof/v1`` proof payload.

    Raises :class:`ReleaseProofValidationError` on ANY schema, metadata,
    coverage, emulation, provider, finiteness, speedup, or parity violation.
    """
    manifest = load_manifest(manifest_path)
    expected_manifest_hash = manifest_sha256(manifest_path)

    if isinstance(proof_path_or_dict, Mapping):
        payload: Any = proof_path_or_dict
    else:
        path = Path(proof_path_or_dict)
        if not path.is_file():
            raise ReleaseProofValidationError(f"Release proof file not found: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReleaseProofValidationError(
                f"Failed to parse release proof JSON {path}: {exc}"
            ) from None

    if not isinstance(payload, Mapping):
        raise ReleaseProofValidationError("Release proof payload must be a JSON object")

    schema = payload.get("schema")
    if schema != PROOF_SCHEMA:
        raise ReleaseProofValidationError(
            f"Invalid proof schema {schema!r}; expected {PROOF_SCHEMA!r}"
        )

    markat_version = payload.get("markat_version")
    if not isinstance(markat_version, str) or not markat_version.strip():
        raise ReleaseProofValidationError("Release proof missing non-empty 'markat_version'")
    if expected_version is not None and markat_version != expected_version:
        raise ReleaseProofValidationError(
            f"Release proof markat_version {markat_version!r} does not match expected {expected_version!r}"
        )

    git_sha = payload.get("git_sha")
    if not isinstance(git_sha, str) or not _GIT_SHA_RE.fullmatch(git_sha.strip()):
        raise ReleaseProofValidationError(
            f"Release proof 'git_sha' must be a 40-character hex SHA, got {git_sha!r}"
        )
    if expected_sha is not None and git_sha.strip().lower() != expected_sha.strip().lower():
        raise ReleaseProofValidationError(
            f"Release proof git_sha {git_sha!r} does not match expected {expected_sha!r}"
        )

    recorded_hash = payload.get("manifest_sha256")
    if not isinstance(recorded_hash, str) or recorded_hash != expected_manifest_hash:
        raise ReleaseProofValidationError(
            f"Release proof manifest_sha256 {recorded_hash!r} does not match "
            f"current manifest {expected_manifest_hash!r}"
        )

    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise ReleaseProofValidationError("Release proof 'results' must be a non-empty list")

    manifest_by_key = {entry["key"]: entry for entry in manifest["models"]}
    observed: dict[tuple[str, str], Mapping[str, Any]] = {}

    for idx, row in enumerate(results):
        if not isinstance(row, Mapping):
            raise ReleaseProofValidationError(f"results[{idx}] must be an object")
        model_key = row.get("model")
        backend = row.get("backend")
        if not isinstance(model_key, str) or not model_key.strip():
            raise ReleaseProofValidationError(
                f"results[{idx}].model must be a non-empty string"
            )
        if model_key not in manifest_by_key:
            raise ReleaseProofValidationError(
                f"results[{idx}].model {model_key!r} is not listed in manifest"
            )
        if not isinstance(backend, str) or backend not in VALID_BACKENDS:
            raise ReleaseProofValidationError(
                f"results[{idx}].backend {backend!r} is not a valid backend"
            )
        pair = (model_key, backend)
        if pair in observed:
            raise ReleaseProofValidationError(
                f"Duplicate proof entry for model={model_key!r} backend={backend!r}"
            )
        observed[pair] = row

        label = f"{model_key}@{backend}"
        status = row.get("status")
        if status != "ok":
            raise ReleaseProofValidationError(
                f"{label}: status must be 'ok', got {status!r}"
            )

        if row.get("emulated") is not False:
            raise ReleaseProofValidationError(
                f"{label}: emulated must be strictly False, got {row.get('emulated')!r}"
            )
        if row.get("fallback_to_cpu") is not False:
            raise ReleaseProofValidationError(
                f"{label}: fallback_to_cpu must be strictly False, got {row.get('fallback_to_cpu')!r}"
            )

        eps_active = row.get("eps_active")
        if (
            not isinstance(eps_active, list)
            or not eps_active
            or any(not isinstance(ep, str) or not ep for ep in eps_active)
        ):
            raise ReleaseProofValidationError(
                f"{label}: eps_active must be a non-empty list of provider strings"
            )
        if not _ep_matches_backend(backend, eps_active):
            expected_desc = (
                f"prefix {TPU_EP_PREFIX!r}"
                if backend == "tpu"
                else repr(EXACT_NATIVE_EPS[backend])
            )
            raise ReleaseProofValidationError(
                f"{label}: eps_active {eps_active!r} missing required native EP ({expected_desc})"
            )

        if "trt_fp16_enable" in row and not isinstance(row["trt_fp16_enable"], bool):
            raise ReleaseProofValidationError(
                f"{label}: trt_fp16_enable must be a bool, got {row['trt_fp16_enable']!r}"
            )

        if row.get("finite") is not True:
            raise ReleaseProofValidationError(
                f"{label}: finite must be strictly True, got {row.get('finite')!r}"
            )

        baseline_p50_ms = row.get("baseline_p50_ms")
        resolved_p50_ms = row.get("resolved_p50_ms")
        if not _is_real_number(baseline_p50_ms) or float(baseline_p50_ms) <= 0.0:
            raise ReleaseProofValidationError(
                f"{label}: baseline_p50_ms must be finite and > 0, got {baseline_p50_ms!r}"
            )
        if not _is_real_number(resolved_p50_ms) or float(resolved_p50_ms) <= 0.0:
            raise ReleaseProofValidationError(
                f"{label}: resolved_p50_ms must be finite and > 0, got {resolved_p50_ms!r}"
            )

        speedup = row.get("speedup")
        if not _is_real_number(speedup):
            raise ReleaseProofValidationError(
                f"{label}: speedup must be a finite number, got {speedup!r}"
            )
        expected_speedup = float(baseline_p50_ms) / float(resolved_p50_ms)
        if not math.isclose(float(speedup), expected_speedup, rel_tol=1e-3, abs_tol=1e-4):
            raise ReleaseProofValidationError(
                f"{label}: speedup {float(speedup):.6f} does not match "
                f"baseline_p50_ms/resolved_p50_ms ({expected_speedup:.6f})"
            )
        if strict and float(speedup) < 1.0:
            raise ReleaseProofValidationError(
                f"{label}: speedup regression detected ({float(speedup):.4f}x < 1.0000x)"
            )

        sqnr_db = row.get("sqnr_db")
        if not _is_real_number(sqnr_db):
            raise ReleaseProofValidationError(
                f"{label}: sqnr_db must be a finite number, got {sqnr_db!r}"
            )
        cos = row.get("cos")
        if not _is_real_number(cos) or not (-1.0 - 1e-6 <= float(cos) <= 1.0 + 1e-6):
            raise ReleaseProofValidationError(
                f"{label}: cos must be a finite number in [-1.0 - 1e-6, 1.0 + 1e-6], got {cos!r}"
            )

        entry = manifest_by_key[model_key]
        if float(sqnr_db) < entry["min_sqnr_db"]:
            raise ReleaseProofValidationError(
                f"{label}: sqnr_db {float(sqnr_db):.2f} dB below manifest floor "
                f"{entry['min_sqnr_db']:.2f} dB"
            )
        if float(cos) < entry["min_cosine"]:
            raise ReleaseProofValidationError(
                f"{label}: cos {float(cos):.6f} below manifest floor "
                f"{entry['min_cosine']:.6f}"
            )

    missing_pairs: list[str] = []
    for entry in manifest["models"]:
        key = entry["key"]
        for backend in entry["required_backends"]:
            if (key, backend) not in observed:
                missing_pairs.append(f"{key}@{backend}")
    if missing_pairs:
        preview = ", ".join(missing_pairs[:10])
        suffix = f" (+{len(missing_pairs) - 10} more)" if len(missing_pairs) > 10 else ""
        raise ReleaseProofValidationError(
            f"Release proof missing {len(missing_pairs)} required model/backend entries: "
            f"{preview}{suffix}"
        )

    return dict(payload)


def parse_shard(shard: str | None) -> tuple[int, int] | None:
    """Parse ``i/N`` (0-indexed ``0 <= i < N``)."""
    if shard is None:
        return None
    match = re.fullmatch(r"(\d+)/(\d+)", shard.strip())
    if not match:
        raise ValueError(f"Invalid --shard {shard!r}; expected 'i/N' (0-indexed)")
    idx, total = int(match.group(1)), int(match.group(2))
    if total < 1 or not (0 <= idx < total):
        raise ValueError(
            f"Invalid --shard {shard!r}; expected 0 <= i < N with N >= 1"
        )
    return (idx, total)


def select_models(
    manifest: Mapping[str, Any],
    *,
    models: Sequence[str] | None = None,
    shard: str | None = None,
) -> list[dict[str, Any]]:
    """Select manifest models by explicit key filter and optional ``i/N`` shard."""
    entries: list[dict[str, Any]] = list(manifest["models"])
    if models:
        wanted = set(models)
        known = {e["key"] for e in entries}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"Unknown model key(s) not in manifest: {unknown}")
        entries = [e for e in entries if e["key"] in wanted]
    parsed = parse_shard(shard)
    if parsed is not None:
        idx, total = parsed
        entries = [e for pos, e in enumerate(entries) if pos % total == idx]
    return entries


def read_pyproject_version(root: Path = ROOT) -> str:
    """Read ``[project].version`` from ``pyproject.toml``."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib  # type: ignore[import-not-found]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ReleaseProofValidationError("pyproject.toml missing [project].version")
    return version.strip()


def probe_git_sha(cwd: Path = ROOT) -> str:
    """Return current 40-char git HEAD SHA, or ``'unknown'`` outside git."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "unknown"


def merge_shards(
    shard_paths: Sequence[Path],
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    out_path: Path = DEFAULT_PROOF_PATH,
    markat_version: str | None = None,
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Merge shard JSON result files into a stamped release registry proof."""
    if not shard_paths:
        raise ReleaseProofValidationError("At least one shard JSON path is required")
    merged_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for path in shard_paths:
        if not path.is_file():
            raise ReleaseProofValidationError(f"Shard file not found: {path}")
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReleaseProofValidationError(
                f"Failed to parse shard JSON {path}: {exc}"
            ) from None
        rows = doc.get("results") if isinstance(doc, Mapping) else None
        if not isinstance(rows, list):
            raise ReleaseProofValidationError(
                f"Shard {path} must contain a JSON object with a 'results' list"
            )
        for row in rows:
            if not isinstance(row, Mapping):
                raise ReleaseProofValidationError(
                    f"Shard {path} contains non-object result row"
                )
            pair = (str(row.get("model", "")), str(row.get("backend", "")))
            if pair in seen:
                raise ReleaseProofValidationError(
                    f"Duplicate shard entry for model={pair[0]!r} backend={pair[1]!r}"
                )
            seen.add(pair)
            merged_rows.append(dict(row))

    merged_rows.sort(key=lambda r: (str(r.get("model", "")), str(r.get("backend", ""))))
    version = markat_version if markat_version is not None else read_pyproject_version(ROOT)
    sha = git_sha if git_sha is not None else probe_git_sha(ROOT)
    payload: dict[str, Any] = {
        "schema": PROOF_SCHEMA,
        "markat_version": version,
        "git_sha": sha,
        "manifest_sha256": manifest_sha256(manifest_path),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results": merged_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def render_release_registry_markdown(
    proof: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | None = None,
) -> str:
    """Deterministically render a release-verified Markdown table from *proof*."""
    domain_by_key: dict[str, str] = {}
    repo_by_key: dict[str, str] = {}
    if manifest is not None:
        for entry in manifest["models"]:
            domain_by_key[entry["key"]] = entry["domain"]
            repo_by_key[entry["key"]] = entry["repo"]

    rows = sorted(
        proof.get("results", []),
        key=lambda r: (str(r.get("model", "")), str(r.get("backend", ""))),
    )
    lines = [
        f"### Release-Verified Model Registry (`v{proof['markat_version']}`, `{str(proof['git_sha'])[:12]}`)",
        "",
        f"- **Schema:** `{proof['schema']}`",
        f"- **Manifest SHA-256:** `{proof['manifest_sha256']}`",
        f"- **Timestamp (UTC):** `{proof.get('timestamp_utc', 'unknown')}`",
        f"- **Verified Rows:** {len(rows)}",
        "",
        "| Model Key | Domain | Source | Backend | Active EPs | Base `p50` (ms) | Resolved `p50` (ms) | Speedup | SQNR (dB) | Cosine | Finite | Status |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        key = str(row["model"])
        domain = domain_by_key.get(key, str(row.get("domain", "-")))
        repo = repo_by_key.get(key, str(row.get("repo", "-")))
        eps = ", ".join(f"`{ep}`" for ep in row.get("eps_active", []))
        base_ms = row.get("baseline_p50_ms")
        res_ms = row.get("resolved_p50_ms")
        base_str = f"{float(base_ms):.3f}" if _is_real_number(base_ms) else "-"
        res_str = f"{float(res_ms):.3f}" if _is_real_number(res_ms) else "-"
        backend_label = str(row["backend"])
        if backend_label == "trt" and isinstance(row.get("trt_fp16_enable"), bool):
            prec_label = "FP16" if row["trt_fp16_enable"] else "FP32"
            backend_label = f"{backend_label} ({prec_label})"
        lines.append(
            f"| `{key}` | `{domain}` | `{repo}` | `{backend_label}` | {eps} | "
            f"{base_str} | {res_str} | {float(row['speedup']):.2f}x | "
            f"{float(row['sqnr_db']):.2f} | {float(row['cos']):.6f} | "
            f"`{row['finite']}` | `{row['status']}` |"
        )
    return "\n".join(lines)


def render_docs(
    proof_path: Path = DEFAULT_PROOF_PATH,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    docs_path: Path = DEFAULT_DOCS_PATH,
    out_path: Path | None = None,
) -> str:
    """Render the Markdown table into marker-bounded ``docs_path`` or ``out_path``."""
    manifest = load_manifest(manifest_path)
    proof = verify_release_registry_proof(
        proof_path, manifest_path=manifest_path, strict=True
    )
    table_md = render_release_registry_markdown(proof, manifest=manifest)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(table_md + "\n", encoding="utf-8")
        return table_md

    if not docs_path.is_file():
        raise ReleaseProofValidationError(f"Registry docs file not found: {docs_path}")
    doc_text = docs_path.read_text(encoding="utf-8")
    start_idx = doc_text.find(DOCS_START_MARKER)
    end_idx = doc_text.find(DOCS_END_MARKER)
    if start_idx == -1 or end_idx == -1 or start_idx >= end_idx:
        raise ReleaseProofValidationError(
            f"Docs file {docs_path} missing valid {DOCS_START_MARKER!r} / {DOCS_END_MARKER!r} markers"
        )
    before = doc_text[: start_idx + len(DOCS_START_MARKER)]
    after = doc_text[end_idx:]
    updated = f"{before}\n\n{table_md}\n\n{after}"
    docs_path.write_text(updated, encoding="utf-8")
    return table_md


def validate_colab_target(gpu: str | None, tpu: str | None) -> tuple[str, str]:
    """Validate mutually exclusive ``--gpu`` / ``--tpu`` Colab target options."""
    if gpu is not None and tpu is not None:
        raise ValueError("Specify either --gpu or --tpu, not both")
    if gpu is None and tpu is None:
        raise ValueError("--mode colab requires either --gpu or --tpu")
    if gpu is not None:
        if gpu not in VALID_COLAB_GPUS:
            raise ValueError(
                f"Unsupported Colab GPU {gpu!r}; expected one of {VALID_COLAB_GPUS}"
            )
        return ("gpu", gpu)
    assert tpu is not None
    if tpu not in VALID_COLAB_TPUS:
        raise ValueError(
            f"Unsupported Colab TPU {tpu!r}; expected one of {VALID_COLAB_TPUS}"
        )
    return ("tpu", tpu)


_COLAB_REMOTE_CUSTOM_MANIFEST = "/content/registry_manifest_custom.yaml"


def build_colab_commands(
    *,
    gpu: str | None,
    tpu: str | None,
    backends: Sequence[str],
    models: Sequence[str] | None,
    shard: str | None,
    remote_json: str = "/content/registry_shard.json",
    local_json: Path = Path("registry_shard.json"),
    archive_path: Path = Path("markat_src.tar.gz"),
    runner_script: Path = Path("_colab_registry_runner.py"),
    timeout_seconds: int = 1800,
    time_budget_s: float | None = None,
    local_manifest: Path | None = None,
    remote_manifest: str | None = None,
) -> dict[str, Any]:
    """Construct the exact ``google-colab-cli`` command sequence."""
    target_kind, target_value = validate_colab_target(gpu, tpu)
    flag = "--gpu" if target_kind == "gpu" else "--tpu"
    if local_manifest is not None and remote_manifest is None:
        remote_manifest = _COLAB_REMOTE_CUSTOM_MANIFEST
    gate_cmd = [
        "python",
        "scripts/release_registry_gate.py",
        "--mode",
        "local",
        "--backends",
        *backends,
        "--out",
        remote_json,
    ]
    if remote_manifest is not None:
        gate_cmd.extend(["--manifest", remote_manifest])
    if models:
        gate_cmd.extend(["--models", *models])
    if shard is not None:
        gate_cmd.extend(["--shard", shard])
    if time_budget_s is not None:
        gate_cmd.extend(["--time-budget-s", str(time_budget_s)])

    plan: dict[str, Any] = {
        "preflight": ["colab", "usage"],
        "accelerator": target_value,
        "target_kind": target_kind,
        "gate_cmd": gate_cmd,
        "new": ["colab", "new", flag, target_value],
        "upload": ["colab", "upload", str(archive_path), "/content/markat_src.tar.gz"],
        "exec": ["colab", "exec", "-f", str(runner_script), "--timeout", str(timeout_seconds)],
        "download": ["colab", "download", remote_json, str(local_json)],
        "stop": ["colab", "stop"],
    }
    if local_manifest is not None:
        assert remote_manifest is not None
        plan["upload_manifest"] = ["colab", "upload", str(local_manifest), remote_manifest]
    return plan


def _render_colab_runner_script(
    target_kind: str,
    gate_cmd: Sequence[str],
    *,
    export_cmd: Sequence[str] | None = None,
    extra_pip_packages: Sequence[str] = (),
) -> str:
    """Render a self-contained runner script for ``colab exec -f``."""
    extra_pkgs = (
        [
            "onnx",
            "onnxscript",
            "onnx_ir",
            "ml_dtypes",
            "onnxruntime-gpu",
            "tensorrt-cu12<11",
            "pyyaml",
            "rich",
            "sympy",
            "safetensors",
            "maturin",
            "timm",
            "transformers",
            "huggingface_hub",
        ]
        if target_kind == "gpu"
        else [
            "onnx",
            "onnxscript",
            "onnx_ir",
            "ml_dtypes",
            "absl-py",
            "onnxruntime",
            "pyyaml",
            "rich",
            "sympy",
            "safetensors",
            "maturin",
            "timm",
            "transformers",
            "huggingface_hub",
        ]
    )
    for pkg in extra_pip_packages:
        if pkg not in extra_pkgs:
            extra_pkgs.append(pkg)
    export_args = (
        [arg if arg != "python" else "__SYS_EXECUTABLE__" for arg in export_cmd]
        if export_cmd is not None
        else None
    )
    gate_args = [arg if arg != "python" else "__SYS_EXECUTABLE__" for arg in gate_cmd]
    tpu_no_deps_install = (
        'subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "jaxonnxruntime"], check=True, env=env)\n'
        if target_kind == "tpu"
        else ""
    )
    gpu_ld_setup = (
        """import site
_search_roots = list(dict.fromkeys([*site.getsitepackages(), site.getusersitepackages(), *sys.path]))
_lib_dirs = []
for _base in _search_roots:
    _bp = Path(_base)
    if not _bp.is_dir():
        continue
    for _sub in ("tensorrt_libs", "tensorrt", "nvidia/cuda_runtime/lib", "nvidia/cudnn/lib", "nvidia/cublas/lib", "nvidia/cufft/lib", "nvidia/curand/lib", "nvidia/nvjitlink/lib", "nvidia/cuda_nvrtc/lib"):
        _cand = _bp / _sub
        if _cand.is_dir():
            _lib_dirs.append(str(_cand))
if _lib_dirs:
    _prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(list(dict.fromkeys(_lib_dirs)) + ([_prev] if _prev else []))
"""
        if target_kind == "gpu"
        else ""
    )
    return f"""import os
import shutil
import subprocess
import sys
from pathlib import Path

repo_dir = Path("/content/markat_repo")
if repo_dir.exists():
    shutil.rmtree(repo_dir)
repo_dir.mkdir(parents=True)

subprocess.run(["tar", "-xzf", "/content/markat_src.tar.gz", "-C", str(repo_dir)], check=True)
env = os.environ.copy()
cargo_bin = Path.home() / ".cargo" / "bin"
if cargo_bin.exists():
    env["PATH"] = f"{{cargo_bin}}:{{env['PATH']}}"
if shutil.which("cargo", path=env["PATH"]) is None:
    subprocess.run(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
        shell=True,
        check=True,
        env=env,
    )
    env["PATH"] = f"{{cargo_bin}}:{{env['PATH']}}"

subprocess.run([sys.executable, "-m", "pip", "install", *{extra_pkgs!r}], check=True, env=env)
{tpu_no_deps_install}{gpu_ld_setup}subprocess.run(
    ["maturin", "build", "--release", "--out", str(repo_dir / "dist")],
    cwd=str(repo_dir),
    check=True,
    env=env,
)
wheels = sorted((repo_dir / "dist").glob("*.whl"))
if not wheels:
    raise RuntimeError("maturin build produced no wheel under dist/")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheels[0])],
    check=True,
    env=env,
)
subprocess.run(
    [
        sys.executable,
        "-c",
        (
            "from markat.egraph._rs_bridge import rust_extension_available; "
            "assert rust_extension_available(), 'Rust extension unavailable'; "
            "import markat._egraph_rs as _rs; print('rust_ext_ok', _rs.__version__)"
        ),
    ],
    cwd=str(repo_dir),
    check=True,
    env=env,
)

def _stream_run(cmd, **kwargs):
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        **kwargs,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


export_spec = {export_args!r}
if export_spec is not None:
    exp_cmd = [sys.executable if a == "__SYS_EXECUTABLE__" else a for a in export_spec]
    exp_rc = _stream_run(exp_cmd, cwd=str(repo_dir), env=env)
    if exp_rc != 0:
        raise SystemExit(exp_rc)

cmd = [sys.executable if a == "__SYS_EXECUTABLE__" else a for a in {gate_args!r}]
gate_rc = _stream_run(cmd, cwd=str(repo_dir), env=env)
if gate_rc != 0:
    raise SystemExit(gate_rc)
"""


def _create_source_archive(archive_path: Path, root: Path = ROOT) -> None:
    proc = subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(archive_path), "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and archive_path.is_file():
        return
    excluded = {".git", "target", ".pytest_cache", "__pycache__", ".mypy_cache", "artifacts"}
    with tarfile.open(archive_path, "w:gz") as tf:
        for item in root.iterdir():
            if item.name in excluded:
                continue
            tf.add(item, arcname=item.name)


def dispatch_colab(
    *,
    gpu: str | None,
    tpu: str | None,
    backends: Sequence[str],
    models: Sequence[str] | None = None,
    shard: str | None = None,
    local_json: Path = Path("registry_shard.json"),
    timeout_seconds: int = 1800,
    time_budget_s: float | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    runner: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Run a shard remotely on Google Colab with guaranteed ``colab stop`` cleanup."""
    exec_cmd: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] = (
        runner
        if runner is not None
        else lambda cmd: subprocess.run(list(cmd), capture_output=True, text=True, check=False)
    )
    target_kind, _ = validate_colab_target(gpu, tpu)
    for backend in backends:
        if backend not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid backend {backend!r}; expected one of {sorted(VALID_BACKENDS)}"
            )

    manifest_p = Path(manifest_path)
    is_custom_manifest = manifest_p.resolve() != DEFAULT_MANIFEST_PATH.resolve()
    if is_custom_manifest and not manifest_p.is_file():
        raise FileNotFoundError(f"Custom manifest file not found: {manifest_p}")
    remote_manifest = _COLAB_REMOTE_CUSTOM_MANIFEST if is_custom_manifest else None
    with tempfile.TemporaryDirectory(prefix="markat_reg_colab_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive_path = tmp_path / "markat_src.tar.gz"
        runner_script = tmp_path / "colab_registry_runner.py"
        plan = build_colab_commands(
            gpu=gpu,
            tpu=tpu,
            backends=backends,
            models=models,
            shard=shard,
            local_json=local_json,
            archive_path=archive_path,
            runner_script=runner_script,
            timeout_seconds=timeout_seconds,
            time_budget_s=time_budget_s,
            local_manifest=(manifest_p if is_custom_manifest else None),
            remote_manifest=remote_manifest,
        )
        export_cmd = [
            "python",
            "scripts/release_registry_gate.py",
            "--mode",
            "export",
        ]
        if remote_manifest is not None:
            export_cmd.extend(["--manifest", remote_manifest])
        if models:
            export_cmd.extend(["--models", *models])
        if shard is not None:
            export_cmd.extend(["--shard", shard])
        extra_pip_packages: list[str] = []
        if manifest_p.is_file():
            selected_entries = select_models(
                load_manifest(manifest_p), models=models, shard=shard
            )
            if any(entry.get("loader") == "lerobot" for entry in selected_entries):
                extra_pip_packages.extend(["lerobot", "num2words"])
        runner_script.write_text(
            _render_colab_runner_script(
                target_kind,
                plan["gate_cmd"],
                export_cmd=export_cmd,
                extra_pip_packages=extra_pip_packages,
            ),
            encoding="utf-8",
        )
        if runner is None:
            local_json.parent.mkdir(parents=True, exist_ok=True)
            _create_source_archive(archive_path)

        def _run_checked(cmd: Sequence[str], stage: str) -> subprocess.CompletedProcess[str]:
            proc = exec_cmd(cmd)
            if proc.returncode != 0:
                detail = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
                raise RuntimeError(
                    f"Colab {stage} failed (exit={proc.returncode}): {' '.join(cmd)}\n{detail}"
                )
            return proc

        _run_checked(plan["preflight"], "usage preflight")
        _run_checked(plan["new"], "new")
        exec_error: BaseException | None = None
        try:
            _run_checked(plan["upload"], "upload")
            if "upload_manifest" in plan:
                _run_checked(plan["upload_manifest"], "upload manifest")
            try:
                _run_checked(plan["exec"], "exec")
            except RuntimeError as exec_exc:
                if "Colab exec failed (exit=" in str(exec_exc):
                    exec_cmd(plan["download"])
                raise
            _run_checked(plan["download"], "download")
        except BaseException as exc:
            exec_error = exc
            raise
        finally:
            stop_proc = exec_cmd(plan["stop"])
            if stop_proc.returncode != 0 and exec_error is None:
                raise RuntimeError(
                    f"Colab stop failed (exit={stop_proc.returncode}): "
                    f"{stop_proc.stderr or stop_proc.stdout}"
                )
        return plan


def _collect_external_locations(model_or_graph: Any, seen: set[str]) -> None:
    from markat.ponnx.external_data import collect_external_locations

    for rel_loc in collect_external_locations(model_or_graph):
        seen.add(rel_loc)


_AV_ONNX_FILENAME_HINTS: dict[str, str] = {
    "sparsedrive_backbone": "sparsedrive_backbone.onnx",
    "diffusion_planner_encoder": "diffusion_planner_encoder.onnx",
    "bevformer_tiny": "bevformer_tiny_fixed.onnx",
    "uniad_stage6": "engines/stage6.onnx",
    "openpilot_supercombo": "0468a55e-bf03-45c9-a32e-e5d05f42b412/24576/big_driving_supercombo.onnx",
}


def _collect_base_choices(ponnx_model: Any) -> dict[str, int]:
    """Return baseline choice index ``0`` for every ``choice_group_id`` in *ponnx_model*."""
    from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN

    base_choices: dict[str, int] = {}
    for node in ponnx_model.graph.node:
        if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN:
            gid = next(
                (a.s.decode("utf-8") for a in node.attribute if a.name == "choice_group_id"),
                "",
            )
            if gid and gid not in base_choices:
                base_choices[gid] = 0
    return base_choices


def _load_external_onnx_adapter(entry: Mapping[str, Any]) -> tuple[Any, tuple[Any, ...]]:
    """Explicit adapter for external ONNX AV repos (requires ``huggingface_hub``)."""
    from pathlib import PurePosixPath
    import onnx

    repo = entry["repo"]
    try:
        from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Adapter 'av_onnx' for {entry['key']!r} ({repo}) requires huggingface_hub. "
            "Install with: pip install huggingface_hub"
        ) from exc
    onnx_files = [f for f in list_repo_files(repo) if f.endswith(".onnx")]
    if not onnx_files:
        raise RuntimeError(f"No .onnx file found in Hugging Face repo {repo!r} for {entry['key']!r}")
    hint = _AV_ONNX_FILENAME_HINTS.get(entry["key"])
    key_stem = entry["key"].lower()
    matched = [f for f in onnx_files if key_stem in Path(f).stem.lower()]
    if hint is not None and hint in onnx_files:
        chosen = hint
    elif len(matched) == 1:
        chosen = matched[0]
    elif len(matched) > 1:
        raise RuntimeError(
            f"Ambiguous .onnx files matched stem {key_stem!r} in {repo!r}: {matched}"
        )
    elif len(onnx_files) == 1:
        chosen = onnx_files[0]
    else:
        raise RuntimeError(
            f"Multiple .onnx files found in {repo!r} for {entry['key']!r} with no stem match: "
            f"{onnx_files}"
        )
    with tempfile.TemporaryDirectory(prefix="markat_hf_onnx_") as tmp_dir:
        local_path = hf_hub_download(repo_id=repo, filename=chosen, local_dir=tmp_dir)
        meta_proto = onnx.load(local_path, load_external_data=False)
        ext_locs: set[str] = set()
        _collect_external_locations(meta_proto, ext_locs)
        chosen_parent = PurePosixPath(chosen).parent
        for rel_loc in sorted(ext_locs):
            rel_posix = PurePosixPath(rel_loc)
            if rel_posix.is_absolute() or ".." in rel_posix.parts:
                raise RuntimeError(
                    f"Unsafe external data location {rel_loc!r} referenced by {chosen!r}"
                )
            sidecar_repo_path = (
                rel_loc if str(chosen_parent) == "." else str(chosen_parent / rel_loc)
            )
            hf_hub_download(repo_id=repo, filename=sidecar_repo_path, local_dir=tmp_dir)
        return onnx.load(local_path, load_external_data=True), ()


_HIVT_CKPT_SHA256: dict[int, str] = {
    128: "c00d54fecb4b4965f1951975939e2ddb94861f62dd33fdc1e92e77acb56d8b3a",
    64: "626c5442a9f6388b959d7618e03c3dc979a9ef9674e35cec5322d83e33e2a350",
}
_HIVT_ALLOWED_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("torch", "FloatStorage"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("pytorch_lightning.callbacks.model_checkpoint", "ModelCheckpoint"),
    }
)
_TIMING_PAIRS = 5
_TIMING_WARMUP_ITERS = 2
_TIMING_TIMED_ITERS = 5


def _load_real_model_and_inputs(entry: Mapping[str, Any]) -> tuple[Any, tuple[Any, ...]]:
    """Load real pretrained weights and deterministic inputs for a manifest entry."""
    import torch

    torch.manual_seed(42)
    loader = entry["loader"]
    repo = entry["repo"]
    key = entry["key"]
    shape = tuple(int(d) for d in entry["input_shape"])

    if loader == "timm":
        import timm  # type: ignore[import-not-found]

        model = timm.create_model(repo.removeprefix("timm/"), pretrained=True).eval()
        return model, (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_image":
        import torch.nn as nn
        from transformers import AutoModel  # type: ignore[import-not-found]

        inner = AutoModel.from_pretrained(repo).eval()

        class _ImgWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                out = self.m(pixel_values=x)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        return _ImgWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_det":
        import torch.nn as nn
        from transformers import AutoModelForObjectDetection  # type: ignore[import-not-found]

        inner = AutoModelForObjectDetection.from_pretrained(repo).eval()

        class _DetWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                out = self.m(pixel_values=x)
                if hasattr(out, "pred_boxes") and out.pred_boxes is not None:
                    return out.logits, out.pred_boxes
                return out.logits if hasattr(out, "logits") else out[0]

        return _DetWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_seg":
        import torch.nn as nn

        if "mask2former" in repo.lower():
            from transformers import AutoModelForUniversalSegmentation  # type: ignore[import-not-found]

            inner = AutoModelForUniversalSegmentation.from_pretrained(repo).eval()

            class _UnivSegWrap(nn.Module):
                def __init__(self, m: Any) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, x: Any) -> Any:
                    out = self.m(pixel_values=x)
                    return out.class_queries_logits, out.masks_queries_logits

            return _UnivSegWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

        from transformers import AutoModelForSemanticSegmentation  # type: ignore[import-not-found]

        try:
            inner = AutoModelForSemanticSegmentation.from_pretrained(repo).eval()
        except ValueError:
            from transformers import AutoModelForUniversalSegmentation  # type: ignore[import-not-found]

            inner = AutoModelForUniversalSegmentation.from_pretrained(repo).eval()

            class _UnivSegFallbackWrap(nn.Module):
                def __init__(self, m: Any) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, x: Any) -> Any:
                    out = self.m(pixel_values=x)
                    return out.class_queries_logits, out.masks_queries_logits

            return _UnivSegFallbackWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

        class _SegWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                out = self.m(pixel_values=x)
                return out.logits if hasattr(out, "logits") else out[0]

        return _SegWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_depth":
        import torch.nn as nn
        from transformers import AutoModelForDepthEstimation  # type: ignore[import-not-found]

        inner = AutoModelForDepthEstimation.from_pretrained(repo).eval()

        class _DepthWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                out = self.m(pixel_values=x)
                return out.predicted_depth if hasattr(out, "predicted_depth") else out[0]

        return _DepthWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_pose":
        import torch.nn as nn
        from transformers import VitPoseForPoseEstimation  # type: ignore[import-not-found]

        inner = VitPoseForPoseEstimation.from_pretrained(repo).eval()
        pixel_values = torch.randn(*shape, dtype=torch.float32)
        if "plus" in key.lower() or "dataset_index=0" in str(entry.get("notes", "")):
            class _PosePlusWrap(nn.Module):
                def __init__(self, m: Any) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, x: Any, dataset_index: Any) -> Any:
                    return self.m(pixel_values=x, dataset_index=dataset_index).heatmaps

            return _PosePlusWrap(inner).eval(), (pixel_values, torch.tensor([0], dtype=torch.long))

        class _PoseWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                return self.m(pixel_values=x).heatmaps

        return _PoseWrap(inner).eval(), (pixel_values,)

    if loader == "hf_clip_vis":
        import torch.nn as nn
        from transformers import CLIPVisionModel  # type: ignore[import-not-found]

        inner = CLIPVisionModel.from_pretrained(repo).eval()

        class _ClipVisWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                out = self.m(pixel_values=x)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        return _ClipVisWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_vlm_vision":
        import torch.nn as nn
        from transformers import AutoModel  # type: ignore[import-not-found]

        full = AutoModel.from_pretrained(repo).eval()
        inner = getattr(full, "vision_model", full).eval().float()

        class _VlmVisWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                out = self.m(pixel_values=x)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        return _VlmVisWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_sam_vision":
        import torch.nn as nn
        from transformers import Sam2Model  # type: ignore[import-not-found]

        full = Sam2Model.from_pretrained(repo).eval()
        inner = getattr(full, "vision_encoder", full).eval()

        class _SamVisWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                out = self.m(x)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        return _SamVisWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_audio":
        import torch.nn as nn

        repo_l = repo.lower()
        if "whisper" in repo_l:
            from transformers import WhisperModel  # type: ignore[import-not-found]

            inner = WhisperModel.from_pretrained(repo).encoder.eval()
        elif "wav2vec2" in repo_l or "hubert" in repo_l:
            from transformers import AutoModel  # type: ignore[import-not-found]

            inner = AutoModel.from_pretrained(repo).eval()

            class _WaveformAudioWrap(nn.Module):
                def __init__(self, m: Any) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, x: Any) -> Any:
                    out = self.m(input_values=x)
                    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

            return _WaveformAudioWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)
        elif "clap" in repo_l:
            from transformers import AutoModel  # type: ignore[import-not-found]

            full = AutoModel.from_pretrained(repo).eval()
            inner = getattr(full, "audio_model", full).eval()

            class _ClapAudioWrap(nn.Module):
                def __init__(self, m: Any) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, x: Any) -> Any:
                    out = self.m(input_features=x)
                    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

            return _ClapAudioWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)
        else:
            from transformers import AutoModel  # type: ignore[import-not-found]

            full = AutoModel.from_pretrained(repo).eval()
            inner = getattr(full, "encoder", getattr(full, "audio_model", full)).eval()

        class _AudioWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                out = self.m(x)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        return _AudioWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "hf_slm":
        import torch.nn as nn
        from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

        inner = AutoModelForCausalLM.from_pretrained(repo).eval().float()

        class _SlmWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, input_ids: Any) -> Any:
                return self.m(input_ids=input_ids, use_cache=False).logits

        return _SlmWrap(inner).eval(), (torch.randint(0, 1000, shape, dtype=torch.long),)

    if loader == "hf_timeseries":
        import torch.nn as nn
        from transformers import AutoModel  # type: ignore[import-not-found]

        full = AutoModel.from_pretrained(repo).eval()
        inner = getattr(full, "encoder", full).eval()
        is_token_encoder = "chronos" in repo.lower() or hasattr(inner, "embed_tokens")

        class _TsTokenWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, input_ids: Any) -> Any:
                out = self.m(input_ids=input_ids)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        if is_token_encoder:
            return _TsTokenWrap(inner).eval(), (torch.randint(0, 1000, shape, dtype=torch.long),)

        class _TsWrap(nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: Any) -> Any:
                if hasattr(self.m, "config") and hasattr(self.m.config, "prediction_length"):
                    out = self.m(past_values=x)
                    return out.prediction_outputs if hasattr(out, "prediction_outputs") else out[0]
                out = self.m(x)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        return _TsWrap(inner).eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "av_onnx":
        return _load_external_onnx_adapter(entry)

    if loader == "av_wayformer":
        import torch.nn as nn
        import torch.nn.functional as F
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        ckpt_path = hf_hub_download(repo, "brier_fde=1.45.ckpt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else {}
        sa_groups = sorted({
            ".".join(k.split(".")[:3])
            for k in sd
            if k.startswith("perceiver_encoder.self_attn_") and k.endswith(".attention.q_proj.weight")
        })

        class _WayFormerBlock(nn.Module):
            def __init__(self, d_model: int = 256, nhead: int = 8, ffn_dim: int = 1024) -> None:
                super().__init__()
                self.norm1 = nn.LayerNorm(d_model)
                self.q_proj = nn.Linear(d_model, d_model)
                self.k_proj = nn.Linear(d_model, d_model)
                self.v_proj = nn.Linear(d_model, d_model)
                self.o_proj = nn.Linear(d_model, d_model)
                self.nhead = nhead
                self.d_head = d_model // nhead
                self.norm2 = nn.LayerNorm(d_model)
                self.ffn1 = nn.Linear(d_model, ffn_dim)
                self.ffn2 = nn.Linear(ffn_dim, d_model)

            def forward(self, x: Any) -> Any:
                b, n, c = x.shape
                h = self.norm1(x)
                q = self.q_proj(h).view(b, n, self.nhead, self.d_head).transpose(1, 2)
                k = self.k_proj(h).view(b, n, self.nhead, self.d_head).transpose(1, 2)
                v = self.v_proj(h).view(b, n, self.nhead, self.d_head).transpose(1, 2)
                attn = F.scaled_dot_product_attention(q, k, v)
                out = self.o_proj(attn.transpose(1, 2).contiguous().view(b, n, c))
                x = x + out
                return x + self.ffn2(F.gelu(self.ffn1(self.norm2(x))))

        class _WayFormerEnc(nn.Module):
            def __init__(self, n_layers: int) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([_WayFormerBlock() for _ in range(n_layers)])
                self.out_norm = nn.LayerNorm(256)

            def forward(self, x: Any) -> Any:
                for blk in self.blocks:
                    x = blk(x)
                return self.out_norm(x)

        if not sa_groups:
            raise RuntimeError(
                f"WayFormer checkpoint {ckpt_path} in {repo!r} missing expected "
                "'perceiver_encoder.self_attn_*.attention.q_proj.weight' keys"
            )
        wf = _WayFormerEnc(len(sa_groups))
        if "perceiver_encoder.out_norm.weight" in sd and "perceiver_encoder.out_norm.bias" in sd:
            wf.out_norm.weight.data.copy_(sd["perceiver_encoder.out_norm.weight"])
            wf.out_norm.bias.data.copy_(sd["perceiver_encoder.out_norm.bias"])
        else:
            wf.out_norm = nn.Identity()
        for idx, grp in enumerate(sa_groups[: len(wf.blocks)]):
            blk = wf.blocks[idx]
            ap = f"{grp}.0.module"
            fp = f"{grp}.1.module"
            required_keys = [
                f"{ap}.norm.weight",
                f"{ap}.norm.bias",
                *(f"{ap}.attention.{proj}.weight" for proj in ("q_proj", "k_proj", "v_proj", "o_proj")),
                *(f"{ap}.attention.{proj}.bias" for proj in ("q_proj", "k_proj", "v_proj", "o_proj")),
                f"{fp}.0.weight",
                f"{fp}.0.bias",
                f"{fp}.1.weight",
                f"{fp}.1.bias",
                f"{fp}.3.weight",
                f"{fp}.3.bias",
            ]
            missing = [k for k in required_keys if k not in sd]
            if missing:
                raise RuntimeError(
                    f"WayFormer checkpoint {ckpt_path} in {repo!r} missing required keys "
                    f"for {grp!r}: {missing}"
                )
            blk.norm1.weight.data.copy_(sd[f"{ap}.norm.weight"])
            blk.norm1.bias.data.copy_(sd[f"{ap}.norm.bias"])
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(blk, proj).weight.data.copy_(sd[f"{ap}.attention.{proj}.weight"])
                getattr(blk, proj).bias.data.copy_(sd[f"{ap}.attention.{proj}.bias"])
            blk.norm2.weight.data.copy_(sd[f"{fp}.0.weight"])
            blk.norm2.bias.data.copy_(sd[f"{fp}.0.bias"])
            blk.ffn1.weight.data.copy_(sd[f"{fp}.1.weight"])
            blk.ffn1.bias.data.copy_(sd[f"{fp}.1.bias"])
            blk.ffn2.weight.data.copy_(sd[f"{fp}.3.weight"])
            blk.ffn2.bias.data.copy_(sd[f"{fp}.3.bias"])
        return wf.eval(), (torch.randn(*shape, dtype=torch.float32),)

    if loader == "slam_keypoint":
        import torch.nn as nn
        from transformers import SuperPointForKeypointDetection  # type: ignore[import-not-found]

        sp = SuperPointForKeypointDetection.from_pretrained(repo).eval()

        class _SPDense(nn.Module):
            def __init__(self, inner: Any) -> None:
                super().__init__()
                self.encoder = inner.encoder
                self.kp = inner.keypoint_decoder
                self.desc = inner.descriptor_decoder

            def forward(self, pixel_values: Any) -> Any:
                enc = self.encoder(pixel_values)[0]
                scores = self.kp.conv_score_b(self.kp.relu(self.kp.conv_score_a(enc)))
                d = self.desc.conv_descriptor_b(self.desc.relu(self.desc.conv_descriptor_a(enc)))
                return scores, nn.functional.normalize(d, p=2, dim=1)

        return _SPDense(sp).eval(), (torch.rand(*shape, dtype=torch.float32),)

    if loader == "lerobot":
        import torch.nn as nn

        if "act_aloha" in key:
            from lerobot.policies.act.modeling_act import ACTPolicy  # type: ignore[import-not-found]

            pol = ACTPolicy.from_pretrained(repo).eval()

            class _ActWrap(nn.Module):
                def __init__(self, inner: Any) -> None:
                    super().__init__()
                    self.model = inner.model

                def forward(self, state: Any, img: Any) -> Any:
                    return self.model({"observation.state": state, "observation.images": [img]})[0]

            return _ActWrap(pol).eval(), (torch.randn(1, 14), torch.randn(*shape, dtype=torch.float32))
        if "diffusion_pusht" in key:
            from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # type: ignore[import-not-found]

            pol = DiffusionPolicy.from_pretrained(repo).eval()
            horizon = pol.config.horizon
            act_dim = pol.config.action_feature.shape[0]
            try:
                in_feats = int(pol.diffusion.unet.down_modules[0][0].cond_encoder[1].in_features)
                step_dim = int(pol.config.diffusion_step_embed_dim)
                cond_dim = in_feats - step_dim
            except (AttributeError, IndexError, TypeError, ValueError) as exc:
                import warnings

                cond_dim = int(shape[-1])
                warnings.warn(
                    f"{key}: failed to infer diffusion_pusht cond_dim from UNet "
                    f"({type(exc).__name__}: {exc}); falling back to shape[-1]={cond_dim}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if cond_dim <= 0:
                raise RuntimeError(
                    f"{key}: invalid inferred diffusion_pusht cond_dim={cond_dim}"
                )

            class _DiffWrap(nn.Module):
                def __init__(self, inner: Any) -> None:
                    super().__init__()
                    self.unet = inner.diffusion.unet

                def forward(self, sample: Any, timestep: Any, global_cond: Any) -> Any:
                    return self.unet(sample, timestep, global_cond=global_cond)

            return _DiffWrap(pol).eval(), (
                torch.randn(1, horizon, act_dim),
                torch.tensor([5], dtype=torch.long),
                torch.randn(1, cond_dim),
            )
        if "smolvla" in key:
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # type: ignore[import-not-found]

            pol = SmolVLAPolicy.from_pretrained(repo).eval()
            ve = pol.model.vlm_with_expert.get_vlm_model().vision_model.eval().float()

            class _SmolVlaVisWrap(nn.Module):
                def __init__(self, inner: Any) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, pixel_values: Any) -> Any:
                    return self.inner(pixel_values=pixel_values).last_hidden_state

            return _SmolVlaVisWrap(ve).eval(), (torch.randn(*shape, dtype=torch.float32),)
        raise RuntimeError(f"Unsupported lerobot model key {key!r} ({repo})")

    if loader in ("av_hivt_decoder", "av_hivt_temporal"):
        import pickle
        import types
        import urllib.request
        import torch.nn as nn
        import torch.nn.functional as F

        dim = int(shape[-1])
        if dim not in (64, 128, 256):
            raise RuntimeError(f"Unsupported HiVT dim={dim} for {key!r}")
        ckpt_dim = 128 if (loader == "av_hivt_temporal" or dim == 256) else 64
        ckpt_urls = {
            128: "https://raw.githubusercontent.com/ZikangZhou/HiVT/main/checkpoints/HiVT-128/checkpoints/epoch%3D63-step%3D411903.ckpt",
            64: "https://raw.githubusercontent.com/ZikangZhou/HiVT/main/checkpoints/HiVT-64/checkpoints/epoch%3D63-step%3D411903.ckpt",
        }
        cache_dir = Path.home() / ".cache" / "markat" / "hivt"
        cache_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = cache_dir / f"HiVT-{ckpt_dim}-epoch63.ckpt"
        expected_sha = _HIVT_CKPT_SHA256[ckpt_dim]
        if not ckpt_path.is_file():
            tmp_ckpt = ckpt_path.with_suffix(".ckpt.tmp")
            try:
                digest = hashlib.sha256()
                with urllib.request.urlopen(ckpt_urls[ckpt_dim], timeout=120) as resp:
                    with tmp_ckpt.open("wb") as fh:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            fh.write(chunk)
                            digest.update(chunk)
                actual_sha = digest.hexdigest()
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"HiVT-{ckpt_dim} checkpoint SHA-256 mismatch: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
                tmp_ckpt.replace(ckpt_path)
            except BaseException:
                tmp_ckpt.unlink(missing_ok=True)
                raise
        else:
            cached_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            if cached_sha != expected_sha:
                raise RuntimeError(
                    f"Cached HiVT-{ckpt_dim} checkpoint SHA-256 mismatch: "
                    f"expected {expected_sha}, got {cached_sha}"
                )

        class _SafeUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                key_pair = (module, name)
                if key_pair not in _HIVT_ALLOWED_PICKLE_GLOBALS:
                    raise pickle.UnpicklingError(
                        f"Disallowed pickle global in HiVT checkpoint: {module}.{name}"
                    )
                if key_pair == ("pytorch_lightning.callbacks.model_checkpoint", "ModelCheckpoint"):
                    return lambda *_a, **_k: None
                return super().find_class(module, name)

        safe_pickle = types.SimpleNamespace(
            __name__="safe_hivt_pickle",
            Unpickler=_SafeUnpickler,
            load=lambda f, **kwargs: _SafeUnpickler(f, **kwargs).load(),
            PersistentLoad=None,
        )
        ckpt = torch.load(
            str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=safe_pickle
        )
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else {}
        if not isinstance(sd, Mapping) or not sd:
            raise RuntimeError(f"HiVT checkpoint {ckpt_path} contains no state_dict")

        if loader == "av_hivt_decoder":
            future_steps = 30
            num_modes = 6
            hidden = ckpt_dim

            class _HiVTMLPDecoderWrap(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.hidden_size = hidden
                    self.num_modes = num_modes
                    self.future_steps = future_steps
                    self.aggr_embed = nn.Sequential(
                        nn.Linear(hidden * 2, hidden),
                        nn.LayerNorm(hidden),
                        nn.ReLU(inplace=False),
                    )
                    self.loc = nn.Sequential(
                        nn.Linear(hidden, hidden),
                        nn.LayerNorm(hidden),
                        nn.ReLU(inplace=False),
                        nn.Linear(hidden, future_steps * 2),
                    )
                    self.scale = nn.Sequential(
                        nn.Linear(hidden, hidden),
                        nn.LayerNorm(hidden),
                        nn.ReLU(inplace=False),
                        nn.Linear(hidden, future_steps * 2),
                    )
                    self.pi = nn.Sequential(
                        nn.Linear(hidden * 2, hidden),
                        nn.LayerNorm(hidden),
                        nn.ReLU(inplace=False),
                        nn.Linear(hidden, hidden),
                        nn.LayerNorm(hidden),
                        nn.ReLU(inplace=False),
                        nn.Linear(hidden, 1),
                    )

                def forward(self, concat_embed: Any) -> Any:
                    local_e, global_single = torch.split(concat_embed, self.hidden_size, dim=-1)
                    local_exp = local_e.unsqueeze(0).expand(self.num_modes, -1, -1)
                    global_exp = global_single.unsqueeze(0).expand(self.num_modes, -1, -1)
                    pi = self.pi(torch.cat((local_exp, global_exp), dim=-1)).squeeze(-1).t()
                    out = self.aggr_embed(torch.cat((global_exp, local_exp), dim=-1))
                    loc = self.loc(out).view(self.num_modes, -1, self.future_steps, 2)
                    scale = (
                        F.elu(self.scale(out), alpha=1.0).view(self.num_modes, -1, self.future_steps, 2)
                        + 1.001
                    )
                    return torch.cat((loc, scale), dim=-1), pi

            dec_mod = _HiVTMLPDecoderWrap().eval()
            dec_sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
            missing, unexpected = dec_mod.load_state_dict(dec_sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"HiVT MLPDecoder checkpoint mismatch for {key!r}: "
                    f"missing={missing}, unexpected={unexpected}"
                )
            return dec_mod, (torch.randn(*shape, dtype=torch.float32),)

        # av_hivt_temporal: HiVT-128 4-layer TemporalEncoder stack
        hist_steps = int(shape[0])
        num_layers = 4
        prefix = "local_encoder.temporal_encoder."

        class _HiVTTemporalLayer(nn.Module):
            def __init__(self, embed_dim: int = 128, num_heads: int = 8) -> None:
                super().__init__()
                self.self_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads)
                self.linear1 = nn.Linear(embed_dim, embed_dim * 4)
                self.linear2 = nn.Linear(embed_dim * 4, embed_dim)
                self.norm1 = nn.LayerNorm(embed_dim)
                self.norm2 = nn.LayerNorm(embed_dim)

            def forward(self, x: Any, attn_mask: Any) -> Any:
                h = self.norm1(x)
                sa = self.self_attn(h, h, h, attn_mask=attn_mask, need_weights=False)[0]
                x = x + sa
                x = x + self.linear2(F.relu(self.linear1(self.norm2(x))))
                return x

        class _HiVTTemporalEncoderWrap(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cls_token = nn.Parameter(torch.zeros(1, 1, ckpt_dim))
                self.pos_embed = nn.Parameter(torch.zeros(hist_steps + 1, 1, ckpt_dim))
                self.register_buffer("attn_mask", torch.zeros(hist_steps + 1, hist_steps + 1))
                self.layers = nn.ModuleList(
                    [_HiVTTemporalLayer(embed_dim=ckpt_dim, num_heads=8) for _ in range(num_layers)]
                )
                self.norm = nn.LayerNorm(ckpt_dim)

            def forward(self, x: Any) -> Any:
                cls_exp = self.cls_token.expand(-1, x.shape[1], -1)
                h = torch.cat((x, cls_exp), dim=0) + self.pos_embed
                for layer in self.layers:
                    h = layer(h, self.attn_mask)
                return self.norm(h)[-1]

        temp_mod = _HiVTTemporalEncoderWrap().eval()
        mapped_sd: dict[str, Any] = {}
        for k, v in sd.items():
            if not k.startswith(prefix):
                continue
            rel = k[len(prefix):]
            if rel in ("padding_token",):
                continue
            if rel.startswith("transformer_encoder.layers."):
                mapped_sd[rel[len("transformer_encoder."):]] = v
            elif rel.startswith("transformer_encoder.norm."):
                mapped_sd[rel[len("transformer_encoder."):]] = v
            else:
                mapped_sd[rel] = v
        missing, unexpected = temp_mod.load_state_dict(mapped_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"HiVT TemporalEncoder checkpoint mismatch for {key!r}: "
                f"missing={missing}, unexpected={unexpected}"
            )
        return temp_mod, (torch.randn(*shape, dtype=torch.float32),)

    if loader == "av_qcnet_mlp":
        raise RuntimeError(
            f"External AV checkpoint adapter {loader!r} for {key!r} ({repo}) requires "
            "upstream Google Drive checkpoint."
        )

    if loader == "slam_matcher":
        raise RuntimeError(
            f"External SLAM adapter {loader!r} for {key!r} ({repo}) requires "
            "upstream lightglue package and checkpoint weights."
        )

    raise ValueError(
        f"Unsupported loader {loader!r} for model {key!r} ({repo})"
    )


def _cmd_export(args: argparse.Namespace) -> int:
    import numpy as np
    import onnx
    from markat.ponnx import export_ponnx, materialize_onnx, validate_ponnx
    from markat.ponnx.materializer import (
        EXTERNAL_DATA_THRESHOLD_BYTES,
        estimate_proto_bytes,
    )

    manifest = load_manifest(args.manifest)
    entries = select_models(manifest, models=args.models, shard=args.shard)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        model, inputs = _load_real_model_and_inputs(entry)
        if isinstance(model, onnx.ModelProto):
            from markat.ponnx.onnx_importer import import_onnx_to_ponnx

            ponnx_model, _ = import_onnx_to_ponnx(
                model,
                precision_choices=("fp16", "int8_dynamic", "int8_qdq"),
                max_chunk_nodes=64,
            )
        else:
            import torch
            import torch.nn as nn

            if isinstance(model, nn.Module):
                model = model.cpu().eval()
            calib_samples: list[tuple[Any, ...]] = []
            if inputs:
                base_tuple = tuple(inputs)
                calib_samples.append(base_tuple)
                for s_idx in range(1, 8):
                    gen = torch.Generator(device="cpu").manual_seed(1000 + s_idx)
                    synth: list[Any] = []
                    for item in base_tuple:
                        if isinstance(item, torch.Tensor) and item.is_floating_point():
                            if item.numel() > 0:
                                f_item = item.detach().float()
                                lo = float(f_item.min().item())
                                hi = float(f_item.max().item())
                                mean = float(f_item.mean().item())
                                std = float(f_item.std().item()) if item.numel() > 1 else 1.0
                                std = std if std > 1e-6 else 1.0
                                val = (torch.randn(item.shape, generator=gen, dtype=torch.float32) * std + mean).clamp(lo, hi)
                                synth.append(val.to(item.dtype))
                            else:
                                synth.append(item)
                        else:
                            synth.append(item)
                    calib_samples.append(tuple(synth))
            ponnx_model, _ = export_ponnx(
                model,
                inputs,
                portable=True,
                max_k=6,
                num_workers=4,
                calibration_data=calib_samples or None,
            )
        report = validate_ponnx(ponnx_model)
        if not report.valid:
            raise ValueError(f"Export validation failed for {entry['key']}: {report.issues}")
        ponnx_path = out_dir / f"{entry['key']}.ponnx"
        if estimate_proto_bytes(ponnx_model) >= EXTERNAL_DATA_THRESHOLD_BYTES:
            clone = onnx.ModelProto()
            clone.CopyFrom(ponnx_model)
            onnx.save_model(
                clone,
                str(ponnx_path),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=f"{ponnx_path.name}.data",
                size_threshold=1024,
            )
        else:
            ponnx_path.write_bytes(ponnx_model.SerializeToString())

        base_onnx, _ = materialize_onnx(
            ponnx_model,
            _collect_base_choices(ponnx_model),
            base_dir=out_dir,
        )
        init_names = {init.name for init in base_onnx.graph.initializer if init.name}
        graph_inputs = [vi.name for vi in base_onnx.graph.input if vi.name not in init_names]
        if inputs:
            feed = {
                name: t.detach().cpu().numpy()
                for name, t in zip(graph_inputs, inputs)
            }
        else:
            from markat.resolve.pipeline import synthesize_ponnx_input_feed

            feed = synthesize_ponnx_input_feed(base_onnx, seed=42)
        np.savez(out_dir / f"{entry['key']}_feed.npz", **feed)
        print(f"exported {entry['key']} -> {ponnx_path}", flush=True)
    return 0


def _compute_parity(ref: Sequence[Any], got: Sequence[Any]) -> tuple[float, float, bool]:
    """Compute strict per-output parity floors without flat cross-head concatenation."""
    import numpy as np

    if not ref or len(ref) != len(got):
        return (float("-inf"), 0.0, False)
    min_sqnr = 150.0
    min_cos = 1.0
    for ref_item, got_item in zip(ref, got):
        r_arr = np.asarray(ref_item)
        g_arr = np.asarray(got_item)
        r_is_float = bool(np.issubdtype(r_arr.dtype, np.floating))
        g_is_float = bool(np.issubdtype(g_arr.dtype, np.floating))
        if r_is_float != g_is_float:
            return (float("-inf"), 0.0, False)
        if not r_is_float:
            if r_arr.dtype != g_arr.dtype or r_arr.shape != g_arr.shape or not bool(
                np.array_equal(r_arr, g_arr)
            ):
                return (float("-inf"), 0.0, False)
            continue
        r_flat = r_arr.astype(np.float64, copy=False).ravel()
        g_flat = g_arr.astype(np.float64, copy=False).ravel()
        if r_flat.shape != g_flat.shape or not (
            bool(np.all(np.isfinite(r_flat))) and bool(np.all(np.isfinite(g_flat)))
        ):
            return (float("-inf"), 0.0, False)
        diff = r_flat - g_flat
        sig_pow = float(np.dot(r_flat, r_flat))
        noise_pow = float(np.dot(diff, diff))
        sqnr = (
            150.0
            if noise_pow == 0.0
            else float(10.0 * math.log10(max(sig_pow, 1e-30) / noise_pow))
        )
        denom = float(np.linalg.norm(r_flat) * np.linalg.norm(g_flat))
        cos = 1.0 if denom == 0.0 else float(np.dot(r_flat, g_flat) / denom)
        min_sqnr = min(min_sqnr, sqnr)
        min_cos = min(min_cos, cos)
    return (min_sqnr, min_cos, True)


def _save_or_bytes_source(
    model: Any,
    tmp_dir: Path,
    stem: str,
    *,
    force_path: bool = False,
) -> tuple[str | bytes, int]:
    """Return ``(session_source, artifact_bytes)`` handling >2 GiB external-data models or ``force_path``."""
    import onnx
    from markat.ponnx.materializer import (
        EXTERNAL_DATA_THRESHOLD_BYTES,
        estimate_proto_bytes,
    )

    est = estimate_proto_bytes(model)
    if est >= EXTERNAL_DATA_THRESHOLD_BYTES:
        out_path = tmp_dir / f"{stem}.onnx"
        data_name = f"{stem}.onnx.data"
        clone = onnx.ModelProto()
        clone.CopyFrom(model)
        onnx.save_model(
            clone,
            str(out_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_name,
            size_threshold=1024,
        )
        total = out_path.stat().st_size
        sidecar = tmp_dir / data_name
        if sidecar.exists():
            total += sidecar.stat().st_size
        return str(out_path), total
    raw = model.SerializeToString()
    if force_path:
        out_path = tmp_dir / f"{stem}.onnx"
        out_path.write_bytes(raw)
        return str(out_path), len(raw)
    return raw, len(raw)


def _paired_interleaved_p50(
    oracle: Any,
    base_src: Any,
    win_src: Any,
    feed: dict[str, Any],
    *,
    pairs: int = _TIMING_PAIRS,
    warmup_iters: int = _TIMING_WARMUP_ITERS,
    timed_iters: int = _TIMING_TIMED_ITERS,
) -> tuple[float, float]:
    """Run paired interleaved ``(base, resolved)`` timing returning ``(base_p50, win_p50)``."""
    import statistics
    from markat.benchmark.oracle import unwrap_oracle

    live_oracle = unwrap_oracle(oracle)
    base_samples: list[float] = []
    win_samples: list[float] = []
    for idx in range(max(1, pairs)):
        if idx % 2 == 0:
            bs = live_oracle.benchmark(
                base_src,
                feed,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                enable_profiling=False,
            )
            ws = live_oracle.benchmark(
                win_src,
                feed,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                enable_profiling=False,
            )
        else:
            ws = live_oracle.benchmark(
                win_src,
                feed,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                enable_profiling=False,
            )
            bs = live_oracle.benchmark(
                base_src,
                feed,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                enable_profiling=False,
            )
        base_samples.extend(bs.samples_ms if bs.samples_ms else (float(bs.p50_ms),))
        win_samples.extend(ws.samples_ms if ws.samples_ms else (float(ws.p50_ms),))
    return float(statistics.median(base_samples)), float(statistics.median(win_samples))


def _cmd_local(args: argparse.Namespace) -> int:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from markat.benchmark.oracle import create_oracle, unwrap_oracle
    from markat.ponnx import materialize_onnx
    from markat.resolve import resolve_ponnx
    import statistics

    manifest = load_manifest(args.manifest)
    entries = select_models(manifest, models=args.models, shard=args.shard)
    backends: list[str] = list(args.backends)
    for be in backends:
        if be not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {be!r}; expected one of {sorted(VALID_BACKENDS)}")
    effective_budget = args.max_evaluations if args.max_evaluations is not None else args.budget
    if effective_budget < 1:
        raise ValueError(f"--budget/--max-evaluations must be >= 1, got {effective_budget!r}")
    time_budget_s = args.time_budget_s
    if time_budget_s is not None and (not math.isfinite(time_budget_s) or time_budget_s <= 0.0):
        raise ValueError(f"--time-budget-s must be finite and > 0, got {time_budget_s!r}")

    rows: list[dict[str, Any]] = []
    any_failure = False
    out_path = args.out if args.out is not None else Path("registry_shard.json")
    trt_cache_root = args.ponnx_dir / "trt_cache"

    def _flush_rows() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_out.write_text(json.dumps({"results": rows}, indent=2) + "\n", encoding="utf-8")
        tmp_out.replace(out_path)

    with tempfile.TemporaryDirectory(prefix="markat_reg_local_", ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        for entry in entries:
            key = entry["key"]
            ponnx_path = args.ponnx_dir / f"{key}.ponnx"
            feed_path = args.ponnx_dir / f"{key}_feed.npz"
            if not ponnx_path.is_file() or not feed_path.is_file():
                raise FileNotFoundError(
                    f"Missing exported artifact for {key!r} under {args.ponnx_dir}; run --mode export first"
                )
            ponnx_model = onnx.load(str(ponnx_path), load_external_data=False)
            npz = np.load(str(feed_path))
            feed = {name: npz[name] for name in npz.files}
            base_choices = _collect_base_choices(ponnx_model)
            base_onnx, _ = materialize_onnx(ponnx_model, base_choices, base_dir=args.ponnx_dir)
            base_src, _ = _save_or_bytes_source(base_onnx, tmp_path, f"{key}_base")
            base_path_src: str | bytes | None = None
            if "tpu" in backends:
                base_path_src, _ = _save_or_bytes_source(
                    base_onnx, tmp_path, f"{key}_base_path", force_path=True
                )

            cpu_sess = ort.InferenceSession(base_src, providers=["CPUExecutionProvider"])
            ref_outputs = cpu_sess.run(None, feed)
            del cpu_sess

            for backend in backends:
                if backend not in entry["required_backends"]:
                    continue
                preset_name = BACKEND_TO_ORACLE_PRESET[backend]
                trt_attempts: tuple[bool, ...] = (True, False) if backend == "trt" else (False,)
                row_data: dict[str, Any] | None = None
                row_ok = False
                try:
                    for trt_fp16 in trt_attempts:
                        trt_dir: Path | None = None
                        oracle_kwargs: dict[str, Any] = {"fallback_to_cpu": False}
                        if backend == "trt":
                            trt_dir = trt_cache_root if trt_fp16 else (trt_cache_root / "fp32")
                            oracle_kwargs["trt_cache_dir"] = trt_dir
                            oracle_kwargs["trt_fp16_enable"] = trt_fp16
                            oracle_kwargs["trt_int8_enable"] = trt_fp16
                        oracle = create_oracle(preset_name, **oracle_kwargs)
                        win_out_path = tmp_path / f"{key}_{backend}{'_fp32' if backend == 'trt' and not trt_fp16 else ''}_resolved.onnx"
                        resolve_kwargs: dict[str, Any] = {
                            "backend": preset_name,
                            "input_feed": feed,
                            "oracle": oracle,
                            "base_dir": args.ponnx_dir,
                            "output_path": win_out_path,
                            "min_sqnr_db": entry["min_sqnr_db"],
                            "min_cosine": entry["min_cosine"],
                            "trt_cache_dir": trt_dir,
                            "probe_ep": True,
                            "fallback_to_cpu": False,
                            "budget": effective_budget,
                            "paired_confirm_pairs": 5,
                        }
                        if backend == "trt":
                            resolve_kwargs["trt_fp16_enable"] = trt_fp16
                            resolve_kwargs["trt_int8_enable"] = trt_fp16
                        if time_budget_s is not None:
                            resolve_kwargs["time_budget_s"] = time_budget_s
                        result = resolve_ponnx(ponnx_path, **resolve_kwargs)
                        from markat.ponnx.external_data import (
                            collect_external_locations,
                            model_has_external_tensors,
                        )

                        if win_out_path.is_file() and model_has_external_tensors(result.winning_model):
                            win_src: str | bytes = str(win_out_path)
                            win_bytes_len = win_out_path.stat().st_size
                            for rel_loc in sorted(collect_external_locations(result.winning_model)):
                                sidecar_path = win_out_path.parent / rel_loc
                                if sidecar_path.is_file():
                                    win_bytes_len += sidecar_path.stat().st_size
                        else:
                            win_src, win_bytes_len = _save_or_bytes_source(
                                result.winning_model,
                                tmp_path,
                                f"{key}_{backend}{'_fp32' if backend == 'trt' and not trt_fp16 else ''}_win",
                                force_path=(backend == "tpu"),
                            )
                        timing_base_src = base_path_src if backend == "tpu" and base_path_src is not None else base_src
                        ov_cleanup: list[Path] = []
                        win_sess: Any = None
                        try:
                            if backend == "tpu":
                                import jax  # type: ignore[import-not-found]

                                devices = [d for d in jax.devices() if d.platform.lower() == "tpu"]
                                if not devices:
                                    raise RuntimeError(f"{key}@tpu: no native TPU device detected in JAX")
                                eps_active = [f"TPU:{devices[0].id}"]
                                got_outputs = oracle.run_outputs(win_src, feed)
                            else:
                                primary_provider = oracle.providers[0]
                                expected_ep = EXACT_NATIVE_EPS[backend]
                                if backend == "trt":
                                    from markat.resolve.trt import adjust_trt_providers_for_model

                                    primary_provider = adjust_trt_providers_for_model(
                                        [primary_provider], result.winning_model
                                    )[0]
                                if expected_ep == "OpenVINOExecutionProvider":
                                    from markat.backends.probe import maybe_add_openvino_win_libs
                                    from markat.benchmark.oracle import _inline_external_data_for_openvino

                                    maybe_add_openvino_win_libs([expected_ep])
                                    win_src = _inline_external_data_for_openvino(
                                        win_src, "OpenVINOExecutionProvider", cleanup_paths=ov_cleanup
                                    )
                                sess_opts = ort.SessionOptions()
                                sess_opts.enable_profiling = True
                                sess_opts.profile_file_prefix = str(tmp_path / f"prof_{key}_{backend}")
                                if backend != "cpu" and hasattr(sess_opts, "add_session_config_entry"):
                                    sess_opts.add_session_config_entry(
                                        "session.disable_cpu_ep_fallback", "1"
                                    )
                                win_sess = ort.InferenceSession(
                                    win_src,
                                    sess_options=sess_opts,
                                    providers=[primary_provider],
                                )
                                eps_active = [str(p) for p in win_sess.get_providers()]
                                if not _ep_matches_backend(backend, eps_active):
                                    raise RuntimeError(
                                        f"{key}@{backend}: requested native EP not active first; "
                                        f"got providers={eps_active}"
                                    )
                                got_outputs = win_sess.run(None, feed)
                                profile_path = win_sess.end_profiling()
                                del win_sess
                                events = json.loads(Path(profile_path).read_text(encoding="utf-8"))
                                node_events = [
                                    ev
                                    for ev in events
                                    if isinstance(ev, dict) and ev.get("cat") == "Node"
                                ]
                                if not node_events:
                                    raise RuntimeError(
                                        f"{key}@{backend}: no node execution events recorded for {expected_ep!r}"
                                    )
                                executed_providers = {
                                    str(ev.get("args", {}).get("provider", "")) for ev in node_events
                                }
                                if executed_providers != {expected_ep}:
                                    raise RuntimeError(
                                        f"{key}@{backend}: EP fallback or mismatch on {expected_ep!r}: "
                                        f"executed on {sorted(executed_providers)!r}"
                                    )
                            sqnr_db, cos, finite = _compute_parity(ref_outputs, got_outputs)
                            parity_ok = (
                                finite
                                and sqnr_db >= float(entry["min_sqnr_db"])
                                and cos >= float(entry["min_cosine"])
                            )
                            if backend == "trt" and trt_fp16 and not parity_ok:
                                # Retry strictly on native TensorrtExecutionProvider with FP16 disabled
                                # (never CPU or CUDA fallback).
                                continue
                            winning_choices = getattr(result.stage2_result, "winning_choices", None)
                            winning_site_overrides = (
                                getattr(result.stage2_result, "winning_site_overrides", None) or {}
                            )
                            is_identical_baseline = (
                                winning_choices is not None
                                and dict(winning_choices) == dict(base_choices)
                                and not winning_site_overrides
                            )
                            if is_identical_baseline:
                                live_oracle = unwrap_oracle(oracle)
                                base_samples: list[float] = []
                                for _ in range(_TIMING_PAIRS):
                                    bs = live_oracle.benchmark(
                                        timing_base_src,
                                        feed,
                                        warmup_iters=_TIMING_WARMUP_ITERS,
                                        timed_iters=_TIMING_TIMED_ITERS,
                                        enable_profiling=False,
                                    )
                                    base_samples.extend(
                                        bs.samples_ms if bs.samples_ms else (float(bs.p50_ms),)
                                    )
                                base_p50_ms = float(statistics.median(base_samples))
                                win_p50_ms = base_p50_ms
                            else:
                                base_p50_ms, win_p50_ms = _paired_interleaved_p50(
                                    oracle, timing_base_src, win_src, feed
                                )
                        finally:
                            win_sess = None
                            for tmp_ov in ov_cleanup:
                                tmp_ov.unlink(missing_ok=True)
                        speedup = float(base_p50_ms) / max(float(win_p50_ms), 1e-12)
                        row_ok = bool(parity_ok and math.isfinite(speedup) and speedup >= 1.0)
                        row_data = {
                            "model": key,
                            "backend": backend,
                            "status": "ok" if row_ok else "failed",
                            "emulated": False,
                            "fallback_to_cpu": False,
                            "eps_active": eps_active,
                            "baseline_p50_ms": base_p50_ms,
                            "resolved_p50_ms": win_p50_ms,
                            "speedup": speedup,
                            "sqnr_db": sqnr_db,
                            "cos": cos,
                            "finite": finite,
                            "artifact_bytes": win_bytes_len,
                        }
                        if backend == "trt":
                            row_data["trt_fp16_enable"] = bool(trt_fp16)
                        break
                except Exception as exc:
                    row_ok = False
                    row_data = {
                        "model": key,
                        "backend": backend,
                        "status": "error",
                        "emulated": False,
                        "fallback_to_cpu": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    print(f"ERROR {key}@{backend}: {type(exc).__name__}: {exc}", flush=True)
                assert row_data is not None
                if not row_ok:
                    any_failure = True
                rows.append(row_data)
                _flush_rows()
                print(
                    f"ROW {key}@{backend} status={row_data['status']} "
                    f"sp={row_data.get('speedup', 0.0):.3f}x "
                    f"sqnr={row_data.get('sqnr_db', 0.0):.1f}dB",
                    flush=True,
                )

    _flush_rows()
    print(f"wrote {len(rows)} rows to {out_path}", flush=True)
    return 1 if any_failure else 0


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mandatory Release Model Registry Gate & Proof Verifier.",
    )
    parser.add_argument(
        "--mode",
        choices=("export", "local", "colab", "merge", "render-docs"),
        default=None,
        help="Execution mode.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to benchmarks/registry_manifest.yaml.",
    )
    parser.add_argument("--models", nargs="+", default=None, help="Filter model keys.")
    parser.add_argument("--shard", default=None, help="Shard selector i/N (0-indexed).")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["cuda", "openvino", "cpu"],
        help="Target backends (subset of cuda, trt, openvino, cpu, tpu).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/registry_ponnx"))
    parser.add_argument("--ponnx-dir", type=Path, default=Path("artifacts/registry_ponnx"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--shards", nargs="+", type=Path, default=[])
    parser.add_argument("--proof", type=Path, default=DEFAULT_PROOF_PATH)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS_PATH)
    parser.add_argument("--gpu", default=None, help=f"Colab GPU ({', '.join(VALID_COLAB_GPUS)}).")
    parser.add_argument("--tpu", default=None, help=f"Colab TPU ({', '.join(VALID_COLAB_TPUS)}).")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--budget", type=int, default=20, help="Stage-2 evaluation budget.")
    parser.add_argument(
        "--max-evaluations",
        type=int,
        default=None,
        help="Alias overriding --budget for Stage-2 max evaluations.",
    )
    parser.add_argument(
        "--time-budget-s",
        type=float,
        default=None,
        help="Optional per-(model, backend) wall-clock budget in seconds for resolve_ponnx.",
    )
    parser.add_argument(
        "--verify-proof",
        type=Path,
        default=None,
        help="Validate a markat-release-registry-proof/v1 JSON proof file and exit.",
    )
    parser.add_argument("--expected-version", default=None)
    parser.add_argument("--expected-sha", default=None)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/release_registry_gate.py``."""
    args = _parse_args(argv)

    if args.verify_proof is not None:
        try:
            payload = verify_release_registry_proof(
                args.verify_proof,
                manifest_path=args.manifest,
                expected_version=args.expected_version,
                expected_sha=args.expected_sha,
                strict=args.strict,
            )
        except ReleaseProofValidationError as exc:
            print(f"RELEASE PROOF VERIFICATION FAILED: {exc}", file=sys.stderr)
            return 1
        print(
            f"RELEASE PROOF OK: v{payload['markat_version']} "
            f"({len(payload['results'])} rows verified)"
        )
        return 0

    if args.mode == "export":
        return _cmd_export(args)
    if args.mode == "local":
        return _cmd_local(args)
    if args.mode == "colab":
        dispatch_colab(
            gpu=args.gpu,
            tpu=args.tpu,
            backends=args.backends,
            models=args.models,
            shard=args.shard,
            local_json=args.out if args.out is not None else Path("registry_shard.json"),
            timeout_seconds=args.timeout,
            time_budget_s=args.time_budget_s,
            manifest_path=args.manifest,
        )
        return 0
    if args.mode == "merge":
        payload = merge_shards(
            args.shards,
            manifest_path=args.manifest,
            out_path=args.out if args.out is not None else DEFAULT_PROOF_PATH,
            markat_version=args.expected_version,
            git_sha=args.expected_sha,
        )
        print(f"merged {len(payload['results'])} rows (v{payload['markat_version']})")
        return 0
    if args.mode == "render-docs":
        out_path = args.out
        md = render_docs(
            args.proof,
            manifest_path=args.manifest,
            docs_path=args.docs,
            out_path=out_path,
        )
        if out_path is None:
            print(md)
        return 0

    print("Specify --mode or --verify-proof", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
