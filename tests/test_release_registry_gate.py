"""Tests for the Mandatory Release Model Registry Gate & Proof Verifier."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "markat_release_registry_gate_test",
    ROOT / "scripts" / "release_registry_gate.py",
)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


def _write_manifest(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _sample_manifest_dict() -> dict[str, Any]:
    return {
        "schema": gate.MANIFEST_SCHEMA,
        "models": [
            {
                "key": "model_a",
                "repo": "org/model-a",
                "domain": "vision_backbone",
                "loader": "hf_image",
                "input_shape": [1, 3, 224, 224],
                "min_sqnr_db": 35.0,
                "min_cosine": 0.999,
                "required_backends": ["cuda", "trt", "openvino", "cpu", "tpu"],
                "colab_gpu": "T4",
                "notes": "Synthetic unit-test fixture A",
            },
            {
                "key": "model_b",
                "repo": "org/model-b",
                "domain": "object_detection",
                "loader": "hf_det",
                "input_shape": [1, 3, 640, 640],
                "min_sqnr_db": 30.0,
                "min_cosine": 0.995,
                "required_backends": ["cuda", "cpu"],
                "colab_gpu": "L4",
                "notes": "Synthetic unit-test fixture B",
            },
        ],
        "excluded_known_blockers": [
            {
                "key": "blocked_x",
                "repo": "org/blocked-x",
                "domain": "av_planning",
                "blocker_type": "custom_op",
                "reason": "Missing plugin",
            }
        ],
    }


def _native_ep(backend: str) -> list[str]:
    if backend == "tpu":
        return ["TPU:0"]
    return [gate.EXACT_NATIVE_EPS[backend]]


def _valid_proof_for(
    manifest_path: Path,
    *,
    version: str = "1.2.0",
    git_sha: str = "a" * 40,
) -> dict[str, Any]:
    manifest = gate.load_manifest(manifest_path)
    results: list[dict[str, Any]] = []
    for entry in manifest["models"]:
        for backend in entry["required_backends"]:
            results.append(
                {
                    "model": entry["key"],
                    "backend": backend,
                    "status": "ok",
                    "emulated": False,
                    "fallback_to_cpu": False,
                    "eps_active": _native_ep(backend),
                    "baseline_p50_ms": 10.0,
                    "resolved_p50_ms": 5.0,
                    "speedup": 2.0,
                    "sqnr_db": entry["min_sqnr_db"] + 5.0,
                    "cos": min(1.0, entry["min_cosine"] + 0.0005),
                    "finite": True,
                }
            )
    return {
        "schema": gate.PROOF_SCHEMA,
        "markat_version": version,
        "git_sha": git_sha,
        "manifest_sha256": gate.manifest_sha256(manifest_path),
        "timestamp_utc": "2026-12-28T00:00:00Z",
        "results": results,
    }


def test_real_manifest_loads_and_matches_stdlib_parser() -> None:
    manifest_path = ROOT / "benchmarks" / "registry_manifest.yaml"
    manifest = gate.load_manifest(manifest_path)
    raw_text = manifest_path.read_text(encoding="utf-8")
    parsed_pyyaml = yaml.safe_load(raw_text)
    parsed_stdlib = gate._parse_simple_yaml(raw_text)

    assert parsed_stdlib == parsed_pyyaml
    assert manifest["schema"] == gate.MANIFEST_SCHEMA
    assert len(manifest["models"]) == len(parsed_pyyaml["models"])
    assert len(manifest["models"]) >= 70
    assert len(manifest["excluded_known_blockers"]) >= 4

    keys = [entry["key"] for entry in manifest["models"]]
    assert len(keys) == len(set(keys))
    for entry in manifest["models"]:
        assert set(entry["required_backends"]).issubset(gate.VALID_BACKENDS)
        assert entry["colab_gpu"] in gate.VALID_COLAB_GPUS
        assert isinstance(entry["min_sqnr_db"], float)
        assert -1.0 <= entry["min_cosine"] <= 1.0


def test_manifest_sha256_matches_canonical_lf_bytes(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path / "manifest.yaml", _sample_manifest_dict())
    expected = hashlib.sha256(manifest_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert gate.manifest_sha256(manifest_path) == expected

    with pytest.raises(gate.ReleaseProofValidationError, match="not found"):
        gate.manifest_sha256(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("mutator", "expected_msg"),
    [
        (lambda d: d.update({"models": []}), "non-empty list"),
        (
            lambda d: d["models"].append(dict(d["models"][0])),
            "Duplicate model key",
        ),
        (lambda d: d["models"][0].pop("loader"), "missing required field 'loader'"),
        (
            lambda d: d["models"][0].update({"required_backends": ["mps"]}),
            "invalid backend",
        ),
        (
            lambda d: d["models"][0].update({"required_backends": ["cuda", "cuda"]}),
            "duplicate backend",
        ),
        (lambda d: d["models"][0].update({"colab_gpu": "V100"}), "colab_gpu"),
        (lambda d: d["models"][0].update({"min_sqnr_db": True}), "min_sqnr_db"),
        (lambda d: d["models"][0].update({"min_cosine": 1.5}), "min_cosine"),
        (lambda d: d["models"][0].update({"input_shape": [1, 0, 3]}), "input_shape"),
        (
            lambda d: d["excluded_known_blockers"][0].update({"reason": ""}),
            "excluded_known_blockers",
        ),
    ],
)
def test_load_manifest_rejects_invalid_entries(
    tmp_path: Path, mutator: Any, expected_msg: str
) -> None:
    data = _sample_manifest_dict()
    mutator(data)
    manifest_path = _write_manifest(tmp_path / "bad.yaml", data)
    with pytest.raises(gate.ReleaseProofValidationError, match=expected_msg):
        gate.load_manifest(manifest_path)


def test_parse_simple_yaml_rejects_bad_syntax() -> None:
    with pytest.raises(gate.ReleaseProofValidationError, match="tab indentation"):
        gate._parse_simple_yaml("models:\n\t- key: a\n")
    with pytest.raises(gate.ReleaseProofValidationError, match="top-level mapping"):
        gate._parse_simple_yaml("just_a_scalar\n")
    with pytest.raises(gate.ReleaseProofValidationError, match="unsupported YAML"):
        gate._parse_simple_yaml("models:\n  - key: a\n      nested: b\n")


def test_verify_release_registry_proof_happy_path_dict_and_file(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path / "manifest.yaml", _sample_manifest_dict())
    proof = _valid_proof_for(manifest_path, version="1.2.0", git_sha="b" * 40)

    checked_dict = gate.verify_release_registry_proof(
        proof,
        manifest_path=manifest_path,
        expected_version="1.2.0",
        expected_sha="b" * 40,
        strict=True,
    )
    assert checked_dict["markat_version"] == "1.2.0"
    assert len(checked_dict["results"]) == 7

    proof_path = tmp_path / "proof.json"
    proof_path.write_text(json.dumps(proof), encoding="utf-8")
    checked_file = gate.verify_release_registry_proof(
        proof_path,
        manifest_path=manifest_path,
        expected_version="1.2.0",
        expected_sha="b" * 40,
        strict=True,
    )
    assert checked_file["manifest_sha256"] == gate.manifest_sha256(manifest_path)


def test_verify_release_registry_proof_rejects_every_violation(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path / "manifest.yaml", _sample_manifest_dict())

    def _fresh() -> dict[str, Any]:
        return _valid_proof_for(manifest_path, version="1.2.0", git_sha="c" * 40)

    # 1. Bad schema
    p = _fresh()
    p["schema"] = "wrong/v0"
    with pytest.raises(gate.ReleaseProofValidationError, match="Invalid proof schema"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 2. Missing / mismatched markat_version
    p = _fresh()
    p["markat_version"] = "1.1.0"
    with pytest.raises(gate.ReleaseProofValidationError, match="markat_version"):
        gate.verify_release_registry_proof(
            p, manifest_path=manifest_path, expected_version="1.2.0"
        )

    # 3. Missing / mismatched git_sha
    p = _fresh()
    p["git_sha"] = "d" * 40
    with pytest.raises(gate.ReleaseProofValidationError, match="git_sha"):
        gate.verify_release_registry_proof(
            p, manifest_path=manifest_path, expected_sha="c" * 40
        )

    # 4. Manifest SHA-256 mismatch
    p = _fresh()
    p["manifest_sha256"] = "0" * 64
    with pytest.raises(gate.ReleaseProofValidationError, match="manifest_sha256"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 5. Missing model
    p = _fresh()
    p["results"] = [r for r in p["results"] if r["model"] != "model_b"]
    with pytest.raises(gate.ReleaseProofValidationError, match="model_b@cuda"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 6. Missing required backend
    p = _fresh()
    p["results"] = [
        r for r in p["results"] if not (r["model"] == "model_a" and r["backend"] == "tpu")
    ]
    with pytest.raises(gate.ReleaseProofValidationError, match="model_a@tpu"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 7. Duplicate (model, backend)
    p = _fresh()
    p["results"].append(dict(p["results"][0]))
    with pytest.raises(gate.ReleaseProofValidationError, match="Duplicate proof entry"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 8. status != "ok"
    p = _fresh()
    p["results"][0]["status"] = "failed"
    with pytest.raises(gate.ReleaseProofValidationError, match="status must be 'ok'"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 9. emulated=True
    p = _fresh()
    p["results"][0]["emulated"] = True
    with pytest.raises(gate.ReleaseProofValidationError, match="emulated"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 10. fallback_to_cpu=True
    p = _fresh()
    p["results"][0]["fallback_to_cpu"] = True
    with pytest.raises(gate.ReleaseProofValidationError, match="fallback_to_cpu"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 11. Wrong native EP (TRT row claiming CUDA EP, TPU row missing TPU: prefix)
    p = _fresh()
    for r in p["results"]:
        if r["model"] == "model_a" and r["backend"] == "trt":
            r["eps_active"] = ["CUDAExecutionProvider"]
    with pytest.raises(gate.ReleaseProofValidationError, match="TensorrtExecutionProvider"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    p = _fresh()
    for r in p["results"]:
        if r["model"] == "model_a" and r["backend"] == "tpu":
            r["eps_active"] = ["CPUExecutionProvider"]
    with pytest.raises(gate.ReleaseProofValidationError, match="prefix 'TPU:'"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 12. finite=False
    p = _fresh()
    p["results"][0]["finite"] = False
    with pytest.raises(gate.ReleaseProofValidationError, match="finite must be strictly True"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 13. speedup < 1.0 rejected when strict=True, permitted when strict=False
    p = _fresh()
    p["results"][0]["baseline_p50_ms"] = 9.4
    p["results"][0]["resolved_p50_ms"] = 10.0
    p["results"][0]["speedup"] = 0.94
    with pytest.raises(gate.ReleaseProofValidationError, match="speedup regression"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path, strict=True)
    ok_non_strict = gate.verify_release_registry_proof(
        p, manifest_path=manifest_path, strict=False
    )
    assert ok_non_strict["results"][0]["speedup"] == 0.94

    # 14. sqnr_db below manifest floor
    p = _fresh()
    p["results"][0]["sqnr_db"] = 34.9
    with pytest.raises(gate.ReleaseProofValidationError, match="sqnr_db"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # 15. cos below manifest floor
    p = _fresh()
    p["results"][0]["cos"] = 0.998
    with pytest.raises(gate.ReleaseProofValidationError, match="cos"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)


def test_shard_selection_merge_and_render_docs(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path / "manifest.yaml", _sample_manifest_dict())
    manifest = gate.load_manifest(manifest_path)

    assert gate.parse_shard(None) is None
    assert gate.parse_shard("0/2") == (0, 2)
    assert [e["key"] for e in gate.select_models(manifest, shard="0/2")] == ["model_a"]
    assert [e["key"] for e in gate.select_models(manifest, shard="1/2")] == ["model_b"]
    assert [e["key"] for e in gate.select_models(manifest, models=["model_b"])] == ["model_b"]

    with pytest.raises(ValueError, match="Invalid --shard"):
        gate.parse_shard("2/2")
    with pytest.raises(ValueError, match="Unknown model key"):
        gate.select_models(manifest, models=["no_such_model"])

    full_proof = _valid_proof_for(manifest_path, version="1.2.0", git_sha="e" * 40)
    shard0 = tmp_path / "shard0.json"
    shard1 = tmp_path / "shard1.json"
    shard0.write_text(json.dumps({"results": full_proof["results"][:3]}), encoding="utf-8")
    shard1.write_text(json.dumps({"results": full_proof["results"][3:]}), encoding="utf-8")

    merged_path = tmp_path / "merged.json"
    merged = gate.merge_shards(
        [shard1, shard0],
        manifest_path=manifest_path,
        out_path=merged_path,
        markat_version="1.2.0",
        git_sha="e" * 40,
    )
    assert merged["schema"] == gate.PROOF_SCHEMA
    assert merged["markat_version"] == "1.2.0"
    assert merged["manifest_sha256"] == gate.manifest_sha256(manifest_path)
    pairs = [(r["model"], r["backend"]) for r in merged["results"]]
    assert pairs == sorted(pairs)
    assert len(pairs) == 7

    with pytest.raises(gate.ReleaseProofValidationError, match="Duplicate shard entry"):
        gate.merge_shards([shard0, shard0], manifest_path=manifest_path, out_path=merged_path)

    docs_file = tmp_path / "model_registry.md"
    docs_file.write_text(
        f"# Registry\n\n{gate.DOCS_START_MARKER}\nold\n{gate.DOCS_END_MARKER}\n\nTail\n",
        encoding="utf-8",
    )
    rendered = gate.render_docs(
        merged_path, manifest_path=manifest_path, docs_path=docs_file
    )
    updated_doc = docs_file.read_text(encoding="utf-8")
    assert "`model_a`" in rendered
    assert "`model_b`" in updated_doc
    assert "old" not in updated_doc
    assert updated_doc.endswith("Tail\n")

    standalone_md = tmp_path / "out.md"
    gate.render_docs(merged_path, manifest_path=manifest_path, out_path=standalone_md)
    assert standalone_md.read_text(encoding="utf-8") == rendered + "\n"

    # CLI verification mode
    assert (
        gate.main(
            [
                "--verify-proof",
                str(merged_path),
                "--manifest",
                str(manifest_path),
                "--expected-version",
                "1.2.0",
                "--expected-sha",
                "e" * 40,
                "--strict",
            ]
        )
        == 0
    )
    assert (
        gate.main(
            [
                "--verify-proof",
                str(merged_path),
                "--manifest",
                str(manifest_path),
                "--expected-version",
                "9.9.9",
            ]
        )
        == 1
    )


def test_colab_dispatch_runs_stop_even_when_exec_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []

    def _ok_run(cmd: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = [str(c) for c in cmd]
        calls.append(cmd_list)
        return subprocess.CompletedProcess(cmd_list, 0, stdout="ok", stderr="")

    monkeypatch.setattr(gate.subprocess, "run", _ok_run)
    monkeypatch.setattr(gate, "_create_source_archive", lambda path: path.write_bytes(b"tar"))

    out_json = tmp_path / "shard.json"
    plan = gate.dispatch_colab(
        gpu="T4",
        tpu=None,
        backends=["cuda", "trt"],
        models=["dinov2_base"],
        shard="0/2",
        local_json=out_json,
    )
    assert plan["accelerator"] == "T4"
    verbs = [c[:2] for c in calls]
    assert verbs == [
        ["colab", "usage"],
        ["colab", "new"],
        ["colab", "upload"],
        ["colab", "exec"],
        ["colab", "download"],
        ["colab", "stop"],
    ]

    # When `colab exec` raises an exception, `colab stop` MUST still execute.
    fail_calls: list[list[str]] = []

    def _exec_raises(cmd: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = [str(c) for c in cmd]
        fail_calls.append(cmd_list)
        if cmd_list[:2] == ["colab", "exec"]:
            raise RuntimeError("remote kernel crashed")
        return subprocess.CompletedProcess(cmd_list, 0, stdout="ok", stderr="")

    monkeypatch.setattr(gate.subprocess, "run", _exec_raises)
    with pytest.raises(RuntimeError, match="remote kernel crashed"):
        gate.dispatch_colab(
            gpu=None,
            tpu="v5e1",
            backends=["tpu"],
            models=["dinov2_base"],
            local_json=out_json,
        )
    assert [c[:2] for c in fail_calls] == [
        ["colab", "usage"],
        ["colab", "new"],
        ["colab", "upload"],
        ["colab", "exec"],
        ["colab", "stop"],
    ]

    with pytest.raises(ValueError, match="not both"):
        gate.validate_colab_target("T4", "v5e1")
    with pytest.raises(ValueError, match="Unsupported Colab GPU"):
        gate.validate_colab_target("B200", None)
    with pytest.raises(ValueError, match="Unsupported Colab TPU"):
        gate.validate_colab_target(None, "v2")


def test_cmd_export_materializes_choice_sites_without_key_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import onnx
    import torch
    import torch.nn as nn
    from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN

    manifest_path = _write_manifest(
        tmp_path / "manifest.yaml",
        {
            "schema": gate.MANIFEST_SCHEMA,
            "models": [
                {
                    "key": "seq_mlp",
                    "repo": "org/seq-mlp",
                    "domain": "vision_backbone",
                    "loader": "timm",
                    "input_shape": [1, 16],
                    "min_sqnr_db": 35.0,
                    "min_cosine": 0.999,
                    "required_backends": ["cpu"],
                    "colab_gpu": "T4",
                    "notes": "regression test for _collect_base_choices",
                }
            ],
        },
    )
    torch.manual_seed(0)
    mod = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16)).eval()
    monkeypatch.setattr(
        gate,
        "_load_real_model_and_inputs",
        lambda _entry: (mod, (torch.randn(1, 16, dtype=torch.float32),)),
    )
    out_dir = tmp_path / "exported"
    rc = gate._cmd_export(
        gate._parse_args(
            ["--mode", "export", "--manifest", str(manifest_path), "--out-dir", str(out_dir)]
        )
    )
    assert rc == 0
    ponnx_path = out_dir / "seq_mlp.ponnx"
    assert ponnx_path.is_file()
    assert (out_dir / "seq_mlp_feed.npz").is_file()
    pm = onnx.load(str(ponnx_path))
    has_site = any(
        n.op_type == CHOICE_SITE_OP and n.domain == PONNX_DOMAIN for n in pm.graph.node
    )
    assert has_site is True
    base_choices = gate._collect_base_choices(pm)
    assert len(base_choices) >= 1
    assert all(v == 0 for v in base_choices.values())


def test_cmd_export_dispatches_onnx_proto_to_import_onnx_to_ponnx(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w_init = helper.make_tensor("w", TensorProto.FLOAT, [4, 4], np.eye(4, dtype=np.float32).ravel())
    node = helper.make_node("MatMul", ["x", "w"], ["y"])
    graph = helper.make_graph([node], "mm_graph", [x_vi], [y_vi], [w_init])
    model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

    manifest_path = _write_manifest(
        tmp_path / "manifest.yaml",
        {
            "schema": gate.MANIFEST_SCHEMA,
            "models": [
                {
                    "key": "raw_onnx_mm",
                    "repo": "org/raw-onnx",
                    "domain": "av_backbone",
                    "loader": "av_onnx",
                    "input_shape": [1, 4],
                    "min_sqnr_db": 35.0,
                    "min_cosine": 0.999,
                    "required_backends": ["cpu"],
                    "colab_gpu": "T4",
                    "notes": "regression test for import_onnx_to_ponnx dispatch",
                }
            ],
        },
    )
    captured: dict[str, Any] = {}
    import markat.ponnx.onnx_importer as onnx_importer

    real_import = onnx_importer.import_onnx_to_ponnx

    def _spy_import(model: Any, **kwargs: Any) -> Any:
        captured["kwargs"] = dict(kwargs)
        return real_import(model, **kwargs)

    monkeypatch.setattr(onnx_importer, "import_onnx_to_ponnx", _spy_import)
    monkeypatch.setattr(
        gate, "_load_real_model_and_inputs", lambda _entry: (model_proto, ())
    )
    out_dir = tmp_path / "exported_onnx"
    rc = gate._cmd_export(
        gate._parse_args(
            ["--mode", "export", "--manifest", str(manifest_path), "--out-dir", str(out_dir)]
        )
    )
    assert rc == 0
    assert captured["kwargs"] == {
        "precision_choices": ("fp16", "int8_dynamic", "int8_qdq"),
        "max_chunk_nodes": 64,
    }
    assert (out_dir / "raw_onnx_mm.ponnx").is_file()
    assert (out_dir / "raw_onnx_mm_feed.npz").is_file()


@pytest.mark.parametrize(
    ("key", "repo", "repo_files", "expected_filename"),
    [
        (
            "uniad_stage6",
            "PeterBaker/uniad-trt-model",
            ["engines/stage1.onnx", "engines/stage6.onnx"],
            "engines/stage6.onnx",
        ),
        (
            "openpilot_supercombo",
            "commaai/openpilot_driving_models",
            [
                "0468a55e-bf03-45c9-a32e-e5d05f42b412/24576/big_driving_supercombo.onnx",
                "1365126a-e71e-4778-be00-8ab92dc82c09/12864/big_driving_supercombo.onnx",
            ],
            "0468a55e-bf03-45c9-a32e-e5d05f42b412/24576/big_driving_supercombo.onnx",
        ),
    ],
)
def test_load_external_onnx_adapter_uses_filename_hints(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    key: str,
    repo: str,
    repo_files: list[str],
    expected_filename: str,
) -> None:
    import types
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    w_init = helper.make_tensor("w", TensorProto.FLOAT, [2, 2], np.eye(2, dtype=np.float32).ravel())
    graph = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "g", [x_vi], [y_vi], [w_init])
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

    downloaded: list[str] = []

    def _fake_download(repo_id: str, filename: str, local_dir: str) -> str:
        assert repo_id == repo
        downloaded.append(filename)
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(proto.SerializeToString())
        return str(dst)

    fake_hf = types.SimpleNamespace(
        list_repo_files=lambda r: list(repo_files) if r == repo else [],
        hf_hub_download=_fake_download,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    loaded_proto, loaded_inputs = gate._load_external_onnx_adapter({"key": key, "repo": repo})
    assert isinstance(loaded_proto, onnx.ModelProto)
    assert loaded_inputs == ()
    assert downloaded == [expected_filename]


def test_av_wayformer_raises_on_missing_checkpoint_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import types
    import torch

    ckpt_empty = tmp_path / "empty.ckpt"
    torch.save({"state_dict": {"unrelated.weight": torch.zeros(1)}}, ckpt_empty)
    fake_hf = types.SimpleNamespace(hf_hub_download=lambda *_a, **_k: str(ckpt_empty))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    with pytest.raises(RuntimeError, match="missing expected"):
        gate._load_real_model_and_inputs(
            {
                "key": "wayformer_perceiver_b16",
                "repo": "GALLERVICH/WayFormer-head",
                "loader": "av_wayformer",
                "input_shape": [1, 4, 256],
            }
        )

    ckpt_partial = tmp_path / "partial.ckpt"
    torch.save(
        {
            "state_dict": {
                "perceiver_encoder.self_attn_0.0.module.attention.q_proj.weight": torch.zeros(256, 256)
            }
        },
        ckpt_partial,
    )
    fake_hf_partial = types.SimpleNamespace(hf_hub_download=lambda *_a, **_k: str(ckpt_partial))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_partial)
    with pytest.raises(RuntimeError, match="missing required keys"):
        gate._load_real_model_and_inputs(
            {
                "key": "wayformer_perceiver_b16",
                "repo": "GALLERVICH/WayFormer-head",
                "loader": "av_wayformer",
                "input_shape": [1, 4, 256],
            }
        )


def test_hf_audio_seg_vlm_slm_loader_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import torch
    import torch.nn as nn

    calls: list[str] = []

    class _FakeAudio(nn.Module):
        def forward(self, **kwargs: Any) -> Any:
            if "input_values" in kwargs:
                calls.append("input_values")
                return types.SimpleNamespace(last_hidden_state=kwargs["input_values"])
            if "input_features" in kwargs:
                calls.append("input_features")
                return types.SimpleNamespace(last_hidden_state=kwargs["input_features"])
            raise AssertionError(f"unexpected kwargs: {kwargs.keys()}")

    class _FakeClap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_model = _FakeAudio()

    class _FakeUnivSeg(nn.Module):
        def forward(self, pixel_values: Any) -> Any:
            return types.SimpleNamespace(
                class_queries_logits=pixel_values + 1.0,
                masks_queries_logits=pixel_values + 2.0,
            )

    class _FakeBf16Vis(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))

        def forward(self, pixel_values: Any) -> Any:
            return types.SimpleNamespace(last_hidden_state=pixel_values @ self.p)

    class _FakeBf16Vlm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = _FakeBf16Vis()

    class _FakeBf16Slm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(1000, 4).to(torch.bfloat16)

        def forward(self, input_ids: Any, use_cache: bool = False) -> Any:
            return types.SimpleNamespace(logits=self.emb(input_ids))

    def _auto_model_from_pretrained(repo: str) -> Any:
        if "clap" in repo.lower():
            return _FakeClap()
        if "smolvlm" in repo.lower():
            return _FakeBf16Vlm()
        return _FakeAudio()

    fake_tf = types.SimpleNamespace(
        AutoModel=types.SimpleNamespace(from_pretrained=_auto_model_from_pretrained),
        AutoModelForUniversalSegmentation=types.SimpleNamespace(
            from_pretrained=lambda _r: _FakeUnivSeg()
        ),
        AutoModelForSemanticSegmentation=types.SimpleNamespace(
            from_pretrained=lambda _r: (_ for _ in ()).throw(ValueError("unsupported"))
        ),
        AutoModelForCausalLM=types.SimpleNamespace(
            from_pretrained=lambda _r: _FakeBf16Slm()
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    # 1. wav2vec2 & hubert call input_values on full model.
    for key, repo in [
        ("wav2vec2_base_960h", "facebook/wav2vec2-base-960h"),
        ("hubert_base_ls960", "facebook/hubert-base-ls960"),
    ]:
        w, ins = gate._load_real_model_and_inputs(
            {"key": key, "repo": repo, "loader": "hf_audio", "input_shape": [1, 8]}
        )
        out = w(*ins)
        assert out.shape == (1, 8)
    assert calls == ["input_values", "input_values"]

    # 2. clap uses audio_model and calls input_features.
    w_clap, ins_clap = gate._load_real_model_and_inputs(
        {
            "key": "clap_htsat_audio",
            "repo": "laion/clap-htsat-unfused",
            "loader": "hf_audio",
            "input_shape": [1, 1, 8, 8],
        }
    )
    assert w_clap(*ins_clap).shape == (1, 1, 8, 8)
    assert calls[-1] == "input_features"

    # 3. mask2former uses AutoModelForUniversalSegmentation and returns (class, mask) tuple.
    w_m2f, ins_m2f = gate._load_real_model_and_inputs(
        {
            "key": "mask2former_swin_tiny",
            "repo": "facebook/mask2former-swin-tiny-coco-panoptic",
            "loader": "hf_seg",
            "input_shape": [1, 3, 4, 4],
        }
    )
    cls_logits, mask_logits = w_m2f(*ins_m2f)
    assert torch.equal(cls_logits, ins_m2f[0] + 1.0)
    assert torch.equal(mask_logits, ins_m2f[0] + 2.0)

    # 4. hf_vlm_vision and hf_slm cast bfloat16 weights to float32.
    w_vlm, ins_vlm = gate._load_real_model_and_inputs(
        {
            "key": "smolvlm_256m_vision",
            "repo": "HuggingFaceTB/SmolVLM-256M-Instruct",
            "loader": "hf_vlm_vision",
            "input_shape": [1, 2],
        }
    )
    assert next(w_vlm.parameters()).dtype == torch.float32
    assert w_vlm(*ins_vlm).dtype == torch.float32

    w_slm, ins_slm = gate._load_real_model_and_inputs(
        {
            "key": "smollm2_135m_instruct",
            "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "loader": "hf_slm",
            "input_shape": [1, 4],
        }
    )
    assert next(w_slm.parameters()).dtype == torch.float32
    assert w_slm(*ins_slm).dtype == torch.float32


def test_cmd_local_passes_output_path_and_reuses_external_data_winning_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_cmd_local must pass output_path to resolve_ponnx and reuse external-data .onnx/.data outputs."""
    import types
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from unittest.mock import patch
    from markat.ponnx import export_ponnx
    import torch
    import torch.nn as nn

    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: ext_dummy\n"
        "    repo: dummy/ext\n"
        "    domain: llm\n"
        "    loader: timm\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: external-data winning model test\n",
        encoding="utf-8",
    )
    ponnx_dir = tmp_path / "ponnx"
    ponnx_dir.mkdir()
    mod = nn.Sequential(nn.Linear(4, 4)).eval()
    x = torch.randn(1, 4)
    pm, _ = export_ponnx(mod, x, portable=True, max_k=2, num_workers=1)
    (ponnx_dir / "ext_dummy.ponnx").write_bytes(pm.SerializeToString())
    np.savez(ponnx_dir / "ext_dummy_feed.npz", input_1=x.numpy())

    # Build an external-data winning model (> threshold simulated by external_data tensors).
    w_arr = mod[0].weight.detach().numpy().T.copy()
    b_arr = mod[0].bias.detach().numpy().copy()
    win_proto = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("MatMul", ["input_1", "w"], ["mm"]),
                helper.make_node("Add", ["mm", "b"], ["y"]),
            ],
            "ext_win",
            [helper.make_tensor_value_info("input_1", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[
                numpy_helper.from_array(w_arr, "w"),
                numpy_helper.from_array(b_arr, "b"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )

    seen_output_paths: list[Any] = []
    seen_win_sources: list[Any] = []

    def _fake_resolve_ponnx(*args: Any, **kwargs: Any) -> Any:
        out_p = kwargs.get("output_path")
        seen_output_paths.append(out_p)
        assert out_p is not None
        out_path = Path(out_p)
        ext_clone = onnx.ModelProto()
        ext_clone.CopyFrom(win_proto)
        onnx.save_model(
            ext_clone,
            str(out_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=f"{out_path.name}.data",
            size_threshold=0,
        )
        return types.SimpleNamespace(
            winning_model=onnx.load(str(out_path), load_external_data=False),
            stage2_result=types.SimpleNamespace(winning_choices={}, fell_back_to_baseline=False),
        )

    orig_save_or_bytes = gate._save_or_bytes_source

    def _spy_save_or_bytes(model: Any, td: Path, stem: str, **kw: Any) -> Any:
        if stem.endswith("_win"):
            raise AssertionError("_cmd_local should reuse output_path directly for external-data winning model")
        return orig_save_or_bytes(model, td, stem, **kw)

    def _fake_paired(oracle: Any, base_src: Any, win_src: Any, feed: Any, **kw: Any) -> tuple[float, float]:
        seen_win_sources.append(win_src)
        return (10.0, 5.0)

    out_json = tmp_path / "ext_shard.json"
    with patch("markat.resolve.resolve_ponnx", side_effect=_fake_resolve_ponnx), patch.object(
        gate, "_save_or_bytes_source", side_effect=_spy_save_or_bytes
    ), patch.object(gate, "_paired_interleaved_p50", side_effect=_fake_paired):
        rc = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode",
                    "local",
                    "--manifest",
                    str(manifest_path),
                    "--ponnx-dir",
                    str(ponnx_dir),
                    "--backends",
                    "cpu",
                    "--out",
                    str(out_json),
                ]
            )
        )
    assert rc == 0
    assert seen_output_paths and seen_output_paths[0] is not None
    assert len(seen_win_sources) == 1
    assert isinstance(seen_win_sources[0], str) and seen_win_sources[0] == str(seen_output_paths[0])
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    row = doc["results"][0]
    assert row["status"] == "ok"
    assert row["artifact_bytes"] > 0


def test_build_colab_commands_forwards_time_budget_s() -> None:
    plan = gate.build_colab_commands(
        gpu="T4",
        tpu=None,
        backends=["cuda", "trt"],
        models=["deit_tiny_patch16_224"],
        shard=None,
        time_budget_s=240.0,
    )
    assert "--time-budget-s" in plan["gate_cmd"]
    idx = plan["gate_cmd"].index("--time-budget-s")
    assert plan["gate_cmd"][idx + 1] == "240.0"


def test_hivt_loaders_validate_state_dict_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import hashlib
    import io
    import os
    import pickle
    import urllib.request
    import torch

    def _make_fake_urlopen(raw_bytes: bytes) -> Any:
        class _Resp(io.BytesIO):
            def __enter__(self) -> "_Resp":
                return self

            def __exit__(self, *_exc: Any) -> None:
                self.close()

        return lambda _url, timeout=None: _Resp(raw_bytes)

    def _serialize_torch(obj: Any) -> bytes:
        buf = io.BytesIO()
        torch.save(obj, buf)
        return buf.getvalue()

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    # 1) Bad SHA-256 must fail closed and delete tmp_ckpt.
    bad_hash_bytes = _serialize_torch({"state_dict": {"unrelated": torch.zeros(1)}})
    monkeypatch.setattr(urllib.request, "urlopen", _make_fake_urlopen(bad_hash_bytes))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        gate._load_real_model_and_inputs(
            {
                "key": "hivt_mlp_decoder_n512",
                "repo": "ZikangZhou/HiVT",
                "loader": "av_hivt_decoder",
                "input_shape": [4, 256],
            }
        )
    cache_dir = tmp_path / ".cache" / "markat" / "hivt"
    assert not list(cache_dir.glob("*.tmp"))
    assert not list(cache_dir.glob("*.ckpt"))

    # 2) Valid SHA-256 with wrong state_dict raises checkpoint mismatch.
    good_sha = hashlib.sha256(bad_hash_bytes).hexdigest()
    monkeypatch.setitem(gate._HIVT_CKPT_SHA256, 128, good_sha)
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        gate._load_real_model_and_inputs(
            {
                "key": "hivt_mlp_decoder_n512",
                "repo": "ZikangZhou/HiVT",
                "loader": "av_hivt_decoder",
                "input_shape": [4, 256],
            }
        )
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        gate._load_real_model_and_inputs(
            {
                "key": "hivt_temporal_encoder",
                "repo": "ZikangZhou/HiVT",
                "loader": "av_hivt_temporal",
                "input_shape": [20, 4, 128],
            }
        )

    # 3) Cached checkpoint with corrupted SHA-256 fails closed.
    monkeypatch.setitem(gate._HIVT_CKPT_SHA256, 128, "0" * 64)
    with pytest.raises(RuntimeError, match="Cached HiVT-128 checkpoint SHA-256 mismatch"):
        gate._load_real_model_and_inputs(
            {
                "key": "hivt_mlp_decoder_n512",
                "repo": "ZikangZhou/HiVT",
                "loader": "av_hivt_decoder",
                "input_shape": [4, 256],
            }
        )

    # 4) Disallowed pickle global (os.system) must raise UnpicklingError.
    class _Evil:
        def __reduce__(self) -> Any:
            return (os.system, ("echo PWNED",))

    evil_bytes = _serialize_torch({"state_dict": _Evil()})
    evil_sha = hashlib.sha256(evil_bytes).hexdigest()
    (cache_dir / "HiVT-128-epoch63.ckpt").unlink()
    monkeypatch.setitem(gate._HIVT_CKPT_SHA256, 128, evil_sha)
    monkeypatch.setattr(urllib.request, "urlopen", _make_fake_urlopen(evil_bytes))
    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        gate._load_real_model_and_inputs(
            {
                "key": "hivt_mlp_decoder_n512",
                "repo": "ZikangZhou/HiVT",
                "loader": "av_hivt_decoder",
                "input_shape": [4, 256],
            }
        )

    with pytest.raises(RuntimeError, match="Unsupported HiVT dim"):
        gate._load_real_model_and_inputs(
            {
                "key": "hivt_bad_dim",
                "repo": "ZikangZhou/HiVT",
                "loader": "av_hivt_decoder",
                "input_shape": [4, 32],
            }
        )
    with pytest.raises(RuntimeError, match="Google Drive checkpoint"):
        gate._load_real_model_and_inputs(
            {
                "key": "qcnet_mlp_layer_n4096",
                "repo": "ZikangZhou/QCNet",
                "loader": "av_qcnet_mlp",
                "input_shape": [4, 256],
            }
        )


def test_hivt_loaders_happy_path_synthetic_checkpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Synthetic valid HiVT-64 and HiVT-128 checkpoints load cleanly and run forward()."""
    import hashlib
    import io
    import urllib.request
    import torch
    import torch.nn as nn

    def _make_urlopen(raw_bytes: bytes) -> Any:
        class _Resp(io.BytesIO):
            def __enter__(self) -> "_Resp":
                return self

            def __exit__(self, *_exc: Any) -> None:
                self.close()

        return lambda _url, timeout=None: _Resp(raw_bytes)

    def _decoder_sd(hidden: int, future_steps: int = 30) -> dict[str, torch.Tensor]:
        mod = nn.Module()
        mod.aggr_embed = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=False)
        )
        mod.loc = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=False),
            nn.Linear(hidden, future_steps * 2),
        )
        mod.scale = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=False),
            nn.Linear(hidden, future_steps * 2),
        )
        mod.pi = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=False),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=False),
            nn.Linear(hidden, 1),
        )
        return {f"decoder.{k}": v for k, v in mod.state_dict().items()}

    def _temporal_sd(embed_dim: int = 128, hist_steps: int = 20) -> dict[str, torch.Tensor]:
        sd: dict[str, torch.Tensor] = {
            "local_encoder.temporal_encoder.cls_token": torch.zeros(1, 1, embed_dim),
            "local_encoder.temporal_encoder.pos_embed": torch.zeros(hist_steps + 1, 1, embed_dim),
            "local_encoder.temporal_encoder.attn_mask": torch.zeros(hist_steps + 1, hist_steps + 1),
            "local_encoder.temporal_encoder.padding_token": torch.zeros(1, 1, embed_dim),
        }
        norm = nn.LayerNorm(embed_dim)
        for k, v in norm.state_dict().items():
            sd[f"local_encoder.temporal_encoder.transformer_encoder.norm.{k}"] = v
        for idx in range(4):
            layer = nn.Module()
            layer.self_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8)
            layer.linear1 = nn.Linear(embed_dim, embed_dim * 4)
            layer.linear2 = nn.Linear(embed_dim * 4, embed_dim)
            layer.norm1 = nn.LayerNorm(embed_dim)
            layer.norm2 = nn.LayerNorm(embed_dim)
            for k, v in layer.state_dict().items():
                sd[f"local_encoder.temporal_encoder.transformer_encoder.layers.{idx}.{k}"] = v
        return sd

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    # HiVT-64 decoder (input_shape [4, 128] -> hidden=64, ckpt_dim=64)
    buf64 = io.BytesIO()
    torch.save({"state_dict": _decoder_sd(64)}, buf64)
    raw64 = buf64.getvalue()
    monkeypatch.setitem(gate._HIVT_CKPT_SHA256, 64, hashlib.sha256(raw64).hexdigest())
    monkeypatch.setattr(urllib.request, "urlopen", _make_urlopen(raw64))
    dec64, dec64_in = gate._load_real_model_and_inputs(
        {
            "key": "hivt_mlp_decoder_64",
            "repo": "ZikangZhou/HiVT",
            "loader": "av_hivt_decoder",
            "input_shape": [4, 128],
        }
    )
    out64, pi64 = dec64(*dec64_in)
    assert out64.shape == (6, 4, 30, 4)
    assert pi64.shape == (4, 6)
    assert torch.isfinite(out64).all() and torch.isfinite(pi64).all()

    # HiVT-128 decoder (dim=256) + temporal encoder sharing HiVT-128 ckpt
    sd128 = {**_decoder_sd(128), **_temporal_sd(128, hist_steps=20)}
    buf128 = io.BytesIO()
    torch.save({"state_dict": sd128}, buf128)
    raw128 = buf128.getvalue()
    monkeypatch.setitem(gate._HIVT_CKPT_SHA256, 128, hashlib.sha256(raw128).hexdigest())
    monkeypatch.setattr(urllib.request, "urlopen", _make_urlopen(raw128))
    dec128, dec128_in = gate._load_real_model_and_inputs(
        {
            "key": "hivt_mlp_decoder_n512",
            "repo": "ZikangZhou/HiVT",
            "loader": "av_hivt_decoder",
            "input_shape": [4, 256],
        }
    )
    out128, pi128 = dec128(*dec128_in)
    assert out128.shape == (6, 4, 30, 4)
    assert pi128.shape == (4, 6)
    assert torch.isfinite(out128).all() and torch.isfinite(pi128).all()

    temp128, temp128_in = gate._load_real_model_and_inputs(
        {
            "key": "hivt_temporal_encoder",
            "repo": "ZikangZhou/HiVT",
            "loader": "av_hivt_temporal",
            "input_shape": [20, 4, 128],
        }
    )
    temp_out = temp128(*temp128_in)
    assert temp_out.shape == (4, 128)
    assert torch.isfinite(temp_out).all()


def test_dispatch_colab_forwards_custom_manifest_and_detects_lerobot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []
    captured_runner_src: list[str] = []
    orig_render = gate._render_colab_runner_script

    def _spy_render(*args: Any, **kwargs: Any) -> str:
        rendered = orig_render(*args, **kwargs)
        captured_runner_src.append(rendered)
        return rendered

    def _ok_run(cmd: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = [str(c) for c in cmd]
        calls.append(cmd_list)
        return subprocess.CompletedProcess(cmd_list, 0, stdout="ok", stderr="")

    monkeypatch.setattr(gate, "_render_colab_runner_script", _spy_render)
    monkeypatch.setattr(gate, "_create_source_archive", lambda path: path.write_bytes(b"tar"))
    monkeypatch.setattr(gate.subprocess, "run", _ok_run)

    # 1) Missing custom manifest fails fast before any colab command runs.
    with pytest.raises(FileNotFoundError, match="Custom manifest file not found"):
        gate.dispatch_colab(
            gpu="T4",
            tpu=None,
            backends=["cuda"],
            manifest_path=tmp_path / "does_not_exist.yaml",
            local_json=tmp_path / "out.json",
        )
    assert calls == []

    # 2) Valid custom manifest is uploaded to /content/registry_manifest_custom.yaml
    #    after archive upload and before colab exec; remote cmds never reference local path.
    custom_manifest = tmp_path / "custom_manifest.yaml"
    custom_manifest.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: custom_policy\n"
        "    repo: lerobot/act_test\n"
        "    domain: robotics_policy\n"
        "    loader: lerobot\n"
        "    input_shape: [1, 3, 64, 64]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cuda]\n"
        "    colab_gpu: T4\n"
        "    notes: custom manifest test\n",
        encoding="utf-8",
    )
    plan = gate.dispatch_colab(
        gpu="T4",
        tpu=None,
        backends=["cuda"],
        manifest_path=custom_manifest,
        local_json=tmp_path / "out.json",
    )
    remote_m = gate._COLAB_REMOTE_CUSTOM_MANIFEST
    assert plan["upload_manifest"] == ["colab", "upload", str(custom_manifest), remote_m]
    upload_archive_idx = next(
        i for i, c in enumerate(calls) if c[:2] == ["colab", "upload"] and c[-1] == "/content/markat_src.tar.gz"
    )
    upload_manifest_idx = next(
        i for i, c in enumerate(calls) if c == ["colab", "upload", str(custom_manifest), remote_m]
    )
    exec_idx = next(i for i, c in enumerate(calls) if c[:2] == ["colab", "exec"])
    assert upload_archive_idx < upload_manifest_idx < exec_idx

    assert "--manifest" in plan["gate_cmd"]
    idx = plan["gate_cmd"].index("--manifest")
    assert plan["gate_cmd"][idx + 1] == remote_m
    assert captured_runner_src
    runner_src = captured_runner_src[0]
    assert f"'--manifest', '{remote_m}'" in runner_src
    assert runner_src.count(remote_m) >= 2
    assert repr(str(custom_manifest)) not in runner_src
    assert str(custom_manifest) not in runner_src
    assert "'lerobot'" in runner_src
    assert "'num2words'" in runner_src

    # 3) Relative path resolving to DEFAULT_MANIFEST_PATH is NOT treated as custom.
    calls.clear()
    captured_runner_src.clear()
    monkeypatch.chdir(gate.ROOT)
    rel_plan = gate.dispatch_colab(
        gpu="T4",
        tpu=None,
        backends=["cuda"],
        manifest_path=Path("benchmarks/registry_manifest.yaml"),
        local_json=tmp_path / "out_rel.json",
    )
    assert "upload_manifest" not in rel_plan
    assert "--manifest" not in rel_plan["gate_cmd"]
    assert captured_runner_src
    assert "--manifest" not in captured_runner_src[0]


def test_trt_fp16_enable_validation_and_markdown_rendering(tmp_path: Path) -> None:
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: m_fp16\n"
        "    repo: org/fp16\n"
        "    domain: vision_backbone\n"
        "    loader: timm\n"
        "    input_shape: [1, 3, 8, 8]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [trt]\n"
        "    colab_gpu: T4\n"
        "    notes: fp16\n"
        "  - key: m_fp32\n"
        "    repo: org/fp32\n"
        "    domain: vision_backbone\n"
        "    loader: timm\n"
        "    input_shape: [1, 3, 8, 8]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [trt]\n"
        "    colab_gpu: T4\n"
        "    notes: fp32\n",
        encoding="utf-8",
    )
    proof: dict[str, Any] = {
        "schema": gate.PROOF_SCHEMA,
        "markat_version": "1.2.0",
        "git_sha": "a" * 40,
        "manifest_sha256": gate.manifest_sha256(manifest_path),
        "timestamp_utc": "2026-12-30T00:00:00Z",
        "results": [
            {
                "model": "m_fp16",
                "backend": "trt",
                "status": "ok",
                "emulated": False,
                "fallback_to_cpu": False,
                "eps_active": ["TensorrtExecutionProvider"],
                "baseline_p50_ms": 2.0,
                "resolved_p50_ms": 2.0,
                "speedup": 1.0,
                "sqnr_db": 60.0,
                "cos": 0.9999,
                "finite": True,
                "trt_fp16_enable": True,
            },
            {
                "model": "m_fp32",
                "backend": "trt",
                "status": "ok",
                "emulated": False,
                "fallback_to_cpu": False,
                "eps_active": ["TensorrtExecutionProvider"],
                "baseline_p50_ms": 4.0,
                "resolved_p50_ms": 4.0,
                "speedup": 1.0,
                "sqnr_db": 100.0,
                "cos": 0.999999,
                "finite": True,
                "trt_fp16_enable": False,
            },
        ],
    }
    proof_path = tmp_path / "proof.json"
    proof_path.write_text(json.dumps(proof), encoding="utf-8")
    checked = gate.verify_release_registry_proof(proof_path, manifest_path=manifest_path, strict=True)
    md = gate.render_release_registry_markdown(checked, manifest=gate.load_manifest(manifest_path))
    assert "`trt (FP16)`" in md
    assert "`trt (FP32)`" in md

    bad_proof = dict(proof)
    bad_rows = [dict(proof["results"][0]), dict(proof["results"][1])]
    bad_rows[0]["trt_fp16_enable"] = "yes"
    bad_proof["results"] = bad_rows
    bad_path = tmp_path / "bad_proof.json"
    bad_path.write_text(json.dumps(bad_proof), encoding="utf-8")
    with pytest.raises(gate.ReleaseProofValidationError, match="trt_fp16_enable must be a bool"):
        gate.verify_release_registry_proof(bad_path, manifest_path=manifest_path, strict=True)


def test_manifest_sha256_normalizes_crlf_to_lf(tmp_path: Path) -> None:
    lf_bytes = b"schema: markat-registry-manifest/v1\nmodels: []\n"
    crlf_bytes = b"schema: markat-registry-manifest/v1\r\nmodels: []\r\n"
    lf_path = tmp_path / "manifest_lf.yaml"
    crlf_path = tmp_path / "manifest_crlf.yaml"
    lf_path.write_bytes(lf_bytes)
    crlf_path.write_bytes(crlf_bytes)
    expected = hashlib.sha256(lf_bytes).hexdigest()
    assert gate.manifest_sha256(lf_path) == expected
    assert gate.manifest_sha256(crlf_path) == expected


def test_cmd_local_trt_enables_int8_and_adjusts_win_sess_providers(
    tmp_path: Path,
) -> None:
    """TRT local mode enables explicit INT8 on oracle/resolve and adjusts win_sess per QDQ."""
    import types
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    from unittest.mock import patch
    from markat.ponnx import export_ponnx
    import torch
    import torch.nn as nn

    manifest_path = tmp_path / "m_trt.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: trt_no_qdq\n"
        "    repo: dummy/noqdq\n"
        "    domain: vision_backbone\n"
        "    loader: timm\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [trt]\n"
        "    colab_gpu: T4\n"
        "    notes: non-QDQ winner disables trt_int8_enable\n"
        "  - key: trt_with_qdq\n"
        "    repo: dummy/qdq\n"
        "    domain: vision_backbone\n"
        "    loader: timm\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [trt]\n"
        "    colab_gpu: T4\n"
        "    notes: explicit Q+DQ winner preserves trt_int8_enable\n",
        encoding="utf-8",
    )
    ponnx_dir = tmp_path / "ponnx"
    ponnx_dir.mkdir()
    mod = nn.Sequential(nn.Linear(4, 4)).eval()
    x = torch.randn(1, 4)
    pm, _ = export_ponnx(mod, x, portable=True, max_k=2, num_workers=1)
    w_arr = mod[0].weight.detach().numpy().T.copy()
    b_arr = mod[0].bias.detach().numpy().copy()
    for key in ("trt_no_qdq", "trt_with_qdq"):
        (ponnx_dir / f"{key}.ponnx").write_bytes(pm.SerializeToString())
        np.savez(ponnx_dir / f"{key}_feed.npz", input_1=x.numpy())

    no_qdq_win = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("MatMul", ["input_1", "w"], ["mm"]),
                helper.make_node("Add", ["mm", "b"], ["y"]),
            ],
            "no_qdq",
            [helper.make_tensor_value_info("input_1", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[
                numpy_helper.from_array(w_arr, "w"),
                numpy_helper.from_array(b_arr, "b"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    qdq_win = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["input_1", "s", "z"], ["qx"]),
                helper.make_node("DequantizeLinear", ["qx", "s", "z"], ["dx"]),
                helper.make_node("MatMul", ["dx", "w"], ["mm"]),
                helper.make_node("Add", ["mm", "b"], ["y"]),
            ],
            "with_qdq",
            [helper.make_tensor_value_info("input_1", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[
                numpy_helper.from_array(np.array(0.05, dtype=np.float32), "s"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "z"),
                numpy_helper.from_array(w_arr, "w"),
                numpy_helper.from_array(b_arr, "b"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )

    oracle_calls: list[dict[str, Any]] = []
    resolve_calls: list[dict[str, Any]] = []
    win_sess_providers: list[Any] = []
    ref_out = (x.numpy() @ w_arr) + b_arr

    class _FakeOracle:
        def __init__(self, providers: list[Any]) -> None:
            self.providers = providers

        def benchmark(self, *a: Any, **kw: Any) -> Any:
            return types.SimpleNamespace(p50_ms=5.0, samples_ms=(5.0,))

    def _fake_create_oracle(preset: str, **kw: Any) -> Any:
        oracle_calls.append({"preset": preset, **kw})
        cache_dir = str(kw.get("trt_cache_dir", tmp_path / "trt_cache"))
        return _FakeOracle(
            [
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": bool(kw.get("trt_fp16_enable", True)),
                        "trt_int8_enable": bool(kw.get("trt_int8_enable", False)),
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": cache_dir,
                    },
                )
            ]
        )

    def _fake_resolve_ponnx(ponnx_path: Any, **kw: Any) -> Any:
        resolve_calls.append(dict(kw))
        win = qdq_win if "trt_with_qdq" in str(ponnx_path) else no_qdq_win
        return types.SimpleNamespace(
            winning_model=win,
            stage2_result=types.SimpleNamespace(
                winning_choices={}, winning_site_overrides={}, fell_back_to_baseline=False
            ),
        )

    import onnxruntime as real_ort

    class _FakeSess:
        def __init__(self, src: Any, sess_options: Any = None, providers: Any = None) -> None:
            self._providers = list(providers or [])
            if self._providers and isinstance(self._providers[0], tuple):
                win_sess_providers.append(self._providers[0])

        def get_providers(self) -> list[str]:
            return [p[0] if isinstance(p, tuple) else str(p) for p in self._providers]

        def run(self, out_names: Any, feed: Any) -> list[Any]:
            return [ref_out.copy()]

        def end_profiling(self) -> str:
            prof = tmp_path / "fake_prof.json"
            prof.write_text(
                json.dumps(
                    [{"cat": "Node", "args": {"provider": "TensorrtExecutionProvider"}}]
                ),
                encoding="utf-8",
            )
            return str(prof)

    class _FakeSessOpts:
        def __init__(self) -> None:
            self.enable_profiling = False
            self.profile_file_prefix = ""
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, k: str, v: str) -> None:
            self.entries[k] = v

    out_json = tmp_path / "trt_shard.json"
    with patch("markat.benchmark.oracle.create_oracle", side_effect=_fake_create_oracle), patch(
        "markat.resolve.resolve_ponnx", side_effect=_fake_resolve_ponnx
    ), patch.object(real_ort, "InferenceSession", _FakeSess), patch.object(
        real_ort, "SessionOptions", _FakeSessOpts
    ), patch.object(
        gate, "_paired_interleaved_p50", return_value=(10.0, 5.0)
    ):
        rc = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode",
                    "local",
                    "--manifest",
                    str(manifest_path),
                    "--ponnx-dir",
                    str(ponnx_dir),
                    "--backends",
                    "trt",
                    "--out",
                    str(out_json),
                ]
            )
        )
    assert rc == 0
    assert len(oracle_calls) == 2 and all(c.get("trt_int8_enable") is True for c in oracle_calls)
    assert len(resolve_calls) == 2 and all(c.get("trt_int8_enable") is True for c in resolve_calls)
    assert len(win_sess_providers) == 2
    no_qdq_ep, no_qdq_opts = win_sess_providers[0]
    qdq_ep, qdq_opts = win_sess_providers[1]
    assert no_qdq_ep == "TensorrtExecutionProvider"
    assert no_qdq_opts["trt_int8_enable"] is False
    assert qdq_ep == "TensorrtExecutionProvider"
    assert qdq_opts["trt_int8_enable"] is True
    assert qdq_opts["trt_engine_cache_path"].endswith("qdq")


def test_cmd_local_trt_fp32_disables_trt_int8(tmp_path: Path) -> None:
    """When trt_fp16=False (FP32 fallback), _cmd_local must pass trt_int8_enable=False."""
    import types
    import numpy as np
    import onnxruntime as real_ort
    import torch
    import torch.nn as nn
    from unittest.mock import patch
    from markat.ponnx import export_ponnx

    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: m_fp32\n"
        "    repo: dummy/m\n"
        "    domain: vision_backbone\n"
        "    loader: timm\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [trt]\n"
        "    colab_gpu: T4\n"
        "    notes: fp32 fallback disables trt_int8_enable\n",
        encoding="utf-8",
    )
    ponnx_dir = tmp_path / "ponnx"
    ponnx_dir.mkdir()
    mod = nn.Sequential(nn.Linear(4, 4)).eval()
    x = torch.randn(1, 4)
    pm, _ = export_ponnx(mod, x, portable=True, max_k=2, num_workers=1)
    (ponnx_dir / "m_fp32.ponnx").write_bytes(pm.SerializeToString())
    np.savez(ponnx_dir / "m_fp32_feed.npz", input_1=x.numpy())
    ref_out = mod(x).detach().numpy()

    from markat.ponnx import materialize_onnx
    win_m, _ = materialize_onnx(pm, gate._collect_base_choices(pm))

    oracle_calls: list[dict[str, Any]] = []
    resolve_calls: list[dict[str, Any]] = []

    class _FakeOracle:
        def __init__(self, providers: list[Any]) -> None:
            self.providers = providers

        def benchmark(self, *_a: Any, **_kw: Any) -> Any:
            return types.SimpleNamespace(p50_ms=5.0, samples_ms=(5.0,))

    def _fake_create_oracle(_preset: str, **kw: Any) -> Any:
        oracle_calls.append(dict(kw))
        return _FakeOracle(
            [
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": bool(kw.get("trt_fp16_enable", True)),
                        "trt_int8_enable": bool(kw.get("trt_int8_enable", False)),
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(kw.get("trt_cache_dir", tmp_path / "tc")),
                    },
                )
            ]
        )

    current_fp16 = [True]

    def _fake_resolve_ponnx(_p: Any, **kw: Any) -> Any:
        resolve_calls.append(dict(kw))
        current_fp16[0] = bool(kw.get("trt_fp16_enable"))
        return types.SimpleNamespace(
            winning_model=win_m,
            stage2_result=types.SimpleNamespace(
                winning_choices={}, winning_site_overrides={}, fell_back_to_baseline=False
            ),
        )

    class _FakeSess:
        def __init__(self, _src: Any, sess_options: Any = None, providers: Any = None) -> None:
            self._is_cpu = any("CPU" in str(p) for p in (providers or []))

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"] if self._is_cpu else ["TensorrtExecutionProvider"]

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input_1")]

        def run(self, *_a: Any, **_kw: Any) -> list[np.ndarray]:
            if (not self._is_cpu) and current_fp16[0]:
                return [np.full_like(ref_out, 100.0)]
            return [ref_out.copy()]

        def end_profiling(self) -> str:
            prof = tmp_path / "fake_prof_fp32.json"
            prof.write_text(
                json.dumps([{"cat": "Node", "args": {"provider": "TensorrtExecutionProvider"}}]),
                encoding="utf-8",
            )
            return str(prof)

    class _FakeSessOpts:
        def __init__(self) -> None:
            self.enable_profiling = False
            self.profile_file_prefix = ""
            self.entries: dict[str, str] = {}

        def add_session_config_entry(self, k: str, v: str) -> None:
            self.entries[k] = v

    with (
        patch("markat.benchmark.oracle.create_oracle", side_effect=_fake_create_oracle),
        patch("markat.resolve.resolve_ponnx", side_effect=_fake_resolve_ponnx),
        patch.object(real_ort, "InferenceSession", _FakeSess),
        patch.object(real_ort, "SessionOptions", _FakeSessOpts),
        patch.object(gate, "_paired_interleaved_p50", return_value=(10.0, 5.0)),
    ):
        rc = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode", "local", "--manifest", str(manifest_path),
                    "--ponnx-dir", str(ponnx_dir), "--backends", "trt",
                    "--out", str(tmp_path / "out.json"),
                ]
            )
        )
    assert rc == 0
    assert oracle_calls[0]["trt_fp16_enable"] is True and oracle_calls[0]["trt_int8_enable"] is True
    assert resolve_calls[0]["trt_fp16_enable"] is True and resolve_calls[0]["trt_int8_enable"] is True
    assert oracle_calls[1]["trt_fp16_enable"] is False and oracle_calls[1]["trt_int8_enable"] is False
    assert resolve_calls[1]["trt_fp16_enable"] is False and resolve_calls[1]["trt_int8_enable"] is False

