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


def test_manifest_sha256_matches_raw_bytes(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path / "manifest.yaml", _sample_manifest_dict())
    expected = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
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
    import urllib.request
    import torch

    def _fake_download_bad(_url: str, dst: Any) -> Any:
        torch.save({"state_dict": {"unrelated": torch.zeros(1)}}, str(dst))
        return (str(dst), None)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(urllib.request, "urlretrieve", _fake_download_bad)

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
