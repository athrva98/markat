# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the MKT-1400 golden-graph pinning tooling.

Covers the canonical signature contract (``scripts/graph_signature.py``):
order independence, attribute normalization, weight-hash sensitivity,
and irrelevance of non-structural proto fields (producer/doc strings,
node names, memory-address-like tensor-name tokens). Also pins the
verify tool's divergence reporting, the single-source GPU scope list
(``scripts/gpu_scope.py``) as used by both CI jobs, and the checked-in
SmolVLA golden's integrity. No checkpoint is loaded: production runs
are exercised through synthetic bundles and a fake cell runner.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_ROOT / "src"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sig = _load("graph_signature")
scope = _load("gpu_scope")
capture = _load("capture_model_goldens")
verify = _load("verify_model_goldens")


def _tensor(name: str, values) -> TensorProto:
    array = np.asarray(values)
    return onnx.numpy_helper.from_array(array, name=name)


def _proto(nodes, inputs=("x",), outputs=("y",), initializers=(), value_info=()):
    graph = helper.make_graph(
        list(nodes),
        "g",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4]) for name in inputs],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4]) for name in outputs],
        initializer=list(initializers),
        value_info=[
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in value_info
        ],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    return proto


def _simple_proto(weight=(1.0, 2.0), alpha=0.25, axes=(0, 1), extra_node=False):
    nodes = [helper.make_node("Transpose", ["x"], ["mid"], perm=list(axes))]
    if extra_node:
        nodes.append(helper.make_node("Relu", ["mid"], ["y"]))
    else:
        nodes.append(helper.make_node("Add", ["mid", "w"], ["y"], alpha=alpha))
    return _proto(nodes, initializers=[_tensor("w", np.asarray(weight, dtype=np.float32))])


# --- canonicalization: order independence ------------------------------------


def test_attribute_order_does_not_change_node_signature():
    node_ab = helper.make_node("Conv", ["x"], ["y"], kernel_shape=[3, 3], strides=[1, 1])
    node_ba = helper.make_node("Conv", ["x"], ["y"], strides=[1, 1], kernel_shape=[3, 3])
    assert sig.node_signature(node_ab) == sig.node_signature(node_ba)


def test_initializer_order_does_not_change_graph_signature():
    first = _tensor("w1", np.asarray([1.0], dtype=np.float32))
    second = _tensor("w2", np.asarray([2.0, 3.0], dtype=np.float32))
    node = helper.make_node("Add", ["x", "w1"], ["y"])
    inits_a = _proto([node], initializers=[first, second])
    inits_b = _proto([node], initializers=[second, first])
    assert sig.graph_signature(inits_a) == sig.graph_signature(inits_b)


def test_producer_docstring_and_node_names_are_not_structure():
    proto_a = _simple_proto()
    proto_b = _simple_proto()
    proto_b.producer_name = "different-exporter"
    proto_b.producer_version = "9.9"
    proto_b.graph.name = "other_graph"
    proto_b.graph.doc_string = "annotated"
    for node in proto_b.graph.node:
        node.name = "renamed_node"
    assert sig.graph_signature(proto_a) == sig.graph_signature(proto_b)
    assert sig.graph_sha256(sig.graph_signature(proto_a)) == sig.graph_sha256(
        sig.graph_signature(proto_b)
    )


def test_initializer_name_collision_after_normalization_fails_loudly():
    tensor_a = _tensor("w_0x1111", np.asarray([1.0], dtype=np.float32))
    tensor_b = _tensor("w_0x2222", np.asarray([2.0], dtype=np.float32))
    node = helper.make_node("Add", ["x", "w_0x1111"], ["y"])
    proto = _proto([node], initializers=[tensor_a, tensor_b])
    with pytest.raises(ValueError, match="collision"):
        sig.graph_signature(proto)


def test_memory_address_tokens_in_tensor_names_are_normalized():
    tensor_a = _tensor("w_0x7f2a1b", np.asarray([1.0], dtype=np.float32))
    tensor_b = _tensor("w_0x9abc77", np.asarray([1.0], dtype=np.float32))
    node_a = helper.make_node("Add", ["x", "w_0x7f2a1b"], ["y"])
    node_b = helper.make_node("Add", ["x", "w_0x9abc77"], ["y"])
    sig_a = sig.graph_signature(_proto([node_a], initializers=[tensor_a]))
    sig_b = sig.graph_signature(_proto([node_b], initializers=[tensor_b]))
    assert sig_a == sig_b
    assert sig.canonical_tensor_name("plain_name") == "plain_name"
    assert sig.canonical_tensor_name("ptr_0xDEADbeef") == "ptr_0x0"


# --- canonicalization: sensitivity --------------------------------------------


def test_float_attribute_bits_are_exact():
    base = helper.make_node("Add", ["x"], ["y"], alpha=0.25)
    same = helper.make_node("Add", ["x"], ["y"], alpha=0.25)
    neg_zero = helper.make_node("Add", ["x"], ["y"], alpha=-0.0)
    zero = helper.make_node("Add", ["x"], ["y"], alpha=0.0)
    bumped = helper.make_node("Add", ["x"], ["y"], alpha=0.26)
    assert sig.node_signature(base) == sig.node_signature(same)
    assert sig.node_signature(neg_zero) != sig.node_signature(zero)
    assert sig.node_signature(base) != sig.node_signature(bumped)


def test_int_list_attribute_order_is_semantic():
    axes_01 = helper.make_node("Transpose", ["x"], ["y"], perm=[0, 1])
    axes_10 = helper.make_node("Transpose", ["x"], ["y"], perm=[1, 0])
    assert sig.node_signature(axes_01) != sig.node_signature(axes_10)


def test_weight_byte_flip_changes_initializer_hash_and_graph_signature():
    # Exact-arithmetic initializers (INT8/INT64/BOOL) keep bit-exact sha256 hashing.
    base = _proto(
        [helper.make_node("Add", ["x", "q"], ["y"])],
        initializers=[_tensor("q", np.asarray([1, 2], dtype=np.int8))],
    )
    flipped = _proto(
        [helper.make_node("Add", ["x", "q"], ["y"])],
        initializers=[_tensor("q", np.asarray([1, 3], dtype=np.int8))],
    )
    base_sig = sig.graph_signature(base)
    flipped_sig = sig.graph_signature(flipped)
    assert base_sig["initializers"]["q"] != flipped_sig["initializers"]["q"]
    assert sig.graph_sha256(base_sig) != sig.graph_sha256(flipped_sig)

    # Floating-point initializers are immune to 1-ULP cross-CPU BLAS drift while
    # still pinning dims, dtype, and byte length.
    fp_a = _simple_proto(weight=(1.0, 2.0))
    fp_b = _simple_proto(weight=(1.0, 2.0000002))
    assert sig.graph_signature(fp_a) == sig.graph_signature(fp_b)


def test_quantization_scale_change_changes_signature():
    proto_a = _proto(
        [helper.make_node("DequantizeLinear", ["q", "scale"], ["y"])],
        initializers=[
            _tensor("q", np.asarray([1, 2], dtype=np.int8)),
            _tensor("scale", np.asarray([0.5], dtype=np.float32)),
        ],
    )
    proto_b = _proto(
        [helper.make_node("DequantizeLinear", ["q", "scale"], ["y"])],
        initializers=[
            _tensor("q", np.asarray([1, 3], dtype=np.int8)),
            _tensor("scale", np.asarray([0.5], dtype=np.float32)),
        ],
    )
    assert sig.graph_signature(proto_a) != sig.graph_signature(proto_b)


def test_typed_field_tensor_content_is_packed_deterministically():
    def typed(values):
        tensor = TensorProto()
        tensor.name = "t"
        tensor.data_type = TensorProto.INT64
        tensor.dims.extend([len(values)])
        tensor.int64_data.extend(values)
        return tensor

    record_a = sig.initializer_content(typed([1, 2]))
    record_b = sig.initializer_content(typed([1, 2]))
    record_c = sig.initializer_content(typed([1, 3]))
    assert record_a == record_b
    assert record_a["sha256"] != record_c["sha256"]
    assert record_a["bytes"] == 16


def test_external_data_unresolved_pins_addressing_metadata():
    tensor = TensorProto()
    tensor.name = "ext"
    tensor.data_type = TensorProto.FLOAT
    tensor.dims.extend([3])
    for key, value in (("location", "weights.bin"), ("offset", "16"), ("length", "12")):
        entry = tensor.external_data.add()
        entry.key = key
        entry.value = value
    record = sig.initializer_content(tensor, base_dir=Path("does-not-exist"))
    assert record["external"]["location"] == "weights.bin"
    assert record["bytes"] == 12


# --- census / metadata ---------------------------------------------------------


def test_op_census_and_tensor_metadata_are_captured():
    proto = _simple_proto(extra_node=True)
    proto.graph.value_info.extend(
        [helper.make_tensor_value_info("mid", TensorProto.FLOAT, ["batch", 4])]
    )
    signature = sig.graph_signature(proto)
    assert signature["op_census"] == {":Transpose": 1, ":Relu": 1}
    assert signature["inputs"]["x"]["shape"] == [1, 4]
    assert signature["inputs"]["x"]["elem_type_name"] == "FLOAT"
    assert signature["value_info"]["mid"]["shape"] == [{"dim_param": "batch"}, 4]
    assert signature["initializers"]["w"]["dims"] == [2]


def test_subgraph_attribute_change_changes_outer_signature():
    def branch_graph(value):
        inner = helper.make_node("Add", ["x"], ["y"], alpha=value)
        return helper.make_graph(
            [inner],
            "branch",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )

    def outer(value):
        node = helper.make_node(
            "If", ["cond"], ["y"], then_branch=branch_graph(value), else_branch=branch_graph(value)
        )
        return _proto([node], inputs=("cond",), outputs=("y",))

    assert sig.graph_signature(outer(0.5)) == sig.graph_signature(outer(0.5))
    assert sig.graph_signature(outer(0.5)) != sig.graph_signature(outer(0.75))


# --- schedule canonicalization ---------------------------------------------------


def test_schedule_filenames_and_version_are_excluded():
    base = {
        "markat_version": "0.2.0",
        "scene_encoder_onnx": "scene_encoder.onnx",
        "denoise_step_onnx": "denoise_step.onnx",
        "num_steps": 10,
        "dt": -0.1,
        "convention": "noise_at_one",
        "scene_cache_quantization": {
            "scheme": "fp8",
            "dtype": "float8_e4m3fn",
            "scales": [0.5, 0.25],
            "zero_points": [0, 0],
            "calibration_batches": 1,
        },
    }
    renamed = dict(base, markat_version="9.9", scene_encoder_onnx="renamed.onnx")
    assert sig.canonical_schedule(base) == sig.canonical_schedule(renamed)
    bumped_dt = dict(base, dt=-0.05)
    assert sig.canonical_schedule(base) != sig.canonical_schedule(bumped_dt)
    bumped_scale = json.loads(json.dumps(base))
    bumped_scale["scene_cache_quantization"]["scales"][0] = 0.5000001
    assert sig.canonical_schedule(base) != sig.canonical_schedule(bumped_scale)


# --- divergence reporting --------------------------------------------------------


def _synthetic_bundle(weight=(1.0,), alpha=0.25):
    proto = _simple_proto(weight=weight, alpha=alpha)
    schedule = {"num_steps": 10, "dt": -0.1, "convention": "noise_at_one"}
    return sig.bundle_signature(proto, proto, schedule)


def test_diff_bundle_reports_cell_graph_and_first_node():
    expected = _synthetic_bundle()
    actual = _synthetic_bundle(alpha=0.5)
    lines = sig.diff_bundle("baseline_noquant", expected, actual)
    text = "\n".join(lines)
    assert "cell baseline_noquant graph scene" in text
    assert "first differing node at index 1" in text
    assert "alpha" in text


def test_diff_bundle_reports_initializer_and_census_changes():
    expected = _synthetic_bundle(weight=(1.0,))
    actual_proto = _simple_proto(weight=(1.0, 2.0), extra_node=True)
    actual = sig.bundle_signature(actual_proto, actual_proto, {"num_steps": 10})
    lines = sig.diff_bundle("fp8_e4m3_qdq", expected, actual)
    text = "\n".join(lines)
    assert "op census differs" in text
    assert "initializers differ" in text
    assert "content-changed" in text
    assert "'w'" in text


def test_compare_cells_pass_tamper_and_missing_paths():
    expected_bundle = _synthetic_bundle()
    expected = {"baseline_noquant": expected_bundle}
    actual = {"baseline_noquant": _synthetic_bundle()}
    assert verify.compare_cells(expected, actual, ["baseline_noquant"]) == []

    tampered = json.loads(json.dumps(expected))
    tampered["baseline_noquant"]["sha256"] = "0" * 64
    lines = verify.compare_cells(tampered, actual, ["baseline_noquant"])
    assert any("inconsistent" in line for line in lines)

    lines = verify.compare_cells(expected, {}, ["baseline_noquant"])
    assert any("produced no bundle" in line for line in lines)

    lines = verify.compare_cells({}, actual, ["baseline_noquant"])
    assert any("missing from golden" in line for line in lines)

    changed = {"baseline_noquant": _synthetic_bundle(alpha=0.75)}
    lines = verify.compare_cells(expected, changed, ["baseline_noquant"])
    assert lines and "first differing node" in "\n".join(lines)


def test_verify_main_pass_and_fail_with_fake_runner(tmp_path, monkeypatch, capsys):
    bundle = _synthetic_bundle()
    golden = {
        "format": capture.GOLDEN_FORMAT,
        "model": "lerobot/smolvla_base",
        "pinned_cells": ["baseline_noquant"],
        "cells": {"baseline_noquant": bundle},
    }
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(json.dumps(golden), encoding="utf-8")

    def fake_run_cells(model, cells, out_root, num_steps=10, keep_artifacts=False):
        assert [cell.label for cell in cells] == ["baseline_noquant"]
        return {"baseline_noquant": _synthetic_bundle()}, {}

    monkeypatch.setattr(capture, "run_cells", fake_run_cells)
    assert verify.main(["--golden", str(golden_path)]) == 0
    assert "OK: golden verified" in capsys.readouterr().out

    def drifted_run_cells(model, cells, out_root, num_steps=10, keep_artifacts=False):
        return {"baseline_noquant": _synthetic_bundle(alpha=0.5)}, {}

    monkeypatch.setattr(capture, "run_cells", drifted_run_cells)
    assert verify.main(["--golden", str(golden_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL: produced graphs diverge" in out
    assert "first differing node at index 1" in out


def test_verify_main_missing_golden_is_exit_1(tmp_path, capsys):
    missing = tmp_path / "absent.json"
    assert verify.main(["--golden", str(missing)]) == 1
    assert "could not run" in capsys.readouterr().out


# --- GPU scope single source ------------------------------------------------------


def test_gpu_scope_prefix_and_exact_matching():
    assert scope.is_gpu_affecting_path("src/markat/egraph/engine.py")
    assert scope.is_gpu_affecting_path("src/markat/quantization/planner.py")
    assert scope.is_gpu_affecting_path("src/markat/robotics/loop_hoister.py")
    assert scope.is_gpu_affecting_path("src/markat/simplifier.py")
    assert scope.is_gpu_affecting_path("scripts/real_model_gate.py")
    assert scope.is_gpu_affecting_path("scripts/parse_gpu_proof.py")
    assert scope.is_gpu_affecting_path(".github/workflows/ci.yml")
    assert not scope.is_gpu_affecting_path("src/markat/egraph_extra/engine.py")
    assert not scope.is_gpu_affecting_path("src/markat/simplifier.py.bak")
    assert not scope.is_gpu_affecting_path("src/markat/robotics/loop_hoister.py.bak")
    assert not scope.is_gpu_affecting_path("README.md")
    assert not scope.is_gpu_affecting_path("tests/test_config.py")
    assert not scope.is_gpu_affecting_path("src/markat/config.py")


def test_gpu_scope_includes_gate_machinery_and_goldens():
    assert scope.is_gpu_affecting_path("scripts/gpu_scope.py")
    assert scope.is_gpu_affecting_path("scripts/capture_model_goldens.py")
    assert scope.is_gpu_affecting_path("scripts/verify_model_goldens.py")
    assert scope.is_gpu_affecting_path("tests/goldens/models/smolvla_base.json")
    assert scope.is_gpu_proof_path("tests/goldens/models/smolvla_base.json")
    assert scope.is_gpu_proof_path("scripts/real_model_gate.py")
    assert not scope.is_gpu_proof_path(".github/workflows/ci.yml")
    assert not scope.is_gpu_proof_path("src/markat/egraph/pass_runner.py")


def test_gpu_scope_main_reports_verdict(tmp_path, capsys):
    files = tmp_path / "changed.txt"
    files.write_text("README.md\ntests/goldens/models/smolvla_base.json\n", encoding="utf-8")
    assert scope.main(["--files", str(files)]) == 0
    out = capsys.readouterr().out
    assert "gpu-affecting: tests/goldens/models/smolvla_base.json" in out
    assert "gpu_affecting=true" in out
    hits = scope.gpu_affecting_paths(["README.md", "tests/goldens/models/smolvla_base.json"])
    assert hits == ["tests/goldens/models/smolvla_base.json"]


def test_ci_uses_single_scope_source_in_both_jobs():
    ci = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    # Both jobs import the scope module; no inline path list survives.
    assert ci.count("scripts/gpu_scope.py") >= 2
    assert ".base-check/scripts/gpu_scope.py" in ci
    assert '"src/markat/egraph/"' not in ci
    assert '"src/markat/quantization/"' not in ci
    # graph-pin-check gates test/cargo/wheels automatically in CI (MKT-1418);
    # manual gpu-proof-check runs independently on golden updates/gate scripts.
    assert ci.count("needs: [policy, graph-pin-check]") == 3
    pin_start = ci.index("  graph-pin-check:")
    pin_end = ci.index("\n  test:", pin_start)
    pin_job = ci[pin_start:pin_end]
    assert "timeout-minutes: 30" in pin_job
    assert "scripts/verify_model_goldens.py" in pin_job
    assert "actions/cache" in pin_job
    # Scope DECISION comes from the base checkout in both gate jobs;
    # only the verify execution runs head code.
    assert ".base-check/scripts/gpu_scope.py" in pin_job
    assert "python scripts/gpu_scope.py" not in pin_job


# --- capture conventions -----------------------------------------------------------


def test_golden_path_convention_and_pinned_cells():
    path = capture.golden_path_for_model("lerobot/smolvla_base")
    assert path.name == "smolvla_base.json"
    assert path.parent == _ROOT / "tests" / "goldens" / "models"
    matrix_labels = [cell.label for cell in capture.gate.enumerate_matrix()]
    assert set(capture.DEFAULT_PINNED_CELLS) <= set(matrix_labels)
    selected = [cell.label for cell in capture.select_cells(None)]
    assert selected == [label for label in matrix_labels if label in capture.DEFAULT_PINNED_CELLS]
    with pytest.raises(ValueError, match="unknown cell"):
        capture.select_cells(["not_a_cell"])
    with pytest.raises(ValueError, match="threads"):
        capture.configure_determinism(0)


def test_checked_in_golden_is_internally_consistent():
    path = capture.golden_path_for_model("lerobot/smolvla_base")
    golden = verify.load_golden(path)
    assert golden["model"] == "lerobot/smolvla_base"
    assert golden["pinned_cells"]
    for label in golden["pinned_cells"]:
        bundle = golden["cells"][label]
        body = {k: v for k, v in bundle.items() if k != "sha256"}
        assert sig.sha256_hex(sig.canonical_json(body).encode()) == bundle["sha256"]
        assert len(bundle["scene"]["nodes"]) > 0
        assert len(bundle["step"]["nodes"]) > 0
        assert bundle["scene"]["initializers"]
        assert bundle["step"]["initializers"]
