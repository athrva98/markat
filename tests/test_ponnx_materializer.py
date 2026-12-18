# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ``.ponnx`` -> ``.onnx`` materializer and lockfile replay."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import AttributeProto, TensorProto, helper, numpy_helper

from markat.egraph.lazy_weights import WeightRecipeEvaluator
from markat.ponnx import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    WEIGHT_RECIPES_PROP,
    PonnXLockfile,
    PonnXValidationError,
    WeightRecipe,
    WeightRecipeTable,
    attach_weight_recipes,
    make_choice_site_node,
    materialize_onnx,
    read_lockfile,
    write_lockfile,
)
from markat.ponnx.materializer import (
    _apply_tensor_rename_to_subgraph,
    _collect_graph_names,
    _collect_referenced_tensors,
    _extract_base_weights,
    _has_external_tensors,
)


def _make_linear_candidate(
    name: str,
    weight_name: str,
    act_op: str,
    *,
    with_local_init: bool = False,
) -> onnx.GraphProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    mm = helper.make_node("MatMul", inputs=["x", weight_name], outputs=["mm_out"], name="mm")
    act = helper.make_node(act_op, inputs=["mm_out"], outputs=["y"], name="act")
    inits = []
    if with_local_init:
        inits.append(numpy_helper.from_array(np.eye(4, dtype=np.float32), name="local_eye"))
        mm_local = helper.make_node("MatMul", inputs=["x", "local_eye"], outputs=["eye_out"], name="eye_mm")
        mm = helper.make_node("MatMul", inputs=["eye_out", weight_name], outputs=["mm_out"], name="mm")
        return helper.make_graph([mm_local, mm, act], name, [x], [y], initializer=inits)
    return helper.make_graph([mm, act], name, [x], [y], initializer=inits)


def _make_tied_ponnx_model() -> onnx.ModelProto:
    cand_relu = _make_linear_candidate("relu_branch", "w_scaled", "Relu", with_local_init=True)
    cand_sig = _make_linear_candidate("sig_branch", "w_unused_branch", "Sigmoid")

    site_0 = make_choice_site_node(
        site_id="site_0",
        choice_group_id="block_act",
        candidates=[cand_relu, cand_sig],
        candidate_meta=[{"op": "Relu"}, {"op": "Sigmoid"}],
        inputs=["model_in"],
        outputs=["mid"],
    )
    site_1 = make_choice_site_node(
        site_id="site_1",
        choice_group_id="block_act",
        candidates=[cand_relu, cand_sig],
        candidate_meta=[{"op": "Relu"}, {"op": "Sigmoid"}],
        inputs=["mid"],
        outputs=["model_out"],
    )

    x_in = helper.make_tensor_value_info("model_in", TensorProto.FLOAT, [1, 4])
    y_out = helper.make_tensor_value_info("model_out", TensorProto.FLOAT, [1, 4])

    w_base = numpy_helper.from_array(np.eye(4, dtype=np.float32) * 2.0, name="w_base")
    scale_0 = numpy_helper.from_array(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32), name="scale_0")
    w_dead = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), name="w_dead_init")
    w_alt_base = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), name="w_alt_base")

    graph = helper.make_graph(
        [site_0, site_1],
        "tied_ponnx",
        [x_in],
        [y_out],
        initializer=[w_base, scale_0, w_dead, w_alt_base],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    table = WeightRecipeTable(
        recipes={
            "w_scaled": WeightRecipe(op="w_scale", inputs=("w_base", "scale_0"), params={"axis": 0}),
            "w_unused_branch": WeightRecipe(op="w_ref", inputs=("w_alt_base",)),
        }
    )
    attach_weight_recipes(model, table)
    return model


def test_lockfile_roundtrip_and_validation(tmp_path: Path) -> None:
    lock = PonnXLockfile(
        choices={"g2": 1, "g1": 0},
        site_overrides={"s_override": 2},
        hardware_fingerprint="cpu-avx2-x86_64",
        measured_latency_ms=1.25,
        metadata={"target": "ort-cpu"},
    )
    lock_path = tmp_path / "nested" / "model.ponnx.lock.json"
    written = write_lockfile(lock, lock_path)
    assert written == lock_path
    loaded = read_lockfile(lock_path)
    assert loaded == lock
    assert loaded.to_json() == lock.to_json()
    assert list(loaded.to_dict()["choices"].keys()) == ["g1", "g2"]

    with pytest.raises(ValueError, match="unsupported lockfile ponnx_version"):
        PonnXLockfile(choices={"g": 0}, ponnx_version="9.9")
    with pytest.raises(ValueError, match="choices keys must be non-empty"):
        PonnXLockfile(choices={"": 0})
    with pytest.raises(ValueError, match="non-negative integer"):
        PonnXLockfile(choices={"g": -1})
    with pytest.raises(ValueError, match="non-negative integer"):
        PonnXLockfile(choices={"g": True})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="choices"):
        PonnXLockfile(choices=["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="site_overrides"):
        PonnXLockfile(choices={}, site_overrides=["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hardware_fingerprint"):
        PonnXLockfile(choices={}, hardware_fingerprint=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metadata"):
        PonnXLockfile(choices={}, metadata=["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="measured_latency_ms"):
        PonnXLockfile(choices={}, measured_latency_ms=-0.5)
    with pytest.raises(ValueError, match="measured_latency_ms"):
        PonnXLockfile(choices={}, measured_latency_ms=True)

    with pytest.raises(ValueError, match="JSON object"):
        PonnXLockfile.from_dict([])
    with pytest.raises(ValueError, match="unknown keys"):
        PonnXLockfile.from_dict({"choices": {}, "extra": 1})
    with pytest.raises(ValueError, match="ponnx_version"):
        PonnXLockfile.from_dict({"ponnx_version": 1, "choices": {}})
    with pytest.raises(ValueError, match="choices"):
        PonnXLockfile.from_dict({"choices": []})
    with pytest.raises(ValueError, match="site_overrides"):
        PonnXLockfile.from_dict({"choices": {}, "site_overrides": []})
    with pytest.raises(ValueError, match="metadata"):
        PonnXLockfile.from_dict({"choices": {}, "metadata": []})
    with pytest.raises(ValueError, match="invalid lockfile JSON"):
        PonnXLockfile.from_json("{not json")


def test_materialize_tied_group_lazy_eval_pruning_and_ort(tmp_path: Path) -> None:
    model = _make_tied_ponnx_model()
    lock = PonnXLockfile(
        choices={"block_act": 0},
        hardware_fingerprint="cpu-test",
        measured_latency_ms=0.42,
    )
    lock_path = write_lockfile(lock, tmp_path / "model.ponnx.lock.json")

    eval_calls: list[str] = []
    orig_eval = WeightRecipeEvaluator.evaluate_node

    def _spy_eval(self: WeightRecipeEvaluator, node: object, eval_child: object) -> object:
        eval_calls.append(getattr(node, "op", ""))
        return orig_eval(self, node, eval_child)  # type: ignore[arg-type]

    with patch.object(WeightRecipeEvaluator, "evaluate_node", _spy_eval):
        mat_a, report = materialize_onnx(model, lock_path)
    mat_b, _ = materialize_onnx(model, lock)

    assert mat_a.SerializeToString() == mat_b.SerializeToString()
    assert mat_a.ir_version <= 10
    assert report.ponnx_version == PONNX_VERSION
    assert report.resolved_groups == {"block_act": 0}
    assert report.resolved_sites == {"site_0": 0, "site_1": 0}
    assert report.evaluated_recipes == ("w_scaled",)
    assert report.skipped_recipes == ("w_unused_branch",)
    assert report.pruned_initializers == ("scale_0", "w_alt_base", "w_base", "w_dead_init")
    assert "w_scale" in eval_calls
    assert len(eval_calls) == 3  # w_scale + 2 w_ref inputs, never w_unused_branch

    assert all(imp.domain != PONNX_DOMAIN for imp in mat_a.opset_import)
    prop_keys = {p.key for p in mat_a.metadata_props}
    assert WEIGHT_RECIPES_PROP not in prop_keys
    assert PONNX_VERSION_PROP not in prop_keys
    assert all(n.domain != PONNX_DOMAIN for n in mat_a.graph.node)

    sess = ort.InferenceSession(mat_a.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)
    (out,) = sess.run(None, {"model_in": x})
    # MatMul(x, diag([1, 2, 3, 4])) twice with Relu: [0, 2, 0, 4] -> [0, 8, 0, 64]
    np.testing.assert_allclose(out, np.array([[0.0, 8.0, 0.0, 64.0]], dtype=np.float32))


def test_materialize_site_override_and_all_recipe_ops() -> None:
    x_in = helper.make_tensor_value_info("x_in", TensorProto.FLOAT, [1, 4])
    y_out = helper.make_tensor_value_info("y_out", TensorProto.FLOAT, [1, 4])

    cand0 = _make_linear_candidate("c0", "w_final", "Relu")
    cand1 = _make_linear_candidate("c1", "w_alt", "Sigmoid")

    site_0 = make_choice_site_node("s0", "grp", [cand0, cand1], [{"c": 0}, {"c": 1}], ["x_in"], ["mid"])
    site_1 = make_choice_site_node("s1", "grp", [cand0, cand1], [{"c": 0}, {"c": 1}], ["mid"], ["y_out"])

    w_half = numpy_helper.from_array(np.eye(2, dtype=np.float32) * 2.0, name="w_half")
    gamma = numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="gamma")
    var = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="var")
    const_bias = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="const_bias")
    const_node = helper.make_node("Constant", inputs=[], outputs=["const_bias"], value=const_bias)
    w_alt = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w_alt")

    graph = helper.make_graph(
        [const_node, site_0, site_1],
        "all_ops",
        [x_in],
        [y_out],
        initializer=[w_half, gamma, var, w_alt],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    table = WeightRecipeTable(
        recipes={
            "w_bd": WeightRecipe(op="w_block_diag", inputs=("w_half", "w_half")),
            "w_bn": WeightRecipe(op="w_fold_bn", inputs=("w_bd", "gamma", "var"), params={"eps": 1e-5}),
            "w_rs": WeightRecipe(op="w_reshape", inputs=("w_bn",), params={"shape": [4, 4]}),
            "w_u": WeightRecipe(op="w_svd_u", inputs=("w_rs",), params={"rank": 4}),
            "w_v": WeightRecipe(op="w_svd_v", inputs=("w_rs",), params={"rank": 4}),
            "w_cat_uv": WeightRecipe(op="w_cat", inputs=("w_u", "w_v"), params={"axis": 0}),
            "w_ref_u": WeightRecipe(op="w_ref", inputs=("w_u",)),
            "w_final": WeightRecipe(op="w_ref", inputs=("w_rs",)),
            "w_bias": WeightRecipe(op="w_bias_shift", inputs=("const_bias", "gamma")),
        }
    )
    attach_weight_recipes(model, table)

    lock = PonnXLockfile(choices={"grp": 0}, site_overrides={"s1": 1})
    mat, report = materialize_onnx(model, lock)
    assert report.resolved_sites == {"s0": 0, "s1": 1}
    assert set(report.evaluated_recipes) == {"w_bd", "w_bn", "w_final", "w_rs"}
    assert "w_bias" in report.skipped_recipes
    assert "w_cat_uv" in report.skipped_recipes

    # Also exercise w_svd_u / w_svd_v / w_cat / w_bias_shift when referenced
    cand_svd = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w_u"], ["xu"], name="m1"),
            helper.make_node("MatMul", ["xu", "w_v"], ["xuv"], name="m2"),
            helper.make_node("Add", ["xuv", "w_bias"], ["y"], name="add"),
        ],
        "svd_cand",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    site_svd = make_choice_site_node("s_svd", "grp_svd", [cand_svd, cand1], [{"a": 0}, {"a": 1}], ["x_in"], ["y_out"])
    model_svd = helper.make_model(
        helper.make_graph([const_node, site_svd], "svd_m", [x_in], [y_out], initializer=[w_half, gamma, var, w_alt]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    attach_weight_recipes(model_svd, table)
    mat_svd, rep_svd = materialize_onnx(model_svd, {"grp_svd": 0})
    assert "w_u" in rep_svd.evaluated_recipes and "w_v" in rep_svd.evaluated_recipes
    assert "w_bias" in rep_svd.evaluated_recipes
    sess = ort.InferenceSession(mat_svd.SerializeToString(), providers=["CPUExecutionProvider"])
    (out,) = sess.run(None, {"x_in": np.ones((1, 4), dtype=np.float32)})
    assert out.shape == (1, 4)


def test_materialize_external_data_sidecar(tmp_path: Path) -> None:
    model = _make_tied_ponnx_model()
    ponnx_path = tmp_path / "model.ponnx"
    onnx.save_model(
        model,
        str(ponnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.ponnx.data",
        size_threshold=0,
    )

    mat_from_file, _ = materialize_onnx(ponnx_path, {"block_act": 0})
    loaded_raw = onnx.load(str(ponnx_path), load_external_data=False)
    mat_from_mem, _ = materialize_onnx(loaded_raw, {"block_act": 0}, base_dir=tmp_path)
    assert mat_from_file.SerializeToString() == mat_from_mem.SerializeToString()

    with pytest.raises(ValueError, match="pass 'base_dir'"):
        materialize_onnx(loaded_raw, {"block_act": 0})


def test_materialize_passthrough_and_nested_subgraphs() -> None:
    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    cond_in = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    # Passthrough candidate (output == input, no nodes)
    pass_cand = helper.make_graph(
        [],
        "pass",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
    )
    relu_cand = helper.make_graph(
        [helper.make_node("Relu", ["a"], ["b"], name="r")],
        "relu",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])],
    )

    then_g = helper.make_graph(
        [make_choice_site_node("inner_site", "inner_grp", [pass_cand, relu_cand], [{"k": 0}, {"k": 1}], ["x"], ["t_out"])],
        "then_g",
        [],
        [helper.make_tensor_value_info("t_out", TensorProto.FLOAT, [1, 4])],
    )
    else_g = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["e_out"], name="id_else")],
        "else_g",
        [],
        [helper.make_tensor_value_info("e_out", TensorProto.FLOAT, [1, 4])],
    )
    if_node = helper.make_node("If", ["cond"], ["y"], then_branch=then_g, else_branch=else_g, name="if_n")
    model = helper.make_model(
        helper.make_graph([if_node], "nested", [cond_in, x_in], [y_out]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )

    mat, report = materialize_onnx(model, {"inner_grp": 0})
    assert report.resolved_sites == {"inner_site": 0}
    sess = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"])
    arr = np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)
    (out,) = sess.run(None, {"cond": np.array(True), "x": arr})
    np.testing.assert_allclose(out, arr)


def test_materialize_error_paths(tmp_path: Path) -> None:
    model = _make_tied_ponnx_model()

    with pytest.raises(KeyError, match="Missing choice"):
        materialize_onnx(model, {"other_group": 0})

    with pytest.raises(ValueError, match="out of range"):
        materialize_onnx(model, {"block_act": 5})

    with pytest.raises(TypeError, match="choices_or_lockfile"):
        materialize_onnx(model, 42)  # type: ignore[arg-type]

    # Invalid .ponnx triggers PonnXValidationError before materialization
    bad_model = _make_tied_ponnx_model()
    del bad_model.opset_import[1]
    with pytest.raises(PonnXValidationError):
        materialize_onnx(bad_model, {"block_act": 0})

    # check_model=False skips onnx.checker.check_model
    mat_unchecked, _ = materialize_onnx(model, {"block_act": 0}, check_model=False)
    assert len(mat_unchecked.graph.node) > 0

    # Plain ONNX with no ChoiceSites or recipes
    plain = helper.make_model(
        helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])],
            "plain",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    mat_plain, rep_plain = materialize_onnx(plain, {})
    assert rep_plain.evaluated_recipes == ()
    assert rep_plain.pruned_initializers == ()
    assert len(mat_plain.graph.node) == 1


def test_materialize_name_collisions_subgraph_rename_and_chained_recipes() -> None:
    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    cond_in = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    # Pre-populate colliding name "s0__tmp" in the outer graph
    pre_node = helper.make_node("Identity", ["x"], ["s0__tmp"], name="s0__op")

    # Candidate produces internal "tmp" and uses it inside an If subgraph
    then_g = helper.make_graph(
        [helper.make_node("Relu", ["tmp"], ["t_out"], name="r")],
        "then_g",
        [],
        [helper.make_tensor_value_info("t_out", TensorProto.FLOAT, [1, 4])],
    )
    else_g = helper.make_graph(
        [helper.make_node("Sigmoid", ["tmp"], ["e_out"], name="s")],
        "else_g",
        [],
        [helper.make_tensor_value_info("e_out", TensorProto.FLOAT, [1, 4])],
    )
    cand0 = helper.make_graph(
        [
            helper.make_node("MatMul", ["a", "w_diamond"], ["tmp"], name="op"),
            helper.make_node("If", ["cond"], ["b"], then_branch=then_g, else_branch=else_g, name="if_inner"),
        ],
        "cand_if",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])],
    )
    cand1 = helper.make_graph(
        [helper.make_node("Relu", ["a"], ["b"], name="r1")],
        "cand_relu",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])],
    )

    site = make_choice_site_node("s0", "grp", [cand0, cand1], [{"c": 0}, {"c": 1}], ["s0__tmp"], ["y"])
    w_base = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w_base")
    model = helper.make_model(
        helper.make_graph([pre_node, site], "collision_m", [cond_in, x_in], [y_out], initializer=[w_base]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    # Diamond dependency: w_diamond -> (w_left, w_right) -> w_base
    table = WeightRecipeTable(
        recipes={
            "w_left": WeightRecipe(op="w_ref", inputs=("w_base",)),
            "w_right": WeightRecipe(op="w_ref", inputs=("w_left",)),
            "w_diamond": WeightRecipe(op="w_bias_shift", inputs=("w_left", "w_right")),
        }
    )
    attach_weight_recipes(model, table)

    mat, report = materialize_onnx(model, {"grp": 0})
    assert set(report.evaluated_recipes) == {"w_diamond", "w_left", "w_right"}
    sess = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"])
    arr = np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)
    (out,) = sess.run(None, {"cond": np.array(True), "x": arr})
    np.testing.assert_allclose(out, np.array([[0.0, 4.0, 0.0, 8.0]], dtype=np.float32))


def test_materialize_external_constant_attr_and_double_collision(tmp_path: Path) -> None:
    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    # Pre-populate both s0__tmp and s0__tmp_1 to trigger collision loop
    n0 = helper.make_node("Identity", ["x"], ["s0__tmp"], name="n0")
    n1 = helper.make_node("Identity", ["s0__tmp"], ["s0__tmp_1"], name="n1")
    cand0 = helper.make_graph(
        [
            helper.make_node("Relu", ["a"], ["tmp"], name="r0"),
            helper.make_node("Sigmoid", ["tmp"], ["b"], name="s0"),
        ],
        "c0",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])],
    )
    cand1 = helper.make_graph(
        [helper.make_node("Relu", ["a"], ["b"], name="r1")],
        "c1",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])],
    )
    site = make_choice_site_node("s0", "grp", [cand0, cand1], [{"a": 0}, {"a": 1}], ["s0__tmp_1"], ["y"])
    c_val = numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="c_ext")
    c_node = helper.make_node("Constant", [], ["c_ext"], value=c_val, name="c_node")
    model = helper.make_model(
        helper.make_graph([n0, n1, c_node, site], "ext_const", [x_in], [y_out]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    ponnx_path = tmp_path / "ext_const.ponnx"
    onnx.external_data_helper.convert_model_to_external_data(
        model,
        all_tensors_to_one_file=True,
        location="ext_const.ponnx.data",
        size_threshold=0,
        convert_attribute=True,
    )
    onnx.save_model(model, str(ponnx_path))
    raw = onnx.load(str(ponnx_path), load_external_data=False)
    with pytest.raises(ValueError, match="pass 'base_dir'"):
        materialize_onnx(raw, {"grp": 0})
    mat, _ = materialize_onnx(raw, {"grp": 0}, base_dir=tmp_path)
    assert any(n.op_type == "Sigmoid" for n in mat.graph.node)


def test_materialize_empty_names_and_constant_non_tensor_attr() -> None:
    empty_vi = onnx.ValueInfoProto()
    named_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    empty_out = onnx.ValueInfoProto()
    named_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    empty_init = onnx.TensorProto()
    named_init = numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="w")

    sub_leaf = helper.make_graph(
        [helper.make_node("Relu", ["", "ext_ref"], ["", "sub_out"], name="sub_relu")],
        "sub_leaf",
        [helper.make_tensor_value_info("local_in", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("sub_out", TensorProto.FLOAT, [1, 4])],
    )
    sub_mid = helper.make_graph(
        [
            helper.make_node(
                "CustomSub",
                ["ext_ref", "local_bound", "unmapped_ext"],
                ["mid_out"],
                name="sub_mid_node",
                then_branch=sub_leaf,
                subgraphs=[sub_leaf],
            )
        ],
        "sub_mid",
        [helper.make_tensor_value_info("local_bound", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("mid_out", TensorProto.FLOAT, [1, 4])],
    )

    const_float = helper.make_node("Constant", [], ["c_f"], value_float=1.0, name="cf")
    main_node = helper.make_node(
        "CustomMain",
        ["", "x"],
        ["", "y"],
        name="main_n",
        subgraphs=[sub_mid],
    )
    graph = helper.make_graph(
        [const_float, main_node],
        "empty_names_g",
        [empty_vi, named_vi],
        [empty_out, named_out],
        initializer=[empty_init, named_init],
    )

    tensor_names, node_names = _collect_graph_names(graph)
    assert {"x", "y", "w", "c_f"} <= tensor_names
    assert "" not in tensor_names
    assert {"cf", "main_n"} <= node_names

    refs: set[str] = set()
    _collect_referenced_tensors(graph, refs)
    assert {"x", "y", "ext_ref", "local_bound", "unmapped_ext"} <= refs
    assert "" not in refs

    weights = _extract_base_weights(graph)
    assert list(weights.keys()) == ["w"]

    # Empty outer_rename is a no-op.
    _apply_tensor_rename_to_subgraph(sub_mid, {})
    assert sub_mid.node[0].input[0] == "ext_ref"

    # Non-empty outer_rename renames unbound external refs recursively through GRAPH and GRAPHS.
    _apply_tensor_rename_to_subgraph(sub_mid, {"ext_ref": "ext_renamed"})
    assert sub_mid.node[0].input[0] == "ext_renamed"
    assert sub_mid.node[0].input[1] == "local_bound"
    assert sub_mid.node[0].input[2] == "unmapped_ext"
    sub_attrs = {a.name: a for a in sub_mid.node[0].attribute}
    assert sub_attrs["then_branch"].g.node[0].input[1] == "ext_renamed"
    assert sub_attrs["subgraphs"].graphs[0].node[0].input[1] == "ext_renamed"


def test_materialize_subgraph_attributes_and_optional_io() -> None:
    empty_vi = onnx.ValueInfoProto()
    a_vi = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])
    b_vi = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])

    nested_cand0 = helper.make_graph(
        [helper.make_node("Relu", ["na"], ["nb"], name="n_relu")],
        "nc0",
        [helper.make_tensor_value_info("na", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("nb", TensorProto.FLOAT, [1, 4])],
    )
    nested_cand1 = helper.make_graph(
        [helper.make_node("Sigmoid", ["na"], ["nb"], name="n_sig")],
        "nc1",
        [helper.make_tensor_value_info("na", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("nb", TensorProto.FLOAT, [1, 4])],
    )
    nested_site = make_choice_site_node(
        "nested_s",
        "nested_grp",
        [nested_cand0, nested_cand1],
        [{"op": "Relu"}, {"op": "Sigmoid"}],
        ["sub_x"],
        ["sub_y"],
    )
    outer_sub_g = helper.make_graph(
        [nested_site],
        "outer_sub_g",
        [helper.make_tensor_value_info("sub_x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("sub_y", TensorProto.FLOAT, [1, 4])],
    )
    outer_graphs_holder = helper.make_node(
        "CustomGraphsOp",
        ["x"],
        ["mid"],
        name="outer_graphs_holder",
        subgraphs=[outer_sub_g],
    )

    inner_sub = helper.make_graph(
        [helper.make_node("Identity", ["a"], ["sub_out"], name="inner_id")],
        "inner_sub",
        [],
        [helper.make_tensor_value_info("sub_out", TensorProto.FLOAT, [1, 4])],
    )
    cand0 = helper.make_graph(
        [
            helper.make_node(
                "CustomCandOp",
                ["a"],
                ["", "b"],
                name="cand_op",
                subgraphs=[inner_sub],
            )
        ],
        "cand0",
        [empty_vi, a_vi],
        [empty_vi, b_vi],
    )
    cand1 = helper.make_graph(
        [helper.make_node("Relu", ["a"], ["b"], name="r1")],
        "cand1",
        [empty_vi, a_vi],
        [empty_vi, b_vi],
    )
    main_site = make_choice_site_node(
        "main_s",
        "main_grp",
        [cand0, cand1],
        [{"c": 0}, {"c": 1}],
        ["", "mid"],
        ["", "y"],
    )

    model = helper.make_model(
        helper.make_graph(
            [outer_graphs_holder, main_site],
            "subgraph_attrs",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
        ir_version=10,
    )

    mat, report = materialize_onnx(model, {"nested_grp": 1, "main_grp": 0}, check_model=False)
    assert report.resolved_sites == {"nested_s": 1, "main_s": 0}
    holder_sub = mat.graph.node[0].attribute[0].graphs[0]
    assert [n.op_type for n in holder_sub.node] == ["Sigmoid"]
    cand_node = mat.graph.node[1]
    assert cand_node.input == ["mid"]
    assert list(cand_node.output) == ["", "y"]
    assert cand_node.attribute[0].graphs[0].node[0].input == ["mid"]


def test_materialize_external_tensors_in_graph_and_graphs_attrs() -> None:
    ext_t = numpy_helper.from_array(np.ones((2,), dtype=np.float32), name="ext_t")
    ext_t.ClearField("raw_data")
    ext_t.ClearField("float_data")
    ext_t.data_location = TensorProto.EXTERNAL
    entry = ext_t.external_data.add()
    entry.key = "location"
    entry.value = "weights.data"

    sub_with_ext = helper.make_graph(
        [],
        "sub_ext",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        initializer=[ext_t],
    )

    g_tensors = helper.make_graph(
        [helper.make_node("CustomTensors", ["x"], ["y"], tensors=[ext_t])],
        "g_tensors",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    g_graph = helper.make_graph(
        [helper.make_node("CustomGraph", ["x"], ["y"], body=sub_with_ext)],
        "g_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    g_graphs = helper.make_graph(
        [helper.make_node("CustomGraphs", ["x"], ["y"], bodies=[sub_with_ext])],
        "g_graphs",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )

    assert _has_external_tensors(g_tensors) is True
    assert _has_external_tensors(g_graph) is True
    assert _has_external_tensors(g_graphs) is True

