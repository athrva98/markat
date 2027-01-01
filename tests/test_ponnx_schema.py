# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ``.ponnx`` specification, WeightRecipeTable, and validator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import AttributeProto, TensorProto, helper, numpy_helper

from markat.ponnx import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PONNX_VERSION,
    PONNX_VERSION_PROP,
    WEIGHT_RECIPE_OPS,
    WEIGHT_RECIPES_PROP,
    PonnXValidationError,
    ValidationIssue,
    WeightRecipe,
    WeightRecipeTable,
    attach_weight_recipes,
    make_choice_site_node,
    read_weight_recipes,
    validate_ponnx,
    verify_ponnx,
)
from markat.ponnx.verifier import _collect_choice_sites, _compute_structural_hash


def _make_candidate_graph(
    name: str,
    op_type: str = "Relu",
    elem_type: int = TensorProto.FLOAT,
    in_shape: list[int | str] | None = None,
    out_shape: list[int | str] | None = None,
) -> onnx.GraphProto:
    in_s = [1, 4] if in_shape is None else in_shape
    out_s = [1, 4] if out_shape is None else out_shape
    x = helper.make_tensor_value_info("x", elem_type, in_s)
    y = helper.make_tensor_value_info("y", elem_type, out_s)
    node = helper.make_node(op_type, inputs=["x"], outputs=["y"], name=f"{name}_op")
    return helper.make_graph([node], name, [x], [y])


def _make_valid_ponnx_model(
    *,
    with_recipes: bool = False,
    with_opset: bool = True,
) -> onnx.ModelProto:
    cand0 = _make_candidate_graph("baseline", "Relu")
    cand1 = _make_candidate_graph("alt", "Sigmoid")
    choice_node = make_choice_site_node(
        site_id="site_0",
        choice_group_id="group_0",
        candidates=[cand0, cand1],
        candidate_meta=[{"role": "baseline"}, {"role": "alt"}],
        inputs=["model_in"],
        outputs=["model_out"],
    )
    x_in = helper.make_tensor_value_info("model_in", TensorProto.FLOAT, [1, 4])
    y_out = helper.make_tensor_value_info("model_out", TensorProto.FLOAT, [1, 4])
    w_init = numpy_helper.from_array(np.ones((4, 4), dtype=np.float32), name="w_base")
    s_init = numpy_helper.from_array(np.full((4,), 0.5, dtype=np.float32), name="scale_0")

    graph = helper.make_graph(
        [choice_node],
        "ponnx_main",
        [x_in],
        [y_out],
        initializer=[w_init, s_init],
    )
    opsets = [helper.make_opsetid("", 17)]
    if with_opset:
        opsets.append(helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION))
    model = helper.make_model(graph, opset_imports=opsets)
    if with_recipes:
        table = WeightRecipeTable(
            recipes={
                "w_scaled": WeightRecipe(op="w_scale", inputs=("w_base", "scale_0"), params={"axis": 0}),
                "w_aliased": WeightRecipe(op="w_ref", inputs=("w_scaled",)),
            }
        )
        attach_weight_recipes(model, table)
    return model


def test_valid_inline_ponnx_and_all_recipe_ops() -> None:
    model = _make_valid_ponnx_model(with_recipes=True)
    const_tensor = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="const_bias")
    const_node = helper.make_node("Constant", inputs=[], outputs=["const_bias"], value=const_tensor)
    model.graph.node.insert(0, const_node)

    all_ops_table = WeightRecipeTable(
        recipes={
            "r_ref": WeightRecipe(op="w_ref", inputs=("w_base",)),
            "r_cat": WeightRecipe(op="w_cat", inputs=("w_base", "r_ref"), params={"axis": 0}),
            "r_scale": WeightRecipe(op="w_scale", inputs=("w_base", "scale_0")),
            "r_bias": WeightRecipe(op="w_bias_shift", inputs=("const_bias", "scale_0")),
            "r_bn": WeightRecipe(op="w_fold_bn", inputs=("w_base", "scale_0", "const_bias")),
            "r_u": WeightRecipe(op="w_svd_u", inputs=("w_base",), params={"rank": 2}),
            "r_v": WeightRecipe(op="w_svd_v", inputs=("w_base",), params={"rank": 2}),
            "r_bd": WeightRecipe(op="w_block_diag", inputs=("w_base", "r_ref")),
            "r_rs": WeightRecipe(op="w_reshape", inputs=("w_base",), params={"shape": [2, -1]}),
            "r_tr": WeightRecipe(op="w_transpose", inputs=("w_base",), params={"perm": [1, 0]}),
            "r_mm": WeightRecipe(op="w_matmul", inputs=("w_base", "r_ref")),
            "r_add": WeightRecipe(op="w_add", inputs=("w_base", "r_ref")),
            "r_sub": WeightRecipe(op="w_sub", inputs=("w_base", "r_ref")),
            "r_mul": WeightRecipe(op="w_mul", inputs=("w_base", "r_ref")),
            "r_div": WeightRecipe(op="w_div", inputs=("w_base", "r_ref")),
            "r_neg": WeightRecipe(op="w_neg", inputs=("w_base",)),
            "r_fp16": WeightRecipe(op="w_cast_fp16", inputs=("w_base",)),
            "r_bf16": WeightRecipe(op="w_cast_bf16", inputs=("w_base",)),
            "r_int8_q": WeightRecipe(op="w_quant_int8", inputs=("w_base",), params={"axis": 0, "qdq_safe": True}),
            "r_int8_s": WeightRecipe(op="w_quant_int8_scale", inputs=("w_base",), params={"axis": 0, "qdq_safe": True}),
            "r_dw_slice": WeightRecipe(op="w_dw_slice", inputs=("w_base",), params={"m_idx": 0, "mult": 2}),
            "r_conv_pad_sum": WeightRecipe(op="w_conv_pad_sum", inputs=("w_base", "r_ref")),
            "r_conv_add_identity": WeightRecipe(op="w_conv_add_identity", inputs=("w_base",), params={"groups": 1}),
        }
    )
    assert set(WEIGHT_RECIPE_OPS) == {r.op for r in all_ops_table.recipes.values()}
    attach_weight_recipes(model, all_ops_table)
    # Re-attaching updates existing metadata_props in place without duplicates.
    attach_weight_recipes(model, all_ops_table)

    parsed = read_weight_recipes(model)
    assert parsed is not None
    assert parsed.to_json() == all_ops_table.to_json()

    report = validate_ponnx(model)
    assert report.valid is True
    assert report.ponnx_version == PONNX_VERSION
    assert report.choice_site_count == 1
    assert report.weight_recipe_count == 23
    assert report.external_tensor_count == 0
    assert report.issues == ()


def test_valid_plain_onnx_without_choice_sites_or_recipes() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "plain", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    assert read_weight_recipes(model) is None
    report = validate_ponnx(model)
    assert report.valid is True
    assert report.choice_site_count == 0
    assert report.weight_recipe_count == 0


def test_valid_external_ponnx_data_sidecar(tmp_path: Path) -> None:
    model = _make_valid_ponnx_model(with_recipes=True)
    ponnx_path = tmp_path / "artifact.ponnx"
    onnx.save_model(
        model,
        str(ponnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="artifact.ponnx.data",
        size_threshold=0,
    )
    assert (tmp_path / "artifact.ponnx.data").is_file()

    report = validate_ponnx(ponnx_path)
    assert report.valid is True
    assert report.external_tensor_count == 2
    assert report.choice_site_count == 1

    loaded_no_data = onnx.load(str(ponnx_path), load_external_data=False)
    report_mem = validate_ponnx(loaded_no_data, base_dir=tmp_path)
    assert report_mem.valid is True
    assert report_mem.external_tensor_count == 2


def test_load_errors_and_raise_on_error_flag(tmp_path: Path) -> None:
    missing = tmp_path / "missing.ponnx"
    report = validate_ponnx(missing, raise_on_error=False)
    assert report.valid is False
    assert report.issues[0].code == "FILE_NOT_FOUND"
    assert "[FILE_NOT_FOUND]" in report.issues[0].format()

    corrupt = tmp_path / "corrupt.ponnx"
    corrupt.write_bytes(b"not-a-protobuf")
    with pytest.raises(PonnXValidationError) as exc_info:
        validate_ponnx(corrupt)
    assert exc_info.value.issues[0].code == "INVALID_PROTO"

    bad_type_report = validate_ponnx(123, raise_on_error=False)  # type: ignore[arg-type]
    assert bad_type_report.valid is False
    assert bad_type_report.issues[0].code == "INVALID_INPUT"


def test_opset_and_metadata_prop_errors() -> None:
    no_opset = _make_valid_ponnx_model(with_opset=False)
    rep = validate_ponnx(no_opset, raise_on_error=False)
    assert any(i.code == "MISSING_OPSET" for i in rep.issues)

    bad_opset = _make_valid_ponnx_model(with_opset=False)
    bad_opset.opset_import.append(helper.make_opsetid(PONNX_DOMAIN, 99))
    rep2 = validate_ponnx(bad_opset, raise_on_error=False)
    assert any(i.code == "INVALID_OPSET" for i in rep2.issues)

    dup_meta = _make_valid_ponnx_model()
    for _ in range(2):
        p = dup_meta.metadata_props.add()
        p.key = PONNX_VERSION_PROP
        p.value = "9.9"
    rep3 = validate_ponnx(dup_meta, raise_on_error=False)
    codes = {i.code for i in rep3.issues}
    assert "DUPLICATE_METADATA_KEY" in codes
    assert "UNSUPPORTED_VERSION" in codes


def test_choice_site_domain_op_and_attribute_errors() -> None:
    # Unknown op in ai.markat.choice domain
    model = _make_valid_ponnx_model()
    model.graph.node.append(helper.make_node("BogusOp", ["model_in"], ["extra"], domain=PONNX_DOMAIN))
    rep = validate_ponnx(model, raise_on_error=False)
    assert any(i.code == "UNKNOWN_CHOICE_OP" for i in rep.issues)

    # ChoiceSite in wrong domain + duplicate attribute + missing attributes
    model2 = _make_valid_ponnx_model()
    bad_node = helper.make_node(CHOICE_SITE_OP, ["model_in"], ["model_out"], domain="wrong.domain")
    bad_node.attribute.append(helper.make_attribute("site_id", "s1"))
    bad_node.attribute.append(helper.make_attribute("site_id", "s1"))
    model2.graph.node[0].CopyFrom(bad_node)
    rep2 = validate_ponnx(model2, raise_on_error=False)
    codes2 = {i.code for i in rep2.issues}
    assert "WRONG_OP_DOMAIN" in codes2
    assert "DUPLICATE_ATTRIBUTE" in codes2
    assert "MALFORMED_ATTRIBUTE" in codes2

    # Wrong attribute type
    model3 = _make_valid_ponnx_model()
    for attr in model3.graph.node[0].attribute:
        if attr.name == "site_id":
            attr.type = AttributeProto.INT
            attr.i = 7
    rep3 = validate_ponnx(model3, raise_on_error=False)
    assert any(i.code == "MALFORMED_ATTRIBUTE" for i in rep3.issues)

    # Empty site_id, empty choice_group_id, invalid UTF-8
    model4 = _make_valid_ponnx_model()
    for attr in model4.graph.node[0].attribute:
        if attr.name == "site_id":
            attr.s = b""
        elif attr.name == "choice_group_id":
            attr.s = b"\xff\xfe"
    rep4 = validate_ponnx(model4, raise_on_error=False)
    assert sum(1 for i in rep4.issues if i.code == "MALFORMED_ATTRIBUTE") >= 2

    # Empty choice_group_id
    model4b = _make_valid_ponnx_model()
    for attr in model4b.graph.node[0].attribute:
        if attr.name == "choice_group_id":
            attr.s = b""
    rep4b = validate_ponnx(model4b, raise_on_error=False)
    assert any(i.code == "MALFORMED_ATTRIBUTE" for i in rep4b.issues)


def test_choice_site_duplicate_site_id_and_candidate_errors() -> None:
    # Duplicate site_id
    model = _make_valid_ponnx_model()
    cand0 = _make_candidate_graph("b2", "Relu")
    cand1 = _make_candidate_graph("a2", "Sigmoid")
    dup_node = make_choice_site_node(
        site_id="site_0",
        choice_group_id="group_1",
        candidates=[cand0, cand1],
        candidate_meta=[{"role": "b"}, {"role": "a"}],
        inputs=["model_out"],
        outputs=["model_out2"],
        name="site_dup",
    )
    model.graph.node.append(dup_node)
    model.graph.output[0].name = "model_out2"
    rep = validate_ponnx(model, raise_on_error=False)
    assert any(i.code == "DUPLICATE_SITE_ID" for i in rep.issues)

    # Zero candidates -> MISSING_BASELINE
    model_zero = _make_valid_ponnx_model()
    for attr in model_zero.graph.node[0].attribute:
        if attr.name == "candidates":
            del attr.graphs[:]
        elif attr.name == "candidate_meta_json":
            del attr.strings[:]
    rep_zero = validate_ponnx(model_zero, raise_on_error=False)
    assert any(i.code == "MISSING_BASELINE" for i in rep_zero.issues)

    # Single candidate + bad candidate_meta_json (length mismatch, invalid UTF-8, invalid JSON, non-dict)
    model_one = _make_valid_ponnx_model()
    for attr in model_one.graph.node[0].attribute:
        if attr.name == "candidates":
            del attr.graphs[1:]
        elif attr.name == "candidate_meta_json":
            del attr.strings[:]
            attr.strings.extend([b"\xff", b"{bad", b"[1,2]"])
    rep_one = validate_ponnx(model_one, raise_on_error=False)
    codes_one = {i.code for i in rep_one.issues}
    assert "INSUFFICIENT_CANDIDATES" in codes_one
    assert "MALFORMED_ATTRIBUTE" in codes_one


def test_choice_site_type_shape_and_arity_mismatches() -> None:
    # Node input/output arity mismatch vs baseline
    cand0 = _make_candidate_graph("b", "Relu")
    cand1 = _make_candidate_graph("a", "Sigmoid")
    node = make_choice_site_node("s1", "g1", [cand0, cand1], [{}, {}], ["x0", "x1"], ["y0", "y1"])
    x0 = helper.make_tensor_value_info("x0", TensorProto.FLOAT, [1, 4])
    x1 = helper.make_tensor_value_info("x1", TensorProto.FLOAT, [1, 4])
    y0 = helper.make_tensor_value_info("y0", TensorProto.FLOAT, [1, 4])
    y1 = helper.make_tensor_value_info("y1", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph([node], "g", [x0, x1], [y0, y1])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)])
    rep = validate_ponnx(model, raise_on_error=False)
    codes = {i.code for i in rep.issues}
    assert "INPUT_ARITY_MISMATCH" in codes
    assert "OUTPUT_ARITY_MISMATCH" in codes

    # Candidate[1] arity mismatch vs baseline
    cand_2in = helper.make_graph(
        [helper.make_node("Add", ["x", "z"], ["y"])],
        "c2",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 4]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, [1, 4]),
        ],
    )
    node2 = make_choice_site_node("s1", "g1", [cand0, cand_2in], [{}, {}], ["x0"], ["y0"])
    model2 = helper.make_model(
        helper.make_graph([node2], "g", [x0], [y0]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    rep2 = validate_ponnx(model2, raise_on_error=False)
    codes2 = {i.code for i in rep2.issues}
    assert "INPUT_ARITY_MISMATCH" in codes2
    assert "OUTPUT_ARITY_MISMATCH" in codes2

    # Elem type mismatch & shape mismatch (rank, dim value, dim_param, missing shape)
    c_bad_type = _make_candidate_graph("c_type", elem_type=TensorProto.INT32)
    c_bad_rank = _make_candidate_graph("c_rank", in_shape=[1, 4, 1], out_shape=[1, 4, 1])
    c_bad_dim = _make_candidate_graph("c_dim", in_shape=[1, 8], out_shape=["N", 4])
    node3 = make_choice_site_node(
        "s1",
        "g1",
        [cand0, c_bad_type, c_bad_rank, c_bad_dim],
        [{}, {}, {}, {}],
        ["x0"],
        ["y0"],
    )
    model3 = helper.make_model(
        helper.make_graph([node3], "g", [x0], [y0]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    rep3 = validate_ponnx(model3, raise_on_error=False)
    codes3 = {i.code for i in rep3.issues}
    assert "INPUT_TYPE_MISMATCH" in codes3
    assert "OUTPUT_TYPE_MISMATCH" in codes3
    assert "INPUT_SHAPE_MISMATCH" in codes3
    assert "OUTPUT_SHAPE_MISMATCH" in codes3


def test_choice_site_sequence_and_missing_shape_mismatches() -> None:
    # Sequence vs tensor type kind mismatch, sequence vs different sequence, and shape presence mismatch
    seq_float = helper.make_tensor_sequence_value_info("x", TensorProto.FLOAT, [1, 4])
    seq_int = helper.make_tensor_sequence_value_info("x", TensorProto.INT32, [1, 4])
    ten_no_shape = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    ten_with_shape = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    g0 = helper.make_graph([helper.make_node("SequenceAt", ["x"], ["y"])], "g0", [seq_float], [ten_no_shape])
    g1 = helper.make_graph([helper.make_node("SequenceAt", ["x"], ["y"])], "g1", [seq_int], [ten_with_shape])
    g2 = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g2", [ten_with_shape], [ten_no_shape])
    g2.input[0].name = "x"

    node = make_choice_site_node("s1", "g1", [g0, g1, g2], [{}, {}, {}], ["x0"], ["y0"])
    x0 = helper.make_tensor_sequence_value_info("x0", TensorProto.FLOAT, [1, 4])
    y0 = helper.make_tensor_value_info("y0", TensorProto.FLOAT, None)
    model = helper.make_model(
        helper.make_graph([node], "main", [x0], [y0]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    rep = validate_ponnx(model, raise_on_error=False)
    codes = {i.code for i in rep.issues}
    assert "INPUT_TYPE_MISMATCH" in codes
    assert "OUTPUT_SHAPE_MISMATCH" in codes


def test_graph_cycles_and_duplicate_outputs() -> None:
    # Cycle inside candidate subgraph + duplicate output in root graph
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    cyclic_cand = helper.make_graph(
        [
            helper.make_node("Add", ["x", "b"], ["a"]),
            helper.make_node("Relu", ["a"], ["b"]),
            helper.make_node("Identity", ["b"], ["y"]),
        ],
        "cyclic",
        [x],
        [y],
    )
    good_cand = _make_candidate_graph("good", "Relu")
    node = make_choice_site_node("s1", "g1", [good_cand, cyclic_cand], [{}, {}], ["x0"], ["y0"])
    dup_a = helper.make_node("Relu", ["x0"], ["dup_t"])
    dup_b = helper.make_node("Relu", ["x0"], ["dup_t"])
    x0 = helper.make_tensor_value_info("x0", TensorProto.FLOAT, [1, 4])
    y0 = helper.make_tensor_value_info("y0", TensorProto.FLOAT, [1, 4])
    model = helper.make_model(
        helper.make_graph([dup_a, dup_b, node], "main", [x0], [y0]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    rep = validate_ponnx(model, raise_on_error=False)
    codes = {i.code for i in rep.issues}
    assert "GRAPH_CYCLE" in codes
    assert "DUPLICATE_OUTPUT" in codes


def test_weight_recipe_table_validation_errors() -> None:
    bad_payloads: list[object] = [
        "{bad json",
        ["not", "a", "dict"],
        {"version": PONNX_VERSION, "recipes": {}, "extra": 1},
        {"version": 123, "recipes": {}},
        {"version": "2.0", "recipes": {}},
        {"version": PONNX_VERSION, "recipes": []},
        {"version": PONNX_VERSION, "recipes": {"": {"op": "w_ref", "inputs": ["a"]}}},
        {"version": PONNX_VERSION, "recipes": {"w1": "not-a-dict"}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_ref", "inputs": ["a"], "extra": 1}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": 123, "inputs": ["a"]}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_ref", "inputs": "a"}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_ref", "inputs": ["a"], "params": []}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_unknown", "inputs": ["a"]}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_ref", "inputs": []}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_ref", "inputs": ["a", "b"]}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_fold_bn", "inputs": ["a"]}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_reshape", "inputs": ["a"], "params": {}}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_reshape", "inputs": ["a"], "params": {"shape": [-1, -1]}}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_cat", "inputs": ["a"], "params": {"axis": True}}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_svd_u", "inputs": ["a"], "params": {"rank": 0}}}},
        {"version": PONNX_VERSION, "recipes": {"w1": {"op": "w_svd_v", "inputs": ["a"], "params": {"rank": True}}}},
    ]
    for payload in bad_payloads:
        raw = payload if isinstance(payload, str) else json.dumps(payload)
        with pytest.raises(ValueError):
            WeightRecipeTable.from_json(raw)

    # Model-level weight recipe errors: invalid JSON, cycle, dangling, duplicate definition
    m_bad_json = _make_valid_ponnx_model()
    p = m_bad_json.metadata_props.add()
    p.key = WEIGHT_RECIPES_PROP
    p.value = "{bad"
    assert any(i.code == "INVALID_WEIGHT_RECIPE_TABLE" for i in validate_ponnx(m_bad_json, raise_on_error=False).issues)

    m_cycle = _make_valid_ponnx_model()
    attach_weight_recipes(
        m_cycle,
        WeightRecipeTable(
            recipes={
                "w_a": WeightRecipe(op="w_ref", inputs=("w_b",)),
                "w_b": WeightRecipe(op="w_ref", inputs=("w_a",)),
                "w_dangling": WeightRecipe(op="w_ref", inputs=("nonexistent_tensor",)),
                "w_base": WeightRecipe(op="w_ref", inputs=("scale_0",)),
            }
        ),
    )
    rep_cycle = validate_ponnx(m_cycle, raise_on_error=False)
    codes = {i.code for i in rep_cycle.issues}
    assert "WEIGHT_RECIPE_CYCLE" in codes
    assert "DANGLING_WEIGHT_RECIPE" in codes
    assert "DUPLICATE_WEIGHT_DEFINITION" in codes


def test_external_data_error_cases(tmp_path: Path) -> None:
    def _make_ext_model(entries: list[tuple[str, str]]) -> onnx.ModelProto:
        m = _make_valid_ponnx_model()
        t = m.graph.initializer[0]
        t.ClearField("raw_data")
        t.ClearField("float_data")
        t.data_location = TensorProto.EXTERNAL
        for k, v in entries:
            e = t.external_data.add()
            e.key = k
            e.value = v
        return m

    # Missing location
    r1 = validate_ponnx(_make_ext_model([("offset", "0")]), raise_on_error=False)
    assert any(i.code == "INVALID_EXTERNAL_DATA" for i in r1.issues)

    # Unsafe path traversal and absolute path
    r2 = validate_ponnx(_make_ext_model([("location", "../escape.data")]), raise_on_error=False)
    assert any(i.code == "INVALID_EXTERNAL_DATA_PATH" for i in r2.issues)

    # Non-integer / negative offset & length
    for bad_kv in [
        [("location", "a.data"), ("offset", "abc")],
        [("location", "a.data"), ("offset", "-1")],
        [("location", "a.data"), ("length", "xyz")],
        [("location", "a.data"), ("length", "-5")],
    ]:
        r_bad = validate_ponnx(_make_ext_model(bad_kv), raise_on_error=False)
        assert any(i.code == "INVALID_EXTERNAL_DATA" for i in r_bad.issues)

    # Missing external data file on disk
    r_missing = validate_ponnx(_make_ext_model([("location", "missing.ponnx.data")]), raise_on_error=False, base_dir=tmp_path)
    assert any(i.code == "MISSING_EXTERNAL_DATA_FILE" for i in r_missing.issues)

    # Out-of-bounds offset + length
    data_file = tmp_path / "small.ponnx.data"
    data_file.write_bytes(b"1234")
    r_oob = validate_ponnx(
        _make_ext_model([("location", "small.ponnx.data"), ("offset", "2"), ("length", "10")]),
        raise_on_error=False,
        base_dir=tmp_path,
    )
    assert any(i.code == "EXTERNAL_DATA_OUT_OF_BOUNDS" for i in r_oob.issues)


def test_validation_issue_format_without_location() -> None:
    issue = ValidationIssue(code="SAMPLE", message="msg")
    assert issue.format() == "[SAMPLE] msg"


def test_nested_subgraph_attributes_and_direct_table_validation() -> None:
    # WeightRecipeTable direct constructor validation
    with pytest.raises(ValueError):
        WeightRecipeTable(recipes={"": WeightRecipe(op="w_ref", inputs=("a",))})
    with pytest.raises(ValueError):
        WeightRecipeTable(recipes={"w": "not-a-recipe"})  # type: ignore[dict-item]

    # Standard node with GRAPH, GRAPHS, TENSORS attributes + empty optional output
    sub_g = _make_candidate_graph("sub", "Relu")
    t1 = numpy_helper.from_array(np.ones((2,), dtype=np.float32), name="t1")
    if_node = helper.make_node(
        "If",
        inputs=["cond"],
        outputs=["", "if_out"],
        then_branch=sub_g,
        else_branch=sub_g,
        subgraphs=[sub_g],
        tensors=[t1],
    )
    cond_in = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    out_vi = helper.make_tensor_value_info("if_out", TensorProto.FLOAT, [1, 4])
    model = helper.make_model(
        helper.make_graph([if_node], "main", [cond_in], [out_vi]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    rep = validate_ponnx(model)
    assert rep.valid is True


def test_verifier_subgraph_collection_hash_props_and_tied_sites() -> None:
    cand_a = _make_candidate_graph("a", "Relu")
    cand_b = _make_candidate_graph("b", "Sigmoid")
    sub_site_1 = make_choice_site_node(
        site_id="sub_s1",
        choice_group_id="sub_grp",
        candidates=[cand_a, cand_b],
        candidate_meta=[{}, {}],
        inputs=["sx"],
        outputs=["sy"],
    )
    sub_site_2 = make_choice_site_node(
        site_id="sub_s2",
        choice_group_id="sub_grp",
        candidates=[cand_a, cand_b],
        candidate_meta=[{}, {}],
        inputs=["sx"],
        outputs=["sy"],
    )
    sub_g1 = helper.make_graph(
        [sub_site_1],
        "sub_g1",
        [helper.make_tensor_value_info("sx", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("sy", TensorProto.FLOAT, [1, 4])],
    )
    sub_g2 = helper.make_graph(
        [sub_site_2],
        "sub_g2",
        [helper.make_tensor_value_info("sx", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("sy", TensorProto.FLOAT, [1, 4])],
    )
    holder = helper.make_node(
        "CustomHolder",
        ["x"],
        ["y"],
        name="holder",
        then_branch=sub_g1,
        subgraphs=[sub_g2],
    )
    sub_model = helper.make_model(
        helper.make_graph(
            [holder],
            "sub_holder",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
        ir_version=10,
    )
    prop = sub_model.metadata_props.add()
    prop.key = "custom_meta"
    prop.value = "v1"

    sites: list[dict[str, object]] = []
    _collect_choice_sites(sub_model.graph, sites)
    assert {s["site_id"] for s in sites} == {"sub_s1", "sub_s2"}
    digest = _compute_structural_hash(sub_model)
    assert len(digest) == 64

    # End-to-end verify_ponnx on a model with two tied ChoiceSites sharing choice_group_id.
    site_0 = make_choice_site_node(
        site_id="tied_0",
        choice_group_id="tied_grp",
        candidates=[cand_a, cand_a],
        candidate_meta=[{}, {}],
        inputs=["x"],
        outputs=["mid"],
    )
    site_1 = make_choice_site_node(
        site_id="tied_1",
        choice_group_id="tied_grp",
        candidates=[cand_a, cand_a],
        candidate_meta=[{}, {}],
        inputs=["mid"],
        outputs=["y"],
    )
    tied_model = helper.make_model(
        helper.make_graph(
            [site_0, site_1],
            "tied_verify",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
        ir_version=10,
    )
    tied_report = verify_ponnx(tied_model)
    assert tied_report.passed is True
    assert len(tied_report.branch_results) == 2


def test_verifier_uint8_initializer_input_and_invalid_determinism_str() -> None:
    x_c = helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 4])
    y_c = helper.make_tensor_value_info("y", TensorProto.UINT8, [1, 4])
    cand0 = helper.make_graph(
        [helper.make_node("Add", ["x", "used_init_in"], ["y"], name="add0")],
        "add0",
        [x_c],
        [y_c],
    )
    cand1 = helper.make_graph(
        [helper.make_node("Add", ["x", "used_init_in"], ["y"], name="add1")],
        "add1",
        [x_c],
        [y_c],
    )
    site = make_choice_site_node(
        site_id="u8_site",
        choice_group_id="u8_grp",
        candidates=[cand0, cand1],
        candidate_meta=[{}, {}],
        inputs=["x"],
        outputs=["y"],
    )
    x_vi = helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 4])
    init_vi = helper.make_tensor_value_info("used_init_in", TensorProto.UINT8, [4])
    init_t = numpy_helper.from_array(np.ones((4,), dtype=np.uint8), name="used_init_in")
    y_vi = helper.make_tensor_value_info("y", TensorProto.UINT8, [1, 4])
    model = helper.make_model(
        helper.make_graph([site], "u8_verify", [x_vi, init_vi], [y_vi], initializer=[init_t]),
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
        ir_version=10,
    )

    ok_report = verify_ponnx(model)
    assert ok_report.passed is True

    bad_det_report = verify_ponnx(model, check_determinism_against="not-a-64-char-hex-hash")
    assert bad_det_report.schema_valid is True
    assert bad_det_report.passed is False
    assert all(b.passed for b in bad_det_report.branch_results)


def test_verifier_branch_ort_execution_failure() -> None:
    cand_ok = _make_candidate_graph("ok", "Relu")

    idx_init = numpy_helper.from_array(np.array([99, 0, 0, 0], dtype=np.int64), name="bad_idx")
    gather_node = helper.make_node("Gather", inputs=["x", "bad_idx"], outputs=["y"], axis=1, name="bad_gather")
    cand_ort_fail = helper.make_graph(
        [gather_node],
        "ort_fail",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[idx_init],
    )

    site = make_choice_site_node(
        site_id="s_fail",
        choice_group_id="g_fail",
        candidates=[cand_ok, cand_ort_fail],
        candidate_meta=[{}, {}],
        inputs=["x"],
        outputs=["y"],
    )
    model = helper.make_model(
        helper.make_graph(
            [site],
            "ort_fail_m",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
        ir_version=10,
    )

    report = verify_ponnx(model)
    assert report.schema_valid is True
    assert report.passed is False
    assert len(report.branch_results) == 2
    assert report.branch_results[0].passed is True
    assert report.branch_results[1].valid_onnx is True
    assert report.branch_results[1].passed is False
    assert "ORT execution failed:" in report.branch_results[1].reason
