# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for MKT-1821: quantization scheme choices in ``.ponnx``."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import onnx
from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest
import torch

from markat.config import QuantScheme, QuantizationConfig
from markat.ponnx import PONNX_DOMAIN, validate_ponnx
from markat.quantization import (
    PonnXQuantChoicePlan,
    PrecisionCandidateSpec,
    annotate_model_quant_choices,
    build_quant_choice_site,
    plan_quant_ponnx_choices,
)
from markat.report import FidelityMetrics, LayerQuantDecision


def _make_gemm_subgraph(
    in_features: int = 8,
    out_features: int = 4,
    seed: int = 0,
    with_bias: bool = True,
) -> tuple[onnx.GraphProto, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.25, size=(out_features, in_features)).astype(np.float32)
    b = rng.normal(0.0, 0.05, size=(out_features,)).astype(np.float32)
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, in_features])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, out_features])
    inits = [numpy_helper.from_array(w, name="W")]
    inputs = ["x", "W"]
    if with_bias:
        inits.append(numpy_helper.from_array(b, name="B"))
        inputs.append("B")
    node = helper.make_node("Gemm", inputs=inputs, outputs=["y"], name="gemm_0", transB=1)
    graph = helper.make_graph([node], "gemm_fp32", [x_vi], [y_vi], initializer=inits)
    calib = {"x": rng.normal(0.0, 1.0, size=(2, in_features)).astype(np.float32)}
    return graph, calib


def _make_two_layer_mlp_model(seed: int = 7) -> tuple[ModelProto, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, 0.2, size=(8, 16)).astype(np.float32)
    b1 = rng.normal(0.0, 0.02, size=(8,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.2, size=(4, 8)).astype(np.float32)
    b2 = rng.normal(0.0, 0.02, size=(4,)).astype(np.float32)

    x_vi = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [2, 16])
    y_vi = helper.make_tensor_value_info("traj_out", TensorProto.FLOAT, [2, 4])

    nodes = [
        helper.make_node("Gemm", ["obs", "enc_w", "enc_b"], ["h1"], name="encoder.fc1", transB=1),
        helper.make_node("Relu", ["h1"], ["h1_act"], name="encoder.relu"),
        helper.make_node("Gemm", ["h1_act", "head_w", "head_b"], ["traj_out"], name="trajectory_head.fc2", transB=1),
    ]
    inits = [
        numpy_helper.from_array(w1, name="enc_w"),
        numpy_helper.from_array(b1, name="enc_b"),
        numpy_helper.from_array(w2, name="head_w"),
        numpy_helper.from_array(b2, name="head_b"),
    ]
    graph = helper.make_graph(nodes, "mlp", [x_vi], [y_vi], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    calib = {"obs": rng.normal(0.0, 1.0, size=(2, 16)).astype(np.float32)}
    return model, calib


def _get_attr(node: NodeProto, name: str) -> Any:
    for attr in node.attribute:
        if attr.name == name:
            return attr
    raise KeyError(name)


def _resolve_choice_model(ponnx_model: ModelProto, target_scheme: str) -> ModelProto:
    """Resolve every ChoiceSite in *ponnx_model* to *target_scheme* for ORT execution."""
    resolved = ModelProto()
    resolved.CopyFrom(ponnx_model)
    if resolved.ir_version > 10 or resolved.ir_version == 0:
        resolved.ir_version = 10
    del resolved.opset_import[:]
    resolved.opset_import.extend(imp for imp in ponnx_model.opset_import if imp.domain != PONNX_DOMAIN)

    new_nodes: list[NodeProto] = []
    for node in resolved.graph.node:
        if node.domain != PONNX_DOMAIN:
            new_nodes.append(node)
            continue
        cands = list(_get_attr(node, "candidates").graphs)
        metas = [json.loads(s.decode("utf-8")) for s in _get_attr(node, "candidate_meta_json").strings]
        chosen_idx = next(i for i, m in enumerate(metas) if m["scheme"] == target_scheme)
        cand_graph = cands[chosen_idx]
        for init in cand_graph.initializer:
            resolved.graph.initializer.append(init)
        in_map = {vi.name: real for vi, real in zip(cand_graph.input, node.input)}
        out_map = {vi.name: real for vi, real in zip(cand_graph.output, node.output)}
        for sub_node in cand_graph.node:
            cloned = NodeProto()
            cloned.CopyFrom(sub_node)
            for i, inp in enumerate(cloned.input):
                if inp in in_map:
                    cloned.input[i] = in_map[inp]
            for i, out in enumerate(cloned.output):
                if out in out_map:
                    cloned.output[i] = out_map[out]
            new_nodes.append(cloned)

    del resolved.graph.node[:]
    resolved.graph.node.extend(new_nodes)
    return resolved


def test_precision_candidate_spec_validation_and_serialization() -> None:
    spec = PrecisionCandidateSpec("int8_qdq", 41.5, 0.012, 0.9992, {"weight_bytes": 32.0})
    meta = spec.to_meta_dict()
    assert meta == {
        "scheme": "int8_qdq",
        "sqnr_db": 41.5,
        "max_abs_err": 0.012,
        "cosine_sim": 0.9992,
        "cost_vec": {"weight_bytes": 32.0},
    }

    locked_spec = PrecisionCandidateSpec("fp32", 120.0, 0.0, 1.0, {"weight_bytes": 128.0}, locked=True)
    assert locked_spec.to_meta_dict()["locked"] is True

    with pytest.raises(ValueError, match="Unsupported precision scheme"):
        PrecisionCandidateSpec("int4", 20.0, 0.1, 0.9, {})


def test_build_quant_choice_site_emits_verified_candidates_without_duplicating_weights() -> None:
    fp32_sub, calib = _make_gemm_subgraph(in_features=16, out_features=8, seed=1)
    choice = build_quant_choice_site(
        site_id="encoder.fc1",
        choice_group_id="quant:encoder.fc1",
        fp32_subgraph=fp32_sub,
        calibration_inputs=[calib, calib],
        min_sqnr_db=35.0,
        min_cosine=0.995,
    )
    assert choice.domain == PONNX_DOMAIN
    assert choice.op_type == "ChoiceSite"
    assert list(choice.input) == ["x"]
    assert list(choice.output) == ["y"]

    cands = list(_get_attr(choice, "candidates").graphs)
    metas = [json.loads(s.decode("utf-8")) for s in _get_attr(choice, "candidate_meta_json").strings]
    schemes = [m["scheme"] for m in metas]
    assert schemes == ["fp32", "fp16", "int8_qdq"]
    assert len(cands) == 3

    # FP16 and INT8-QDQ candidates must NOT duplicate float weight initializers ("W", "B").
    fp16_init_names = {init.name for init in cands[1].initializer}
    qdq_init_names = {init.name for init in cands[2].initializer}
    assert "W" not in fp16_init_names
    assert "B" not in fp16_init_names
    assert "W" not in qdq_init_names
    assert "B" not in qdq_init_names

    # Cost vector decreases monotonically across fp32 -> fp16 -> int8_qdq.
    assert metas[0]["cost_vec"]["weight_bytes"] > metas[1]["cost_vec"]["weight_bytes"] > metas[2]["cost_vec"]["weight_bytes"]
    assert metas[1]["sqnr_db"] >= 35.0
    assert metas[2]["sqnr_db"] >= 35.0
    assert metas[2]["cosine_sim"] >= 0.995


def test_build_quant_choice_site_protected_patterns_and_guardrails() -> None:
    fp32_sub, calib = _make_gemm_subgraph(in_features=16, out_features=8, seed=2, with_bias=False)

    # Protected site locks to FP32 baseline only.
    protected_choice = build_quant_choice_site(
        site_id="trajectory_head.proj",
        choice_group_id="quant:trajectory_head.proj",
        fp32_subgraph=fp32_sub,
        calibration_inputs=calib,
        protected_patterns=("trajectory_head",),
    )
    metas = [json.loads(s.decode("utf-8")) for s in _get_attr(protected_choice, "candidate_meta_json").strings]
    assert len(metas) == 1
    assert metas[0]["scheme"] == "fp32"
    assert metas[0]["locked"] is True

    # High SQNR floor (55 dB) prunes INT8-QDQ while keeping FP32 and FP16.
    strict_choice = build_quant_choice_site(
        site_id="encoder.proj",
        choice_group_id="quant:encoder.proj",
        fp32_subgraph=fp32_sub,
        calibration_inputs=calib,
        min_sqnr_db=55.0,
        min_cosine=0.999,
    )
    strict_schemes = [
        json.loads(s.decode("utf-8"))["scheme"]
        for s in _get_attr(strict_choice, "candidate_meta_json").strings
    ]
    assert strict_schemes == ["fp32", "fp16"]

    # Extreme SQNR floor (100 dB) prunes both FP16 and INT8-QDQ.
    fp32_only = build_quant_choice_site(
        site_id="encoder.proj",
        choice_group_id="quant:encoder.proj",
        fp32_subgraph=fp32_sub,
        calibration_inputs=calib,
        min_sqnr_db=100.0,
    )
    assert [
        json.loads(s.decode("utf-8"))["scheme"]
        for s in _get_attr(fp32_only, "candidate_meta_json").strings
    ] == ["fp32"]


def test_build_quant_choice_site_invalid_inputs() -> None:
    fp32_sub, calib = _make_gemm_subgraph()
    with pytest.raises(ValueError, match="site_id"):
        build_quant_choice_site("", "g", fp32_sub, calib)
    with pytest.raises(ValueError, match="choice_group_id"):
        build_quant_choice_site("s", "", fp32_sub, calib)
    with pytest.raises(ValueError, match="calibration_inputs"):
        build_quant_choice_site("s", "g", fp32_sub, [])
    with pytest.raises(ValueError, match="min_sqnr_db"):
        build_quant_choice_site("s", "g", fp32_sub, calib, min_sqnr_db=math.nan)
    with pytest.raises(ValueError, match="min_cosine"):
        build_quant_choice_site("s", "g", fp32_sub, calib, min_cosine=1.5)


def test_plan_and_annotate_model_quant_choices_and_ort_execution() -> None:
    model, calib = _make_two_layer_mlp_model(seed=11)
    config = QuantizationConfig(min_sqnr_db=35.0)
    qmap = {
        "trajectory_head.fc2": LayerQuantDecision(
            node_name="trajectory_head.fc2",
            module_type="Linear",
            scheme=QuantScheme.FP32,
            weight_shape=(4, 8),
            original_bytes=128,
            quantized_bytes=128,
            estimated_error=0.0,
            estimated_sqnr_db=120.0,
        )
    }

    plan = plan_quant_ponnx_choices(
        model,
        calib,
        config=config,
        quantization_map=qmap,
        min_cosine=0.995,
    )
    assert isinstance(plan, PonnXQuantChoicePlan)
    assert plan.locked_sites == ("trajectory_head.fc2",)
    assert [s.scheme for s in plan.site_candidates["encoder.fc1"]] == ["fp32", "fp16", "int8_qdq"]
    assert [s.scheme for s in plan.site_candidates["trajectory_head.fc2"]] == ["fp32"]

    # Resulting .ponnx model passes schema validation and preserves single-copy float weights.
    report = validate_ponnx(plan.model)
    assert report.valid is True
    assert report.choice_site_count == 1

    # Protected head remains a plain Gemm node, while encoder.fc1 is a ChoiceSite.
    assert plan.model.graph.node[0].domain == PONNX_DOMAIN
    assert plan.model.graph.node[1].op_type == "Relu"
    assert plan.model.graph.node[2].op_type == "Gemm"
    assert plan.model.graph.node[2].name == "trajectory_head.fc2"

    # Float weights remain only in top-level graph.initializer (not duplicated in candidates).
    top_float_inits = [i.name for i in plan.model.graph.initializer if i.data_type == TensorProto.FLOAT]
    assert set(top_float_inits) == {"enc_w", "enc_b", "head_w", "head_b"}
    for attr in plan.model.graph.node[0].attribute:
        if attr.name == "candidates":
            for cand in attr.graphs:
                cand_init_names = {i.name for i in cand.initializer}
                assert cand_init_names.isdisjoint({"enc_w", "enc_b", "head_w", "head_b"})

    # Resolve each candidate scheme and execute end-to-end on ORT CPU.
    ref_sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ref_out = ref_sess.run(None, calib)[0]

    for scheme in ("fp32", "fp16", "int8_qdq"):
        resolved = _resolve_choice_model(plan.model, scheme)
        sess = ort.InferenceSession(resolved.SerializeToString(), providers=["CPUExecutionProvider"])
        out = sess.run(None, calib)[0]
        assert out.shape == ref_out.shape
        metrics = FidelityMetrics.compute(torch.from_numpy(ref_out), torch.from_numpy(out))
        assert metrics.sqnr_db >= 35.0
        assert metrics.cosine_similarity >= 0.995

    # Convenience wrapper annotate_model_quant_choices returns equivalent valid ModelProto.
    annotated = annotate_model_quant_choices(model, calib, min_sqnr_db=100.0)
    rep_all_locked = validate_ponnx(annotated)
    assert rep_all_locked.valid is True
    assert rep_all_locked.choice_site_count == 0


def test_build_quant_choice_site_shared_ndarray_and_non_float_branches() -> None:
    from markat.ponnx.schema import PONNX_OPSET_VERSION, PONNX_VERSION, PONNX_VERSION_PROP
    from markat.quantization.ponnx_choices import (
        _build_fp16_candidate,
        _build_int8_qdq_candidate,
        _is_float_value_info,
    )

    rng = np.random.default_rng(42)
    w_arr = rng.normal(0.0, 0.2, size=(4, 4)).astype(np.float32)
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
    idx_vi = helper.make_tensor_value_info("idx", TensorProto.INT64, [2])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])

    # Multi-node subgraph: Gather(x, idx) -> h (intermediate), MatMul(h, W) -> y
    nodes = [
        helper.make_node("Gather", ["x", "idx"], ["h"], name="gather_0", axis=0),
        helper.make_node("MatMul", ["h", "W"], ["y"], name="matmul_0"),
    ]
    sub = helper.make_graph(nodes, "gather_matmul", [x_vi, idx_vi], [y_vi])
    calib = {
        "x": rng.normal(0.0, 1.0, size=(2, 4)).astype(np.float32),
        "idx": np.array([0, 1], dtype=np.int64),
    }

    choice = build_quant_choice_site(
        site_id="gather_matmul",
        choice_group_id="quant:gather_matmul",
        fp32_subgraph=sub,
        calibration_inputs=calib,
        shared_initializers={
            "W": w_arr,
            "non_float_meta": np.array([1, 2], dtype=np.int64),
        },
        min_sqnr_db=30.0,
        min_cosine=0.99,
    )
    metas = [json.loads(s.decode("utf-8")) for s in _get_attr(choice, "candidate_meta_json").strings]
    assert [m["scheme"] for m in metas] == ["fp32", "fp16", "int8_qdq"]

    # _is_float_value_info returns False for non-tensor ValueInfoProto
    empty_vi = onnx.ValueInfoProto()
    empty_vi.name = "opaque"
    assert _is_float_value_info(empty_vi) is False

    # _build_fp16_candidate skips Cast on non-float outputs
    int_out_vi = helper.make_tensor_value_info("y_int", TensorProto.INT64, [2, 4])
    sub_int_out = helper.make_graph(
        [helper.make_node("Identity", ["idx"], ["y_int"], name="id_int")],
        "int_only",
        [idx_vi],
        [int_out_vi],
    )
    fp16_int = _build_fp16_candidate(sub_int_out, {})
    assert all(n.op_type != "Cast" for n in fp16_int.node)

    # _build_int8_qdq_candidate skips input QDQ when calibration batch lacks the input
    qdq_no_batch = _build_int8_qdq_candidate(sub, {"W": numpy_helper.from_array(w_arr, name="W")}, [{}], "s0")
    quant_inputs = [n.input[0] for n in qdq_no_batch.node if n.op_type == "QuantizeLinear"]
    assert quant_inputs == ["W"]

    # Check pre-existing PONNX opset + metadata_props + ir_version=0 + duplicate needed tensor + non-init MatMul
    model, mlp_calib = _make_two_layer_mlp_model(seed=13)
    model.ir_version = 0
    model.graph.value_info.append(onnx.ValueInfoProto())
    del model.opset_import[:]
    model.opset_import.extend([
        helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        helper.make_opsetid("", 17),
    ])
    prop = model.metadata_props.add()
    prop.key = PONNX_VERSION_PROP
    prop.value = PONNX_VERSION

    # Add a second Gemm using "obs" (duplicate needed activation) and an activation-only MatMul (no float init)
    model.graph.input.append(helper.make_tensor_value_info("extra", TensorProto.FLOAT, [4, 4]))
    model.graph.output[0].name = "final_out"
    model.graph.node.append(helper.make_node("Gemm", ["obs", "enc_w", "enc_b"], ["h_dup"], name="dup_gemm", transB=1))
    model.graph.node.append(helper.make_node("MatMul", ["traj_out", "extra"], ["final_out"], name="act_matmul"))
    mlp_calib["extra"] = rng.normal(0.0, 1.0, size=(4, 4)).astype(np.float32)

    plan = plan_quant_ponnx_choices(model, mlp_calib, min_sqnr_db=30.0)
    assert "dup_gemm" in plan.site_candidates
    assert "act_matmul" not in plan.site_candidates
    assert sum(1 for imp in plan.model.opset_import if imp.domain == PONNX_DOMAIN) == 1
    assert sum(1 for p in plan.model.metadata_props if p.key == PONNX_VERSION_PROP) == 1

    # Model with no standard ONNX opset and no eligible nodes hits default opset_version=17 fallback
    custom_only_graph = helper.make_graph(
        [helper.make_node("CustomOp", ["obs"], ["out"], name="c0", domain="custom.domain")],
        "custom_only",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 4])],
    )
    custom_only_model = helper.make_model(
        custom_only_graph,
        opset_imports=[helper.make_opsetid("custom.domain", 1)],
        ir_version=10,
    )
    empty_plan = plan_quant_ponnx_choices(custom_only_model, {"obs": np.ones((2, 4), dtype=np.float32)})
    assert empty_plan.site_candidates == {}
    assert empty_plan.locked_sites == ()
