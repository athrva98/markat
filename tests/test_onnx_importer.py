# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for importing existing ONNX models into validated .ponnx ChoiceGraphs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest

from markat.ponnx.materializer import materialize_onnx
from markat.ponnx.onnx_importer import import_onnx_to_ponnx
from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN


def _make_tiny_mlp_onnx() -> onnx.ModelProto:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.standard_normal((8, 4)).astype(np.float32) * 0.2, name="w")
    b = numpy_helper.from_array(rng.standard_normal((4,)).astype(np.float32) * 0.1, name="b")
    g = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["mm"], name="mm0"),
            helper.make_node("Add", ["mm", "b"], ["add0"], name="add0"),
            helper.make_node("Relu", ["add0"], ["y"], name="relu0"),
        ],
        "tiny_mlp",
        [x_vi],
        [y_vi],
        [w, b],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 10
    return m


def test_import_onnx_to_ponnx_fp16_and_int8_qdq_roundtrip(tmp_path: Path) -> None:
    src = _make_tiny_mlp_onnx()
    src_path = tmp_path / "src.onnx"
    out_path = tmp_path / "out.ponnx"
    onnx.save(src, str(src_path))

    ponnx, report = import_onnx_to_ponnx(
        src_path,
        precision_choices=("fp32", "fp16", "int8_qdq"),
        output_path=out_path,
        validate=True,
    )
    assert out_path.is_file()
    assert report is not None and report.valid
    sites = [n for n in ponnx.graph.node if n.op_type == CHOICE_SITE_OP and n.domain == PONNX_DOMAIN]
    assert len(sites) == 1
    cands = next(a.graphs for a in sites[0].attribute if a.name == "candidates")
    assert len(cands) == 3  # fp32, fp16, int8_qdq

    x = np.random.default_rng(1).standard_normal((1, 8)).astype(np.float32)
    ref = ort.InferenceSession(src.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    for cand_idx, atol in ((0, 1e-6), (1, 1e-2), (2, 5e-2)):
        mat, _ = materialize_onnx(ponnx, {"cg_onnx_site_0000": cand_idx}, validate_input=False, check_model=True)
        got = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        assert np.allclose(ref, got, atol=atol, rtol=1e-2)


def test_import_onnx_isolates_precision_unsafe_ops() -> None:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    sc = numpy_helper.from_array(np.array(0.1, dtype=np.float32), name="sc")
    zp = numpy_helper.from_array(np.array(0, dtype=np.int8), name="zp")
    w = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w")
    g = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["m1"], name="m1"),
            helper.make_node("QuantizeLinear", ["m1", "sc", "zp"], ["q1"], name="q1"),
            helper.make_node("DequantizeLinear", ["q1", "sc", "zp"], ["y"], name="dq1"),
        ],
        "mixed_qdq",
        [x_vi],
        [y_vi],
        [w, sc, zp],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 10

    ponnx, report = import_onnx_to_ponnx(m, precision_choices=("fp16",), validate=True)
    assert report is not None and report.valid
    sites = [n for n in ponnx.graph.node if n.op_type == CHOICE_SITE_OP]
    assert len(sites) == 1
    assert any(n.op_type == "QuantizeLinear" for n in ponnx.graph.node)


def test_import_onnx_invalid_type_raises() -> None:
    with pytest.raises(TypeError, match="Expected onnx.ModelProto or path"):
        import_onnx_to_ponnx(123)  # type: ignore[arg-type]


def test_import_onnx_helper_edge_cases() -> None:
    from markat.ponnx.onnx_importer import _tensor_proto_to_torch, _value_info_for_tensor

    # BFLOAT16 with raw_data, BFLOAT16 without raw_data, unsupported dtype, broken tensor
    bf16_raw = helper.make_tensor(
        "bf16",
        TensorProto.BFLOAT16,
        [2],
        np.array([0, 0x3F80], dtype=np.uint16).tobytes(),
        raw=True,
    )
    t_bf16 = _tensor_proto_to_torch(bf16_raw)
    assert t_bf16 is not None and t_bf16.dtype.is_floating_point

    bf16_empty = TensorProto()
    bf16_empty.name = "bf16_empty"
    bf16_empty.data_type = TensorProto.BFLOAT16
    assert _tensor_proto_to_torch(bf16_empty) is None

    str_tp = TensorProto()
    str_tp.name = "s"
    str_tp.data_type = TensorProto.STRING
    assert _tensor_proto_to_torch(str_tp) is None

    broken_tp = TensorProto()
    broken_tp.name = "broken"
    broken_tp.data_type = TensorProto.FLOAT
    broken_tp.dims.extend([10])
    broken_tp.raw_data = b"\x00"  # wrong byte length
    assert _tensor_proto_to_torch(broken_tp) is None

    # _value_info_for_tensor initializer fallback and undefined fallback
    w_init = numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), name="w_init")
    vi_init = _value_info_for_tensor("w_init", {}, {"w_init": w_init})
    assert vi_init.type.tensor_type.elem_type == TensorProto.FLOAT
    vi_undef = _value_info_for_tensor("unknown_t", {}, {})
    assert vi_undef.type.tensor_type.elem_type == TensorProto.UNDEFINED

    # Model with missing default opset_import and un-inferable node shape
    g = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"], name="r0")],
        "no_opset",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    m = helper.make_model(g)
    del m.opset_import[:]
    m.ir_version = 10
    ponnx, report = import_onnx_to_ponnx(m, precision_choices=("fp16",), validate=True)
    assert report is not None and report.valid
    assert any(op.domain == "" for op in ponnx.opset_import)


def test_import_onnx_isolates_custom_domain_ops() -> None:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w")
    custom_node = helper.make_node(
        "DeformableAggregationPlugin",
        ["m1"],
        ["c1"],
        name="custom_deform",
        domain="custom_op",
    )
    g = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["m1"], name="m1"),
            custom_node,
            helper.make_node("MatMul", ["c1", "w"], ["y"], name="m2"),
        ],
        "custom_op_graph",
        [x_vi],
        [y_vi],
        [w],
    )
    m = helper.make_model(
        g,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom_op", 1)],
    )
    m.ir_version = 10

    ponnx, report = import_onnx_to_ponnx(m, precision_choices=("fp16",), validate=True)
    assert report is not None and report.valid
    sites = [n for n in ponnx.graph.node if n.op_type == CHOICE_SITE_OP]
    assert len(sites) == 2  # both surrounding MatMul stages remain optimizable
    assert any(n.op_type == "DeformableAggregationPlugin" and n.domain == "custom_op" for n in ponnx.graph.node)


def test_import_onnx_lowers_tinygrad_contiguous_and_chunks_stages() -> None:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w")
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["m1"], name="m1"),
        helper.make_node("Contiguous", ["m1"], ["c1"], name="tg_contig", domain="org.tinygrad"),
        helper.make_node("MatMul", ["c1", "w"], ["m2"], name="m2"),
        helper.make_node("MatMul", ["m2", "w"], ["y"], name="m3"),
    ]
    g = helper.make_graph(nodes, "tinygrad_graph", [x_vi], [y_vi], [w])
    m = helper.make_model(
        g,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("org.tinygrad", 1)],
    )
    m.ir_version = 10

    ponnx, report = import_onnx_to_ponnx(m, precision_choices=("fp16",), validate=True, max_chunk_nodes=2)
    assert report is not None and report.valid
    sites = [n for n in ponnx.graph.node if n.op_type == CHOICE_SITE_OP]
    assert len(sites) == 2  # split into two stages by max_chunk_nodes=2

    # Materialize and execute cleanly in ORT CPU with no org.tinygrad op left.
    choices = {f"cg_onnx_site_{i:04d}": 0 for i in range(len(sites))}
    mat, _ = materialize_onnx(ponnx, choices, validate_input=False, check_model=True)
    assert not any(n.domain == "org.tinygrad" for n in mat.graph.node)
    assert any(n.op_type == "Identity" for n in mat.graph.node)
    x = np.random.default_rng(7).standard_normal((1, 4)).astype(np.float32)
    out = ort.InferenceSession(mat.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.allclose(out, x, atol=1e-6)
