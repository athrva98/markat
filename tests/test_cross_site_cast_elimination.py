# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for aggressive cross-site boundary Cast elimination (Worker C)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from markat.ponnx.external_data import ExternalWeightStore, write_torch_weights_external
from markat.ponnx.materializer import _eliminate_redundant_cast_pairs


def _run_ort(model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return list(sess.run(None, feeds))


def _make_model(graph: onnx.GraphProto, opset: int = 17) -> onnx.ModelProto:
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 10
    return m


def _cast_count(graph: onnx.GraphProto) -> int:
    return sum(1 for n in graph.node if n.op_type == "Cast")


def test_split_qkv_between_fp16_exit_and_entry_casts() -> None:
    x_val = np.arange(24, dtype=np.float32).reshape(1, 2, 12) * 0.25
    split_sizes = numpy_helper.from_array(np.array([4, 4, 4], dtype=np.int64), name="splits")
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Split", ["x_f", "splits"], ["q", "k", "v"], name="qkv_split", axis=-1),
        helper.make_node("Cast", ["q"], ["q_h"], name="sq_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["k"], ["k_h"], name="sk_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["v"], ["v_h"], name="sv_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Add", ["q_h", "k_h"], ["qk_h"], name="qk_add"),
        helper.make_node("Add", ["qk_h", "v_h"], ["sum_h"], name="qkv_add"),
        helper.make_node("Cast", ["sum_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "qkv_split",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 12])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4])],
        [split_sizes],
    )
    model = _make_model(graph)
    ref = _run_ort(model, {"x": x_val})[0]

    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 2
    assert _cast_count(model.graph) == 2
    got = _run_ort(model, {"x": x_val})[0]
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_split_with_unpromoted_fp32_output_does_not_promote() -> None:
    x_val = np.arange(12, dtype=np.float32).reshape(1, 6, 2)
    split_sizes = numpy_helper.from_array(np.array([2, 2, 2], dtype=np.int64), name="splits")
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Split", ["x_f", "splits"], ["q", "k", "v"], name="qkv_split", axis=1),
        helper.make_node("Cast", ["q"], ["q_h"], name="sq_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["q_h"], ["y_q"], name="sq_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Relu", ["k"], ["y_k"], name="fp32_k"),
        helper.make_node("Relu", ["v"], ["y_v"], name="fp32_v"),
    ]
    graph = helper.make_graph(
        nodes,
        "split_mixed",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 6, 2])],
        [
            helper.make_tensor_value_info("y_q", TensorProto.FLOAT, [1, 2, 2]),
            helper.make_tensor_value_info("y_k", TensorProto.FLOAT, [1, 2, 2]),
            helper.make_tensor_value_info("y_v", TensorProto.FLOAT, [1, 2, 2]),
        ],
        [split_sizes],
    )
    model = _make_model(graph)
    _eliminate_redundant_cast_pairs(model.graph)
    # Split must remain FP32 because k and v feed unpromoted FP32 Relu nodes.
    assert any(n.op_type == "Cast" and n.output[0] == "x_f" for n in model.graph.node)
    got = _run_ort(model, {"x": x_val})
    assert all(out.dtype == np.float32 for out in got)


def test_vit_gather_expand_concat_where_eliminates_interior_casts() -> None:
    x_val = np.array([[1.0, -2.0, 3.0, 4.0], [-1.0, 0.5, 2.0, -3.0]], dtype=np.float32)
    idx_val = np.array([0, 1], dtype=np.int64)
    cond_val = np.array([[True, False, True, False], [False, True, False, True]], dtype=bool)
    shape_init = numpy_helper.from_array(np.array([2, 4], dtype=np.int64), name="exp_shape")
    fallback_init = numpy_helper.from_array(np.array(-10.0, dtype=np.float32), name="fallback")
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Gather", ["x_f", "idx"], ["g_f"], name="gather0", axis=0),
        helper.make_node("Expand", ["g_f", "exp_shape"], ["e_f"], name="expand0"),
        helper.make_node("Concat", ["g_f", "e_f"], ["c_f"], name="concat0", axis=0),
        helper.make_node("Slice", ["c_f", "starts", "ends", "axes"], ["sl_f"], name="slice0"),
        helper.make_node("Where", ["cond", "sl_f", "fallback"], ["w_f"], name="where0"),
        helper.make_node("Cast", ["w_f"], ["w_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["w_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    inits = [
        shape_init,
        fallback_init,
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="starts"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="ends"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="axes"),
    ]
    graph = helper.make_graph(
        nodes,
        "vit_ops",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4]),
            helper.make_tensor_value_info("idx", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, [2, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        inits,
    )
    model = _make_model(graph)
    ref = _run_ort(model, {"x": x_val, "idx": idx_val, "cond": cond_val})[0]

    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    assert _cast_count(model.graph) == 2
    got = _run_ort(model, {"x": x_val, "idx": idx_val, "cond": cond_val})[0]
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_pad_and_clip_with_fp32_scalar_initializers_eliminate_interior_casts() -> None:
    x_val = np.array([[[[-2.0, 1.0], [3.0, 9.0]]]], dtype=np.float32)
    inits = [
        numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), name="pads"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="cval"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="lo"),
        numpy_helper.from_array(np.array(6.0, dtype=np.float32), name="hi"),
    ]
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Pad", ["x_f", "pads", "cval"], ["p_f"], name="pad0", mode="constant"),
        helper.make_node("Clip", ["p_f", "lo", "hi"], ["c_f"], name="clip0"),
        helper.make_node("Cast", ["c_f"], ["c_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["c_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "pad_clip",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])],
        inits,
    )
    model = _make_model(graph, opset=18)
    ref = _run_ort(model, {"x": x_val})[0]

    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    assert _cast_count(model.graph) == 2
    init_dtypes = {i.name: i.data_type for i in model.graph.initializer}
    assert init_dtypes["cval"] == TensorProto.FLOAT
    assert init_dtypes["cval_cast_fp16"] == TensorProto.FLOAT16
    assert init_dtypes["lo_cast_fp16"] == TensorProto.FLOAT16
    assert init_dtypes["hi_cast_fp16"] == TensorProto.FLOAT16
    got = _run_ort(model, {"x": x_val})[0]
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_pow_neg_abs_sqrt_reciprocal_tile_eliminate_interior_casts() -> None:
    x_val = np.array([[1.0, 2.0, 4.0, 9.0]], dtype=np.float32)
    inits = [
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), name="exp"),
        numpy_helper.from_array(np.array([1, 2], dtype=np.int64), name="reps"),
    ]
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Neg", ["x_f"], ["n_f"], name="neg0"),
        helper.make_node("Abs", ["n_f"], ["a_f"], name="abs0"),
        helper.make_node("Sqrt", ["a_f"], ["sq_f"], name="sqrt0"),
        helper.make_node("Reciprocal", ["sq_f"], ["r_f"], name="recip0"),
        helper.make_node("Pow", ["r_f", "exp"], ["pw_f"], name="pow0"),
        helper.make_node("Tile", ["pw_f", "reps"], ["t_f"], name="tile0"),
        helper.make_node("Cast", ["t_f"], ["t_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["t_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "math_ops",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])],
        inits,
    )
    model = _make_model(graph)
    ref = _run_ort(model, {"x": x_val})[0]

    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    assert _cast_count(model.graph) == 2
    got = _run_ort(model, {"x": x_val})[0]
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_reused_constant_cache_and_non_float_cos_guard() -> None:
    x_val = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    c_val = numpy_helper.from_array(np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32), name="c_r")
    nodes = [
        helper.make_node("Constant", [], ["c_f"], name="const_reused", value=c_val),
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Add", ["x_f", "c_f"], ["a1"], name="add1"),
        helper.make_node("Mul", ["a1", "c_f"], ["a2"], name="mul2"),
        helper.make_node("Cast", ["a2"], ["a2_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["a2_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        # Non-float ConstantOfShape feeding Cast(->fp32) must NOT be rewritten.
        helper.make_node("Shape", ["x"], ["xs"], name="sh"),
        helper.make_node(
            "ConstantOfShape",
            ["xs"],
            ["cos_i"],
            name="cos_i",
            value=numpy_helper.from_array(np.array([2], dtype=np.int64), name="iv"),
        ),
        helper.make_node("Cast", ["cos_i"], ["y_f_from_i"], name="cast_i_to_f", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "const_reuse",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("y_f_from_i", TensorProto.FLOAT, [4]),
        ],
    )
    model = _make_model(graph)
    _eliminate_redundant_cast_pairs(model.graph)
    # Only one cloned fp16 Constant should be emitted even though two promoted ops consume c_f.
    fp16_consts = [n for n in model.graph.node if n.op_type == "Constant" and n.output[0] == "c_f_cast_fp16"]
    assert len(fp16_consts) == 1
    assert _cast_count(model.graph) == 3  # 2 boundary casts + cast_i_to_f
    got, yi = _run_ort(model, {"x": x_val})
    np.testing.assert_allclose(got, (x_val + 1.0) * 1.0, rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(yi, np.full(4, 2.0, dtype=np.float32))


def test_shape_and_size_consumers_do_not_block_push_through() -> None:
    x_val = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Shape", ["x_f"], ["x_shape"], name="shape_exit"),
        helper.make_node("Relu", ["x_f"], ["r_f"], name="relu0"),
        helper.make_node("Size", ["r_f"], ["r_size"], name="size_mid"),
        helper.make_node("Cast", ["r_f"], ["r_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["r_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "shape_query",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("x_shape", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("r_size", TensorProto.INT64, []),
        ],
    )
    model = _make_model(graph)
    ref = _run_ort(model, {"x": x_val})

    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    assert _cast_count(model.graph) == 2
    got = _run_ort(model, {"x": x_val})
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(got[1], ref[1])
    np.testing.assert_array_equal(got[2], ref[2])


def test_pass_a_redirects_shape_consumer_on_direct_cancel() -> None:
    x_val = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Shape", ["x_f"], ["s_out"], name="shape_on_exit"),
        helper.make_node("Cast", ["x_f"], ["x_h2"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h2"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "pass_a_shape",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3]),
            helper.make_tensor_value_info("s_out", TensorProto.INT64, [2]),
        ],
    )
    model = _make_model(graph)
    _eliminate_redundant_cast_pairs(model.graph)
    assert _cast_count(model.graph) == 2
    y, s = _run_ort(model, {"x": x_val})
    np.testing.assert_allclose(y, x_val, rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(s, np.array([1, 3], dtype=np.int64))


def test_shared_fp32_constant_node_clones_for_promoted_and_keeps_original() -> None:
    x_val = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    c_val = numpy_helper.from_array(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32), name="c_t")
    nodes = [
        helper.make_node("Constant", [], ["c_f"], name="const_shared", value=c_val),
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Add", ["x_f", "c_f"], ["a_f"], name="add_promoted"),
        helper.make_node("Cast", ["a_f"], ["a_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["a_h"], ["y_p"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Add", ["x", "c_f"], ["y_fp32"], name="add_unpromoted"),
    ]
    graph = helper.make_graph(
        nodes,
        "shared_const",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [
            helper.make_tensor_value_info("y_p", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("y_fp32", TensorProto.FLOAT, [4]),
        ],
    )
    model = _make_model(graph)
    ref = _run_ort(model, {"x": x_val})

    _eliminate_redundant_cast_pairs(model.graph)
    consts = {n.output[0]: n.attribute[0].t.data_type for n in model.graph.node if n.op_type == "Constant"}
    assert consts["c_f"] == TensorProto.FLOAT
    assert consts["c_f_cast_fp16"] == TensorProto.FLOAT16
    assert _cast_count(model.graph) == 2
    got = _run_ort(model, {"x": x_val})
    assert got[0].dtype == np.float32
    assert got[1].dtype == np.float32
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(got[1], ref[1], rtol=1e-6, atol=1e-6)


def test_constant_of_shape_standalone_and_where_bf16_promotion() -> None:
    x_val = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32)
    cond_val = np.array([True, False, True, False], dtype=bool)
    zero_val = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="z")
    int_val = numpy_helper.from_array(np.array([7], dtype=np.int64), name="i")
    nodes = [
        helper.make_node("Shape", ["x"], ["xs"], name="sh"),
        # Default-value ConstantOfShape (float32 0.0) feeding bf16 entry cast directly.
        helper.make_node("ConstantOfShape", ["xs"], ["cos_def"], name="cos_default"),
        helper.make_node("Cast", ["cos_def"], ["cos_bf16"], name="cos_entry_cast_fp32_to_bf16", to=TensorProto.BFLOAT16),
        # Explicit float ConstantOfShape feeding promoted Where branch.
        helper.make_node("ConstantOfShape", ["xs"], ["cos_exp"], name="cos_explicit", value=zero_val),
        helper.make_node("Cast", ["x"], ["x_bf16"], name="x_entry_cast_fp32_to_bf16", to=TensorProto.BFLOAT16),
        helper.make_node("Cast", ["x_bf16"], ["x_f"], name="x_exit_cast_bf16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Where", ["cond", "x_f", "cos_exp"], ["w_f"], name="where_bf16"),
        helper.make_node("Cast", ["w_f"], ["w_bf16"], name="w_entry_cast_fp32_to_bf16", to=TensorProto.BFLOAT16),
        helper.make_node("Cast", ["w_bf16"], ["y"], name="w_exit_cast_bf16_to_fp32", to=TensorProto.FLOAT),
        # Non-float ConstantOfShape must remain untouched (INT64).
        helper.make_node("ConstantOfShape", ["xs"], ["y_int"], name="cos_int", value=int_val),
    ]
    graph = helper.make_graph(
        nodes,
        "cos_bf16",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, [4]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("cos_bf16", TensorProto.BFLOAT16, [4]),
            helper.make_tensor_value_info("y_int", TensorProto.INT64, [4]),
        ],
    )
    model = _make_model(graph)
    _eliminate_redundant_cast_pairs(model.graph)
    cos_dtypes = {
        n.output[0]: (n.attribute[0].t.data_type if n.attribute else TensorProto.FLOAT)
        for n in model.graph.node
        if n.op_type == "ConstantOfShape"
    }
    assert cos_dtypes["cos_exp_cast_bf16"] == TensorProto.BFLOAT16
    assert cos_dtypes["y_int"] == TensorProto.INT64
    # Dead original cos_exp should be pruned because only the promoted Where used it.
    assert "cos_exp" not in cos_dtypes
    assert cos_dtypes["cos_def"] == TensorProto.FLOAT  # cos_bf16 is a graph output, kept intact
    onnx.checker.check_model(model)


def test_constant_of_shape_standalone_internal_entry_cast_eliminated() -> None:
    nodes = [
        helper.make_node("Shape", ["x"], ["xs"], name="sh"),
        helper.make_node("ConstantOfShape", ["xs"], ["cos_z"], name="cos_z"),
        helper.make_node("Cast", ["cos_z"], ["cos_h"], name="c_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Relu", ["cos_h"], ["r_h"], name="r_h"),
        helper.make_node("Cast", ["r_h"], ["y"], name="c_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "cos_standalone",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
    )
    model = _make_model(graph)
    _eliminate_redundant_cast_pairs(model.graph)
    cos_node = next(n for n in model.graph.node if n.op_type == "ConstantOfShape")
    assert cos_node.attribute[0].t.data_type == TensorProto.FLOAT16
    assert _cast_count(model.graph) == 1
    out = _run_ort(model, {"x": np.ones((2, 2), dtype=np.float32)})[0]
    np.testing.assert_array_equal(out, np.zeros((2, 2), dtype=np.float32))


def test_constant_of_shape_bf16_standalone_entry_cast_eliminated() -> None:
    nodes = [
        helper.make_node("Shape", ["x"], ["xs"], name="sh"),
        helper.make_node("ConstantOfShape", ["xs"], ["cos_z"], name="cos_z"),
        helper.make_node("Cast", ["cos_z"], ["cos_b"], name="c_entry_cast_fp32_to_bf16", to=TensorProto.BFLOAT16),
        helper.make_node("Cast", ["cos_b"], ["y"], name="c_exit_cast_bf16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "cos_standalone_bf16",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
    )
    model = _make_model(graph)
    _eliminate_redundant_cast_pairs(model.graph)
    cos_node = next(n for n in model.graph.node if n.op_type == "ConstantOfShape")
    assert cos_node.attribute[0].t.data_type == TensorProto.BFLOAT16
    assert _cast_count(model.graph) == 1
    onnx.checker.check_model(model)


def test_pass_c_identity_lossless_and_intentional_rounding() -> None:
    x_val = np.array([1.2345678, -0.00012345, 3.1415927, 42.003906], dtype=np.float32)
    nodes = [
        # Identity Cast(fp32 -> fp32) -> must be removed.
        helper.make_node("Cast", ["x"], ["x_id"], name="id_cast", to=TensorProto.FLOAT),
        # Intentional rounding Cast(fp32 -> fp16) -> Cast(fp16 -> fp32) -> MUST NOT collapse!
        helper.make_node("Cast", ["x_id"], ["x_round_h"], name="round_to_h", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_round_h"], ["x_round_f"], name="round_to_f", to=TensorProto.FLOAT),
        # Unnamed lossless Cast(fp16 -> fp32) -> Cast(fp32 -> fp16) -> MUST collapse!
        helper.make_node("Cast", ["x_h_in"], ["xh_f"], name="unnamed_up_fp16", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["xh_f"], ["xh_back"], name="unnamed_dn_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Add", ["xh_back", "xh_back"], ["xh_sum"], name="add_h"),
        helper.make_node("Cast", ["xh_sum"], ["y_h"], name="out_up_fp16", to=TensorProto.FLOAT),
        # Unnamed lossless Cast(bf16 -> fp32) -> Cast(fp32 -> bf16) -> MUST collapse!
        helper.make_node("Cast", ["x_b_in"], ["xb_f"], name="unnamed_up_bf16", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["xb_f"], ["xb_back"], name="unnamed_dn_bf16", to=TensorProto.BFLOAT16),
        helper.make_node("Relu", ["xb_back"], ["xb_out"], name="relu_b"),
        # Dead cast whose only consumer is Shape -> must redirect Shape and prune cast.
        helper.make_node("Cast", ["x_h_in"], ["dead_f"], name="dead_for_shape", to=TensorProto.FLOAT),
        helper.make_node("Shape", ["dead_f"], ["sh_out"], name="shape_dead"),
        # Bool / int64 inference ops kept valid.
        helper.make_node("Greater", ["x", "x_round_f"], ["cmp_out"], name="cmp"),
        helper.make_node("Cast", ["cmp_out"], ["cmp_id"], name="cmp_id_cast", to=TensorProto.BOOL),
        helper.make_node("Not", ["cmp_id"], ["cmp_not"], name="cmp_not"),
        helper.make_node("Identity", ["x_round_f"], ["y_round"], name="out_round"),
    ]
    graph = helper.make_graph(
        nodes,
        "pass_c",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("x_h_in", TensorProto.FLOAT16, [4]),
            helper.make_tensor_value_info("x_b_in", TensorProto.BFLOAT16, [4]),
        ],
        [
            helper.make_tensor_value_info("y_round", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("y_h", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("xb_out", TensorProto.BFLOAT16, [4]),
            helper.make_tensor_value_info("sh_out", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("cmp_not", TensorProto.BOOL, [4]),
        ],
    )
    model = _make_model(graph)
    _eliminate_redundant_cast_pairs(model.graph)

    names = {n.name for n in model.graph.node}
    assert "id_cast" not in names
    assert "cmp_id_cast" not in names
    assert "unnamed_up_fp16" not in names
    assert "unnamed_dn_fp16" not in names
    assert "unnamed_up_bf16" not in names
    assert "unnamed_dn_bf16" not in names
    assert "dead_for_shape" not in names
    # Intentional rounding pair MUST remain!
    assert "round_to_h" in names
    assert "round_to_f" in names
    # Verify dead Cast redirected Shape directly to x_h_in.
    shape_node = next(n for n in model.graph.node if n.name == "shape_dead")
    assert shape_node.input[0] == "x_h_in"
    onnx.checker.check_model(model)


def test_dead_constant_with_shape_consumer_is_preserved() -> None:
    c_val = numpy_helper.from_array(np.ones((2, 3), dtype=np.float32), name="c_s")
    nodes = [
        helper.make_node("Constant", [], ["c_out"], name="const_for_shape", value=c_val),
        helper.make_node("Shape", ["c_out"], ["y"], name="shape_of_const"),
    ]
    graph = helper.make_graph(
        nodes,
        "const_shape_live",
        [],
        [helper.make_tensor_value_info("y", TensorProto.INT64, [2])],
    )
    model = _make_model(graph)
    _eliminate_redundant_cast_pairs(model.graph)
    assert any(n.name == "const_for_shape" for n in model.graph.node)
    out = _run_ort(model, {})[0]
    np.testing.assert_array_equal(out, np.array([2, 3], dtype=np.int64))


def test_clip_constant_node_bounds_and_pad_with_constant_node() -> None:
    x_val = np.array([[[[-1.0, 2.0], [5.0, 10.0]]]], dtype=np.float32)
    pads = numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), name="pads")
    cval_t = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="cval_t")
    lo_t = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="lo_t")
    hi_t = numpy_helper.from_array(np.array(6.0, dtype=np.float32), name="hi_t")
    nodes = [
        helper.make_node("Constant", [], ["cval"], name="const_cval", value=cval_t),
        helper.make_node("Constant", [], ["lo"], name="const_lo", value=lo_t),
        helper.make_node("Constant", [], ["hi"], name="const_hi", value=hi_t),
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Pad", ["x_f", "pads", "cval"], ["p_f"], name="pad0", mode="constant"),
        helper.make_node("Clip", ["p_f", "lo", "hi"], ["c_f"], name="clip0"),
        helper.make_node("Cast", ["c_f"], ["c_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["c_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "pad_clip_consts",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])],
        [pads],
    )
    model = _make_model(graph, opset=18)
    ref = _run_ort(model, {"x": x_val})[0]
    _eliminate_redundant_cast_pairs(model.graph)
    assert _cast_count(model.graph) == 2
    got = _run_ort(model, {"x": x_val})[0]
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_pass_c_intentional_rounding_runtime_parity() -> None:
    x_val = np.array([1.2345678, -0.00012345, 3.1415927, 42.003906], dtype=np.float32)
    nodes = [
        helper.make_node("Cast", ["x"], ["x_id"], name="id_cast", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["x_id"], ["x_round_h"], name="round_to_h", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_round_h"], ["y"], name="round_to_f", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "rounding_parity",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
    )
    model = _make_model(graph)
    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed == 1
    assert {n.name for n in model.graph.node} == {"round_to_h", "round_to_f"}
    got = _run_ort(model, {"x": x_val})[0]
    np.testing.assert_array_equal(got, x_val.astype(np.float16).astype(np.float32))


def test_mixed_fp16_bf16_does_not_merge_and_external_weight_store(tmp_path: Path) -> None:
    b = torch.tensor([1.0, 2.0], dtype=torch.float32)
    b_desc = write_torch_weights_external({"b": b}, tmp_path / "base.data")[0]
    nodes = [
        # Mixed fp16 + bf16 Add must NOT merge.
        helper.make_node("Cast", ["xh"], ["xh_f"], name="e1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["xb"], ["xb_f"], name="e2_exit_cast_bf16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Add", ["xh_f", "xb_f"], ["m_f"], name="mixed_add"),
        helper.make_node("Cast", ["m_f"], ["y_mix"], name="m_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        # External initializer cast through Pad (data + constant_value) uses weight_store.
        helper.make_node("Add", ["xh_f", "b"], ["a_f"], name="ext_add"),
        helper.make_node("Cast", ["a_f"], ["y_ext"], name="a_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
    ]
    graph = helper.make_graph(
        nodes,
        "mixed_and_ext",
        [
            helper.make_tensor_value_info("xh", TensorProto.FLOAT16, [1, 2]),
            helper.make_tensor_value_info("xb", TensorProto.BFLOAT16, [1, 2]),
        ],
        [
            helper.make_tensor_value_info("y_mix", TensorProto.FLOAT16, [1, 2]),
            helper.make_tensor_value_info("y_ext", TensorProto.FLOAT16, [1, 2]),
        ],
        initializer=[b_desc],
    )
    store = ExternalWeightStore(graph, base_dir=tmp_path, derived_path=tmp_path / "drv.data")
    # Put y_mix/y_ext behind final fp32 exit casts so entry casts are eligible.
    graph.node[3].output[0] = "m_h"
    graph.node[5].output[0] = "a_h"
    graph.node.extend(
        [
            helper.make_node("Cast", ["m_h"], ["y_mix"], name="m_out", to=TensorProto.FLOAT),
            helper.make_node("Cast", ["a_h"], ["y_ext"], name="a_out", to=TensorProto.FLOAT),
        ]
    )
    graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    graph.output[1].type.tensor_type.elem_type = TensorProto.FLOAT

    _eliminate_redundant_cast_pairs(graph, base_dir=tmp_path, weight_store=store)
    names = {n.name for n in graph.node}
    # Mixed Add must remain FP32 with both exit casts preserved.
    assert "e1_exit_cast_fp16_to_fp32" in names
    assert "e2_exit_cast_bf16_to_fp32" in names
    assert "m_entry_cast_fp32_to_fp16" in names
    # External Add promoted using ExternalWeightStore.
    assert "a_entry_cast_fp32_to_fp16" not in names
    assert any(
        init.name == "b_cast_fp16" and init.data_location == TensorProto.EXTERNAL
        for init in graph.initializer
    )
    assert torch.allclose(store.get_torch("b_cast_fp16"), b.to(torch.float16))


def test_gathernd_scatternd_softmax_reduce_minmax_eliminate_interior_casts() -> None:
    x_val = np.array([[0.5, 1.0], [1.5, 2.0]], dtype=np.float32)
    idx_val = np.array([[0], [1]], dtype=np.int64)
    sc_idx = numpy_helper.from_array(np.array([[0, 1]], dtype=np.int64), name="sc_idx")
    sc_upd = numpy_helper.from_array(np.array([0.25], dtype=np.float32), name="sc_upd")
    axes_init = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="r_axes")
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("GatherND", ["x_f", "idx"], ["g_f"], name="gnd0"),
        helper.make_node("ScatterND", ["g_f", "sc_idx", "sc_upd"], ["sc_f"], name="snd0"),
        helper.make_node("Softmax", ["sc_f"], ["sm_f"], name="sm0", axis=-1),
        helper.make_node("ReduceMax", ["sm_f", "r_axes"], ["rmx_f"], name="rmx0", keepdims=1),
        helper.make_node("ReduceMin", ["rmx_f", "r_axes"], ["rmn_f"], name="rmn0", keepdims=1),
        helper.make_node("Cast", ["rmn_f"], ["rmn_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["rmn_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "swin_window_ops",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("idx", TensorProto.INT64, [2, 1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 1])],
        [sc_idx, sc_upd, axes_init],
    )
    model = _make_model(graph, opset=18)
    ref = _run_ort(model, {"x": x_val, "idx": idx_val})[0]

    removed = _eliminate_redundant_cast_pairs(model.graph)
    assert removed >= 1
    assert _cast_count(model.graph) == 2
    init_dtypes = {i.name: i.data_type for i in model.graph.initializer}
    assert init_dtypes["sc_upd"] == TensorProto.FLOAT
    assert init_dtypes["sc_upd_cast_fp16"] == TensorProto.FLOAT16
    got = _run_ort(model, {"x": x_val, "idx": idx_val})[0]
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)


def test_overflow_sensitive_exp_not_pushed_but_inferred_when_native_fp16() -> None:
    x_val = np.array([[0.5, 1.0]], dtype=np.float32)
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Exp", ["x_f"], ["e_f"], name="exp0"),
        helper.make_node("Cast", ["e_f"], ["e_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["e_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "exp_guard",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    model = _make_model(graph, opset=18)
    _eliminate_redundant_cast_pairs(model.graph)
    # Exp stays FP32 (overflow-sensitive), so exit/entry casts remain.
    assert any(n.op_type == "Cast" and n.output[0] == "x_f" for n in model.graph.node)
    got = _run_ort(model, {"x": x_val})[0]
    np.testing.assert_allclose(got, np.exp(x_val), rtol=1e-2, atol=1e-2)

    # Native FP16 Exp feeding Cast(fp16->fp32)->Cast(fp32->fp16) IS inferred as FP16 by Pass C.
    nodes2 = [
        helper.make_node("Exp", ["xh"], ["eh"], name="exp_h"),
        helper.make_node("Cast", ["eh"], ["ef"], name="up_f", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["ef"], ["eb"], name="dn_h", to=TensorProto.FLOAT16),
        helper.make_node("Relu", ["eb"], ["yh"], name="relu_h"),
    ]
    graph2 = helper.make_graph(
        nodes2,
        "exp_fp16_infer",
        [helper.make_tensor_value_info("xh", TensorProto.FLOAT16, [1, 2])],
        [helper.make_tensor_value_info("yh", TensorProto.FLOAT16, [1, 2])],
    )
    model2 = _make_model(graph2, opset=18)
    _eliminate_redundant_cast_pairs(model2.graph)
    assert _cast_count(model2.graph) == 0
    got2 = _run_ort(model2, {"xh": x_val.astype(np.float16)})[0]
    assert got2.dtype == np.float16
    np.testing.assert_allclose(got2.astype(np.float32), np.exp(x_val), rtol=1e-2, atol=1e-2)


def test_scatternd_mismatched_updates_dtype_does_not_promote() -> None:
    x_val = np.array([[0.5, 1.0], [1.5, 2.0]], dtype=np.float32)
    sc_idx = numpy_helper.from_array(np.array([[0, 1]], dtype=np.int64), name="sc_idx")
    nodes = [
        helper.make_node("Cast", ["x"], ["x_h"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_h"], ["x_f"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("ScatterND", ["x_f", "sc_idx", "upd"], ["sc_f"], name="snd_mix"),
        helper.make_node("Cast", ["sc_f"], ["sc_h"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["sc_h"], ["y"], name="s1_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "scatter_mix",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("upd", TensorProto.FLOAT, [1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        [sc_idx],
    )
    model = _make_model(graph, opset=18)
    _eliminate_redundant_cast_pairs(model.graph)
    assert any(n.op_type == "Cast" and n.output[0] == "x_f" for n in model.graph.node)
    got = _run_ort(model, {"x": x_val, "upd": np.array([3.0], dtype=np.float32)})[0]
    assert got.dtype == np.float32
    assert got[0, 1] == 3.0

