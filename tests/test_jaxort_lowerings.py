# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for _lower_unsupported_ops_for_jaxort (issue #733)."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from markat.benchmark.oracle import _lower_unsupported_ops_for_jaxort


def _make_model(nodes, inputs, outputs, inits=None, opset=18):
    graph = helper.make_graph(nodes, "jaxort_733", inputs, outputs, initializer=inits or [])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)


def test_no_target_ops_returns_original_model() -> None:
    model = _make_model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    assert _lower_unsupported_ops_for_jaxort(model) is model


def test_tile_constant_chain_unsqueeze_concat_cast_add_mul() -> None:
    """Fold a siglip-style dynamic-looking constant chain for Tile repeats."""
    x = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    nodes = [
        helper.make_node("Constant", [], ["one_s"], value_int=1),
        helper.make_node("Constant", [], ["axes0"], value_ints=[0]),
        helper.make_node("Unsqueeze", ["one_s", "axes0"], ["one_1d"]),
        helper.make_node("Constant", [], ["two_f"], value_float=2.0),
        helper.make_node("Constant", [], ["one_f_arr"], value_floats=[1.0]),
        helper.make_node("Cast", ["one_f_arr"], ["one_i"], to=TensorProto.INT64),
        helper.make_node("Add", ["one_i", "one_1d"], ["two_1d"]),
        helper.make_node("Mul", ["one_1d", "one_1d"], ["mul_one_1d"]),
        helper.make_node("Concat", ["mul_one_1d", "two_1d", "one_1d"], ["reps"], axis=0),
        helper.make_node("Tile", ["x", "reps"], ["y"]),
    ]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 3])],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert all(n.op_type != "Tile" for n in patched.graph.node)
    # The final node should be the lowered Concat for axis 1 (repeat=2).
    assert patched.graph.node[-1].op_type == "Concat"

    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(patched.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_tile_constant_chain_reshape_squeeze_slice_to_concat() -> None:
    x = np.array([[1.0, 2.0]], dtype=np.float32)
    base = np.array([[1, 2, 3]], dtype=np.int64)
    nodes = [
        helper.make_node("Constant", [], ["shape_1_3"], value_ints=[0, 3]),
        helper.make_node("Reshape", ["base", "shape_1_3"], ["rsh"], allowzero=0),
        helper.make_node("Constant", [], ["sq_ax"], value_ints=[0]),
        helper.make_node("Squeeze", ["rsh", "sq_ax"], ["sqz"]),
        helper.make_node("Constant", [], ["sl_start"], value_ints=[0]),
        helper.make_node("Constant", [], ["sl_end"], value_ints=[2]),
        helper.make_node("Constant", [], ["sl_ax"], value_ints=[0]),
        helper.make_node("Constant", [], ["sl_step"], value_ints=[1]),
        helper.make_node("Slice", ["sqz", "sl_start", "sl_end", "sl_ax", "sl_step"], ["reps"]),
        helper.make_node("Tile", ["x", "reps"], ["y"]),
    ]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        inits=[numpy_helper.from_array(base, "base")],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert all(n.op_type != "Tile" for n in patched.graph.node)

    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(patched.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_tile_constant_chain_opset11_attr_axes_and_identity() -> None:
    x = np.array([[1.0, 2.0]], dtype=np.float32)
    nodes = [
        helper.make_node("Constant", [], ["c_one"], value=numpy_helper.from_array(np.array(1, dtype=np.int64))),
        helper.make_node("Unsqueeze", ["c_one"], ["u1"], axes=[0]),
        helper.make_node("Unsqueeze", ["u1"], ["u2"], axes=[0]),
        helper.make_node("Squeeze", ["u2"], ["s1"], axes=[0]),
        helper.make_node("Constant", [], ["s0"], value=numpy_helper.from_array(np.array([0], dtype=np.int64))),
        helper.make_node("Constant", [], ["e1"], value=numpy_helper.from_array(np.array([1], dtype=np.int64))),
        helper.make_node("Slice", ["s1", "s0", "e1"], ["sl"]),
        helper.make_node("Concat", ["sl", "sl"], ["reps"], axis=0),
        helper.make_node("Tile", ["x", "reps"], ["y"]),
    ]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        opset=11,
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert all(n.op_type != "Tile" for n in patched.graph.node)
    assert patched.graph.node[-1].op_type == "Identity"


def test_resize_constant_chain_folded_to_initializer_with_exact_parity() -> None:
    """Fold DINOv2-style Slice->Reshape->Transpose->Resize(cubic) constant chains for jaxort."""
    # Mirror DINOv2 interpolate_pos_encoding: pos_emb [1, 17, 4] -> slice [1, 16, 4] -> reshape [1, 4, 4, 4] -> transpose [1, 4, 4, 4] -> cubic resize [1, 4, 6, 6]
    rng = np.random.default_rng(0)
    pos_emb = rng.standard_normal((1, 17, 4)).astype(np.float32)
    x = rng.standard_normal((1, 4, 6, 6)).astype(np.float32)
    nodes = [
        helper.make_node("Slice", ["pos_emb", "sl_start", "sl_end", "sl_axis", "sl_step"], ["sl"]),
        helper.make_node("Reshape", ["sl", "rsh_shape"], ["rsh"]),
        helper.make_node("Transpose", ["rsh"], ["tr"], perm=[0, 3, 1, 2]),
        helper.make_node(
            "Resize",
            ["tr", "", "", "target_sizes"],
            ["resized"],
            mode="cubic",
            cubic_coeff_a=-0.75,
            coordinate_transformation_mode="pytorch_half_pixel",
            exclude_outside=0,
            nearest_mode="floor",
            antialias=0,
            extrapolation_value=0.0,
            keep_aspect_ratio_policy="stretch",
        ),
        helper.make_node("Add", ["x", "resized"], ["y"]),
    ]
    inits = [
        numpy_helper.from_array(pos_emb, "pos_emb"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_start"),
        numpy_helper.from_array(np.array([17], dtype=np.int64), "sl_end"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_axis"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_step"),
        numpy_helper.from_array(np.array([1, 4, 4, 4], dtype=np.int64), "rsh_shape"),
        numpy_helper.from_array(np.array([1, 4, 6, 6], dtype=np.int64), "target_sizes"),
    ]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 6, 6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6])],
        inits=inits,
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert all(n.op_type != "Resize" for n in patched.graph.node)
    assert any(init.name == "resized" for init in patched.graph.initializer)

    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(patched.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_resize_dynamic_input_left_untouched() -> None:
    """Dynamic Resize (runtime tensor input) must remain untouched."""
    model = _make_model(
        [
            helper.make_node("Resize", ["x", "", "", "sizes"], ["y"], mode="nearest"),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 8, 8])],
        inits=[numpy_helper.from_array(np.array([1, 2, 8, 8], dtype=np.int64), "sizes")],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert [n.op_type for n in patched.graph.node] == ["Resize"]


def test_tile_dynamic_or_unfoldable_repeats_left_untouched() -> None:
    """Dynamic repeats and invalid constant folds must keep Tile untouched."""
    nodes = [
        helper.make_node("Tile", ["x", "dyn_reps"], ["y_dyn"]),
        # Invalid Reshape shape
        helper.make_node("Constant", [], ["arr2"], value_ints=[1, 2]),
        helper.make_node("Constant", [], ["bad_sh"], value_ints=[5]),
        helper.make_node("Reshape", ["arr2", "bad_sh"], ["r_bad"]),
        helper.make_node("Tile", ["x", "r_bad"], ["y_rbad"]),
        # Slice with dynamic axes
        helper.make_node("Constant", [], ["s0"], value_ints=[0]),
        helper.make_node("Constant", [], ["e1"], value_ints=[1]),
        helper.make_node("Slice", ["arr2", "s0", "e1", "dyn_ax"], ["sl_dyn_ax"]),
        helper.make_node("Tile", ["x", "sl_dyn_ax"], ["y_sl_ax"]),
        # Slice with dynamic steps
        helper.make_node("Slice", ["arr2", "s0", "e1", "s0", "dyn_st"], ["sl_dyn_st"]),
        helper.make_node("Tile", ["x", "sl_dyn_st"], ["y_sl_st"]),
        # Squeeze with dynamic axes
        helper.make_node("Squeeze", ["arr2", "dyn_ax"], ["sq_dyn"]),
        helper.make_node("Tile", ["x", "sq_dyn"], ["y_sq_dyn"]),
    ]
    model = _make_model(
        nodes,
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("dyn_reps", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("dyn_ax", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("dyn_st", TensorProto.INT64, [1]),
        ],
        [
            helper.make_tensor_value_info("y_dyn", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("y_rbad", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("y_sl_ax", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("y_sl_st", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("y_sq_dyn", TensorProto.FLOAT, [1, 2]),
        ],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    tile_outs = {n.output[0] for n in patched.graph.node if n.op_type == "Tile"}
    assert tile_outs == {"y_dyn", "y_rbad", "y_sl_ax", "y_sl_st", "y_sq_dyn"}


def test_pad_all_zero_from_constant_chain_lowers_to_identity() -> None:
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    nodes = [
        helper.make_node("Constant", [], ["z4"], value_ints=[0, 0, 0, 0]),
        helper.make_node("Add", ["z4", "z4"], ["z4_a"]),
        helper.make_node("Concat", ["z4_a", "z4_a"], ["pads_8"], axis=0),
        helper.make_node("Pad", ["x", "pads_8"], ["xp"], mode="constant"),
        helper.make_node("Conv", ["xp", "w"], ["y"], pads=[0, 0, 0, 0], auto_pad="NOTSET"),
    ]
    w = np.ones((1, 1, 1, 1), dtype=np.float32)
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])],
        inits=[numpy_helper.from_array(w, "w")],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert all(n.op_type != "Pad" for n in patched.graph.node)
    assert any(n.op_type == "Identity" and n.output[0] == "xp" for n in patched.graph.node)
    conv = next(n for n in patched.graph.node if n.op_type == "Conv")
    assert all(a.name != "pads" for a in conv.attribute)
    assert any(a.name == "auto_pad" and a.s == b"VALID" for a in conv.attribute)

    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(patched.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_pad_nonzero_and_conv_nonzero_pads_left_untouched() -> None:
    nodes = [
        helper.make_node("Pad", ["x", "pads_nz"], ["xp"], mode="constant"),
        helper.make_node("Conv", ["xp", "w"], ["y"], pads=[1, 1, 1, 1]),
    ]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 6, 6])],
        inits=[
            numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads_nz"),
            numpy_helper.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), "w"),
        ],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert [n.op_type for n in patched.graph.node] == ["Pad", "Conv"]
    conv = patched.graph.node[1]
    assert any(a.name == "pads" and list(a.ints) == [1, 1, 1, 1] for a in conv.attribute)


def test_conv_bias_only_dtype_mismatch_casts_bias_and_propagates_output_dtype() -> None:
    """When x_dt == w_dt (fp16) and b_dt == fp32, cast ONLY bias and propagate fp16 output."""
    nodes = [
        helper.make_node("Conv", ["x", "w1", "b1_fp32"], ["mid"], pads=[0, 0, 0, 0]),
        # Downstream conv receives `mid` (should be known fp16) with fp16 w2 and fp32 b2.
        helper.make_node("Conv", ["mid", "w2", "b2_fp32"], ["y"]),
    ]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 2, 4, 4])],
        inits=[
            numpy_helper.from_array(np.ones((2, 2, 1, 1), dtype=np.float16), "w1"),
            numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "b1_fp32"),
            numpy_helper.from_array(np.ones((2, 2, 1, 1), dtype=np.float16), "w2"),
            numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "b2_fp32"),
        ],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert [n.op_type for n in patched.graph.node] == ["Cast", "Conv", "Cast", "Conv"]
    c1, conv1, c2, conv2 = patched.graph.node
    assert c1.input[0] == "b1_fp32" and c1.attribute[0].i == TensorProto.FLOAT16
    assert conv1.input[0] == "x" and conv1.input[2] == c1.output[0]
    assert all(a.name != "pads" for a in conv1.attribute)
    assert any(a.name == "auto_pad" and a.s == b"VALID" for a in conv1.attribute)
    assert c2.input[0] == "b2_fp32" and c2.attribute[0].i == TensorProto.FLOAT16
    assert conv2.input[0] == "mid" and conv2.input[2] == c2.output[0]


def test_conv_input_and_bias_dtype_mismatch_casts_both() -> None:
    nodes = [
        helper.make_node("Conv", ["x", "w", "b"], ["y"]),
    ]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 2, 4, 4])],
        inits=[
            numpy_helper.from_array(np.ones((2, 2, 1, 1), dtype=np.float16), "w"),
            numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "b"),
        ],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert [n.op_type for n in patched.graph.node] == ["Cast", "Cast", "Conv"]
    cx, cb, conv = patched.graph.node
    assert cx.input[0] == "x" and cx.attribute[0].i == TensorProto.FLOAT16
    assert cb.input[0] == "b" and cb.attribute[0].i == TensorProto.FLOAT16
    assert list(conv.input) == [cx.output[0], "w", cb.output[0]]


def test_conv_unknown_input_dtype_still_casts_mismatched_bias() -> None:
    nodes = [
        helper.make_node("Conv", ["x_unknown", "w", "b"], ["y"]),
    ]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x_unknown", TensorProto.UNDEFINED, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 2, 4, 4])],
        inits=[
            numpy_helper.from_array(np.ones((2, 2, 1, 1), dtype=np.float16), "w"),
            numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "b"),
        ],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert [n.op_type for n in patched.graph.node] == ["Cast", "Conv"]
    cb, conv = patched.graph.node
    assert cb.input[0] == "b" and cb.attribute[0].i == TensorProto.FLOAT16
    assert conv.input[0] == "x_unknown" and conv.input[2] == cb.output[0]


def test_conv_matching_dtypes_inserts_no_cast() -> None:
    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["y"])]
    model = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 2, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 2, 4, 4])],
        inits=[
            numpy_helper.from_array(np.ones((2, 2, 1, 1), dtype=np.float16), "w"),
            numpy_helper.from_array(np.zeros((2,), dtype=np.float16), "b"),
        ],
    )
    patched = _lower_unsupported_ops_for_jaxort(model)
    assert [n.op_type for n in patched.graph.node] == ["Conv"]


def test_constant_propagation_ignores_invalid_shapes_and_missing_outputs() -> None:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    inits = [
        numpy_helper.from_array(np.array([1, 2], dtype=np.int64), name="c2"),
        numpy_helper.from_array(np.array([1, 2, 3], dtype=np.int64), name="c3"),
        numpy_helper.from_array(np.array([5], dtype=np.int64), name="bad_ax"),
    ]
    nodes = [
        helper.make_node("Constant", [], [], name="no_out", value_int=1),
        helper.make_node("Unsqueeze", ["c2", "bad_ax"], ["u_bad"], name="unsq_bad"),
        helper.make_node("Squeeze", ["c2", "bad_ax"], ["sq_bad"], name="sq_bad"),
        helper.make_node("Cast", ["c2"], ["cast_bad"], name="cast_bad", to=9999),
        helper.make_node("Add", ["c2", "c3"], ["add_bad"], name="add_bad"),
        helper.make_node("Mul", ["c2", "c3"], ["mul_bad"], name="mul_bad"),
        helper.make_node(
            "Slice",
            ["c2", "c2", "c3", "bad_ax"],
            ["slice_bad"],
            name="slice_bad",
        ),
        helper.make_node("Tile", ["x", "c2"], ["y"], name="tile_ok"),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "bad_fold", [x_vi], [y_vi], inits),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    lowered = _lower_unsupported_ops_for_jaxort(model)
    assert any(n.op_type == "Concat" for n in lowered.graph.node)


def test_lower_unsupported_ops_for_jaxort_hardsigmoid_exact_parity() -> None:
    """HardSigmoid must lower to XLA-native ops with exact FP32/FP16 parity."""
    x_vals = np.array([-10.0, -3.0, -0.5, 0.0, 0.5, 3.0, 10.0], dtype=np.float32)
    cases = [
        (TensorProto.FLOAT, np.float32, {}, 1e-5),
        (TensorProto.FLOAT, np.float32, {"alpha": 0.16666667, "beta": 0.5}, 1e-5),
        (TensorProto.FLOAT16, np.float16, {}, 1e-2),
        (TensorProto.FLOAT16, np.float16, {"alpha": 0.16666667, "beta": 0.5}, 1e-2),
    ]
    for onnx_dt, np_dt, attrs, tol in cases:
        model = _make_model(
            [helper.make_node("HardSigmoid", ["x"], ["y"], name="hs0", **attrs)],
            [helper.make_tensor_value_info("x", onnx_dt, [7])],
            [helper.make_tensor_value_info("y", onnx_dt, [7])],
        )
        lowered = _lower_unsupported_ops_for_jaxort(model)
        assert all(n.op_type != "HardSigmoid" for n in lowered.graph.node)
        x_in = x_vals.astype(np_dt)
        ref_sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        got_sess = ort.InferenceSession(lowered.SerializeToString(), providers=["CPUExecutionProvider"])
        ref = ref_sess.run(None, {"x": x_in})[0]
        got = got_sess.run(None, {"x": x_in})[0]
        np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


def test_lower_unsupported_ops_for_jaxort_slice_clamps_int64_max_for_x32() -> None:
    """Slice bounds exceeding int32 range must clamp cleanly without mutating shared inits."""
    x = np.arange(1 * 1370 * 768, dtype=np.float32).reshape(1, 1370, 768)
    int64_max = np.int64(9223372036854775807)
    int64_min = np.int64(-9223372036854775808)

    # Initializer variant matching dinov2_base: (1, 1370, 768) -> Slice[1:] -> Reshape [1, 37, 37, 768]
    model_init = _make_model(
        [
            helper.make_node("Slice", ["x", "starts", "ends", "axes", "steps"], ["sliced"], name="sl0"),
            helper.make_node("Reshape", ["sliced", "shape"], ["y"], name="rs0"),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1370, 768])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 37, 37, 768])],
        inits=[
            numpy_helper.from_array(np.array([1], dtype=np.int64), "starts"),
            numpy_helper.from_array(np.array([int64_max], dtype=np.int64), "ends"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "axes"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "steps"),
            numpy_helper.from_array(np.array([1, 37, 37, 768], dtype=np.int64), "shape"),
        ],
    )
    lowered_init = _lower_unsupported_ops_for_jaxort(model_init)
    sl_node = next(n for n in lowered_init.graph.node if n.op_type == "Slice")
    inits_map = {i.name: numpy_helper.to_array(i) for i in lowered_init.graph.initializer}
    assert sl_node.input[2] != "ends"
    clamped_end = inits_map[sl_node.input[2]]
    assert clamped_end.dtype == np.int64
    assert int(clamped_end[0]) == 2147483647
    assert int(np.int32(clamped_end[0])) == 2147483647
    assert int(inits_map["ends"][0]) == int(int64_max)
    ref_init = ort.InferenceSession(model_init.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got_init = ort.InferenceSession(lowered_init.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_array_equal(got_init, ref_init)

    # Constant-node variant with both < INT32_MIN start and > INT32_MAX end
    model_const = _make_model(
        [
            helper.make_node("Constant", [], ["c_starts"], value=numpy_helper.from_array(np.array([int64_min], dtype=np.int64), "c_starts_t")),
            helper.make_node("Constant", [], ["c_ends"], value=numpy_helper.from_array(np.array([int64_max], dtype=np.int64), "c_ends_t")),
            helper.make_node("Constant", [], ["c_axes"], value=numpy_helper.from_array(np.array([1], dtype=np.int64), "c_axes_t")),
            helper.make_node("Slice", ["x", "c_starts", "c_ends", "c_axes"], ["y"], name="sl_c"),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1370, 768])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1370, 768])],
    )
    lowered_const = _lower_unsupported_ops_for_jaxort(model_const)
    sl_c = next(n for n in lowered_const.graph.node if n.op_type == "Slice")
    inits_c = {i.name: numpy_helper.to_array(i) for i in lowered_const.graph.initializer}
    assert int(inits_c[sl_c.input[1]][0]) == -2147483648
    assert int(inits_c[sl_c.input[2]][0]) == 2147483647
    ref_c = ort.InferenceSession(model_const.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got_c = ort.InferenceSession(lowered_const.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_array_equal(got_c, ref_c)


def test_jax_xla_oracle_tpu_defaults_to_high_matmul_precision() -> None:
    """JaxXlaOracle defaults TPU FP32 matmul precision to 'high', while preserving overrides."""
    from contextlib import contextmanager
    from markat.benchmark.oracle import JaxXlaOracle

    events: list[tuple[str, str | None]] = []
    active_prec: list[str | None] = [None]

    class _FakeJax:
        @contextmanager
        def default_matmul_precision(self, prec: str):
            prev = active_prec[0]
            active_prec[0] = prec
            try:
                yield
            finally:
                active_prec[0] = prev

        def devices(self, backend: str):
            return [f"{backend}:0"]

        def device_put(self, arr, device=None):
            return arr

        def jit(self, fn):
            events.append(("jit", active_prec[0]))

            def _wrapped(*args):
                events.append(("call", active_prec[0]))
                return fn(*args)

            return _wrapped

    class _FakeConverter:
        def convert(self, model_proto):
            events.append(("convert", active_prec[0]))
            return lambda x: x

    model = _make_model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
    )
    feed = {"x": np.array([1.0, -2.0], dtype=np.float32)}

    # TPU defaults to "high" and restores prior precision on exit.
    events.clear()
    oracle_tpu = JaxXlaOracle(backend="tpu", jax_module=_FakeJax(), converter_module=_FakeConverter())
    assert oracle_tpu.matmul_precision == "high"
    oracle_tpu.run_outputs(model, feed)
    assert events == [("convert", "high"), ("jit", "high"), ("call", "high")]
    assert active_prec[0] is None

    # CPU does NOT force "high" unless explicitly requested.
    events.clear()
    oracle_cpu = JaxXlaOracle(backend="cpu", jax_module=_FakeJax(), converter_module=_FakeConverter())
    assert oracle_cpu.matmul_precision is None
    oracle_cpu.run_outputs(model, feed)
    assert events == [("convert", None), ("jit", None), ("call", None)]

    # Explicit override on TPU is respected.
    events.clear()
    oracle_ovr = JaxXlaOracle(
        backend="tpu",
        matmul_precision="default",
        jax_module=_FakeJax(),
        converter_module=_FakeConverter(),
    )
    assert oracle_ovr.matmul_precision == "default"
    oracle_ovr.run_outputs(model, feed)
    assert events == [("convert", "default"), ("jit", "default"), ("call", "default")]
    assert active_prec[0] is None

    # Explicit opt-in on CPU is respected.
    events.clear()
    oracle_cpu_high = JaxXlaOracle(
        backend="cpu",
        matmul_precision="high",
        jax_module=_FakeJax(),
        converter_module=_FakeConverter(),
    )
    assert oracle_cpu_high.matmul_precision == "high"
    oracle_cpu_high.run_outputs(model, feed)
    assert events == [("convert", "high"), ("jit", "high"), ("call", "high")]
    assert active_prec[0] is None


def test_lower_resize_and_transpose_fallback_paths_for_jaxort() -> None:
    """Invalid Transpose perm and non-foldable/output Resize must fail open cleanly and propagate dtype."""
    # 1) Transpose constant with mismatched perm alongside a Resize target op hits
    #    the Transpose except (ValueError, TypeError) handler in _lower_unsupported_ops_for_jaxort
    #    without materializing t_bad.
    bad_tr_model = _make_model(
        [
            helper.make_node("Transpose", ["c_2d"], ["t_bad"], perm=[0, 1, 2]),
            helper.make_node("Resize", ["t_bad", "roi", "scales_ok"], ["y"], mode="nearest"),
        ],
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        inits=[
            numpy_helper.from_array(np.ones((2, 3), dtype=np.float32), "c_2d"),
            numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
            numpy_helper.from_array(np.array([1.0, 1.0], dtype=np.float32), "scales_ok"),
        ],
    )
    lowered_tr = _lower_unsupported_ops_for_jaxort(bad_tr_model)
    assert any(n.op_type == "Transpose" for n in lowered_tr.graph.node)
    assert not any(i.name == "t_bad" for i in lowered_tr.graph.initializer)

    # 2) Static Resize with invalid scales length hits ReferenceEvaluator fallback and propagates dtype.
    bad_resize_model = _make_model(
        [
            helper.make_node(
                "Resize",
                ["c_img", "roi", "scales"],
                ["r_out"],
                mode="nearest",
            ),
            helper.make_node("Identity", ["r_out"], ["y"]),
        ],
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        inits=[
            numpy_helper.from_array(np.ones((1, 1, 2, 2), dtype=np.float32), "c_img"),
            numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
            numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "scales"),
        ],
    )
    lowered_rs = _lower_unsupported_ops_for_jaxort(bad_resize_model)
    assert any(n.op_type == "Resize" for n in lowered_rs.graph.node)
    assert not any(i.name == "r_out" for i in lowered_rs.graph.initializer)

    # 3) Static Resize that directly produces a graph output must NOT be folded away.
    output_resize_model = _make_model(
        [
            helper.make_node(
                "Resize",
                ["c_img", "roi", "scales_4d"],
                ["r_graph_out"],
                mode="nearest",
            ),
        ],
        [],
        [helper.make_tensor_value_info("r_graph_out", TensorProto.FLOAT, None)],
        inits=[
            numpy_helper.from_array(np.ones((1, 1, 2, 2), dtype=np.float32), "c_img"),
            numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
            numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "scales_4d"),
        ],
    )
    lowered_out = _lower_unsupported_ops_for_jaxort(output_resize_model)
    assert any(n.op_type == "Resize" and n.output[0] == "r_graph_out" for n in lowered_out.graph.node)
    assert not any(i.name == "r_graph_out" for i in lowered_out.graph.initializer)

