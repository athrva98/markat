# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Targeted behavioral tests closing diff-cover gaps across #779 modules."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest
import torch

from markat.benchmark import oracle as oracle_mod
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.lazy_weights import (
    _broadcast_shape,
    _propagate_w_binary,
    _propagate_w_cast,
    _propagate_w_matmul,
    _propagate_w_neg,
    _propagate_w_quant_int8,
    _propagate_w_transpose,
)
from markat.ponnx.exporter import (
    _canonical_graph_signature,
    _eval_const_node,
    _tensor_proto_raw_bytes,
)
from markat.ponnx.external_data import write_model_external_streaming
from markat.ponnx.schema import WeightRecipe
from markat.ponnx.verifier import (
    _normalize_input_feed,
    _run_ort_cpu,
)
from markat.resolve.cache import _stream_model_hash


def _make_ext_tensor(name: str, dims: list[int], loc: str = "ext.bin") -> TensorProto:
    tp = TensorProto()
    tp.name = name
    tp.data_type = TensorProto.FLOAT
    tp.dims.extend(dims)
    tp.data_location = TensorProto.EXTERNAL
    for k, v in (("location", loc), ("offset", "0"), ("length", "16")):
        e = tp.external_data.add()
        e.key = k
        e.value = v
    return tp


# ---------------------------------------------------------------------------
# 1. ponnx.exporter: _tensor_proto_raw_bytes, _canonical_graph_signature, _eval_const_node
# ---------------------------------------------------------------------------


def test_canonical_graph_signature_covers_all_attr_types_and_recipes() -> None:
    ext_t = _make_ext_tensor("w_ext", [2, 2])
    assert b"ext.bin" in _tensor_proto_raw_bytes(ext_t)

    raw_t = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "c_raw")
    inline_t = helper.make_tensor("c_inl", TensorProto.FLOAT, [2], [1.0, 2.0])
    assert len(_tensor_proto_raw_bytes(inline_t)) == 8

    node = helper.make_node(
        "Custom",
        ["x", "", "w_ext", "r_cyc"],
        ["y", ""],
        t_attr=raw_t,
        i_attr=7,
        is_attr=[1, 2],
        f_attr=1.5,
        fs_attr=[0.5, 2.5],
        s_attr="hello",
        ss_attr=["a", "b"],
        ts_attr=[inline_t],
    )
    g = helper.make_graph(
        [node],
        "sig_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        initializer=[ext_t],
    )
    recipes = {
        "r_cyc": WeightRecipe(op="w_neg", inputs=("r_cyc",), params={"k": [1, 2]}),
    }
    sig1 = _canonical_graph_signature(g, recipes)
    sig2 = _canonical_graph_signature(g, recipes)
    assert sig1 == sig2
    assert sig1[0] == (TensorProto.FLOAT,)
    assert sig1[1] == (TensorProto.FLOAT,)


def test_eval_const_node_ops_and_guards() -> None:
    arr_a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    arr_b = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float32)
    int_a = np.array([7, -7], dtype=np.int64)
    int_b = np.array([2, 2], dtype=np.int64)
    int_zero = np.array([0, 2], dtype=np.int64)
    cond = np.array([[True, False], [False, True]], dtype=np.bool_)
    env = {
        "a": arr_a,
        "b": arr_b,
        "ia": int_a,
        "ib": int_b,
        "iz": int_zero,
        "cond": cond,
        "shp": np.array([0, 2], dtype=np.int64),
        "bad_shp": np.array([5, 5], dtype=np.int64),
        "ax": np.array([0], dtype=np.int64),
        "ax_dup": np.array([0, 0], dtype=np.int64),
        "exp_s": np.array([2, 2, 2], dtype=np.int64),
        "s0": np.array([0], dtype=np.int64),
        "s1": np.array([1], dtype=np.int64),
        "sn": np.array([-1], dtype=np.int64),
        "step_neg": np.array([-1], dtype=np.int64),
        "step_zero": np.array([0], dtype=np.int64),
    }
    lim = 1024

    # Arithmetic + Equal + int Div + div-by-zero + bytes guard
    np.testing.assert_allclose(_eval_const_node(helper.make_node("Add", ["a", "b"], ["o"]), env, max_output_bytes=lim), arr_a + arr_b)
    np.testing.assert_allclose(_eval_const_node(helper.make_node("Sub", ["a", "b"], ["o"]), env, max_output_bytes=lim), arr_a - arr_b)
    np.testing.assert_allclose(_eval_const_node(helper.make_node("Mul", ["a", "b"], ["o"]), env, max_output_bytes=lim), arr_a * arr_b)
    np.testing.assert_allclose(_eval_const_node(helper.make_node("Div", ["a", "b"], ["o"]), env, max_output_bytes=lim), arr_a / arr_b)
    np.testing.assert_array_equal(_eval_const_node(helper.make_node("Div", ["ia", "ib"], ["o"]), env, max_output_bytes=lim), np.array([3, -3], dtype=np.int64))
    assert _eval_const_node(helper.make_node("Div", ["ia", "iz"], ["o"]), env, max_output_bytes=lim) is None
    np.testing.assert_array_equal(_eval_const_node(helper.make_node("Equal", ["a", "b"], ["o"]), env, max_output_bytes=lim), np.equal(arr_a, arr_b))
    assert _eval_const_node(helper.make_node("Add", ["a", "b"], ["o"]), env, max_output_bytes=4) is None
    assert _eval_const_node(helper.make_node("Add", ["a"], ["o"]), env, max_output_bytes=lim) is None

    # Where
    np.testing.assert_allclose(_eval_const_node(helper.make_node("Where", ["cond", "a", "b"], ["o"]), env, max_output_bytes=lim), np.where(cond, arr_a, arr_b))
    assert _eval_const_node(helper.make_node("Where", ["cond", "a"], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Where", ["cond", "a", "b"], ["o"]), env, max_output_bytes=4) is None

    # Reshape (allowzero=0 copies dim 0, invalid shape returns None)
    assert _eval_const_node(helper.make_node("Reshape", ["a", "shp"], ["o"]), env, max_output_bytes=lim).shape == (2, 2)
    assert _eval_const_node(helper.make_node("Reshape", ["a", "bad_shp"], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Reshape", ["a"], ["o"]), env, max_output_bytes=lim) is None

    # Unsqueeze & Squeeze (input axes, attr axes, invalid/dup axes)
    assert _eval_const_node(helper.make_node("Unsqueeze", ["a", "ax"], ["o"]), env, max_output_bytes=lim).shape == (1, 2, 2)
    assert _eval_const_node(helper.make_node("Unsqueeze", ["a"], ["o"], axes=[-1]), env, max_output_bytes=lim).shape == (2, 2, 1)
    assert _eval_const_node(helper.make_node("Unsqueeze", ["a"], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Unsqueeze", ["a", "ax_dup"], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Unsqueeze", [], ["o"]), env, max_output_bytes=lim) is None

    sq_env = {**env, "u": arr_a[None, :, :]}
    assert _eval_const_node(helper.make_node("Squeeze", ["u", "ax"], ["o"]), sq_env, max_output_bytes=lim).shape == (2, 2)
    assert _eval_const_node(helper.make_node("Squeeze", ["u"], ["o"]), sq_env, max_output_bytes=lim).shape == (2, 2)
    assert _eval_const_node(helper.make_node("Squeeze", ["u", "ax_dup"], ["o"]), sq_env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Squeeze", [], ["o"]), sq_env, max_output_bytes=lim) is None

    # Expand
    assert _eval_const_node(helper.make_node("Expand", ["a", "exp_s"], ["o"]), env, max_output_bytes=lim).shape == (2, 2, 2)
    assert _eval_const_node(helper.make_node("Expand", ["a", "exp_s"], ["o"]), env, max_output_bytes=4) is None
    assert _eval_const_node(helper.make_node("Expand", ["a"], ["o"]), env, max_output_bytes=lim) is None

    # Cast (FLOAT16 ok, BFLOAT16 refused, missing `to` refused, byte guard)
    assert _eval_const_node(helper.make_node("Cast", ["a"], ["o"], to=TensorProto.FLOAT16), env, max_output_bytes=lim).dtype == np.float16
    assert _eval_const_node(helper.make_node("Cast", ["a"], ["o"], to=TensorProto.BFLOAT16), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Cast", ["a"], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Cast", ["a"], ["o"], to=TensorProto.DOUBLE), env, max_output_bytes=4) is None
    assert _eval_const_node(helper.make_node("Cast", [], ["o"], to=TensorProto.FLOAT16), env, max_output_bytes=lim) is None

    # Slice (dynamic + attr + negative step + invalid step/axis/length)
    assert _eval_const_node(helper.make_node("Slice", ["a", "s0", "s1", "ax"], ["o"]), env, max_output_bytes=lim).shape == (1, 2)
    assert _eval_const_node(helper.make_node("Slice", ["a", "sn", "s0", "ax", "step_neg"], ["o"]), env, max_output_bytes=lim).shape == (1, 2)
    assert _eval_const_node(helper.make_node("Slice", ["a", "s0", "s1", "ax", "step_zero"], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Slice", ["a", "s0", "s1", "ax_dup"], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Slice", ["a"], ["o"], starts=[0], ends=[1]), env, max_output_bytes=lim).shape == (1, 2)
    assert _eval_const_node(helper.make_node("Slice", ["a"], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Slice", [], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Slice", ["a"], ["o"], starts=[0], ends=[1], axes=[5]), env, max_output_bytes=lim) is None

    # Concat & Transpose & unsupported op
    assert _eval_const_node(helper.make_node("Concat", ["a", "b"], ["o"], axis=-1), env, max_output_bytes=lim).shape == (2, 4)
    assert _eval_const_node(helper.make_node("Concat", ["a", ""], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Concat", ["a", "b"], ["o"], axis=5), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Concat", ["a", "b"], ["o"], axis=0), env, max_output_bytes=4) is None
    np.testing.assert_allclose(_eval_const_node(helper.make_node("Transpose", ["a"], ["o"]), env, max_output_bytes=lim), arr_a.T)
    assert _eval_const_node(helper.make_node("Transpose", ["a"], ["o"], perm=[0]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Transpose", [], ["o"]), env, max_output_bytes=lim) is None
    assert _eval_const_node(helper.make_node("Relu", ["a"], ["o"]), env, max_output_bytes=lim) is None


# ---------------------------------------------------------------------------
# 2. egraph.lazy_weights propagators
# ---------------------------------------------------------------------------


def test_lazy_weight_propagators_cover_happy_and_conflict_paths() -> None:
    # _broadcast_shape
    assert _broadcast_shape((1, 4), (3, 1)) == (3, 4)
    assert _broadcast_shape((3, 4), (2, 4)) is None
    assert _broadcast_shape((4,), (2, 4)) == (2, 4)

    # _propagate_w_transpose
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", ()), [], out)
    assert "requires 1 operand" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,)), [None], out)
    assert out.shape is None
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,)), [ClassMeta(shape=None, dtype="torch.float32")], out)
    assert out.dtype == "torch.float32"
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,), ("bad",)), [ClassMeta(shape=(2, 3))], out)
    assert "tuple of ints" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,), ((0,),)), [ClassMeta(shape=(2, 3))], out)
    assert "perm length" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,), ((True, 0),)), [ClassMeta(shape=(2, 3))], out)
    assert "must be ints" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,), ((0, 5),)), [ClassMeta(shape=(2, 3))], out)
    assert "out of range" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,), ((0, 0),)), [ClassMeta(shape=(2, 3))], out)
    assert "duplicate axis" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,)), [ClassMeta(shape=(2,))], out)
    assert "at least 2D" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_transpose(ENode("w_transpose", (0,), ((-1, 0),)), [ClassMeta(shape=(2, 3))], out)
    assert out.shape == (3, 2)

    # _propagate_w_matmul
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(2, 3))], out)
    assert "requires 2" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=()), ClassMeta(shape=(2,))], out)
    assert "at least 1D" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(3,)), ClassMeta(shape=(4,))], out)
    assert "inner dimension" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(3,)), ClassMeta(shape=(3,))], out)
    assert out.shape == ()
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(3,)), ClassMeta(shape=(2, 4, 5))], out)
    assert "inner dimension" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(3,)), ClassMeta(shape=(2, 3, 5))], out)
    assert out.shape == (2, 5)
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(2, 3, 4)), ClassMeta(shape=(5,))], out)
    assert "inner dimension" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(2, 3, 4)), ClassMeta(shape=(4,))], out)
    assert out.shape == (2, 3)
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(2, 3, 4)), ClassMeta(shape=(5, 4, 6))], out)
    assert "not broadcastable" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_matmul([ClassMeta(shape=(2, 3, 4)), ClassMeta(shape=(2, 5, 6))], out)
    assert "inner dimension" in (out.conflict or "")

    # _propagate_w_binary, _propagate_w_neg, _propagate_w_cast, _propagate_w_quant_int8
    out = ClassMeta()
    _propagate_w_binary(ENode("w_add", ()), [ClassMeta(shape=(2,))], out)
    assert "requires 2" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_binary(ENode("w_add", (0, 1)), [ClassMeta(shape=(2,)), ClassMeta(shape=(3,))], out)
    assert "not broadcastable" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_neg([ClassMeta(shape=(2,))], out)
    assert out.shape == (2,)
    out = ClassMeta()
    _propagate_w_neg([], out)
    assert "requires 1" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_cast("w_cast_fp16", "torch.float16", [], out)
    assert "requires 1" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_quant_int8(ENode("w_quant_int8", ()), [], out)
    assert "requires 1" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_quant_int8(ENode("w_quant_int8", (0,), ("bad",)), [ClassMeta(shape=(2, 2))], out)
    assert "axis must be" in (out.conflict or "")
    out = ClassMeta()
    _propagate_w_quant_int8(ENode("w_quant_int8", (0,)), [ClassMeta(shape=())], out)
    assert "at least 1D" in (out.conflict or "")


# ---------------------------------------------------------------------------
# 3. ponnx.verifier & resolve.cache & oracle
# ---------------------------------------------------------------------------


def test_verifier_normalize_and_external_ort_cpu(tmp_path: Path) -> None:
    norm = _normalize_input_feed({"a": torch.ones((1, 2)), "b": np.zeros((1, 2), dtype=np.float32)})
    assert isinstance(norm["a"], np.ndarray) and isinstance(norm["b"], np.ndarray)

    w = numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")
    g = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "ext_v",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[w],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    ext_path = tmp_path / "m.onnx"
    write_model_external_streaming(m, ext_path)
    ext_m = onnx.load(str(ext_path), load_external_data=False)
    outs = _run_ort_cpu(ext_m, {"x": np.array([[3.0, 4.0]], dtype=np.float32)}, base_dir=tmp_path)
    np.testing.assert_allclose(outs[0], np.array([[3.0, 4.0]], dtype=np.float32))


def test_stream_model_hash_covers_subgraphs_functions_and_metadata() -> None:
    sub_g = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "sub",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    t_attr = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "ta")
    fn = helper.make_function(
        domain="local.fn",
        fname="id_fn",
        inputs=["a"],
        outputs=["b"],
        nodes=[helper.make_node("Identity", ["a"], ["b"])],
        opset_imports=[helper.make_opsetid("", 18)],
        attributes=["alpha"],
        doc_string="fn doc",
    )
    fn.metadata_props.add(key="fk", value="fv")
    node = helper.make_node(
        "Custom",
        ["x"],
        ["y"],
        t_attr=t_attr,
        ts_attr=[t_attr],
        g_attr=sub_g,
        gs_attr=[sub_g],
        i_attr=3,
    )
    g = helper.make_graph(
        [node],
        "hash_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        value_info=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    m = helper.make_model(
        g,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
        functions=[fn],
    )
    m.metadata_props.add(key="mk", value="mv")
    h1 = _stream_model_hash(m)
    h2 = _stream_model_hash(m)
    assert h1 == h2 and len(h1) == 64


def test_jaxort_lowerings_dtypes_and_load_model_proto_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for elem_t in (TensorProto.FLOAT16, TensorProto.DOUBLE, TensorProto.BFLOAT16):
        g = helper.make_graph(
            [
                helper.make_node("HardSwish", ["x"], ["h1"]),
                helper.make_node("HardSigmoid", ["h1"], ["y"], alpha=0.2, beta=0.5),
            ],
            f"hs_{elem_t}",
            [helper.make_tensor_value_info("x", elem_t, [1, 4])],
            [helper.make_tensor_value_info("y", elem_t, [1, 4])],
        )
        m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
        out = oracle_mod._lower_unsupported_ops_for_jaxort(m)
        ops = [n.op_type for n in out.graph.node]
        assert "HardSwish" not in ops and "HardSigmoid" not in ops
        assert "Max" in ops and "Min" in ops

    j_oracle = oracle_mod.JaxXlaOracle(backend="cpu")
    with pytest.raises(FileNotFoundError, match="ONNX artifact not found"):
        j_oracle._load_model_proto(tmp_path / "missing.onnx")

    ext_t = _make_ext_tensor("w", [2, 2])
    g_ext = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "ext_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[ext_t],
    )
    m_ext = helper.make_model(g_ext, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    with pytest.raises(ValueError, match="external data"):
        j_oracle._load_model_proto(m_ext)
    with pytest.raises(ValueError, match="external data"):
        j_oracle._load_model_proto(m_ext.SerializeToString())

    # Cache compilation + eviction when > 16 entries
    fake_jax = SimpleNamespace(
        jit=lambda fn: fn,
        numpy=np,
    )
    calls = {"n": 0}
    g_id = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "id_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    m_id = helper.make_model(g_id, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    monkeypatch.setattr(
        j_oracle,
        "_lower_onnx_to_jax",
        lambda *_a, **_kw: (calls.__setitem__("n", calls["n"] + 1) or (lambda *xs: xs[0])),
    )
    for i in range(18):
        arg = np.zeros((1, i + 1), dtype=np.float32)
        j_oracle._get_compiled_callable(m_id, fake_jax, "jaxonnxruntime", None, [arg], "cpu")
    assert len(j_oracle._compiled_cache) == 16
    assert calls["n"] == 18


# ---------------------------------------------------------------------------
# 4. Wave 2: exporter smoothquant/const-fold, materializer, legality, importer, external_data
# ---------------------------------------------------------------------------


def test_exporter_smoothquant_absmax_and_const_fold() -> None:
    from markat.ponnx.exporter import (
        _compute_per_channel_abs_max,
        _compute_smoothquant_scales,
        _fold_pure_constant_subgraphs,
        _quantize_smoothed_weight_qdq_safe,
    )

    # _compute_per_channel_abs_max edge cases
    assert _compute_per_channel_abs_max([], 1) is None
    assert _compute_per_channel_abs_max([np.array(1.0, dtype=np.float32)], 0) is None
    assert _compute_per_channel_abs_max([np.array([[np.nan, 1.0]], dtype=np.float32)], 1) is None
    assert _compute_per_channel_abs_max([np.ones((1, 2), dtype=np.float32)], 5) is None
    assert _compute_per_channel_abs_max([np.ones((1, 2), dtype=np.float32), np.ones((1, 3), dtype=np.float32)], -1) is None
    am = _compute_per_channel_abs_max([np.array([[1.0, 2.0], [3.0, 1.0]], dtype=np.float32)], -1)
    np.testing.assert_allclose(am, np.array([3.0, 2.0], dtype=np.float32))

    # _compute_smoothquant_scales edge cases + outlier happy path
    w = np.ones((4, 4), dtype=np.float32)
    assert _compute_smoothquant_scales(np.ones((2, 2), dtype=np.float32), w, 1) is None
    assert _compute_smoothquant_scales(np.ones((4,), dtype=np.float32), w, 5) is None
    assert _compute_smoothquant_scales(np.array([np.inf, 1.0, 1.0, 1.0], dtype=np.float32), w, 1) is None
    assert _compute_smoothquant_scales(np.ones((4,), dtype=np.float32), w, 1) is None
    s = _compute_smoothquant_scales(np.array([1.0, 1.0, 1.0, 100.0], dtype=np.float32), w, -1)
    assert s is not None and s.shape == (4,) and np.all(np.isfinite(s))

    w_q, w_scale = _quantize_smoothed_weight_qdq_safe(torch.from_numpy(w), s, 1, 0)
    assert w_q.shape == (4, 4) and w_scale.shape == (4,)

    # _fold_pure_constant_subgraphs folds chained pure ops and drops dead constants
    c1 = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "c1")
    c2 = numpy_helper.from_array(np.array([3.0, 4.0], dtype=np.float32), "c2")
    g = helper.make_graph(
        [
            helper.make_node("Add", ["c1", "c2"], ["folded"]),
            helper.make_node("Add", ["x", "folded"], ["y"]),
        ],
        "fold_g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        initializer=[c1, c2],
    )
    fg = _fold_pure_constant_subgraphs(g)
    assert [n.op_type for n in fg.node] == ["Add"]
    assert any(i.name == "folded" for i in fg.initializer)


def test_materializer_cast_helpers_and_overflow_guards(tmp_path: Path) -> None:
    from markat.ponnx.materializer import (
        _make_cast_initializer,
        _make_cast_value_tensor,
        _resolve_external_base_dir,
    )

    ext_huge = _make_ext_tensor("huge", [2])
    assert _resolve_external_base_dir(ext_huge, None, None) is None
    assert _resolve_external_base_dir(ext_huge, tmp_path, None) == tmp_path

    # keep_external_data=True with weight_store=None must raise
    with pytest.raises(ValueError, match="derived_weight_store is None"):
        _make_cast_initializer(
            ext_huge, "c_out", "fp16", TensorProto.FLOAT16, base_dir=tmp_path, keep_external_data=True
        )

    # Inline FP16 overflow must raise
    ovf = numpy_helper.from_array(np.array([1e6], dtype=np.float32), "ovf")
    with pytest.raises(ValueError, match="finite-to-infinite overflow"):
        _make_cast_initializer(ovf, "ovf16", "fp16", TensorProto.FLOAT16)

    # BF16 cast helper & None source tensor
    ok_init = numpy_helper.from_array(np.array([1.5, -2.0], dtype=np.float32), "ok")
    bf_init = _make_cast_initializer(ok_init, "ok_bf", "bf16", TensorProto.BFLOAT16)
    assert bf_init.data_type == TensorProto.BFLOAT16
    assert _make_cast_value_tensor(None, "fp16", TensorProto.FLOAT16).data_type == TensorProto.FLOAT16
    assert _make_cast_value_tensor(None, "bf16", TensorProto.BFLOAT16).data_type == TensorProto.BFLOAT16
    assert _make_cast_value_tensor(ok_init, "fp16", TensorProto.FLOAT16).data_type == TensorProto.FLOAT16
    # External tensor value without readable file falls back to metadata hash + raises on load
    with pytest.raises(FileNotFoundError):
        _make_cast_value_tensor(ext_huge, "fp16", TensorProto.FLOAT16, base_dir=tmp_path)


def test_legality_infer_types_and_nested_subgraph_checks() -> None:
    from markat.backends import TargetBackendProfile
    from markat.resolve.legality import _check_graph_nodes_legality, _infer_graph_elem_types

    w_i8 = numpy_helper.from_array(np.ones((2, 2), dtype=np.int8), "w_i8")
    zp_u8 = numpy_helper.from_array(np.array(128, dtype=np.uint8), "zp_u8")
    s_f32 = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s_f32")
    g = helper.make_graph(
        [
            helper.make_node("Constant", [], ["ci"], value_int=5),
            helper.make_node("Constant", [], ["cf"], value_float=1.5),
            helper.make_node("ConstantOfShape", ["ci"], ["cos_t"]),
            helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xz"]),
            helper.make_node("MatMulInteger", ["xq", "w_i8", "xz", "zp_u8"], ["yi"]),
            helper.make_node("QuantizeLinear", ["x", "s_f32", "zp_u8"], ["qu8"]),
            helper.make_node("DequantizeLinear", ["qu8", "s_f32", "zp_u8"], ["dq"]),
            helper.make_node("Where", ["cond", "dq", "x"], ["w_out"]),
            helper.make_node("Gather", ["w_out", "ci"], ["g_out"]),
        ],
        "leg_inf",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, [1, 2]),
        ],
        [helper.make_tensor_value_info("g_out", TensorProto.FLOAT, [1, 2])],
        initializer=[w_i8, zp_u8, s_f32],
    )
    et = _infer_graph_elem_types(g)
    assert et["ci"] == TensorProto.INT64
    assert et["cf"] == TensorProto.FLOAT
    assert et["cos_t"] == TensorProto.FLOAT
    assert et["xq"] == TensorProto.UINT8
    assert et["xs"] == TensorProto.FLOAT
    assert et["yi"] == TensorProto.INT32
    assert et["qu8"] == TensorProto.UINT8
    assert et["dq"] == TensorProto.FLOAT
    assert et["g_out"] == TensorProto.FLOAT

    # Nested If branch with illegal op for TRT must be caught recursively.
    bad_branch = helper.make_graph(
        [helper.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"])],
        "bad_then",
        [],
        [helper.make_tensor_value_info("q", TensorProto.UINT8, [1, 2])],
    )
    ok_branch = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["q"])],
        "ok_else",
        [],
        [helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 2])],
    )
    if_g = helper.make_graph(
        [helper.make_node("If", ["cond"], ["q"], then_branch=bad_branch, else_branch=ok_branch)],
        "if_outer",
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
        ],
        [helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 2])],
    )
    reason = _check_graph_nodes_legality(if_g, TargetBackendProfile.tensorrt_gpu())
    assert reason is not None and "If.then_branch" in reason

    # QOperator check
    qop_g = helper.make_graph(
        [helper.make_node("QLinearMatMul", ["x", "s", "z", "w", "s", "z", "s", "z"], ["y"])],
        "qop",
        [],
        [],
    )
    assert "QLinearMatMul" in (_check_graph_nodes_legality(qop_g, TargetBackendProfile.tensorrt_gpu()) or "")

    # UINT8 QDQ rejected on symmetric-only profile
    u8_qdq_g = helper.make_graph(
        [helper.make_node("DequantizeLinear", ["qu8", "s_f32", "zp_u8"], ["y"])],
        "u8_qdq",
        [helper.make_tensor_value_info("qu8", TensorProto.UINT8, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[s_f32, zp_u8],
    )
    assert "UINT8 DequantizeLinear" in (_check_graph_nodes_legality(u8_qdq_g, TargetBackendProfile.cuda_gpu()) or "")


def test_onnx_importer_and_external_data_nested_graphs(tmp_path: Path) -> None:
    from markat.ponnx.onnx_importer import _build_chunk_graph, _collect_subgraph_free_inputs

    sub_g = helper.make_graph(
        [helper.make_node("Add", ["outer_in", "local_in"], ["sub_out"])],
        "sub_free",
        [helper.make_tensor_value_info("local_in", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("sub_out", TensorProto.FLOAT, [1, 2])],
    )
    out_order: list[str] = []
    _collect_subgraph_free_inputs(sub_g, out_order, set())
    assert out_order == ["outer_in"]

    if_node = helper.make_node("If", ["cond"], ["y"], then_branch=sub_g, else_branch=sub_g)
    chunk_g, chunk_in, chunk_out = _build_chunk_graph(
        [if_node],
        site_id="s0",
        vi_map={
            "cond": helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            "outer_in": helper.make_tensor_value_info("outer_in", TensorProto.FLOAT, [1, 2]),
            "y": helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2]),
        },
        init_by_name={},
        outer_outputs={"y"},
        all_consumers={"y": 1},
    )
    assert "outer_in" in chunk_in and chunk_out == ["y"]
    assert len(chunk_g.output) == 1

    # Stream external data with sparse initializer, TENSOR/TENSORS/SPARSE_TENSOR/GRAPH/GRAPHS attrs
    vals = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "sp_v")
    idxs = numpy_helper.from_array(np.array([0, 3], dtype=np.int64), "sp_i")
    sp_t = helper.make_sparse_tensor(vals, idxs, [4])
    big_t = numpy_helper.from_array(np.ones((256, 256), dtype=np.float32), "big_t")
    sub_attr_g = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "sg",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [256, 256])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [256, 256])],
        initializer=[big_t],
    )
    c_node = helper.make_node(
        "Custom",
        ["x"],
        ["y"],
        t_a=big_t,
        ts_a=[big_t],
        sp_a=sp_t,
        sps_a=[sp_t],
        g_a=sub_attr_g,
        gs_a=[sub_attr_g],
    )
    m = helper.make_model(
        helper.make_graph(
            [c_node],
            "ext_full",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [256, 256])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [256, 256])],
            sparse_initializer=[sp_t],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    out_p = tmp_path / "full.onnx"
    write_model_external_streaming(m, out_p)
    assert out_p.is_file() and (tmp_path / "full.onnx.data").stat().st_size > 0


# ---------------------------------------------------------------------------
# 5. Wave 3: corpus_audit, resolve.cache, resolve.trt, verifier fidelity, profiles, cpp_runner
# ---------------------------------------------------------------------------


def test_corpus_audit_sqnr_and_cosine_helpers() -> None:
    from markat.ponnx.corpus_audit import _compute_cosine, _compute_sqnr_db

    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert np.isinf(_compute_sqnr_db(a, a))
    assert np.isinf(_compute_sqnr_db(a, np.array([1.0, np.nan, 3.0], dtype=np.float32)))
    assert _compute_sqnr_db(a, np.array([1.0, 2.0], dtype=np.float32)) == float("-inf")
    assert _compute_cosine(a, a) == pytest.approx(1.0)
    assert _compute_cosine(a, np.array([1.0, np.nan, 3.0], dtype=np.float32)) == 0.0
    assert _compute_sqnr_db(np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)) == float("-inf")


def test_resolve_cache_provider_options_and_oracle_extraction() -> None:
    from markat.benchmark.oracle import JaxXlaOracle, RemoteHilOracle, TrtexecOracle
    from markat.resolve.cache import _extract_provider_options_from_oracle, _normalize_provider_options

    assert _normalize_provider_options({"b": 2, "a": 1}) == (("a", "1"), ("b", "2"))
    assert _normalize_provider_options([("b", "2"), ("a", "1")]) == (("a", "1"), ("b", "2"))
    with pytest.raises(ValueError, match="2-tuples"):
        _normalize_provider_options([("only_one",)])
    with pytest.raises(ValueError, match="mapping or sequence"):
        _normalize_provider_options(123)

    trt_opts = _extract_provider_options_from_oracle(TrtexecOracle(extra_args=("--fp16",)))
    assert any(k == "extra_args" for k, _ in trt_opts)
    jax_opts = _extract_provider_options_from_oracle(JaxXlaOracle(backend="cpu"))
    assert any(k == "backend" for k, _ in jax_opts)
    hil_opts = _extract_provider_options_from_oracle(
        RemoteHilOracle(target="ssh://dev", transport=lambda *_a, **_kw: [])
    )
    assert any(k == "target" for k, _ in hil_opts)
    custom = SimpleNamespace(provider_options={"k": "v"}, benchmark=lambda *_a, **_kw: None)
    assert ("k", "v") in _extract_provider_options_from_oracle(custom)


def test_resolve_trt_precision_signals_and_tag() -> None:
    from markat.resolve.trt import _candidate_precision_tag, _collect_graph_precision_signals

    sub_g = helper.make_graph(
        [helper.make_node("Cast", ["x"], ["y"], to=TensorProto.BFLOAT16)],
        "sg",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [1, 2])],
    )
    fn = helper.make_function(
        domain="local.t",
        fname="f",
        inputs=["a"],
        outputs=["b"],
        nodes=[helper.make_node("Cast", ["a"], ["b"], to=TensorProto.FLOAT16)],
        opset_imports=[helper.make_opsetid("", 18)],
    )
    g = helper.make_graph(
        [helper.make_node("If", ["cond"], ["y"], then_branch=sub_g, else_branch=sub_g)],
        "outer",
        [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[numpy_helper.from_array(np.ones((2,), dtype=np.float16), "wf16")],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)], functions=[fn])
    ops, dts = _collect_graph_precision_signals(m.graph)
    assert "Cast" in ops and TensorProto.BFLOAT16 in dts and TensorProto.FLOAT16 in dts
    assert _candidate_precision_tag(m, {"precision": "custom"}) == "custom"
    assert _candidate_precision_tag(m) in ("fp16", "bf16")

    g_dyn = helper.make_graph(
        [helper.make_node("DynamicQuantizeLinear", ["x"], ["q", "s", "z"])],
        "dg",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("q", TensorProto.UINT8, [1, 2])],
    )
    assert _candidate_precision_tag(helper.make_model(g_dyn)) == "int8_dynamic"


def test_verifier_fidelity_int_bool_empty_and_nonfinite() -> None:
    from markat.ponnx.verifier import _compute_output_fidelity

    # Exact bool mismatch & match
    m_b_ok, e_b_ok = _compute_output_fidelity([np.array([True, False])], [np.array([True, False])])
    assert e_b_ok == "" and m_b_ok.sqnr_db == 120.0
    m_b_bad, e_b_bad = _compute_output_fidelity([np.array([True, False])], [np.array([False, False])])
    assert "Exact mismatch" in e_b_bad and m_b_bad.max_abs_error == 1.0

    # Int dtype mismatch & value mismatch
    _, e_dt = _compute_output_fidelity([np.array([1], dtype=np.int32)], [np.array([1], dtype=np.int64)])
    assert "dtype mismatch" in e_dt
    m_i_bad, e_i_bad = _compute_output_fidelity([np.array([1, 5], dtype=np.int64)], [np.array([1, 8], dtype=np.int64)])
    assert "Exact mismatch" in e_i_bad and m_i_bad.max_abs_error == 3.0

    # Unsupported dtype pair & NaN & empty float
    _, e_unsup = _compute_output_fidelity([np.array(["a"])], [np.array(["a"])])
    assert "unsupported output dtype pair" in e_unsup
    _, e_nan = _compute_output_fidelity([np.array([1.0], dtype=np.float32)], [np.array([np.nan], dtype=np.float32)])
    assert "Non-finite" in e_nan
    m_empty, e_empty = _compute_output_fidelity([np.zeros((0,), dtype=np.float32)], [np.zeros((0,), dtype=np.float32)])
    assert e_empty == "" and m_empty.sqnr_db == 120.0


# ---------------------------------------------------------------------------
# 6. Wave 4: stage2 oracle/cost_vec, profiles YAML validation, cpp_runner, pipeline
# ---------------------------------------------------------------------------


def test_stage2_resolve_oracle_providers_and_tensor_bytes() -> None:
    from markat.benchmark.oracle import MockRuntimeOracle, RemoteHilOracle, TrtexecOracle
    from markat.resolve.stage2 import _resolve_oracle_providers, _tensor_proto_byte_count

    assert _resolve_oracle_providers(MockRuntimeOracle()) == ["CPUExecutionProvider"]
    assert _resolve_oracle_providers(SimpleNamespace(ep_name="CPUExecutionProvider", benchmark=lambda *_a: None)) == [
        "CPUExecutionProvider"
    ]
    assert _resolve_oracle_providers(SimpleNamespace(backend="mlas", benchmark=lambda *_a: None)) == [
        "CPUExecutionProvider"
    ]
    with pytest.raises(RuntimeError, match="not a CPU ORT oracle"):
        _resolve_oracle_providers(TrtexecOracle())
    with pytest.raises(RuntimeError, match="not a CPU ORT oracle"):
        _resolve_oracle_providers(RemoteHilOracle(target="ssh://d", transport=lambda *_a: []))
    with pytest.raises(RuntimeError, match="non-CPU backend"):
        _resolve_oracle_providers(SimpleNamespace(backend="cuda", benchmark=lambda *_a: None))
    with pytest.raises(RuntimeError, match="not explicitly a CPU ORT oracle"):
        _resolve_oracle_providers(SimpleNamespace(benchmark=lambda *_a: None))

    # _tensor_proto_byte_count with external length, bad length fallback, and zero dim
    ext_ok = _make_ext_tensor("e1", [2, 2])
    assert _tensor_proto_byte_count(ext_ok) == 16
    ext_bad = TensorProto()
    ext_bad.name = "e2"
    ext_bad.data_type = TensorProto.FLOAT16
    ext_bad.dims.extend([2, 3])
    ext_bad.data_location = TensorProto.EXTERNAL
    ext_bad.external_data.add(key="length", value="not_int")
    assert _tensor_proto_byte_count(ext_bad) == 12
    ext_zero = TensorProto()
    ext_zero.name = "e3"
    ext_zero.data_type = TensorProto.FLOAT
    ext_zero.dims.extend([0, 4])
    ext_zero.data_location = TensorProto.EXTERNAL
    assert _tensor_proto_byte_count(ext_zero) == 0


def test_profiles_yaml_validation_and_cpp_runner_errors(tmp_path: Path) -> None:
    from markat.backends.profiles import (
        _require_float,
        _require_str_list,
        _validate_hardware_dict,
    )
    from markat.robotics.cpp_runner import _format_cpp_float32_literal, _validate_f32_finite

    p = tmp_path / "t.yaml"
    with pytest.raises(ValueError, match="must be a float"):
        _require_float({"f": True}, "f", 1.0, p)
    with pytest.raises(ValueError, match="must be finite"):
        _require_float({"f": float("inf")}, "f", 1.0, p)
    with pytest.raises(ValueError, match="must be > 0"):
        _require_float({"f": 0.0}, "f", 1.0, p, strictly_positive=True)
    with pytest.raises(ValueError, match="must be >="):
        _require_float({"f": -1.0}, "f", 1.0, p, min_value=0.0)
    with pytest.raises(ValueError, match="must be <="):
        _require_float({"f": 10.0}, "f", 1.0, p, max_value=5.0)
    with pytest.raises(ValueError, match="list of non-empty strings"):
        _require_str_list({"s": ["ok", ""]}, "s", [], p)
    with pytest.raises(ValueError, match="non-empty list"):
        _require_str_list({"s": []}, "s", [], p, allow_empty=False)
    with pytest.raises(ValueError, match="must be a mapping"):
        _validate_hardware_dict({"hardware": "bad"}, p)
    with pytest.raises(ValueError, match="Unknown hardware key"):
        _validate_hardware_dict({"hardware": {"bogus": 1}}, p)
    with pytest.raises(ValueError, match="non-empty string"):
        _validate_hardware_dict({"hardware": {"name": "  "}}, p)

    # cpp_runner float32 literal & validation errors
    assert _format_cpp_float32_literal(-0.0) == "-0.0f"
    assert _format_cpp_float32_literal(0.0) == "0.0f"
    assert _format_cpp_float32_literal(2.0) == "2.0f"
    with pytest.raises(ValueError, match="overflows"):
        _format_cpp_float32_literal(1e50)
    with pytest.raises(ValueError, match="underflows"):
        _format_cpp_float32_literal(1e-60)
    with pytest.raises(ValueError, match="finite float"):
        _validate_f32_finite("dt", True)
    with pytest.raises(ValueError, match="overflows"):
        _validate_f32_finite("dt", 1e50)
    with pytest.raises(ValueError, match="underflows"):
        _validate_f32_finite("dt", 1e-60)


def test_pipeline_synthesize_inputs_and_oracle_ep_validation() -> None:
    from markat.benchmark.oracle import MockRuntimeOracle
    from markat.resolve.pipeline import _validate_caller_oracle_ep, synthesize_ponnx_input_feed

    g = helper.make_graph(
        [helper.make_node("Identity", ["f"], ["f_out"])],
        "syn_g",
        [
            helper.make_tensor_value_info("f", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("b", TensorProto.BOOL, [1, 2]),
            helper.make_tensor_value_info("i", TensorProto.INT64, [1, 2]),
        ],
        [helper.make_tensor_value_info("f_out", TensorProto.FLOAT, [1, 2])],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    feed = synthesize_ponnx_input_feed(m, seed=7)
    assert feed["f"].dtype == np.float32 and feed["b"].dtype == np.bool_ and feed["i"].dtype == np.int64
    with pytest.raises(ValueError, match="seed must be an integer"):
        synthesize_ponnx_input_feed(m, seed=True)
    with pytest.raises(ValueError, match="MockRuntimeOracle cannot be used"):
        _validate_caller_oracle_ep(MockRuntimeOracle(), "CUDAExecutionProvider")


def test_exporter_whole_site_precision_dtype_inference_and_fp16_overflow() -> None:
    from markat.ponnx.exporter import _build_whole_site_precision_candidate

    k_val = numpy_helper.from_array(np.array([1], dtype=np.int64), "k_val")
    ovf = numpy_helper.from_array(np.array([1e6, 1.0], dtype=np.float32), "ovf_w")
    c_ovf = numpy_helper.from_array(np.array([1e6], dtype=np.float32), "c_ovf")
    w_ok = numpy_helper.from_array(np.eye(2, dtype=np.float32), "w_ok")
    g = helper.make_graph(
        [
            helper.make_node("Constant", [], ["c_big"], value=c_ovf),
            helper.make_node("Add", ["x", "ovf_w"], ["ovf_out"]),
            helper.make_node("MatMul", ["x", "w_ok"], ["mm_o"]),
            helper.make_node("TopK", ["mm_o", "k_val"], ["tk_v", "tk_i"]),
            helper.make_node("MaxPool", ["img"], ["mp_v", "mp_i"], kernel_shape=[1, 1]),
            helper.make_node("Dropout", ["mm_o"], ["dr_v", "dr_m"]),
            helper.make_node("Unique", ["mm_o"], ["uq_v", "uq_i", "uq_inv", "uq_cnt"]),
            helper.make_node("Equal", ["mm_o", "mm_o"], ["eq_o"]),
            helper.make_node("OneHot", ["k_val", "k_val", "mm_o"], ["oh_o"]),
            helper.make_node("Multinomial", ["mm_o"], ["mn_o"], dtype=TensorProto.INT32),
            helper.make_node("RandomNormal", [], ["rn_o"], shape=[1, 2], dtype=TensorProto.FLOAT),
            helper.make_node("RandomNormalLike", ["mm_o"], ["rnl_o"], dtype=TensorProto.FLOAT),
            helper.make_node("RandomUniformLike", ["mm_o"], ["rul_o"]),
            helper.make_node("EyeLike", ["img2d"], ["el_o"]),
            helper.make_node("EyeLike", ["img2d"], ["el_dt"], dtype=TensorProto.FLOAT),
            helper.make_node("Range", ["k_val", "k_val", "k_val"], ["rg_o"]),
            helper.make_node("CastLike", ["mm_o", "tk_i"], ["cl_o"]),
            helper.make_node("StringNormalizer", ["str_in"], ["sn_o"]),
            helper.make_node("ConstantOfShape", ["k_val"], ["cos_o"], value=numpy_helper.from_array(np.array([1.0], dtype=np.float32))),
            helper.make_node("Where", ["eq_o", "mm_o", "dr_v"], ["wh_o"]),
            helper.make_node("Identity", ["wh_o"], ["y"]),
        ],
        "dtype_inf_site",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("img", TensorProto.FLOAT, [1, 1, 2, 2]),
            helper.make_tensor_value_info("img2d", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("str_in", TensorProto.STRING, [1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[k_val, ovf, w_ok],
    )
    cand = _build_whole_site_precision_candidate(
        g,
        precision="fp16",
        base_weights={},
        recipe_table={},
        site_recipes={},
        site_id="s_inf",
        cand_idx=1,
        act_input_names=["x", "img", "img2d", "str_in"],
        weight_names_set={"ovf_w", "w_ok"},
    )
    # Overflowing initializer must remain FLOAT32 rather than becoming Inf in FP16.
    ovf_nodes = [n for n in cand.node if n.op_type == "Add" and "ovf_w" in n.input]
    assert len(ovf_nodes) == 1
    ovf_inits = [i for i in cand.initializer if i.name == "ovf_w"]
    assert len(ovf_inits) == 1 and ovf_inits[0].data_type == TensorProto.FLOAT


# ---------------------------------------------------------------------------
# 7. Wave 6: oracle, verifier, cache, regimes, probe, stage2 validation
# ---------------------------------------------------------------------------


def test_oracle_ep_error_openvino_inline_trtexec_hil_and_jax_lower(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sys

    assert oracle_mod._is_ep_execution_error(oracle_mod.EpCandidateExecutionError("boom")) is True
    assert oracle_mod._is_ep_execution_error(oracle_mod.EpProviderMismatchError("ep missing")) is False
    assert oracle_mod._is_ep_execution_error(RuntimeError("arbitrary runtime bug")) is False
    assert oracle_mod._is_ep_execution_error(ValueError("prog bug")) is False

    # _inline_external_data_for_openvino passthrough & actual inline
    w = numpy_helper.from_array(np.eye(2, dtype=np.float32), "w")
    g = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "ov_inl",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[w],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    ov_path = tmp_path / "ov_ext.onnx"
    write_model_external_streaming(m, ov_path)
    assert oracle_mod._inline_external_data_for_openvino(str(ov_path), "CPUExecutionProvider") == str(ov_path)
    inlined = oracle_mod._inline_external_data_for_openvino(str(ov_path), "OpenVINOExecutionProvider")
    assert isinstance(inlined, bytes) and len(inlined) > 0

    # TrtexecOracle: external-data ModelProto rejection, missing file, non-zero exit, stdout fallback
    ext_t = _make_ext_tensor("ext_w", [2, 2])
    m_ext = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "ext_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            initializer=[ext_t],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    trt_err = oracle_mod.TrtexecOracle(
        trtexec_bin="fake_trtexec",
        runner=lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="bad engine"),
    )
    with pytest.raises(ValueError, match="external data"):
        trt_err.benchmark(m_ext, {"x": np.zeros((1, 2), dtype=np.float32)})
    with pytest.raises(FileNotFoundError, match="ONNX artifact not found"):
        trt_err.benchmark(tmp_path / "nope.onnx", {"x": np.zeros((1, 2), dtype=np.float32)})
    with pytest.raises(RuntimeError, match="exit code 1"):
        trt_err.benchmark(m, {"x": np.zeros((1, 2), dtype=np.float32)}, warmup_iters=0, timed_iters=1)

    def _fake_trt_times(cmd: list[str], **_kw: object) -> SimpleNamespace:
        for arg in cmd:
            if arg.startswith("--exportTimes="):
                Path(arg.split("=", 1)[1]).write_text(
                    json.dumps([{"computeMs": 1.25}, {"latencyMs": 1.5}]), encoding="utf-8"
                )
            if arg.startswith("--exportProfile="):
                Path(arg.split("=", 1)[1]).write_text(json.dumps([{"name": "op0"}]), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    trt_ok = oracle_mod.TrtexecOracle(
        trtexec_bin="fake_trtexec",
        timing_cache_file=str(tmp_path / "t.cache"),
        runner=_fake_trt_times,
    )
    st = trt_ok.benchmark(
        m, {"x": np.zeros((1, 2), dtype=np.float32)}, warmup_iters=0, timed_iters=2, enable_profiling=True
    )
    assert st.num_samples == 2 and st.profile_trace_opt == [{"name": "op0"}]

    # RemoteHilOracle: bytes/ModelProto external data & missing file errors
    hil = oracle_mod.RemoteHilOracle(transport=lambda *_a: {"mean_ms": 1.0, "p50_ms": 1.0, "p95_ms": 1.0, "p99_ms": 1.0, "std_ms": 0.0, "ci_low_ms": 1.0, "ci_high_ms": 1.0, "num_samples": 1})
    with pytest.raises(ValueError, match="external data"):
        hil.benchmark(m_ext.SerializeToString(), {})
    with pytest.raises(ValueError, match="external data"):
        hil.benchmark(m_ext, {})
    with pytest.raises(FileNotFoundError, match="ONNX artifact not found"):
        hil.benchmark(tmp_path / "nope.onnx", {})

    # JaxXlaOracle._lower_onnx_to_jax (onnx2jax tuple, callable, invalid, jaxonnxruntime config restore)
    jo = oracle_mod.JaxXlaOracle(backend="cpu")
    fn_t = jo._lower_onnx_to_jax(m, "onnx2jax", SimpleNamespace(convert=lambda _m: (lambda p, x: x + p, 3)), [])
    assert fn_t(2) == 5
    fn_c = jo._lower_onnx_to_jax(m, "onnx2jax", SimpleNamespace(convert=lambda _m: (lambda x: x * 2)), [])
    assert fn_c(4) == 8
    with pytest.raises(TypeError, match="unsupported object"):
        jo._lower_onnx_to_jax(m, "onnx2jax", SimpleNamespace(convert=lambda _m: 42), [])

    class _Cfg:
        def __init__(self) -> None:
            self.values = {"jaxort_only_allow_initializers_as_static_args": True}

        def update(self, k: str, v: bool) -> None:
            self.values[k] = v

    cfg = _Cfg()
    fake_conv = SimpleNamespace(
        config=cfg,
        call_onnx_model=lambda _proto, _args: (lambda p, xs: xs[0] + p, 10),
    )
    fn_j = jo._lower_onnx_to_jax(m, "jaxonnxruntime", fake_conv, [np.zeros((1, 2), dtype=np.float32)])
    assert fn_j(5) == 15
    assert cfg.values["jaxort_only_allow_initializers_as_static_args"] is True

    # Ensure _probe_jax_tpu handles missing devices, errors, and non-finite outputs
    from markat.backends.probe import _probe_jax_tpu, probe_ep_capabilities

    with pytest.raises(ValueError, match="opset_version"):
        probe_ep_capabilities("CPUExecutionProvider", opset_version=True)

    missing_res = probe_ep_capabilities("DefinitelyFakeEP", use_cache=False)
    assert missing_res.active is False

    fake_jnp = SimpleNamespace(
        float16="f16",
        bfloat16="bf16",
        ones=lambda shape, dtype=None: np.ones(shape, dtype=np.float32),
        eye=lambda n, dtype=None: np.eye(n, dtype=np.float32),
        matmul=lambda a, b: a @ b,
    )

    class _FakeOut:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def block_until_ready(self) -> None:
            return None

        def __array__(self, dtype: object = None) -> np.ndarray:
            return np.asarray(self._arr, dtype=dtype)

    monkeypatch.setitem(
        sys.modules,
        "jax",
        SimpleNamespace(
            __version__="0.0-test",
            devices=lambda _kind: [],
            jit=lambda fn: fn,
            device_put=lambda x, device=None: x,
            numpy=fake_jnp,
        ),
    )
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    assert _probe_jax_tpu("JaxXlaExecutionProvider").active is False

    monkeypatch.setitem(
        sys.modules,
        "jax",
        SimpleNamespace(
            __version__="0.0-test",
            devices=lambda _kind: [object()],
            jit=lambda fn: (lambda a, b: _FakeOut(np.full((4, 4), np.nan, dtype=np.float32))),
            device_put=lambda x, device=None: x,
            numpy=fake_jnp,
        ),
    )
    nf_res = _probe_jax_tpu("JaxXlaExecutionProvider")
    assert nf_res.active is True and nf_res.supports_fp16 is False and nf_res.supports_bf16 is False
    assert any("non-finite" in d for d in nf_res.diagnostics)

    monkeypatch.setitem(
        sys.modules,
        "jax",
        SimpleNamespace(
            __version__="0.0-test",
            devices=lambda _kind: (_ for _ in ()).throw(RuntimeError("tpu init fail")),
            numpy=fake_jnp,
        ),
    )
    err_res = _probe_jax_tpu("JaxXlaExecutionProvider")
    assert err_res.active is False and any("tpu init fail" in d for d in err_res.diagnostics)


def test_verifier_fidelity_boundaries_and_determinism_checks(tmp_path: Path) -> None:
    from markat.ponnx.verifier import _check_determinism, _compute_output_fidelity

    # Zero ref vs non-zero cand -> inf rel_l2, sqnr 0.0, cos 0.0
    m_z, e_z = _compute_output_fidelity([np.zeros(2, dtype=np.float32)], [np.ones(2, dtype=np.float32)])
    assert e_z == "" and np.isinf(m_z.relative_l2_error) and m_z.sqnr_db == 0.0 and m_z.cosine_similarity == 0.0

    # Zero ref vs zero cand -> rel_l2 0.0, sqnr 120.0, cos 1.0
    m_zz, e_zz = _compute_output_fidelity([np.zeros(2, dtype=np.float32)], [np.zeros(2, dtype=np.float32)])
    assert e_zz == "" and m_zz.sqnr_db == 120.0 and m_zz.cosine_similarity == 1.0

    # Tiny diff (<= 1e-12 * ref_norm) -> sqnr capped at 120.0
    r_big = np.array([1.0, 2.0], dtype=np.float64)
    c_tiny = r_big + 1e-14
    m_t, e_t = _compute_output_fidelity([r_big], [c_tiny])
    assert e_t == "" and m_t.sqnr_db == 120.0

    # _check_determinism error paths + hex digest match/mismatch
    h = "a" * 64
    assert _check_determinism(h, h) == (True, "")
    ok_mm, err_mm = _check_determinism(h, "b" * 64)
    assert not ok_mm and "mismatch" in err_mm
    ok_dir, err_dir = _check_determinism(h, tmp_path)
    assert not ok_dir and "directory" in err_dir
    ok_dir_s, err_dir_s = _check_determinism(h, str(tmp_path))
    assert not ok_dir_s and "directory" in err_dir_s
    ok_miss, err_miss = _check_determinism(h, tmp_path / "missing.ponnx")
    assert not ok_miss and "not found" in err_miss
    ok_miss_s, err_miss_s = _check_determinism(h, str(tmp_path / "missing.ponnx"))
    assert not ok_miss_s and "not found" in err_miss_s


def test_cache_corrupt_entry_sparse_hash_and_regimes_validation(tmp_path: Path) -> None:
    from markat.benchmark.oracle import compute_latency_stats
    from markat.resolve.cache import HardwareFingerprint, TimingCache, TimingCacheKey
    from markat.resolve.regimes import RegimeSpec, _specialize_model_for_regime, resolve_regimes
    from markat.resolve.screener import Stage1ScreeningResult
    from markat.resolve.stage2 import resolve_whole_graph

    # _stream_model_hash with sparse_tensor / sparse_tensors / quantization_annotation / fn attr_proto
    vals = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "sv")
    idxs = numpy_helper.from_array(np.array([0], dtype=np.int64), "si")
    sp_t = helper.make_sparse_tensor(vals, idxs, [2])
    node = helper.make_node("Custom", ["x"], ["y"], sp_a=sp_t, sps_a=[sp_t])
    g = helper.make_graph(
        [node],
        "sp_hash",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        sparse_initializer=[sp_t],
    )
    qa = g.quantization_annotation.add()
    qa.tensor_name = "x"
    fn = helper.make_function(
        domain="d", fname="f", inputs=["a"], outputs=["b"],
        nodes=[helper.make_node("Identity", ["a"], ["b"])],
        opset_imports=[helper.make_opsetid("", 18)],
    )
    ap = fn.attribute_proto.add()
    ap.name = "p"
    ap.type = onnx.AttributeProto.INT
    ap.i = 1
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)], functions=[fn])
    assert len(_stream_model_hash(m)) == 64

    # TimingCache put + corrupt file warning + validation errors
    hw = HardwareFingerprint.detect()
    with pytest.raises(ValueError, match="warmup_iters"):
        TimingCacheKey("0" * 64, (("x", (1, 2)),), hw.ep_name, hw.ep_version, hw.fingerprint_id(), warmup_iters=-1)
    with pytest.raises(ValueError, match="timed_iters"):
        TimingCacheKey("0" * 64, (("x", (1, 2)),), hw.ep_name, hw.ep_version, hw.fingerprint_id(), timed_iters=-1)
    with pytest.raises(ValueError, match="enable_profiling"):
        TimingCacheKey("0" * 64, (("x", (1, 2)),), hw.ep_name, hw.ep_version, hw.fingerprint_id(), **{"enable_profiling": "yes"})

    cache = TimingCache(cache_dir=tmp_path / "tcache")
    key = TimingCacheKey(
        subgraph_hash="0" * 64,
        input_shapes=(("x", (1, 2)),),
        ep_name=hw.ep_name,
        ep_version=hw.ep_version,
        device_fingerprint=hw.fingerprint_id(),
        warmup_iters=1,
        timed_iters=2,
    )
    stats = compute_latency_stats([1.0, 1.1])
    entry_path = cache.put(key, stats, op_signature=("Identity",), metadata={"k": "v"})
    assert entry_path is not None and entry_path.is_file()
    assert cache.has(key) is True
    # Corrupt entry on disk and load in a fresh TimingCache
    entry_path.write_text("{corrupt", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="Skipping corrupt timing cache entry"):
        fresh = TimingCache(cache_dir=tmp_path / "tcache")
    with pytest.warns(RuntimeWarning, match="Ignoring corrupt timing cache entry"):
        assert fresh.get(key) is None

    # _specialize_model_for_regime validation + bool/int/missing shape paths
    rm = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["f"], ["o"])],
            "rg",
            [
                helper.make_tensor_value_info("f", TensorProto.FLOAT, [1, 2]),
                helper.make_tensor_value_info("b", TensorProto.BOOL, [1, 2]),
                helper.make_tensor_value_info("i", TensorProto.INT64, [1, 2]),
            ],
            [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    spec_ok = RegimeSpec(name="r1", input_shapes={"f": (2, 2)})
    _, feed = _specialize_model_for_regime(rm, spec_ok, seed=0)
    assert feed["f"].shape == (2, 2) and feed["b"].dtype == np.bool_ and feed["i"].dtype == np.int64
    with pytest.raises(ValueError, match="seed must be an integer"):
        _specialize_model_for_regime(rm, spec_ok, seed=True)
    with pytest.raises(ValueError, match="unknown model inputs"):
        _specialize_model_for_regime(rm, RegimeSpec(name="bad", input_shapes={"nope": (1,)}), seed=0)
    with pytest.raises(ValueError, match="rank"):
        _specialize_model_for_regime(rm, RegimeSpec(name="rk", input_shapes={"f": (1, 2, 3)}), seed=0)

    # resolve_regimes validation guards
    with pytest.raises(ValueError, match="fallback_to_cpu=True is forbidden"):
        resolve_regimes(rm, [spec_ok], output_dir=tmp_path / "o", fallback_to_cpu=True)
    with pytest.raises(ValueError, match="non-empty"):
        resolve_regimes(rm, [], output_dir=tmp_path / "o")
    with pytest.raises(ValueError, match="model_name"):
        resolve_regimes(rm, [spec_ok], output_dir=tmp_path / "o", model_name="bad name!")
    with pytest.raises(ValueError, match="budget"):
        resolve_regimes(rm, [spec_ok], output_dir=tmp_path / "o", budget=0)
    with pytest.raises(ValueError, match="Duplicate regime names"):
        resolve_regimes(rm, [spec_ok, spec_ok], output_dir=tmp_path / "o")
    with pytest.raises(ValueError, match="default_regime"):
        resolve_regimes(rm, [spec_ok], output_dir=tmp_path / "o", default_regime="missing")

    # resolve_whole_graph argument validation guards
    dummy_s1 = Stage1ScreeningResult(
        winner_choices={},
        rankings={},
        relative_latency_shares={},
    )
    dummy_o = oracle_mod.MockRuntimeOracle()
    with pytest.raises(ValueError, match="max_evaluations"):
        resolve_whole_graph(rm, dummy_s1, dummy_o, {}, max_evaluations=0)
    with pytest.raises(ValueError, match="max_parity_bisect_probes"):
        resolve_whole_graph(rm, dummy_s1, dummy_o, {}, max_parity_bisect_probes=-1)
    with pytest.raises(ValueError, match="alpha"):
        resolve_whole_graph(rm, dummy_s1, dummy_o, {}, alpha=1.5)
    with pytest.raises(ValueError, match="seed"):
        resolve_whole_graph(rm, dummy_s1, dummy_o, {}, seed=True)
    with pytest.raises(ValueError, match="warmup_iters"):
        resolve_whole_graph(rm, dummy_s1, dummy_o, {}, warmup_iters=-1)
    with pytest.raises(ValueError, match="timed_iters"):
        resolve_whole_graph(rm, dummy_s1, dummy_o, {}, timed_iters=0)


# ---------------------------------------------------------------------------
# 8. Wave 7: exporter _downcast_fp64_trig_ops, stage2 parity, cache/ext_data
# ---------------------------------------------------------------------------


def test_exporter_downcast_fp64_trig_ops_all_paths() -> None:
    from markat.ponnx.exporter import _downcast_fp64_trig_ops

    c_excl = numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float64), "c_excl")
    i_excl = numpy_helper.from_array(np.array([0.5, 1.5], dtype=np.float64), "i_excl")
    i_shared = numpy_helper.from_array(np.array([0.25, 0.75], dtype=np.float64), "i_shared")

    sub_g = helper.make_graph(
        [helper.make_node("Sin", ["i_shared"], ["sub_sin"])],
        "sub_trig",
        [],
        [helper.make_tensor_value_info("sub_sin", TensorProto.DOUBLE, [2])],
    )
    g = helper.make_graph(
        [
            helper.make_node("Constant", [], ["c_out"], value=c_excl),
            helper.make_node("Cos", ["c_out"], ["cos_elide"]),
            helper.make_node("Cast", ["cos_elide"], ["cos_f32"], to=TensorProto.FLOAT),
            helper.make_node("Sin", ["i_excl"], ["sin_excl"]),
            helper.make_node("Cos", ["x_in"], ["cos_shared"]),
            helper.make_node("Sin", ["x_in"], ["sin_shared"]),
            helper.make_node("Add", ["cos_shared", "sin_shared"], ["sum_d"]),
            helper.make_node("If", ["cond"], ["if_out"], then_branch=sub_g, else_branch=sub_g),
        ],
        "trig_g",
        [
            helper.make_tensor_value_info("x_in", TensorProto.DOUBLE, [2]),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
        ],
        [
            helper.make_tensor_value_info("cos_f32", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("sin_excl", TensorProto.DOUBLE, [2]),
            helper.make_tensor_value_info("sum_d", TensorProto.DOUBLE, [2]),
            helper.make_tensor_value_info("if_out", TensorProto.DOUBLE, [2]),
        ],
        initializer=[i_excl, i_shared],
        value_info=[helper.make_tensor_value_info("c_out", TensorProto.DOUBLE, [2])],
    )
    rewritten = _downcast_fp64_trig_ops(g, prefix="p")
    # 4 top-level trig ops + 2 subgraph branch trig ops
    assert rewritten == 6
    # Exclusive Constant downcasted in place to FLOAT.
    c_node = next(n for n in g.node if n.op_type == "Constant")
    assert c_node.attribute[0].t.data_type == TensorProto.FLOAT
    # Exclusive initializer downcasted in place to FLOAT.
    init_excl = next(i for i in g.initializer if i.name == "i_excl")
    assert init_excl.data_type == TensorProto.FLOAT
    # Redundant Cast(to=FLOAT) after cos_elide was elided.
    assert not any(n.op_type == "Cast" and n.input == ["cos_elide"] for n in g.node)
    # Shared graph input got a single reused Cast(to=FLOAT) feeding both Cos and Sin.
    in_casts = [n for n in g.node if n.op_type == "Cast" and n.input == ["x_in"]]
    assert len(in_casts) == 1 and in_casts[0].attribute[0].i == TensorProto.FLOAT


def test_stage2_parity_error_paths_and_external_base_dir_precedence(tmp_path: Path) -> None:
    from markat.ponnx.external_data import ExternalWeightStore
    from markat.ponnx.materializer import _resolve_external_base_dir
    from markat.resolve.stage2 import _run_ort_outputs, _run_parity_outputs

    m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "p_id",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    # Empty feed: baseline raises, candidate returns None
    with pytest.raises(RuntimeError, match="non-empty mapping"):
        _run_ort_outputs(m, {}, is_baseline=True)
    assert _run_ort_outputs(m, {}, is_baseline=False) is None

    # Input mismatch: baseline raises, candidate returns None
    with pytest.raises(RuntimeError, match="input mismatch"):
        _run_ort_outputs(m, {"wrong": np.zeros((1, 2), dtype=np.float32)}, is_baseline=True)
    assert _run_ort_outputs(m, {"wrong": np.zeros((1, 2), dtype=np.float32)}, is_baseline=False) is None

    # oracle.run_outputs error: baseline raises, candidate returns None
    class _BadRunOracle:
        ep_name = "CPUExecutionProvider"

        def run_outputs(self, _model: object, _feed: object) -> list[np.ndarray]:
            raise RuntimeError("native failure")

        def benchmark(self, *_a: object, **_kw: object) -> object:
            raise AssertionError("unused")

    with pytest.raises(RuntimeError, match="oracle.run_outputs"):
        _run_parity_outputs(m, {"x": np.zeros((1, 2), dtype=np.float32)}, oracle=_BadRunOracle(), is_baseline=True)
    assert _run_parity_outputs(m, {"x": np.zeros((1, 2), dtype=np.float32)}, oracle=_BadRunOracle(), is_baseline=False) is None

    # External base_dir precedence: derived > per-location > caller > store.base_dir
    d_store = tmp_path / "store"
    d_caller = tmp_path / "caller"
    d_loc = tmp_path / "loc"
    d_derived = tmp_path / "derived"
    for d in (d_store, d_caller, d_loc, d_derived):
        d.mkdir()
    store = ExternalWeightStore(m.graph, base_dir=d_store, derived_path=d_derived / "der.bin")
    store._base_dirs["ext.bin"] = d_loc
    tp_ext = _make_ext_tensor("w_ext", [2, 2], loc="ext.bin")
    assert _resolve_external_base_dir(tp_ext, d_caller, store) == d_loc
    tp_other = _make_ext_tensor("w_other", [2, 2], loc="other.bin")
    assert _resolve_external_base_dir(tp_other, d_caller, store) == d_caller
    assert _resolve_external_base_dir(tp_other, None, store) == d_store
    tp_der = store.store_derived("w_der", torch.ones((2, 2)))
    assert _resolve_external_base_dir(tp_der, d_caller, store) == d_derived
