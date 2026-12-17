"""Host-invariant execution of float16 contractions (aarch64 ORT CPU regression).

ORT 1.32.0 on aarch64 runs a float16 ``Gemm`` with a float16-accumulating MLAS
kernel (isolated SQNR 58.85 dB), while x86-64 promotes it to float32 compute
(73.72 dB): the same artifact measured 55.9 dB vs 71.2 dB through the corpus
gate. ``fp32_accumulate_execution_model`` pins the float16-storage /
float32-accumulate contract on the executed form.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest

from markat.exporter import onnx_export
from markat.exporter.onnx_export import (
    _graph_elem_types,
    _open_fp32_accumulate_session,
    fp32_accumulate_execution_model,
)

_K = 4096


def _model(nodes, inputs, outputs, inits) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, "g", inputs, outputs, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    return model


def _half_gemm(k: int = _K, n: int = 8) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    # Same-sign operands: every product is positive, so a float16 accumulator
    # loses low bits on every add once the running sum is large.
    w = rng.uniform(0.2, 0.3, size=(n, k)).astype(np.float16)
    b = np.zeros((n,), dtype=np.float16)
    model = _model(
        [helper.make_node("Gemm", ["a", "w", "b"], ["y"], transB=1)],
        [helper.make_tensor_value_info("a", TensorProto.FLOAT16, [2, k])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [2, n])],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
    )
    x = rng.uniform(0.2, 0.3, size=(2, k)).astype(np.float16)
    return model, x, w


def _run(model: onnx.ModelProto, feed: dict[str, np.ndarray]) -> np.ndarray:
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, feed)[0]


def test_promotion_rewrites_half_gemm_and_preserves_boundaries() -> None:
    model, _, _ = _half_gemm()
    before = model.SerializeToString()
    promoted, count = fp32_accumulate_execution_model(model)
    assert count == 1
    assert model.SerializeToString() == before, "the emitted artifact must not be mutated"
    ops = [n.op_type for n in promoted.graph.node]
    assert ops == ["Cast", "Cast", "Cast", "Gemm", "Cast"]
    gemm = next(n for n in promoted.graph.node if n.op_type == "Gemm")
    elems = _graph_elem_types(promoted.graph)
    assert [elems[name] for name in gemm.input] == [TensorProto.FLOAT] * 3
    assert promoted.graph.output[0].name == "y"
    assert promoted.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT16
    last = promoted.graph.node[-1]
    assert (list(last.output), last.attribute[0].i) == (["y"], TensorProto.FLOAT16)


def test_float32_model_is_returned_untouched() -> None:
    model = _model(
        [helper.make_node("MatMul", ["a", "b"], ["y"])],
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        [numpy_helper.from_array(np.ones((3, 4), dtype=np.float32), "b")],
    )
    same, count = fp32_accumulate_execution_model(model)
    assert count == 0
    assert same is model


def test_adversarial_same_sign_reduction_accumulates_in_fp32() -> None:
    """K=4096 same-sign products: only fp16 output rounding (<= 2**-11 rel) is allowed."""
    model, x, w = _half_gemm()
    promoted, _ = fp32_accumulate_execution_model(model)
    exact = x.astype(np.float64) @ w.astype(np.float64).T
    out = _run(promoted, {"a": x}).astype(np.float64)
    rel = np.abs(out - exact) / np.abs(exact)
    assert float(rel.max()) <= 2.0**-11 * 1.0001


def test_executed_form_has_no_half_contraction(tmp_path: Path) -> None:
    """Pin the invariant on ORT's optimized graph, not only on Markat's output."""
    model, x, _ = _half_gemm()
    promoted, _ = fp32_accumulate_execution_model(model)
    options = ort.SessionOptions()
    optimized = tmp_path / "optimized.onnx"
    options.optimized_model_filepath = str(optimized)
    session = ort.InferenceSession(
        promoted.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    session.run(None, {"a": x})
    executed = onnx.load(str(optimized))
    elems = _graph_elem_types(executed.graph)
    contractions = [
        n for n in executed.graph.node if n.op_type in ("Gemm", "MatMul", "FusedGemm", "Conv")
    ]
    assert contractions
    for node in contractions:
        float_inputs = [elems[name] for name in node.input if name and name in elems]
        assert float_inputs
        assert set(float_inputs) == {TensorProto.FLOAT}, (node.op_type, float_inputs)


def test_matmul_conv_and_subgraph_are_promoted() -> None:
    rng = np.random.default_rng(3)
    w_mm = rng.normal(size=(4, 5)).astype(np.float16)
    w_2 = rng.normal(size=(5, 5)).astype(np.float16)
    wm = numpy_helper.from_array(w_mm, "wm")
    w2 = numpy_helper.from_array(w_2, "w2")
    wc = numpy_helper.from_array(rng.normal(size=(2, 1, 3, 3)).astype(np.float16), "wc")
    then_graph = helper.make_graph(
        [helper.make_node("MatMul", ["m_out", "w2"], ["t_out"])],
        "then",
        [],
        [helper.make_tensor_value_info("t_out", TensorProto.FLOAT16, [3, 5])],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Identity", ["m_out"], ["e_pre"]), helper.make_node("MatMul", ["e_pre", "w2"], ["e_out"])],
        "else",
        [],
        [helper.make_tensor_value_info("e_out", TensorProto.FLOAT16, [3, 5])],
    )
    model = _model(
        [
            helper.make_node("MatMul", ["a", "wm"], ["m_out"]),
            helper.make_node("Conv", ["c", "wc"], ["c_out"]),
            helper.make_node("If", ["cond"], ["if_out"], then_branch=then_graph, else_branch=else_graph),
        ],
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT16, [3, 4]),
            helper.make_tensor_value_info("c", TensorProto.FLOAT16, [1, 1, 5, 5]),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
        ],
        [
            helper.make_tensor_value_info("if_out", TensorProto.FLOAT16, [3, 5]),
            helper.make_tensor_value_info("c_out", TensorProto.FLOAT16, [1, 2, 3, 3]),
        ],
        [wm, w2, wc],
    )
    # ``m_out`` is produced by an fp16 MatMul and consumed inside both branches.
    model.graph.value_info.append(
        helper.make_tensor_value_info("m_out", TensorProto.FLOAT16, [3, 5])
    )
    promoted, count = fp32_accumulate_execution_model(model)
    assert count == 4

    def contractions(graph: onnx.GraphProto) -> list[tuple[onnx.GraphProto, onnx.NodeProto]]:
        found = [(graph, n) for n in graph.node if n.op_type in ("MatMul", "Conv")]
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    found.extend(contractions(attr.g))
        return found

    nodes = contractions(promoted.graph)
    assert len(nodes) == 4
    top = _graph_elem_types(promoted.graph)
    for _, node in nodes[:2]:
        assert {top[n] for n in node.input} == {TensorProto.FLOAT}
    for sub, node in nodes[2:]:
        elems = _graph_elem_types(sub, top)
        assert {elems[n] for n in node.input} == {TensorProto.FLOAT}
    feed = {
        "a": rng.normal(size=(3, 4)).astype(np.float16),
        "c": rng.normal(size=(1, 1, 5, 5)).astype(np.float16),
        "cond": np.array(True),
    }
    session = ort.InferenceSession(promoted.SerializeToString(), providers=["CPUExecutionProvider"])
    outs = session.run(None, feed)
    assert [o.dtype for o in outs] == [np.float16, np.float16]
    expected = (feed["a"].astype(np.float64) @ w_mm.astype(np.float64)) @ w_2.astype(np.float64)
    np.testing.assert_allclose(outs[0].astype(np.float64), expected, rtol=2e-3, atol=2e-3)


def test_session_from_bytes_executes_with_fp32_accumulation() -> None:
    model, x, w = _half_gemm()
    session = _open_fp32_accumulate_session(model.SerializeToString())
    out = session.run(None, {"a": x})[0].astype(np.float64)
    exact = x.astype(np.float64) @ w.astype(np.float64).T
    assert float((np.abs(out - exact) / exact).max()) <= 2.0**-11 * 1.0001
    # A float32 graph keeps the original bytes (no rewrite).
    f32 = _model(
        [helper.make_node("Relu", ["a"], ["y"])],
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        [],
    )
    out32 = _open_fp32_accumulate_session(f32.SerializeToString()).run(
        None, {"a": np.array([-1.0, 2.0], dtype=np.float32)}
    )[0]
    assert out32.tolist() == [0.0, 2.0]


def test_session_from_path_without_half_contractions(tmp_path: Path) -> None:
    f32 = _model(
        [helper.make_node("Relu", ["a"], ["y"])],
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        [],
    )
    path = tmp_path / "f32.onnx"
    onnx.save_model(f32, str(path))
    out = _open_fp32_accumulate_session(str(path)).run(
        None, {"a": np.array([-1.0, 2.0], dtype=np.float32)}
    )[0]
    assert out.tolist() == [0.0, 2.0]
    assert sorted(os.listdir(tmp_path)) == ["f32.onnx"]


def test_session_from_external_data_path_rewrites_and_cleans_up(tmp_path: Path) -> None:
    model, x, w = _half_gemm()
    path = tmp_path / "half.onnx"
    onnx.save_model(
        model,
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="half.onnx.data",
        size_threshold=0,
    )
    before = sorted(os.listdir(tmp_path))
    session = _open_fp32_accumulate_session(str(path))
    out = session.run(None, {"a": x})[0].astype(np.float64)
    exact = x.astype(np.float64) @ w.astype(np.float64).T
    assert float((np.abs(out - exact) / exact).max()) <= 2.0**-11 * 1.0001
    assert sorted(os.listdir(tmp_path)) == before, "temporary rewritten model must be removed"


@pytest.mark.parametrize("op", ["Gemm", "MatMul", "Conv", "ConvTranspose"])
def test_contraction_op_set_is_pinned(op: str) -> None:
    assert op in onnx_export._HALF_ACCUMULATE_CONTRACTION_OPS
    assert len(onnx_export._HALF_ACCUMULATE_CONTRACTION_OPS) == 4
