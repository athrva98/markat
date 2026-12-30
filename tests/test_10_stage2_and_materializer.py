# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Stage-2 parity fail-closed without CPU fallback and materializer cast guards."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest

from markat.benchmark.oracle import LatencyStats
from markat.ponnx.materializer import _eliminate_redundant_cast_pairs
from markat.ponnx.schema import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    make_choice_site_node,
)
from markat.resolve.screener import Stage1ScreeningResult
import markat.resolve.stage2 as stage2_mod
from markat.resolve.stage2 import _run_ort_outputs, resolve_whole_graph


def _stats(p50: float) -> LatencyStats:
    return LatencyStats(
        p50_ms=p50,
        p95_ms=p50,
        p99_ms=p50,
        mean_ms=p50,
        std_ms=0.0,
        ci_low_ms=p50,
        ci_high_ms=p50,
        num_samples=3,
        samples_ms=(p50, p50, p50),
    )


def _make_two_cand_ponnx() -> onnx.ModelProto:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
    zero_init = helper.make_tensor("zero", TensorProto.FLOAT, [4], [0.0, 0.0, 0.0, 0.0])

    g0 = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"], name="base_id")],
        "cand_0",
        [x_vi],
        [y_vi],
    )
    g1 = helper.make_graph(
        [helper.make_node("Div", ["zero", "zero"], ["y"], name="bad_div")],
        "cand_1",
        [x_vi],
        [y_vi],
    )
    site = make_choice_site_node(
        site_id="site_0",
        choice_group_id="g0",
        candidates=[g0, g1],
        candidate_meta=[{"precision": "fp32"}, {"precision": "fp16"}],
        inputs=["x"],
        outputs=["y"],
    )
    graph = helper.make_graph([site], "root", [x_vi], [y_vi], [zero_init])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    model.ir_version = 10
    return model


def test_run_ort_outputs_fails_closed_without_cpu_fallback(monkeypatch) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "id_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    real_session = ort.InferenceSession
    seen_providers: list[list[str]] = []

    def _flaky_session(model_bytes, sess_options=None, providers=None, **kwargs):
        eps = list(providers or [])
        seen_providers.append(eps)
        if eps == ["FakeBrokenExecutionProvider"]:
            raise RuntimeError("simulated custom EP failure")
        return real_session(model_bytes, sess_options=sess_options, providers=eps, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", _flaky_session)
    x = np.array([3.0, 4.0], dtype=np.float32)
    with pytest.raises(RuntimeError, match="FakeBrokenExecutionProvider"):
        _run_ort_outputs(model, {"x": x}, providers=["FakeBrokenExecutionProvider"])
    assert seen_providers == [["FakeBrokenExecutionProvider"]]


def test_resolve_whole_graph_fails_closed_when_candidate_unverifiable(monkeypatch) -> None:
    ponnx = _make_two_cand_ponnx()
    stage1 = Stage1ScreeningResult(
        rankings={"g0": [1, 0]},
        winner_choices={"g0": 1},
        relative_latency_shares={"g0": 1.0},
    )

    class _FasterBadOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(self, model: onnx.ModelProto, input_feed: object, *, enable_profiling: bool = False) -> LatencyStats:
            is_bad = any(n.op_type == "Div" for n in model.graph.node)
            return _stats(1.0 if is_bad else 10.0)

    def _fake_run(model: onnx.ModelProto, input_feed: object, providers=None, *, is_baseline: bool = False):
        if any(n.op_type == "Div" for n in model.graph.node):
            return None
        return [np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)]

    monkeypatch.setattr(stage2_mod, "_run_ort_outputs", _fake_run)
    res = resolve_whole_graph(
        ponnx,
        stage1,
        _FasterBadOracle(),
        {"x": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)},
        max_evaluations=5,
        check_output_finite=True,
    )
    assert res.winning_choices == {"g0": 0}
    assert res.fell_back_to_baseline is True
    assert res.rejected_for_parity >= 1


def test_materializer_shared_fanout_and_mixed_fp32_fp16_preserves_exit_cast() -> None:
    x_val = np.ones((1, 4, 2, 2), dtype=np.float32)
    b_val = np.full((1, 4, 2, 2), 0.5, dtype=np.float32)
    w_mm = np.ones((2, 2), dtype=np.float32)
    w_conv = np.ones((4, 4, 1, 1), dtype=np.float32)
    ln_s = np.ones((2,), dtype=np.float32)
    ln_b = np.zeros((2,), dtype=np.float32)

    inits = [
        helper.make_tensor("b_fp32", TensorProto.FLOAT, list(b_val.shape), b_val.flatten().tolist()),
        helper.make_tensor("w_mm", TensorProto.FLOAT, list(w_mm.shape), w_mm.flatten().tolist()),
        helper.make_tensor("w_conv", TensorProto.FLOAT, list(w_conv.shape), w_conv.flatten().tolist()),
        helper.make_tensor("ln_s", TensorProto.FLOAT, list(ln_s.shape), ln_s.flatten().tolist()),
        helper.make_tensor("ln_b", TensorProto.FLOAT, list(ln_b.shape), ln_b.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Cast", ["x"], ["x_fp16"], name="s0_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["x_fp16"], ["x_shared_fp32"], name="s0_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        # Branch 1 (eligible for Pass B push-through): Add -> entry cast back to fp16
        helper.make_node("Add", ["x_shared_fp32", "b_fp32"], ["add_out"], name="branch_add"),
        helper.make_node("Cast", ["add_out"], ["y_fp16"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        # Branch 2 (FP32 consumers sharing x_shared_fp32): MatMul, LayerNormalization, Conv
        helper.make_node("MatMul", ["x_shared_fp32", "w_mm"], ["mm_out"], name="branch_mm"),
        helper.make_node("LayerNormalization", ["mm_out", "ln_s", "ln_b"], ["ln_out"], name="branch_ln", axis=-1),
        helper.make_node("Conv", ["ln_out", "w_conv"], ["y_fp32"], name="branch_conv"),
    ]
    graph = helper.make_graph(
        nodes,
        "shared_fanout",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 2, 2])],
        [
            helper.make_tensor_value_info("y_fp16", TensorProto.FLOAT16, [1, 4, 2, 2]),
            helper.make_tensor_value_info("y_fp32", TensorProto.FLOAT, [1, 4, 2, 2]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10

    _eliminate_redundant_cast_pairs(model.graph)
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    y_fp16, y_fp32 = sess.run(None, {"x": x_val})
    assert y_fp16.dtype == np.float16
    assert y_fp32.dtype == np.float32
    assert np.allclose(y_fp16, np.full((1, 4, 2, 2), 1.5, dtype=np.float16))
    assert np.all(np.isfinite(y_fp32))


def test_materializer_guards_mixed_pad_clip_pow_and_fp32_exit_suffix() -> None:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    inits = [
        helper.make_tensor("x_fp32_init", TensorProto.FLOAT, [1, 4], [1.0, 2.0, 3.0, 4.0]),
        helper.make_tensor("pads", TensorProto.INT64, [4], [0, 0, 0, 0]),
        helper.make_tensor("pad_val_fp32", TensorProto.FLOAT, [], [0.0]),
        helper.make_tensor("min_fp32", TensorProto.FLOAT, [], [0.0]),
        helper.make_tensor("exp_fp32", TensorProto.FLOAT, [], [2.0]),
    ]
    nodes = [
        # FP32 initializer with misleading _exit_cast_fp16_to_fp32 suffix must not be dropped.
        helper.make_node("Cast", ["x_fp32_init"], ["c_fp32"], name="bad_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["c_fp32"], ["c_fp16"], name="s1_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        # Mixed Pad / Clip / Pow must not propagate fp16 through non-matching inputs.
        helper.make_node("Pad", ["c_fp16", "pads", "pad_val_fp32"], ["pad_out"], name="mixed_pad"),
        helper.make_node("Cast", ["pad_out"], ["pad_fp32"], name="pad_exit", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["pad_fp32"], ["pad_h"], name="p2_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Clip", ["pad_h", "min_fp32"], ["clip_out"], name="mixed_clip"),
        helper.make_node("Cast", ["clip_out"], ["clip_fp32"], name="clip_exit", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["clip_fp32"], ["clip_h"], name="p3_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Pow", ["clip_h", "exp_fp32"], ["pow_out"], name="mixed_pow"),
        helper.make_node("Cast", ["pow_out"], ["pow_fp32"], name="pow_exit", to=TensorProto.FLOAT),
        helper.make_node("Cast", ["pow_fp32"], ["pow_h"], name="p4_entry_cast_fp32_to_fp16", to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["pow_h"], ["y"], name="p4_exit_cast_fp16_to_fp32", to=TensorProto.FLOAT),
    ]
    g = helper.make_graph(nodes, "mixed_ops", [x_vi], [y_vi], inits)
    removed = _eliminate_redundant_cast_pairs(g)
    # Pass C eliminates the standalone identity Cast(fp32 -> fp32), while the
    # fp32 -> fp16 entry cast and mixed Pad / Clip / Pow boundaries stay intact.
    node_names = {n.name for n in g.node}
    assert removed == 1
    assert "bad_exit_cast_fp16_to_fp32" not in node_names
    assert "s1_entry_cast_fp32_to_fp16" in node_names
    assert {"mixed_pad", "mixed_clip", "mixed_pow"} <= node_names
    assert len(g.node) == 11
