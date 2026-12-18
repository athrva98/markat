# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for gray-box EP profiler attribution and online surrogate adaptation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from markat.benchmark import (
    CostVec,
    KernelTiming,
    OnlineCostSurrogate,
    attribute_timings_to_sites,
    fallback_stage1_latency_ordering,
    parse_ort_profile_trace,
    parse_trtexec_profile_trace,
    rank_groups_with_optional_profile,
)
from markat.diagnostics.provenance import NodeLineage, RewriteRecord


def test_parse_ort_profile_trace_aggregates_and_filters(tmp_path: Path) -> None:
    """ORT trace parser aggregates Node/Kernel events in ms and skips non-node events."""
    events = [
        {
            "cat": "Session",
            "name": "model_run",
            "dur": 9000,
            "args": {},
        },
        {
            "cat": "Node",
            "name": "conv_0_kernel_time",
            "dur": 1500,
            "args": {"op_name": "Conv", "provider": "CUDAExecutionProvider"},
        },
        {
            "cat": "Node",
            "name": "conv_0_kernel_time",
            "dur": 500,
            "args": {"op_name": "Conv", "provider": "CUDAExecutionProvider"},
        },
        {
            "cat": "Kernel",
            "name": "matmul_1",
            "dur": 3000,
            "args": {"op_name": "MatMul", "provider": "CPUExecutionProvider"},
        },
        {"cat": "Node", "name": "bad_dur", "dur": -5, "args": {}},
        {"cat": "Node", "name": "bool_dur", "dur": True, "args": {}},
        {"cat": "Node", "name": "", "dur": 100, "args": {}},
        "not_a_dict",
    ]
    trace_file = tmp_path / "ort_trace.json"
    trace_file.write_text(json.dumps(events), encoding="utf-8")

    from_path = parse_ort_profile_trace(trace_file)
    from_str_path = parse_ort_profile_trace(str(trace_file))
    from_wrapped_dict = parse_ort_profile_trace({"traceEvents": events})

    assert from_path == from_str_path == from_wrapped_dict
    assert len(from_path) == 2
    assert from_path[0] == KernelTiming(
        name="matmul_1",
        op_type="MatMul",
        duration_ms=3.0,
        count=1,
        provider="CPUExecutionProvider",
    )
    assert from_path[1] == KernelTiming(
        name="conv_0",
        op_type="Conv",
        duration_ms=2.0,
        count=2,
        provider="CUDAExecutionProvider",
    )


def test_parse_ort_profile_trace_invalid_inputs(tmp_path: Path) -> None:
    """ORT trace parser rejects missing files, wrong types, and malformed payloads."""
    with pytest.raises(ValueError, match="does not exist"):
        parse_ort_profile_trace(tmp_path / "missing.json")
    with pytest.raises(ValueError, match="does not exist"):
        parse_ort_profile_trace(str(tmp_path / "missing.json"))
    with pytest.raises(ValueError, match="empty"):
        parse_ort_profile_trace("   ")
    with pytest.raises(TypeError, match="expected Path"):
        parse_ort_profile_trace(123)
    with pytest.raises(ValueError, match="traceEvents"):
        parse_ort_profile_trace({"wrong": []})
    with pytest.raises(ValueError, match="JSON list or Chrome-trace dict"):
        parse_ort_profile_trace(json.dumps("scalar"))


def test_parse_trtexec_profile_trace_formats_and_errors(tmp_path: Path) -> None:
    """trtexec parser supports averageMs, medianMs, timeMs, and layers dict wrapper."""
    layers = [
        {"name": "Conv_0 + Relu_1", "averageMs": 2.5, "type": "Convolution"},
        {"name": "Conv_0 + Relu_1", "averageMs": 0.5, "type": "Convolution"},
        {"layerName": "Gemm_2", "medianMs": 1.25},
        {"name": "Softmax_3", "timeMs": 0.75, "op_type": "Softmax"},
        {"name": "bad_negative", "averageMs": -1.0},
        {"name": "missing_time"},
        {"name": "", "averageMs": 1.0},
        "skip_non_dict",
    ]
    json_str = json.dumps(layers)
    parsed_list = parse_trtexec_profile_trace(json_str)
    parsed_dict = parse_trtexec_profile_trace({"layers": layers})

    assert parsed_list == parsed_dict
    assert [t.name for t in parsed_list] == ["Conv_0 + Relu_1", "Gemm_2", "Softmax_3"]
    assert parsed_list[0].duration_ms == pytest.approx(3.0)
    assert parsed_list[0].count == 2
    assert parsed_list[0].op_type == "Convolution"
    assert parsed_list[1].duration_ms == pytest.approx(1.25)
    assert parsed_list[1].op_type == "TensorRTLayer"
    assert parsed_list[2].duration_ms == pytest.approx(0.75)

    with pytest.raises(ValueError, match="layers"):
        parse_trtexec_profile_trace({"other": []})
    with pytest.raises(ValueError, match="JSON list or layers dict"):
        parse_trtexec_profile_trace(json.dumps(42))


def test_attribute_timings_to_sites_fused_and_lineage() -> None:
    """Fused kernel timings split proportionally across matched sites and NodeLineage."""
    lineage = NodeLineage(
        origin_module="site_conv",
        rewrites=[RewriteRecord(rewrite_id="group_fuse_0", phase="fusion", rule_name="conv_relu", detail="fused")],
    )
    timings = [
        KernelTiming(name="Conv_0 + Relu_1", op_type="Convolution", duration_ms=6.0),
        KernelTiming(name="MatMul_2", op_type="MatMul", duration_ms=4.0),
        KernelTiming(name="Unmatched_3", op_type="Add", duration_ms=9.0),
        KernelTiming(name="Multi_4", op_type="Custom", duration_ms=5.0),
    ]
    node_to_site = {
        "Conv_0": lineage,
        "Relu_1": "site_relu",
        "MatMul_2": ("site_matmul",),
        "Multi_4": 123,  # non-string/non-sequence ignored cleanly
    }

    attributed = attribute_timings_to_sites(timings, node_to_site)

    # Conv_0 -> ["site_conv", "group_fuse_0"], Relu_1 -> ["site_relu"] => 3 sites sharing 6.0 ms
    assert attributed["site_conv"] == pytest.approx(2.0)
    assert attributed["group_fuse_0"] == pytest.approx(2.0)
    assert attributed["site_relu"] == pytest.approx(2.0)
    assert attributed["site_matmul"] == pytest.approx(4.0)
    assert "Unmatched_3" not in attributed
    assert "Multi_4" not in attributed


def test_online_cost_surrogate_ridge_and_ranking() -> None:
    """OnlineCostSurrogate matches closed-form ridge solution and ranks Stage-2 swaps."""
    surrogate = OnlineCostSurrogate(l2_reg=0.1)
    vecs = [
        CostVec(compute=1.0, memory_bytes=0.5, latency_ms=2.0, launch_overhead=0.1, fusion_penalty=0.0),
        CostVec(compute=2.0, memory_bytes=1.0, latency_ms=3.0, launch_overhead=0.2, fusion_penalty=0.1),
        CostVec(compute=0.5, memory_bytes=2.0, latency_ms=1.0, launch_overhead=0.3, fusion_penalty=0.2),
        CostVec(compute=3.0, memory_bytes=1.5, latency_ms=4.0, launch_overhead=0.0, fusion_penalty=0.3),
    ]
    residuals = np.array([0.8, 1.5, 0.4, 2.2], dtype=np.float64)

    # Incremental updates must match batch closed-form ridge regression.
    surrogate.update(vecs[:2], residuals[:2])
    w_online = surrogate.update(vecs[2:], residuals[2:])

    x_mat = np.vstack([v.as_array() for v in vecs])
    expected_w = np.linalg.solve(x_mat.T @ x_mat + 0.1 * np.eye(5), x_mat.T @ residuals)
    np.testing.assert_allclose(w_online, expected_w, rtol=1e-10, atol=1e-10)
    assert surrogate.sample_count == 4

    # Single CostVec prediction returns scalar float; batch returns 1-D ndarray.
    single_pred = surrogate.predict_delta(vecs[0])
    assert isinstance(single_pred, float)
    batch_pred = surrogate.predict_delta(x_mat)
    assert batch_pred.shape == (4,)
    np.testing.assert_allclose(single_pred, batch_pred[0], rtol=1e-10)

    # Raw 1-D sequence prediction is also supported.
    vec1d_pred = surrogate.predict_delta([1.0, 0.5, 2.0, 0.1, 0.0])
    assert vec1d_pred.shape == (1,)

    group_stats = {
        "g_low": CostVec(compute=0.1, memory_bytes=0.1, latency_ms=1.0),
        "g_high": {"latency_ms": 2.0, "cost_vec": vecs[3]},
        "g_float": 5.0,
    }
    ranked_auto = surrogate.prioritize_groups(group_stats)
    assert ranked_auto[0] == "g_float"  # 5.0 + 0.0 > 2.0 + ~2.2 > 1.0 + ~0.0

    ranked_explicit = surrogate.prioritize_groups(
        group_stats,
        predicted_deltas={"g_low": 10.0, "g_high": 0.0, "g_float": 0.0},
    )
    assert ranked_explicit == ["g_low", "g_float", "g_high"]


def test_online_cost_surrogate_validation_errors() -> None:
    """OnlineCostSurrogate validates regularization, feature dimensions, and shapes."""
    with pytest.raises(ValueError, match="l2_reg"):
        OnlineCostSurrogate(l2_reg=0.0)
    with pytest.raises(ValueError, match="feature_dim"):
        OnlineCostSurrogate(feature_dim=0)

    surrogate = OnlineCostSurrogate()
    with pytest.raises(ValueError, match="empty"):
        surrogate.update([], [])
    with pytest.raises(ValueError, match="empty"):
        surrogate.update(np.zeros((0, 5)), [])
    with pytest.raises(ValueError, match="shape"):
        surrogate.update(np.zeros((2, 3)), [1.0, 2.0])
    with pytest.raises(ValueError, match="residuals length"):
        surrogate.update(np.zeros((2, 5)), [1.0])
    with pytest.raises(TypeError, match="unsupported group_stats"):
        fallback_stage1_latency_ordering({"bad": "not_a_stat"})


def test_optional_profile_fallback_and_end_to_end() -> None:
    """Missing or unparseable profile_trace_opt falls back cleanly to Stage-1 ordering."""
    group_stats = {
        "g_a": CostVec(compute=1.0, memory_bytes=0.2, latency_ms=2.0),
        "g_b": CostVec(compute=2.0, memory_bytes=0.5, latency_ms=5.0),
        "g_c": {"latency_ms": 3.0},
    }
    expected_stage1 = ["g_b", "g_c", "g_a"]

    # None profile -> Stage-1 fallback
    assert rank_groups_with_optional_profile(group_stats, None, {"n": "g_a"}) == expected_stage1
    # Unparseable JSON -> Stage-1 fallback
    assert rank_groups_with_optional_profile(group_stats, "{bad json", {"n": "g_a"}) == expected_stage1
    # Unrecognized dict/list -> Stage-1 fallback
    assert rank_groups_with_optional_profile(group_stats, {"unknown": 1}, {"n": "g_a"}) == expected_stage1
    assert rank_groups_with_optional_profile(group_stats, [{"foo": 1}], {"n": "g_a"}) == expected_stage1
    assert rank_groups_with_optional_profile(group_stats, "123", {"n": "g_a"}) == expected_stage1
    # Empty trace -> Stage-1 fallback
    assert rank_groups_with_optional_profile(group_stats, [], {"n": "g_a"}) == expected_stage1
    # Unmapped nodes -> Stage-1 fallback
    ort_trace = [{"cat": "Node", "name": "other", "dur": 1000, "args": {"op_name": "Relu"}}]
    assert rank_groups_with_optional_profile(group_stats, ort_trace, {"n": "g_a"}) == expected_stage1

    # Valid ORT trace where g_a actually took 10.0 ms (residual +8.0 ms), overtaking g_b
    ort_trace_hot = [
        {"cat": "Node", "name": "node_a", "dur": 10000, "args": {"op_name": "Conv"}},
        {"cat": "Node", "name": "node_b", "dur": 4000, "args": {"op_name": "MatMul"}},
        {"cat": "Node", "name": "node_c", "dur": 3000, "args": {"op_name": "Add"}},
    ]
    node_map = {"node_a": "g_a", "node_b": "g_b", "node_c": "g_c"}
    ranked_ort = rank_groups_with_optional_profile(group_stats, ort_trace_hot, node_map)
    assert ranked_ort[0] == "g_a"

    # Valid trtexec trace auto-detected
    trt_trace = [
        {"name": "node_a", "averageMs": 12.0},
        {"name": "node_b", "averageMs": 4.0},
    ]
    ranked_trt = rank_groups_with_optional_profile(group_stats, trt_trace, node_map)
    assert ranked_trt[0] == "g_a"
