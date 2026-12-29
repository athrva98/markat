from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper

from markat.benchmark.oracle import LatencyStats
from markat.ponnx.schema import CHOICE_SITE_OP, PONNX_DOMAIN, PONNX_VERSION
from markat.resolve.screener import Stage1ScreeningResult
from markat.resolve.stage2 import resolve_whole_graph


class _FakeOracle:
    ep_name = "CPUExecutionProvider"

    def __init__(self, latencies_by_node_count: dict[int, float]) -> None:
        self._lat = latencies_by_node_count
        self.profile_flags: list[bool] = []

    def benchmark(self, model: onnx.ModelProto, input_feed, *, enable_profiling: bool = False) -> LatencyStats:
        self.profile_flags.append(enable_profiling)
        n = len(model.graph.node)
        ms = self._lat.get(n, 2.0)
        return LatencyStats(
            p50_ms=ms,
            p95_ms=ms,
            p99_ms=ms,
            mean_ms=ms,
            std_ms=0.0,
            ci_low_ms=ms,
            ci_high_ms=ms,
            num_samples=3,
            samples_ms=(ms, ms, ms),
        )


def _make_two_cand_ponnx() -> onnx.ModelProto:
    g0 = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "c0",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    g1 = helper.make_graph(
        [
            helper.make_node("Identity", ["x"], ["t"]),
            helper.make_node("Identity", ["t"], ["y"]),
        ],
        "c1",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    site = helper.make_node(
        CHOICE_SITE_OP,
        ["x"],
        ["y"],
        domain=PONNX_DOMAIN,
        site_id="s0",
        choice_group_id="g0",
        candidates=[g0, g1],
    )
    graph = helper.make_graph(
        [site],
        "m",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    model.metadata_props.append(onnx.StringStringEntryProto(key="markat.ponnx_version", value=PONNX_VERSION))
    return model


def test_stage2_reverts_to_baseline_when_c_init_is_slower() -> None:
    ponnx = _make_two_cand_ponnx()
    s1 = Stage1ScreeningResult(
        winner_choices={"g0": 1},
        rankings={"g0": [1, 0]},
        relative_latency_shares={"g0": 1.0},
    )
    oracle = _FakeOracle({1: 1.0, 2: 1.08})  # c1 is 8% slower than baseline c0
    res = resolve_whole_graph(
        ponnx,
        s1,
        oracle,
        {"x": np.zeros((1, 4), dtype=np.float32)},
        max_evaluations=4,
    )
    assert res.winning_choices == {"g0": 0}
    assert res.winning_stats.p50_ms == 1.0
    assert oracle.profile_flags
    assert not any(oracle.profile_flags)
