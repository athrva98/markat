# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Stage-2 whole-graph coordinate descent, pair swaps & monotonicity floor."""

from __future__ import annotations

from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest
import torch

from markat.benchmark import LatencyStats, OrtEpOracle, compute_latency_stats
from markat.ponnx import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    PonnXLockfile,
    WeightRecipe,
    WeightRecipeTable,
    attach_weight_recipes,
    make_choice_site_node,
)
from markat.resolve import (
    Stage1ScreeningResult,
    Stage2ResolutionResult,
    resolve_whole_graph,
)


def _cand_graph(op_type: str, tag: str, *, weight_name: str | None = None) -> onnx.GraphProto:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    if weight_name is not None:
        node = helper.make_node(op_type, ["x", weight_name], ["y"], name=f"{tag}_{op_type}")
    else:
        node = helper.make_node(op_type, ["x"], ["y"], name=f"{tag}_{op_type}")
    return helper.make_graph([node], f"cand_{tag}", [x_vi], [y_vi])


def _make_two_site_ponnx(
    *,
    num_cands_a: int = 3,
    num_cands_b: int = 3,
    with_middle_relu: bool = True,
    with_recipe_weight: bool = False,
) -> tuple[onnx.ModelProto, dict[str, torch.Tensor]]:
    ops_a = ["Relu", "Sigmoid", "Tanh", "Identity"][:num_cands_a]
    ops_b = ["Relu", "Tanh", "Sigmoid", "Identity"][:num_cands_b]

    cands_a = []
    for idx, op in enumerate(ops_a):
        if with_recipe_weight and idx == 1:
            cands_a.append(_cand_graph("Add", f"a{idx}", weight_name="bias_scaled"))
        else:
            cands_a.append(_cand_graph(op, f"a{idx}"))

    cands_b = [_cand_graph(op, f"b{idx}") for idx, op in enumerate(ops_b)]

    node_a = make_choice_site_node(
        site_id="site_a",
        choice_group_id="grp_a",
        candidates=cands_a,
        candidate_meta=[{"idx": i} for i in range(len(cands_a))],
        inputs=["model_in"],
        outputs=["mid_a"],
    )
    nodes = [node_a]
    b_in = "mid_a"
    if with_middle_relu:
        nodes.append(helper.make_node("Identity", ["mid_a"], ["mid_b"], name="bridge_id"))
        b_in = "mid_b"

    node_b = make_choice_site_node(
        site_id="site_b",
        choice_group_id="grp_b",
        candidates=cands_b,
        candidate_meta=[{"idx": i} for i in range(len(cands_b))],
        inputs=[b_in],
        outputs=["model_out"],
    )
    nodes.append(node_b)

    in_vi = helper.make_tensor_value_info("model_in", TensorProto.FLOAT, [1, 4])
    out_vi = helper.make_tensor_value_info("model_out", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph(nodes, "two_site_ponnx", [in_vi], [out_vi])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    base_weights: dict[str, torch.Tensor] = {}
    if with_recipe_weight:
        table = WeightRecipeTable(
            recipes={
                "bias_scaled": WeightRecipe(
                    op="w_scale",
                    inputs=("bias_raw", "scale_vec"),
                    params={"axis": 0},
                )
            }
        )
        attach_weight_recipes(model, table)
        base_weights = {
            "bias_raw": torch.ones((4,), dtype=torch.float32),
            "scale_vec": torch.full((4,), 0.5, dtype=torch.float32),
        }
    return model, base_weights


def _signature_from_model(model: onnx.ModelProto) -> tuple[str, str]:
    ops_a = [n.op_type for n in model.graph.node if n.name.startswith("site_a__")]
    ops_b = [n.op_type for n in model.graph.node if n.name.startswith("site_b__")]
    return (ops_a[0] if ops_a else "", ops_b[0] if ops_b else "")


class _LookupOracle:
    """Deterministic table-driven RuntimeOracle keyed by materialized node ops."""

    ep_name = "CPUExecutionProvider"

    def __init__(
        self,
        latency_table: dict[tuple[str, str], float],
        *,
        default_ms: float = 20.0,
        jitter_ms: float = 0.0,
        profile_trace: Any | None = None,
        timed_iters: int = 10,
    ) -> None:
        self.latency_table = latency_table
        self.default_ms = default_ms
        self.jitter_ms = jitter_ms
        self.profile_trace = profile_trace
        self.timed_iters = timed_iters
        self.calls: list[tuple[str, str]] = []

    def benchmark(
        self,
        model_path_or_proto: Any,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _ = (input_feed, warmup_iters, timed_iters)
        sig = _signature_from_model(model_path_or_proto)
        self.calls.append(sig)
        lat = self.latency_table.get(sig, self.default_ms)
        if self.jitter_ms == 0.0:
            samples = [lat] * self.timed_iters
        else:
            offsets = np.linspace(-self.jitter_ms, self.jitter_ms, self.timed_iters)
            samples = [max(1.0e-6, lat + float(off)) for off in offsets]
        trace = self.profile_trace
        return compute_latency_stats(samples, profile_trace_opt=trace, seed=0)


def test_stage2_adversarial_boundary_clash_pair_swap_recovers_optimum() -> None:
    """Stage-1 local winners clash at A->B; pair-swap recovers global optimum (2, 2)."""
    ponnx_model, _ = _make_two_site_ponnx(num_cands_a=3, num_cands_b=3)
    # Candidate op mapping:
    #   grp_a: 0=Relu, 1=Sigmoid (Stage-1 winner), 2=Tanh
    #   grp_b: 0=Relu, 1=Tanh    (Stage-1 winner), 2=Sigmoid
    # Baseline (0, 0) = (Relu, Relu) -> 10.0 ms
    # Stage-1 init (1, 1) = (Sigmoid, Tanh) -> 14.0 ms (boundary clash!)
    # Single-site coordinate moves from (1, 1):
    #   (2, 1) = (Tanh, Tanh) -> 15.0 ms (rejected)
    #   (0, 1) = (Relu, Tanh) -> 12.0 ms (accepted over 14.0 ms)
    # Single-site coordinate moves from (0, 1):
    #   (0, 2) = (Relu, Sigmoid) -> 15.0 ms (rejected)
    #   (0, 0) = (Relu, Relu) -> 10.0 ms (accepted over 12.0 ms, cached!)
    # Pair-swap on (grp_a, grp_b) from (0, 0) tests (2, 2) = (Tanh, Sigmoid) -> 6.0 ms!
    table = {
        ("Relu", "Relu"): 10.0,
        ("Sigmoid", "Tanh"): 14.0,
        ("Tanh", "Tanh"): 15.0,
        ("Relu", "Tanh"): 12.0,
        ("Relu", "Sigmoid"): 15.0,
        ("Tanh", "Sigmoid"): 6.0,
    }
    oracle = _LookupOracle(table, default_ms=16.0)
    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 1, "grp_b": 1},
        rankings={"grp_a": [1, 2, 0], "grp_b": [1, 2, 0]},
        relative_latency_shares={"grp_a": 0.6, "grp_b": 0.4},
    )
    feed = {"model_in": np.ones((1, 4), dtype=np.float32)}

    result = resolve_whole_graph(ponnx_model, stage1, oracle, feed, max_evaluations=20)

    assert isinstance(result, Stage2ResolutionResult)
    assert result.winning_choices == {"grp_a": 2, "grp_b": 2}
    assert result.winning_stats.p50_ms == pytest.approx(6.0)
    assert result.baseline_stats.p50_ms == pytest.approx(10.0)
    assert result.fell_back_to_baseline is False
    assert result.evaluations_used <= 20
    assert result.lockfile == PonnXLockfile(
        choices={"grp_a": 2, "grp_b": 2},
        measured_latency_ms=6.0,
    )
    onnx.checker.check_model(result.winning_model)
    assert not any(
        n.op_type == CHOICE_SITE_OP and n.domain == PONNX_DOMAIN
        for n in result.winning_model.graph.node
    )


def test_stage2_monotonicity_floor_forces_fallback_to_baseline() -> None:
    """When all non-baseline configurations are slower than c_base, fall back to c_base."""
    ponnx_model, _ = _make_two_site_ponnx(num_cands_a=2, num_cands_b=2)
    table = {
        ("Relu", "Relu"): 5.0,  # c_base = (0, 0)
        ("Sigmoid", "Tanh"): 9.0,  # c_init = (1, 1)
        ("Relu", "Tanh"): 7.0,
        ("Sigmoid", "Relu"): 8.0,
    }
    oracle = _LookupOracle(table, jitter_ms=0.1)
    # Give rankings that omit 0 so coordinate descent only tries 1, leaving best worse than 0
    # Wait: _candidate_order includes 0..K-1, so if (0, 0) is faster it could be found by search;
    # to test the floor specifically, make c_init=(1, 1) at 9.0, (0, 1)=7.0, (1, 0)=8.0, and
    # set max_evaluations=2 so only c_base and c_init are measured!
    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 1, "grp_b": 1},
        rankings={"grp_a": [1, 0], "grp_b": [1, 0]},
        relative_latency_shares={"grp_a": 0.5, "grp_b": 0.5},
    )
    feed = {"model_in": np.ones((1, 4), dtype=np.float32)}

    result = resolve_whole_graph(ponnx_model, stage1, oracle, feed, max_evaluations=2)

    assert result.evaluations_used == 2
    assert result.fell_back_to_baseline is True
    assert result.winning_choices == {"grp_a": 0, "grp_b": 0}
    assert result.winning_stats.p50_ms == pytest.approx(5.0)
    assert _signature_from_model(result.winning_model) == ("Relu", "Relu")


def test_stage2_monotonicity_floor_statistical_regression() -> None:
    """Floor triggers fallback when candidate has equal p50 but significantly worse mean."""
    ponnx_model, _ = _make_two_site_ponnx(num_cands_a=2, num_cands_b=2)

    class _SkewedOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(
            self,
            model_path_or_proto: Any,
            input_feed: Any,
            warmup_iters: int = 10,
            timed_iters: int = 50,
            enable_profiling: bool = False,
        ) -> LatencyStats:
            _ = (input_feed, warmup_iters, timed_iters, enable_profiling)
            sig = _signature_from_model(model_path_or_proto)
            if sig == ("Relu", "Relu"):
                return compute_latency_stats([5.0] * 10, seed=0)
            # Same p50=5.0, but heavy tail makes mean significantly higher
            return compute_latency_stats([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 15.0, 15.0, 15.0, 15.0], seed=0)

    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 1, "grp_b": 0},
        rankings={"grp_a": [1, 0], "grp_b": [0, 1]},
        relative_latency_shares={"grp_a": 0.9, "grp_b": 0.1},
    )
    result = resolve_whole_graph(
        ponnx_model,
        stage1,
        _SkewedOracle(),
        {"model_in": np.ones((1, 4), dtype=np.float32)},
        max_evaluations=5,
    )
    assert result.fell_back_to_baseline is True
    assert result.winning_choices == {"grp_a": 0, "grp_b": 0}


def test_stage2_evaluation_budget_enforcement_and_caching() -> None:
    """Evaluation count never exceeds max_evaluations and repeated configs use cache."""
    ponnx_model, _ = _make_two_site_ponnx(num_cands_a=3, num_cands_b=3)
    table = {
        ("Relu", "Relu"): 10.0,
        ("Sigmoid", "Tanh"): 8.0,
    }
    oracle = _LookupOracle(table, default_ms=9.0)
    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 1, "grp_b": 1},
        rankings={"grp_a": [1], "grp_b": [1, 0]},
        relative_latency_shares={"grp_a": 0.7, "grp_b": 0.3},
    )
    feed = {"model_in": np.ones((1, 4), dtype=np.float32)}

    res_one = resolve_whole_graph(ponnx_model, stage1, oracle, feed, max_evaluations=1)
    assert res_one.evaluations_used == 1
    assert res_one.fell_back_to_baseline is True
    assert res_one.winning_choices == {"grp_a": 0, "grp_b": 0}

    oracle_three = _LookupOracle(table, default_ms=9.0)
    res_three = resolve_whole_graph(ponnx_model, stage1, oracle_three, feed, max_evaluations=3)
    assert res_three.evaluations_used == 3
    # 3 budgeted evals + 3 interleaved acceptance pairs (6 fresh calls).
    assert len(oracle_three.calls) == 9
    assert res_three.fell_back_to_baseline is False
    assert res_three.winning_choices == {"grp_a": 1, "grp_b": 1}

    # Budget exhaustion inside pair-swap loop on 3x3 graph
    oracle_seven = _LookupOracle(
        {("Relu", "Relu"): 10.0, ("Sigmoid", "Tanh"): 9.0},
        default_ms=12.0,
    )
    res_seven = resolve_whole_graph(ponnx_model, stage1, oracle_seven, feed, max_evaluations=7)
    assert res_seven.evaluations_used == 7
    # 7 budgeted evals + 3 interleaved acceptance pairs (6 fresh calls).
    assert len(oracle_seven.calls) == 13
    assert res_seven.fell_back_to_baseline is False


def test_stage2_profile_trace_prioritization_and_base_weights() -> None:
    """ORT profile trace prioritizes bottleneck group and base_weights materialize cleanly."""
    ponnx_model, base_weights = _make_two_site_ponnx(
        num_cands_a=2,
        num_cands_b=2,
        with_middle_relu=False,
        with_recipe_weight=True,
    )
    # Profile trace attributes high duration to site_b__b1_Tanh -> grp_b ranked first
    ort_trace = {
        "traceEvents": [
            {
                "cat": "Node",
                "name": "site_a__a1_Add_kernel_time",
                "dur": 500,
                "args": {"op_name": "Add", "provider": "CPUExecutionProvider"},
            },
            {
                "cat": "Node",
                "name": "site_b__b1_Tanh_kernel_time",
                "dur": 9000,
                "args": {"op_name": "Tanh", "provider": "CPUExecutionProvider"},
            },
        ]
    }
    table = {
        ("Relu", "Relu"): 10.0,  # (0, 0)
        ("Add", "Tanh"): 9.0,  # (1, 1)
        ("Add", "Relu"): 4.0,  # (1, 0) -> grp_b swap to 0 wins immediately!
        ("Relu", "Tanh"): 11.0,
    }
    oracle = _LookupOracle(table, profile_trace=ort_trace)
    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 1, "grp_b": 1},
        rankings={"grp_a": [1, 0], "grp_b": [1, 0]},
        relative_latency_shares={"grp_a": 0.8, "grp_b": 0.2},
    )
    feed = {"model_in": np.ones((1, 4), dtype=np.float32)}

    # With max_evaluations=3: (0,0), (1,1), and 1st coordinate move must be grp_b -> (1, 0) = 4.0 ms!
    result = resolve_whole_graph(
        ponnx_model,
        stage1,
        oracle,
        feed,
        base_weights=base_weights,
        max_evaluations=3,
        adjacent_pairs=[("grp_a", "grp_b"), ("grp_a", "grp_a")],
    )
    assert result.winning_choices == {"grp_a": 1, "grp_b": 0}
    assert result.winning_stats.p50_ms == pytest.approx(4.0)
    assert result.fell_back_to_baseline is False

    # Verify materialized model runs cleanly on OrtEpOracle
    ort_oracle = OrtEpOracle("cpu")
    ort_stats = ort_oracle.benchmark(result.winning_model, feed, warmup_iters=1, timed_iters=2)
    assert ort_stats.p50_ms > 0.0


def test_stage2_no_choice_groups_and_identical_init() -> None:
    """Empty ChoiceSite graphs and c_init == c_base execute cleanly without extra evals."""
    in_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    plain_graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"], name="plain_relu")],
        "plain",
        [in_vi],
        [out_vi],
    )
    plain_model = helper.make_model(plain_graph, opset_imports=[helper.make_opsetid("", 17)])
    stage1_empty = Stage1ScreeningResult(
        winner_choices={},
        rankings={},
        relative_latency_shares={},
    )
    oracle = _LookupOracle({}, default_ms=3.0)
    res_plain = resolve_whole_graph(
        plain_model,
        stage1_empty,
        oracle,
        {"x": np.ones((1, 4), dtype=np.float32)},
    )
    assert res_plain.winning_choices == {}
    assert res_plain.evaluations_used == 1
    assert res_plain.fell_back_to_baseline is False

    # c_init == c_base case
    ponnx_model, _ = _make_two_site_ponnx(num_cands_a=2, num_cands_b=2)
    stage1_base = Stage1ScreeningResult(
        winner_choices={"grp_a": 0, "grp_b": 0},
        rankings={"grp_a": [0, 1], "grp_b": [0, 1]},
        relative_latency_shares={"grp_a": 0.5, "grp_b": 0.5},
    )
    oracle2 = _LookupOracle({("Relu", "Relu"): 2.0}, default_ms=5.0)
    res_base = resolve_whole_graph(
        ponnx_model,
        stage1_base,
        oracle2,
        {"model_in": np.ones((1, 4), dtype=np.float32)},
        max_evaluations=10,
    )
    assert res_base.winning_choices == {"grp_a": 0, "grp_b": 0}
    assert res_base.fell_back_to_baseline is False
    assert res_base.evaluations_used == 4


def test_stage2_invalid_inputs_raise_value_error() -> None:
    """Invalid parameters, out-of-range choices, and mismatched groups fail fast."""
    ponnx_model, _ = _make_two_site_ponnx(num_cands_a=2, num_cands_b=2)
    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 0, "grp_b": 0},
        rankings={"grp_a": [0, 1], "grp_b": [0, 1]},
        relative_latency_shares={"grp_a": 0.5, "grp_b": 0.5},
    )
    oracle = _LookupOracle({("Relu", "Relu"): 2.0})
    feed = {"model_in": np.ones((1, 4), dtype=np.float32)}

    with pytest.raises(ValueError, match="max_evaluations"):
        resolve_whole_graph(ponnx_model, stage1, oracle, feed, max_evaluations=0)
    with pytest.raises(ValueError, match="max_evaluations"):
        resolve_whole_graph(ponnx_model, stage1, oracle, feed, max_evaluations=True)
    with pytest.raises(ValueError, match="alpha"):
        resolve_whole_graph(ponnx_model, stage1, oracle, feed, alpha=1.5)
    with pytest.raises(ValueError, match="adjacent_pairs"):
        resolve_whole_graph(
            ponnx_model,
            stage1,
            oracle,
            feed,
            adjacent_pairs=[("grp_a", "unknown_group")],
        )
    bad_pairs: Any = [("grp_a",)]
    with pytest.raises(ValueError, match="2-tuples"):
        resolve_whole_graph(
            ponnx_model,
            stage1,
            oracle,
            feed,
            adjacent_pairs=bad_pairs,
        )

    bad_stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 99, "grp_b": 0},
        rankings={},
        relative_latency_shares={},
    )
    with pytest.raises(ValueError, match="out of range"):
        resolve_whole_graph(ponnx_model, bad_stage1, oracle, feed)

    # Mismatched candidate counts across two sites sharing grp_dup
    s1 = make_choice_site_node(
        site_id="s1",
        choice_group_id="grp_dup",
        candidates=[_cand_graph("Relu", "1a"), _cand_graph("Tanh", "1b")],
        candidate_meta=[{"idx": 0}, {"idx": 1}],
        inputs=["x"],
        outputs=["m"],
    )
    s2 = make_choice_site_node(
        site_id="s2",
        choice_group_id="grp_dup",
        candidates=[_cand_graph("Relu", "2a")],
        candidate_meta=[{"idx": 0}],
        inputs=["m"],
        outputs=["y"],
    )
    bad_graph = helper.make_graph(
        [s1, s2],
        "bad_dup",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    bad_model = helper.make_model(
        bad_graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    with pytest.raises(ValueError, match="mismatched candidate counts"):
        resolve_whole_graph(bad_model, stage1, oracle, {"x": np.ones((1, 4), dtype=np.float32)})


def test_stage2_helper_edge_branches() -> None:
    from markat.resolve.stage2 import (
        _candidate_order,
        _inspect_ponnx_groups,
        _normalize_adjacent_pairs,
        _prepare_working_ponnx,
    )

    # 50->49: _attach_base_weights skips names already in initializers
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    existing_init = numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="w_exist")
    base_g = helper.make_graph(
        [helper.make_node("Add", ["x", "w_exist"], ["y"])],
        "g_bw",
        [x_vi],
        [y_vi],
        initializer=[existing_init],
    )
    base_m = helper.make_model(base_g, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    attached = _prepare_working_ponnx(
        base_m,
        {"w_exist": torch.zeros(4), "w_new": torch.ones(4)},
    )
    init_names = [i.name for i in attached.graph.initializer]
    assert init_names.count("w_exist") == 1
    assert "w_new" in init_names

    # 78->84, 88->90, 92->94, 94->91, 102->101, 104->101: _inspect_ponnx_groups edge cases
    cx = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    cy = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    unnamed_cand = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "c_unnamed", [cx], [cy])
    named_cand = helper.make_graph(
        [helper.make_node("Tanh", ["x"], ["y"], name="n_tanh")], "c_named", [cx], [cy]
    )

    # Site without site_id attribute (88->90, 92->94, 94->91)
    s_no_id = helper.make_node(
        CHOICE_SITE_OP,
        ["x"],
        ["a1"],
        name="site_no_id",
        domain=PONNX_DOMAIN,
        choice_group_id="grp_a",
        candidates=[unnamed_cand, named_cand],
    )
    # Tied site in grp_a consuming a1 (78->84, 102->101)
    s_a2 = make_choice_site_node(
        site_id="site_a2",
        choice_group_id="grp_a",
        candidates=[unnamed_cand, named_cand],
        candidate_meta=[{}, {}],
        inputs=["a1"],
        outputs=["a2"],
    )
    # Two sites in grp_b both consuming grp_a -> duplicate pair (grp_a, grp_b) (104->101)
    s_b1 = make_choice_site_node(
        site_id="site_b1",
        choice_group_id="grp_b",
        candidates=[unnamed_cand, named_cand],
        candidate_meta=[{}, {}],
        inputs=["a2"],
        outputs=["b1"],
    )
    s_b2 = make_choice_site_node(
        site_id="site_b2",
        choice_group_id="grp_b",
        candidates=[unnamed_cand, named_cand],
        candidate_meta=[{}, {}],
        inputs=["a2"],
        outputs=["y"],
    )
    inspect_g = helper.make_graph([s_no_id, s_a2, s_b1, s_b2], "inspect_g", [x_vi], [y_vi])
    group_ids, num_cands, node_map, pairs = _inspect_ponnx_groups(inspect_g)
    assert group_ids == ["grp_a", "grp_b"]
    assert num_cands == {"grp_a": 2, "grp_b": 2}
    assert node_map["n_tanh"] == "grp_b"
    assert pairs == [("grp_a", "grp_b")]

    # 147->136: _normalize_adjacent_pairs deduplicates reversed pairs
    norm_pairs = _normalize_adjacent_pairs(
        [("grp_a", "grp_b"), ("grp_b", "grp_a"), ("grp_a", "grp_a")],
        [],
        {"grp_a", "grp_b"},
    )
    assert norm_pairs == [("grp_a", "grp_b")]

    # 162->161: _candidate_order ignores out-of-range and duplicate indices
    assert _candidate_order("grp_a", 3, {"grp_a": [99, 1, 1, -1]}) == [1, 0, 2]


def test_stage2_uniform_top_fallback_when_faster_p50_overlaps_ci() -> None:
    """When uniform top seed has lower p50_ms but overlapping CI vs best, stay on baseline."""
    ponnx_model, _ = _make_two_site_ponnx(num_cands_a=2, num_cands_b=2)

    class _OverlappingOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(
            self,
            model_path_or_proto: Any,
            input_feed: Any,
            warmup_iters: int = 10,
            timed_iters: int = 50,
            enable_profiling: bool = False,
        ) -> LatencyStats:
            _ = (input_feed, warmup_iters, timed_iters, enable_profiling)
            sig = _signature_from_model(model_path_or_proto)
            if sig == ("Relu", "Relu"):
                return compute_latency_stats([10.0] * 10, seed=0)
            if sig == ("Sigmoid", "Tanh"):
                # p50=9.95 < 10.0, mean=9.99 < 10.0, CI overlaps 10.0 so
                # _is_strictly_faster rejects it under the strict zero-regression gate.
                return compute_latency_stats([9.95] * 6 + [10.05] * 4, seed=0)
            return compute_latency_stats([12.0] * 10, seed=0)

    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 1, "grp_b": 0},
        rankings={"grp_a": [1, 0], "grp_b": [0, 1]},
        relative_latency_shares={"grp_a": 0.5, "grp_b": 0.5},
    )
    result = resolve_whole_graph(
        ponnx_model,
        stage1,
        _OverlappingOracle(),
        {"model_in": np.ones((1, 4), dtype=np.float32)},
        max_evaluations=10,
    )
    assert result.winning_choices == {"grp_a": 0, "grp_b": 0}
    assert result.winning_stats.p50_ms == pytest.approx(10.0)
    assert result.fell_back_to_baseline is True


def test_stage2_pair_swap_improvement_and_budget_exhaustion() -> None:
    """Pair-swap search discovers coupled optima and exits cleanly when budget runs out."""
    ponnx_model, _ = _make_two_site_ponnx(num_cands_a=3, num_cands_b=3)
    # In _make_two_site_ponnx: ops_a=(Relu,Sigmoid,Tanh), ops_b=(Relu,Tanh,Sigmoid).
    # Uniform top is (2, 2)=(Tanh, Sigmoid); put optimum at (1, 1)=(Sigmoid, Tanh)
    # so pair-swap (lines 560-565) discovers it after single-site moves stall at (0, 0).
    table = {
        ("Relu", "Relu"): 10.0,
        ("Tanh", "Sigmoid"): 11.0,
        ("Sigmoid", "Tanh"): 5.0,
    }
    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 0, "grp_b": 0},
        rankings={"grp_a": [0, 1, 2], "grp_b": [0, 1, 2]},
        relative_latency_shares={"grp_a": 0.5, "grp_b": 0.5},
    )
    feed = {"model_in": np.ones((1, 4), dtype=np.float32)}

    oracle_full = _LookupOracle(table, default_ms=12.0, jitter_ms=0.05)
    res_full = resolve_whole_graph(ponnx_model, stage1, oracle_full, feed, max_evaluations=20)
    assert res_full.winning_choices == {"grp_a": 1, "grp_b": 1}
    assert res_full.winning_stats.p50_ms == pytest.approx(5.0)

    # Budget=7 covers: c_base (1), c_uniform_top (2), coord descent 4 moves (6),
    # then exhausts inside the adjacent-site pair-swap loop (lines 554-555, 567, 569).
    oracle_cap = _LookupOracle(table, default_ms=12.0, jitter_ms=0.05)
    res_cap = resolve_whole_graph(ponnx_model, stage1, oracle_cap, feed, max_evaluations=7)
    assert res_cap.evaluations_used == 7
    assert res_cap.winning_choices == {"grp_a": 1, "grp_b": 1}


def test_stage2_fp16_bisect_fallback_mem_and_disk_and_trt_ort_adjust(tmp_path: Any) -> None:
    """Cover INT8->FP16-first bisection (both hit & FP32 fallback) in-memory and disk-backed."""
    from pathlib import Path
    import onnxruntime as real_ort
    from unittest.mock import patch
    from pathlib import Path
    from markat.ponnx.external_data import DiskBackedWorkspace
    from markat.resolve.stage2 import (
        _build_fp16_bisect_fallback,
        _extract_group_precision_map,
        _run_ort_outputs,
    )

    # _extract_group_precision_map skips malformed JSON.
    bad_node = helper.make_node(
        CHOICE_SITE_OP,
        ["in0"],
        ["out0"],
        domain=PONNX_DOMAIN,
        site_id="s_bad",
        choice_group_id="g_bad",
        candidates=[
            helper.make_graph(
                [helper.make_node("Relu", ["in0"], ["out0"])],
                "c0",
                [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
                [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
            )
        ],
        candidate_meta_json=[b"{invalid-json"],
    )
    g_bad = helper.make_graph(
        [bad_node],
        "g_bad",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
    )
    assert _extract_group_precision_map(g_bad) == {}

    # _build_fp16_bisect_fallback returns None when no INT8 QDQ or no distinct FP16 fallback.
    assert _build_fp16_bisect_fallback({"g0": 1}, {"g0": 0}, ["g0"], {"g0": {0: "fp32", 1: "fp16"}}, None) is None
    assert _build_fp16_bisect_fallback({"g0": 1}, {"g0": 0}, ["g0"], {"g0": {0: "fp32", 1: "int8_static_qdq"}}, None) is None
    assert _build_fp16_bisect_fallback(
        {"g0": 2, "g1": 1},
        {"g0": 0, "g1": 0},
        ["g0", "g1"],
        {"g0": {0: "fp32", 1: "fp16", 2: "int8_static_qdq"}, "g1": {0: "fp32", 1: "fp16"}},
        None,
    ) == {"g0": 1, "g1": 1}

    # Two-group .ponnx with candidates [fp32=0, fp16=1, int8_static_qdq=2].
    def _mk_site(sid: str, gid: str, inp: str, out: str) -> onnx.NodeProto:
        c0 = helper.make_graph(
            [helper.make_node("Relu", [inp], [out])],
            f"{sid}_c0",
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 4])],
        )
        c1 = helper.make_graph(
            [helper.make_node("Sigmoid", [inp], [out])],
            f"{sid}_c1",
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 4])],
        )
        c2 = helper.make_graph(
            [helper.make_node("Tanh", [inp], [out])],
            f"{sid}_c2",
            [helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 4])],
        )
        return make_choice_site_node(
            site_id=sid,
            choice_group_id=gid,
            candidates=[c0, c1, c2],
            candidate_meta=[
                {"precision": "fp32"},
                {"precision": "fp16"},
                {"precision": "int8_static_qdq"},
            ],
            inputs=[inp],
            outputs=[out],
        )

    pm = helper.make_model(
        helper.make_graph(
            [_mk_site("sa", "ga", "x", "h"), _mk_site("sb", "gb", "h", "y")],
            "int8_bisect",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    stage1 = Stage1ScreeningResult(
        winner_choices={"ga": 2, "gb": 2},
        rankings={"ga": [2, 1, 0], "gb": [2, 1, 0]},
        relative_latency_shares={"ga": 0.5, "gb": 0.5},
    )
    feed = {"x": np.ones((1, 4), dtype=np.float32)}

    class _BisectOracle:
        providers = ["CPUExecutionProvider"]

        def __init__(self, *, allow_fp16_bisect: bool, force_fp32_secondary: bool = False) -> None:
            self.allow_fp16_bisect = allow_fp16_bisect
            self.force_fp32_secondary = force_fp32_secondary

        def _ops(self, model_or_path: Any) -> tuple[str, str]:
            m = onnx.load(str(model_or_path), load_external_data=False) if isinstance(model_or_path, (str, Path)) else model_or_path
            return tuple(n.op_type for n in m.graph.node)  # type: ignore[return-value]

        def benchmark(self, model_or_path: Any, *_a: Any, **_kw: Any) -> LatencyStats:
            ops = self._ops(model_or_path)
            if ops == ("Tanh", "Tanh"):
                lat = 2.0
            elif ops == ("Sigmoid", "Tanh"):
                lat = 3.0
            elif ops == ("Relu", "Tanh"):
                lat = 4.0
            else:
                lat = 10.0
            return LatencyStats(
                p50_ms=lat,
                p95_ms=lat,
                p99_ms=lat,
                mean_ms=lat,
                std_ms=0.0,
                ci_low_ms=lat,
                ci_high_ms=lat,
                num_samples=1,
                samples_ms=(lat,),
            )

        def run_outputs(self, model_or_path: Any, _feed: Any) -> list[np.ndarray]:
            ops = self._ops(model_or_path)
            if ops == ("Relu", "Relu"):
                return [np.ones((1, 4), dtype=np.float32)]
            if self.force_fp32_secondary:
                if ops in (("Sigmoid", "Sigmoid"), ("Relu", "Tanh")):
                    return [np.ones((1, 4), dtype=np.float32)]
                return [np.full((1, 4), 100.0, dtype=np.float32)]
            if self.allow_fp16_bisect and ops in (("Sigmoid", "Sigmoid"), ("Sigmoid", "Tanh")):
                return [np.ones((1, 4), dtype=np.float32)]
            if ops == ("Relu", "Tanh") and not self.allow_fp16_bisect:
                return [np.ones((1, 4), dtype=np.float32)]
            return [np.full((1, 4), 100.0, dtype=np.float32)]

    # In-memory: FP16 bisect succeeds, FP32 bisect succeeds, and FP16->FP32 secondary bisect succeeds.
    for allow_fp16, sec_fp32, expected_ga in ((True, False, 1), (False, False, 0), (True, True, 0)):
        res_mem = resolve_whole_graph(
            pm,
            stage1,
            _BisectOracle(allow_fp16_bisect=allow_fp16, force_fp32_secondary=sec_fp32),
            feed,
            max_evaluations=10,
            min_sqnr_db=35.0,
            min_cosine=0.999,
            max_parity_bisect_probes=6,
        )
        assert res_mem.winning_choices == {"ga": expected_ga, "gb": 2}
        assert res_mem.bisect_probes_used >= 1

    # Disk-backed: FP16 bisect succeeds, FP32 bisect succeeds, and FP16->FP32 secondary bisect succeeds.
    for allow_fp16, sec_fp32, expected_ga in ((True, False, 1), (False, False, 0), (True, True, 0)):
        with DiskBackedWorkspace(tmp_path / f"ws_{allow_fp16}_{sec_fp32}") as ws:
            res_disk = resolve_whole_graph(
                pm,
                stage1,
                _BisectOracle(allow_fp16_bisect=allow_fp16, force_fp32_secondary=sec_fp32),
                feed,
                max_evaluations=10,
                min_sqnr_db=35.0,
                min_cosine=0.999,
                max_parity_bisect_probes=6,
                disk_workspace=ws,
            )
            assert res_disk.winning_choices == {"ga": expected_ga, "gb": 2}
            assert res_disk.bisect_probes_used >= 1

    # _run_ort_outputs invokes adjust_trt_providers_for_model for TensorrtExecutionProvider.
    seen_eps: list[Any] = []
    simple_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])],
            "s",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )

    class _FakeTrtSess:
        def __init__(self, _src: Any, sess_options: Any = None, providers: Any = None) -> None:
            seen_eps.extend(providers or [])

        def get_providers(self) -> list[str]:
            return ["TensorrtExecutionProvider"]

        def get_inputs(self) -> list[Any]:
            return [type("_I", (), {"name": "x"})()]

        def run(self, _o: Any, _f: Any) -> list[np.ndarray]:
            return [np.ones((1, 4), dtype=np.float32)]

    with patch.object(real_ort, "InferenceSession", _FakeTrtSess):
        outs = _run_ort_outputs(
            simple_m,
            feed,
            providers=[("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_int8_enable": True})],
        )
    assert outs is not None
    assert seen_eps[0][1]["trt_int8_enable"] is False


def test_stage2_disk_backed_extra_seed_failure_and_cached_fp16_bisect(tmp_path: Path) -> None:
    """F-004 & F-014: disk-backed extra_seeds drops failing trials and reuses cached fp16_fb at remaining==1."""
    from pathlib import Path
    from markat.ponnx.external_data import DiskBackedWorkspace

    g_relu = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "r",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    g_sig = helper.make_graph(
        [helper.make_node("Sigmoid", ["x"], ["y"])],
        "s",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    g_tanh = helper.make_graph(
        [helper.make_node("Tanh", ["x"], ["y"])],
        "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    meta = [
        {"is_baseline": True},
        {"precision": "fp16", "precision_source": "baseline"},
        {"precision": "int8_static_qdq", "precision_source": "baseline"},
    ]
    n_a = make_choice_site_node("sa", "ga", [g_relu, g_sig, g_tanh], meta, ["in0"], ["h0"])
    n_b = make_choice_site_node("sb", "gb", [g_relu, g_sig, g_tanh], meta, ["h0"], ["out0"])
    pm = helper.make_model(
        helper.make_graph(
            [n_a, n_b],
            "pm_xseed_fail",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    stage1 = Stage1ScreeningResult(
        winner_choices={"ga": 0, "gb": 0},
        rankings={"ga": [0, 1, 2], "gb": [0, 1, 2]},
        relative_latency_shares={"ga": 0.5, "gb": 0.5},
    )
    feed = {"x": np.ones((1, 4), dtype=np.float32)}

    class _FailExtraOracle:
        providers = ["CPUExecutionProvider"]

        def _ops(self, m_or_p: Any) -> tuple[str, str]:
            m = onnx.load(str(m_or_p), load_external_data=False) if isinstance(m_or_p, (str, Path)) else m_or_p
            return tuple(n.op_type for n in m.graph.node)  # type: ignore[return-value]

        def benchmark(self, m_or_p: Any, *_a: Any, **_kw: Any) -> LatencyStats:
            from markat.benchmark.oracle import EpCandidateExecutionError

            ops = self._ops(m_or_p)
            if ops == ("Tanh", "Relu"):
                raise EpCandidateExecutionError("simulated TRT build failure")
            lat = 10.0 if ops == ("Relu", "Relu") else 5.0
            return LatencyStats(
                p50_ms=lat, p95_ms=lat, p99_ms=lat, mean_ms=lat, std_ms=0.0,
                ci_low_ms=lat, ci_high_ms=lat, num_samples=1, samples_ms=(lat,),
            )

        def run_outputs(self, m_or_p: Any, _feed: Any) -> list[np.ndarray]:
            return [np.ones((1, 4), dtype=np.float32)]

    with DiskBackedWorkspace(tmp_path / "ws_xseed") as ws:
        res = resolve_whole_graph(
            pm,
            stage1,
            _FailExtraOracle(),
            feed,
            max_evaluations=10,
            min_sqnr_db=35.0,
            min_cosine=0.999,
            extra_seeds=[{"ga": 2, "gb": 0}],
            disk_workspace=ws,
        )
    assert res.dropped_trials >= 1
    assert any("simulated TRT build failure" in r for r in res.dropped_trial_reasons)


def test_stage2_cached_fp16_bisect_and_disk_profiling(tmp_path: Path) -> None:
    """Hit cached fp16_fb bisection in disk-backed & in-memory modes, plus disk-backed profiling."""
    from pathlib import Path
    from markat.ponnx.external_data import DiskBackedWorkspace

    g_relu = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "r",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    g_sig = helper.make_graph(
        [helper.make_node("Sigmoid", ["x"], ["y"])],
        "s",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    g_tanh = helper.make_graph(
        [helper.make_node("Tanh", ["x"], ["y"])],
        "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    meta = [
        {"is_baseline": True},
        {"precision": "fp16", "precision_source": "baseline"},
        {"precision": "int8_static_qdq", "precision_source": "baseline"},
    ]
    n_a = make_choice_site_node("sa", "ga", [g_relu, g_sig, g_tanh], meta, ["in0"], ["h0"])
    n_b = make_choice_site_node("sb", "gb", [g_relu, g_sig, g_tanh], meta, ["h0"], ["out0"])
    pm = helper.make_model(
        helper.make_graph(
            [n_a, n_b],
            "pm_cached_fb",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    stage1 = Stage1ScreeningResult(
        winner_choices={"ga": 2, "gb": 2},
        rankings={"ga": [2, 1, 0], "gb": [2, 1, 0]},
        relative_latency_shares={"ga": 0.5, "gb": 0.5},
    )
    feed = {"x": np.ones((1, 4), dtype=np.float32)}

    class _CachedFbOracle:
        providers = ["CPUExecutionProvider"]
        supports_profiling = True

        def __init__(self) -> None:
            self.profile_calls = 0

        def _ops(self, m_or_p: Any) -> tuple[str, str]:
            m = onnx.load(str(m_or_p), load_external_data=False) if isinstance(m_or_p, (str, Path)) else m_or_p
            return tuple(n.op_type for n in m.graph.node)  # type: ignore[return-value]

        def benchmark(self, m_or_p: Any, *_a: Any, enable_profiling: bool = False, **_kw: Any) -> LatencyStats:
            ops = self._ops(m_or_p)
            if "Tanh" in ops:
                lat = 2.0
            elif ops == ("Sigmoid", "Sigmoid"):
                lat = 5.0
            elif ops == ("Relu", "Relu"):
                lat = 10.0
            else:
                lat = 6.0
            trace = None
            if enable_profiling:
                self.profile_calls += 1
                trace = [{"name": "sa_r", "dur": 100}]
            return LatencyStats(
                p50_ms=lat, p95_ms=lat, p99_ms=lat, mean_ms=lat, std_ms=0.0,
                ci_low_ms=lat, ci_high_ms=lat, num_samples=1, samples_ms=(lat,),
                profile_trace_opt=trace,
            )

        def run_outputs(self, m_or_p: Any, _feed: Any) -> list[np.ndarray]:
            ops = self._ops(m_or_p)
            if ops in (("Relu", "Relu"), ("Sigmoid", "Sigmoid")):
                return [np.ones((1, 4), dtype=np.float32)]
            return [np.zeros((1, 4), dtype=np.float32)]

    # Disk-backed mode hits stage2.py:1524-1525 and stage2.py:1700-1708.
    db_oracle = _CachedFbOracle()
    with DiskBackedWorkspace(tmp_path / "ws_cached_fb") as ws:
        res_db = resolve_whole_graph(
            pm,
            stage1,
            db_oracle,
            feed,
            max_evaluations=12,
            min_sqnr_db=35.0,
            min_cosine=0.999,
            extra_seeds=[{"ga": 2, "gb": 1}],
            disk_workspace=ws,
        )
    assert res_db.winning_choices == {"ga": 1, "gb": 1}
    assert res_db.rejected_for_parity >= 2
    assert db_oracle.profile_calls >= 1

    # In-memory mode hits stage2.py:2232-2233.
    mem_oracle = _CachedFbOracle()
    res_mem = resolve_whole_graph(
        pm,
        stage1,
        mem_oracle,
        feed,
        max_evaluations=12,
        min_sqnr_db=35.0,
        min_cosine=0.999,
        extra_seeds=[{"ga": 2, "gb": 1}],
    )
    assert res_mem.winning_choices == {"ga": 1, "gb": 1}
    assert res_mem.rejected_for_parity >= 2

