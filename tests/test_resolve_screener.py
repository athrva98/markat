# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Stage-1 isolated choice-group extraction and screener."""

from __future__ import annotations

from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest
import torch

from markat.benchmark import LatencyStats, MockRuntimeOracle, OrtEpOracle, compute_latency_stats
from markat.ponnx import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    WeightRecipe,
    WeightRecipeTable,
    attach_weight_recipes,
    make_choice_site_node,
)
from markat.resolve import (
    Stage1ScreeningResult,
    extract_choice_group_candidates,
    screen_choice_groups,
)


def _make_multi_io_ponnx_with_recipes() -> tuple[onnx.ModelProto, dict[str, torch.Tensor]]:
    # Candidate 0: y0 = MatMul(a, w_scaled) + b_shifted, y1 = Relu(b)
    a0 = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])
    b0 = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])
    y0_0 = helper.make_tensor_value_info("y0", TensorProto.FLOAT, [1, 4])
    y1_0 = helper.make_tensor_value_info("y1", TensorProto.FLOAT, [1, 4])
    cand0 = helper.make_graph(
        [
            helper.make_node("MatMul", ["a", "w_scaled"], ["mm_out"], name="c0_mm"),
            helper.make_node("Add", ["mm_out", "b_shifted"], ["y0"], name="c0_add"),
            helper.make_node("Relu", ["b"], ["y1"], name="c0_relu"),
        ],
        "cand_0",
        [a0, b0],
        [y0_0, y1_0],
    )

    # Candidate 1: uses w_svd_u -> w_svd_v factorized MatMul + w_cat bias, y1 = Sigmoid(b)
    # Intentionally omit shape/type on cand1 boundary to verify outer value_info patching.
    a1 = helper.make_tensor_value_info("a", TensorProto.UNDEFINED, None)
    b1 = helper.make_tensor_value_info("b", TensorProto.UNDEFINED, None)
    y0_1 = helper.make_tensor_value_info("y0", TensorProto.UNDEFINED, None)
    y1_1 = helper.make_tensor_value_info("y1", TensorProto.UNDEFINED, None)
    cand1 = helper.make_graph(
        [
            helper.make_node("MatMul", ["a", "w_u"], ["mid"], name="c1_mm_u"),
            helper.make_node("MatMul", ["mid", "w_v"], ["mm_out"], name="c1_mm_v"),
            helper.make_node("Add", ["mm_out", "b_cat"], ["y0"], name="c1_add"),
            helper.make_node("Sigmoid", ["b"], ["y1"], name="c1_sig"),
        ],
        "cand_1",
        [a1, b1],
        [y0_1, y1_1],
    )

    choice_node = make_choice_site_node(
        site_id="site_multi",
        choice_group_id="grp_block",
        candidates=[cand0, cand1],
        candidate_meta=[{"kind": "dense"}, {"kind": "svd"}],
        inputs=["outer_a", "outer_b"],
        outputs=["outer_y0", "outer_y1"],
    )

    outer_a = helper.make_tensor_value_info("outer_a", TensorProto.FLOAT, [1, 4])
    outer_b = helper.make_tensor_value_info("outer_b", TensorProto.FLOAT, [1, 4])
    outer_y0 = helper.make_tensor_value_info("outer_y0", TensorProto.FLOAT, [1, 4])
    outer_y1 = helper.make_tensor_value_info("outer_y1", TensorProto.FLOAT, [1, 4])

    graph = helper.make_graph(
        [choice_node],
        "ponnx_multi",
        [outer_a, outer_b],
        [outer_y0, outer_y1],
        initializer=[
            numpy_helper.from_array(np.ones((4,), dtype=np.float32), name="bias_base"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    table = WeightRecipeTable(
        recipes={
            "w_ref_alias": WeightRecipe(op="w_ref", inputs=("w_base",)),
            "w_scaled": WeightRecipe(
                op="w_scale", inputs=("w_ref_alias", "scale_vec"), params={"axis": 0}
            ),
            "b_shifted": WeightRecipe(op="w_bias_shift", inputs=("bias_base", "bias_delta")),
            "w_u": WeightRecipe(op="w_svd_u", inputs=("w_base",), params={"rank": 2}),
            "w_v": WeightRecipe(op="w_svd_v", inputs=("w_base",), params={"rank": 2}),
            "b_cat": WeightRecipe(
                op="w_cat", inputs=("bias_half", "bias_half"), params={"axis": 0}
            ),
        }
    )
    attach_weight_recipes(model, table)

    base_weights = {
        "w_base": torch.eye(4, dtype=torch.float32),
        "scale_vec": torch.full((4,), 0.5, dtype=torch.float32),
        "bias_delta": torch.full((4,), 0.25, dtype=torch.float32),
        "bias_half": torch.zeros((2,), dtype=torch.float32),
    }
    return model, base_weights


class _GraphAwareFakeOracle:
    """Deterministic oracle keyed on extracted graph name / node count."""

    def __init__(
        self,
        latencies_by_graph: dict[str, tuple[float, float]],
        *,
        overlap_until_iters: dict[str, int] | None = None,
    ) -> None:
        self.latencies_by_graph = latencies_by_graph
        self.overlap_until_iters = overlap_until_iters or {}
        self.calls: list[tuple[str, int]] = []

    def benchmark(
        self,
        model_path_or_proto: Any,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _ = (input_feed, warmup_iters, enable_profiling)
        assert isinstance(model_path_or_proto, onnx.ModelProto)
        gname = model_path_or_proto.graph.name
        self.calls.append((gname, timed_iters))
        mean_ms, jitter = self.latencies_by_graph[gname]
        if gname in self.overlap_until_iters and timed_iters <= self.overlap_until_iters[gname]:
            jitter = max(jitter, 5.0)
        if jitter == 0.0:
            samples = [mean_ms] * timed_iters
        else:
            offsets = np.linspace(-jitter, jitter, num=timed_iters)
            samples = [max(1.0e-6, float(mean_ms + off)) for off in offsets]
        return compute_latency_stats(samples, seed=0)


def test_extract_multi_io_and_selective_recipe_materialization() -> None:
    model, base_weights = _make_multi_io_ponnx_with_recipes()
    model.ir_version = 14
    extracted = extract_choice_group_candidates(model, base_weights)

    assert list(extracted.keys()) == ["grp_block"]
    cands = extracted["grp_block"]
    assert len(cands) == 2

    for cand_model in cands:
        onnx.checker.check_model(cand_model)
        assert 0 < cand_model.ir_version <= 10
        assert all(imp.domain != PONNX_DOMAIN for imp in cand_model.opset_import)
        assert [vi.name for vi in cand_model.graph.input] == ["a", "b"]
        assert [vi.name for vi in cand_model.graph.output] == ["y0", "y1"]
        for vi in list(cand_model.graph.input) + list(cand_model.graph.output):
            assert vi.type.tensor_type.elem_type == TensorProto.FLOAT
            assert [d.dim_value for d in vi.type.tensor_type.shape.dim] == [1, 4]

    c0_inits = {init.name: numpy_helper.to_array(init) for init in cands[0].graph.initializer}
    assert set(c0_inits.keys()) == {"w_scaled", "b_shifted"}
    np.testing.assert_allclose(c0_inits["w_scaled"], np.eye(4, dtype=np.float32) * 0.5)
    np.testing.assert_allclose(c0_inits["b_shifted"], np.full((4,), 1.25, dtype=np.float32))

    c1_inits = {init.name: numpy_helper.to_array(init) for init in cands[1].graph.initializer}
    assert set(c1_inits.keys()) == {"w_u", "w_v", "b_cat"}
    assert c1_inits["w_u"].shape == (4, 2)
    assert c1_inits["w_v"].shape == (2, 4)
    np.testing.assert_allclose(c1_inits["b_cat"], np.zeros((4,), dtype=np.float32))


def test_extract_additional_recipe_ops_and_tied_sites() -> None:
    x0 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y0 = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    c0_a = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w_bn"], ["y"], name="mm_bn")],
        "c0_a",
        [x0],
        [y0],
    )
    c1_a = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w_bd"], ["y"], name="mm_bd")],
        "c1_a",
        [x0],
        [y0],
    )
    c0_b = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w_res"], ["y"], name="mm_res")],
        "c0_b",
        [x0],
        [y0],
    )
    c1_b = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"], name="relu_b")],
        "c1_b",
        [x0],
        [y0],
    )

    site_a = make_choice_site_node("s_a", "tied_grp", [c0_a, c1_a], [{}, {}], ["x"], ["y"])
    site_b = make_choice_site_node("s_b", "tied_grp", [c0_b, c1_b], [{}, {}], ["x"], ["y"])
    graph = helper.make_graph([site_a, site_b], "tied_main", [x0], [y0])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    table = WeightRecipeTable(
        recipes={
            "w_bn": WeightRecipe(op="w_fold_bn", inputs=("w4", "gamma", "var"), params={"eps": 1e-5}),
            "w_bd": WeightRecipe(op="w_block_diag", inputs=("w2a", "w2b")),
            "w_res": WeightRecipe(op="w_reshape", inputs=("w_flat",), params={"shape": [4, 4]}),
        }
    )
    attach_weight_recipes(model, table)
    base_weights = {
        "w4": np.ones((4, 4), dtype=np.float32),
        "gamma": np.full((4,), 2.0, dtype=np.float32),
        "var": np.full((4,), 3.0, dtype=np.float32),
        "w2a": np.ones((2, 2), dtype=np.float32),
        "w2b": np.full((2, 2), 2.0, dtype=np.float32),
        "w_flat": np.arange(16, dtype=np.float32),
    }

    extracted = extract_choice_group_candidates(model, base_weights)
    assert list(extracted.keys()) == ["tied_grp"]
    assert len(extracted["tied_grp"]) == 2
    for cand_model in extracted["tied_grp"]:
        onnx.checker.check_model(cand_model)
        assert len(cand_model.graph.input) == 2
        assert len(cand_model.graph.output) == 2
    assert {i.name for i in extracted["tied_grp"][0].graph.initializer} == {"w_bn", "w_res"}
    assert {i.name for i in extracted["tied_grp"][1].graph.initializer} == {"w_bd"}


def test_screen_choice_groups_successive_halving_and_early_stopping() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    cands = [
        helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], f"g0_c{i}", [x], [y])
        for i in range(4)
    ]
    site0 = make_choice_site_node("site_0", "g0", cands, [{} for _ in cands], ["x"], ["y"])
    site1 = make_choice_site_node(
        "site_1",
        "g1",
        cands[:2],
        [{}, {}],
        ["x"],
        ["y"],
    )
    model = helper.make_model(
        helper.make_graph([site0, site1], "sh_test", [x], [y]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )

    oracle = _GraphAwareFakeOracle(
        latencies_by_graph={
            # g0: cand 2 is fastest (1.0), cand 0 is close (1.4), cand 1 (4.0) & cand 3 (15.0) are slower
            "g0_cand_0": (1.4, 0.1),
            "g0_cand_1": (4.0, 0.2),
            "g0_cand_2": (1.0, 0.1),
            "g0_cand_3": (15.0, 0.2),
            # g1: cand 1 (3.0) faster than cand 0 (6.0)
            "g1_cand_0": (6.0, 0.1),
            "g1_cand_1": (3.0, 0.1),
        },
        overlap_until_iters={"g0_cand_0": 5},
    )

    result = screen_choice_groups(
        model,
        oracle,
        {"x": np.zeros((1, 4), dtype=np.float32)},
        initial_iters=5,
        max_iters=20,
        halving_factor=2,
    )
    assert isinstance(result, Stage1ScreeningResult)
    assert result.winner_choices == {"g0": 2, "g1": 1}
    assert result.rankings["g0"] == [2, 0, 1, 3]
    assert result.rankings["g1"] == [1, 0]
    assert result.early_stopped["g0"][3] == 5
    assert result.early_stopped["g0"][1] == 5
    # cand 3 was early-stopped in round 1 (5 iters) and never re-benchmarked at 10 or 20
    assert ("g0_cand_3", 10) not in oracle.calls
    assert ("g0_cand_3", 20) not in oracle.calls
    assert sum(result.relative_latency_shares.values()) == pytest.approx(1.0)
    assert result.relative_latency_shares["g0"] == pytest.approx(1.0 / 4.0)
    assert result.relative_latency_shares["g1"] == pytest.approx(3.0 / 4.0)


def test_screen_choice_groups_with_mock_and_real_ort_ep_oracle() -> None:
    model, base_weights = _make_multi_io_ponnx_with_recipes()
    feeds = {
        "a": np.ones((1, 4), dtype=np.float32),
        "b": np.full((1, 4), -0.5, dtype=np.float32),
    }

    mock_oracle = MockRuntimeOracle(base_latency_ms=2.5, jitter_ms=0.1, seed=7)
    mock_res = screen_choice_groups(
        model,
        mock_oracle,
        feeds,
        base_weights=base_weights,
        initial_iters=5,
        max_iters=10,
    )
    assert set(mock_res.winner_choices.keys()) == {"grp_block"}
    assert mock_res.winner_choices["grp_block"] in (0, 1)
    assert sorted(mock_res.rankings["grp_block"]) == [0, 1]
    assert mock_res.relative_latency_shares == {"grp_block": 1.0}

    ort_oracle = OrtEpOracle(providers=["CPUExecutionProvider"], adaptive_warmup=False)
    ort_res = screen_choice_groups(
        model,
        ort_oracle,
        feeds,
        base_weights=base_weights,
        initial_iters=3,
        max_iters=6,
        warmup_iters=1,
    )
    assert set(ort_res.winner_choices.keys()) == {"grp_block"}
    assert ort_res.winner_choices["grp_block"] in (0, 1)
    assert sorted(ort_res.rankings["grp_block"]) == [0, 1]
    assert ort_res.candidate_stats["grp_block"][0].mean_ms > 0.0
    assert ort_res.candidate_stats["grp_block"][1].mean_ms > 0.0
    assert ort_res.relative_latency_shares == {"grp_block": 1.0}


def test_feed_formats_and_degenerate_cases() -> None:
    # 1. Empty model with no ChoiceSite nodes
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    plain_model = helper.make_model(
        helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "plain", [x], [y]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    assert extract_choice_group_candidates(plain_model) == {}
    empty_res = screen_choice_groups(plain_model, MockRuntimeOracle(), None)
    assert empty_res.winner_choices == {}
    assert empty_res.rankings == {}
    assert empty_res.relative_latency_shares == {}

    # 2. Single-candidate site + various feed formats (None, spec tuple, group dict, array, callable)
    c0 = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "solo", [x], [y])
    solo_site = make_choice_site_node("s0", "solo_grp", [c0], [{}], ["x"], ["y"])
    solo_model = helper.make_model(
        helper.make_graph([solo_site], "solo_m", [x], [y]),
        opset_imports=[helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    zero_oracle = _GraphAwareFakeOracle({"solo_grp_cand_0": (0.0, 0.0)})
    for feed_arg in (
        None,
        {"solo_grp": {"x": ([1, 4], "float32")}},
        {"solo_grp": {"x": ([1, 4], "int64")}},
        {"solo_grp": {"x": ([1, 4], "bool")}},
        {"other_name": np.zeros((1, 4), dtype=np.float32)},
        np.zeros((1, 4), dtype=np.float32),
        [([1, 4], np.float32)],
        lambda m: {m.graph.input[0].name: np.zeros((1, 4), dtype=np.float32)},
        "opaque_custom_feed",
    ):
        res = screen_choice_groups(solo_model, zero_oracle, feed_arg, initial_iters=2, max_iters=4)
        assert res.winner_choices == {"solo_grp": 0}
        assert res.relative_latency_shares == {"solo_grp": 1.0}

    # 3. Synthesize int64 and bool ValueInfoProto inputs
    xi = helper.make_tensor_value_info("xi", TensorProto.INT64, [1, 2])
    xb = helper.make_tensor_value_info("xb", TensorProto.BOOL, [1, 2])
    yi = helper.make_tensor_value_info("yi", TensorProto.INT64, [1, 2])
    yb = helper.make_tensor_value_info("yb", TensorProto.BOOL, [1, 2])
    c_types = helper.make_graph(
        [
            helper.make_node("Identity", ["xi"], ["yi"]),
            helper.make_node("Identity", ["xb"], ["yb"]),
        ],
        "types",
        [xi, xb],
        [yi, yb],
    )
    t_site = make_choice_site_node("st", "t_grp", [c_types], [{}], ["xi", "xb"], ["yi", "yb"])
    t_model = helper.make_model(
        helper.make_graph([t_site], "tm", [xi, xb], [yi, yb]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    t_res = screen_choice_groups(t_model, MockRuntimeOracle(), None, initial_iters=2, max_iters=4)
    assert t_res.winner_choices == {"t_grp": 0}


def test_halving_with_more_than_two_survivors_and_shared_recipes() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    # 4 candidates all close enough in round 1 (not early-stopped) -> halved to 2
    cands = [
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w_shared"], ["y"])],
            f"c{i}",
            [x],
            [y],
            initializer=[numpy_helper.from_array(np.eye(4, dtype=np.float32), name="local_init")]
            if i == 0
            else [],
        )
        for i in range(4)
    ]
    site_a = make_choice_site_node("sa", "g_halve", cands, [{} for _ in cands], ["x"], ["y"])
    site_b = make_choice_site_node("sb", "g_halve", cands, [{} for _ in cands], ["x"], ["y"])
    model = helper.make_model(
        helper.make_graph([site_a, site_b], "halve_m", [x], [y]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    attach_weight_recipes(
        model,
        WeightRecipeTable(
            recipes={
                "w_shared": WeightRecipe(op="w_scale", inputs=("w_base", "scale_neg"), params={"axis": -2}),
            }
        ),
    )
    base_weights = {
        "w_base": numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w_base"),
        "scale_neg": np.ones((4,), dtype=np.float32),
    }
    oracle = _GraphAwareFakeOracle(
        latencies_by_graph={
            "g_halve_cand_0": (1.0, 2.0),
            "g_halve_cand_1": (1.1, 2.0),
            "g_halve_cand_2": (1.2, 2.0),
            "g_halve_cand_3": (1.3, 2.0),
        }
    )
    res = screen_choice_groups(
        model,
        oracle,
        None,
        base_weights=base_weights,
        initial_iters=3,
        max_iters=6,
        halving_factor=2,
    )
    assert res.winner_choices == {"g_halve": 0}
    assert res.rounds_run["g_halve"] == 2
    assert ("g_halve_cand_2", 6) not in oracle.calls
    assert ("g_halve_cand_3", 6) not in oracle.calls


def test_malformed_choice_site_errors() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    bad_missing = helper.make_node("ChoiceSite", ["x"], ["y"], domain=PONNX_DOMAIN, name="bad0")
    m0 = helper.make_model(helper.make_graph([bad_missing], "m0", [x], [y]))
    with pytest.raises(ValueError, match="missing required"):
        extract_choice_group_candidates(m0)

    bad_empty_gid = make_choice_site_node("s", "", [helper.make_graph([], "g", [x], [y])], [{}], ["x"], ["y"])
    m1 = helper.make_model(helper.make_graph([bad_empty_gid], "m1", [x], [y]))
    with pytest.raises(ValueError, match="empty 'choice_group_id'"):
        extract_choice_group_candidates(m1)

    bad_empty_cands = helper.make_node("ChoiceSite", ["x"], ["y"], domain=PONNX_DOMAIN, name="bad_cands")
    attr_gid = onnx.AttributeProto(name="choice_group_id", type=onnx.AttributeProto.STRING, s=b"gid")
    attr_cands = onnx.AttributeProto(name="candidates", type=onnx.AttributeProto.GRAPHS)
    bad_empty_cands.attribute.extend([attr_gid, attr_cands])
    m2 = helper.make_model(helper.make_graph([bad_empty_cands], "m2", [x], [y]))
    with pytest.raises(ValueError, match="no candidate graphs"):
        extract_choice_group_candidates(m2)


def test_validation_and_error_paths() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    c0 = helper.make_graph([helper.make_node("MatMul", ["x", "missing_w"], ["y"])], "c0", [x], [y])
    c1 = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "c1", [x], [y])
    site = make_choice_site_node("s0", "g0", [c0, c1], [{}, {}], ["x"], ["y"])
    model = helper.make_model(
        helper.make_graph([site], "err_m", [x], [y]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )

    oracle = MockRuntimeOracle()
    with pytest.raises(ValueError, match="initial_iters"):
        screen_choice_groups(model, oracle, None, initial_iters=0)
    with pytest.raises(ValueError, match="max_iters"):
        screen_choice_groups(model, oracle, None, initial_iters=10, max_iters=5)
    with pytest.raises(ValueError, match="halving_factor"):
        screen_choice_groups(model, oracle, None, halving_factor=1)
    with pytest.raises(ValueError, match="warmup_iters"):
        screen_choice_groups(model, oracle, None, warmup_iters=-1)

    with pytest.raises(KeyError, match="missing_w"):
        extract_choice_group_candidates(model)

    with pytest.raises(TypeError, match="Unsupported weight tensor type"):
        extract_choice_group_candidates(model, {"missing_w": "not_a_tensor"})

    # Cyclic recipe
    attach_weight_recipes(
        model,
        WeightRecipeTable(
            recipes={
                "missing_w": WeightRecipe(op="w_ref", inputs=("other_w",)),
                "other_w": WeightRecipe(op="w_ref", inputs=("missing_w",)),
            }
        ),
    )
    with pytest.raises(ValueError, match="Cyclic weight recipe"):
        extract_choice_group_candidates(model)

    # Mismatched candidate counts across tied sites
    site_a = make_choice_site_node("sa", "g_mis", [c1, c1], [{}, {}], ["x"], ["y"])
    site_b = make_choice_site_node("sb", "g_mis", [c1], [{}], ["x"], ["y"])
    mis_model = helper.make_model(
        helper.make_graph([site_a, site_b], "mis_m", [x], [y]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    with pytest.raises(ValueError, match="mismatched candidate counts"):
        extract_choice_group_candidates(mis_model)

    # Missing feed key in multi-input model
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4])
    c_multi = helper.make_graph([helper.make_node("Add", ["a", "b"], ["y"])], "cm", [a, b], [y])
    multi_site = make_choice_site_node("sm", "gm", [c_multi, c_multi], [{}, {}], ["a", "b"], ["y"])
    multi_model = helper.make_model(
        helper.make_graph([multi_site], "mm", [a, b], [y]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )
    with pytest.raises(KeyError, match="missing required inputs"):
        screen_choice_groups(multi_model, oracle, {"only_one": np.zeros((1, 4), dtype=np.float32)})


def test_screener_helper_edge_branches() -> None:
    from markat.resolve.screener import _synthesize_from_value_info, _to_tensor_proto

    # Line 79: _to_tensor_proto rejects unsupported types directly
    with pytest.raises(TypeError, match="Unsupported weight tensor type"):
        _to_tensor_proto("bad_w", "not_a_tensor")

    # _synthesize_from_value_info: no tensor_type (441->450), elem_type=0 (443->445), no shape (445->450)
    rng = np.random.default_rng(42)
    vi_empty = onnx.ValueInfoProto()
    vi_empty.name = "v_empty"
    arr_empty = _synthesize_from_value_info(vi_empty, rng)
    assert arr_empty.shape == (1,) and arr_empty.dtype == np.float32

    vi_no_elem_no_shape = onnx.ValueInfoProto()
    vi_no_elem_no_shape.name = "v_partial"
    vi_no_elem_no_shape.type.tensor_type.elem_type = TensorProto.UNDEFINED
    arr_partial = _synthesize_from_value_info(vi_no_elem_no_shape, rng)
    assert arr_partial.shape == (1,) and arr_partial.dtype == np.float32

    # Build a model exercising:
    # - external-location initializer skipped in _build_base_weight_store (90->89)
    # - duplicate value_info name (202->197)
    # - outer value_info without tensor_type (218->220)
    # - custom opset domain in opset_import (249->243)
    # - empty output name "" in cand_graph node (261->260)
    # - w_ref chaining to another recipe (161)
    # - w_scale with axis == w.ndim - 1 (121->125)
    # - tied sites where site 0 has initializer w_shared and site 1 references w_shared (412)
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    mid_vi = onnx.ValueInfoProto()
    mid_vi.name = "mid"
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    cx = helper.make_tensor_value_info("cx", TensorProto.UNDEFINED, None)
    cy = helper.make_tensor_value_info("cy", TensorProto.FLOAT, [1, 4])

    w_shared_init = numpy_helper.from_array(np.eye(4, dtype=np.float32), name="w_shared")
    c0_s0 = helper.make_graph(
        [helper.make_node("MatMul", ["cx", "w_shared"], ["cy"], name="s0_mm")],
        "c0_s0",
        [cx],
        [cy],
        initializer=[w_shared_init],
    )
    c1_s0 = helper.make_graph(
        [helper.make_node("Relu", ["cx"], ["cy"], name="s0_relu")],
        "c1_s0",
        [cx],
        [cy],
    )
    # Site 1 uses Dropout with optional "" second output and references w_shared & w_scaled_last
    c0_s1 = helper.make_graph(
        [
            helper.make_node("MatMul", ["cx", "w_shared"], ["m1"], name="s1_mm1"),
            helper.make_node("MatMul", ["m1", "w_scaled_last"], ["m2"], name="s1_mm2"),
            helper.make_node("Dropout", ["m2"], ["cy", ""], name="s1_drop"),
        ],
        "c0_s1",
        [cx],
        [cy],
    )
    c1_s1 = helper.make_graph(
        [helper.make_node("Relu", ["cx"], ["cy"], name="s1_relu")],
        "c1_s1",
        [cx],
        [cy],
    )

    site0 = make_choice_site_node("s0", "grp_edge", [c0_s0, c1_s0], [{}, {}], ["x"], ["mid"])
    site1 = make_choice_site_node("s1", "grp_edge", [c0_s1, c1_s1], [{}, {}], ["mid"], ["y"])

    ext_init = TensorProto()
    ext_init.name = "ext_ignored"
    ext_init.data_type = TensorProto.FLOAT
    ext_init.dims.extend([1])
    ext_init.data_location = TensorProto.EXTERNAL

    dup_x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph(
        [site0, site1],
        "edge_graph",
        [x_vi],
        [y_vi],
        initializer=[ext_init],
        value_info=[dup_x_vi, mid_vi],
    )
    model = helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("custom.domain", 1),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    table = WeightRecipeTable(
        recipes={
            "w_step1": WeightRecipe(op="w_ref", inputs=("w_base",)),
            "w_step2": WeightRecipe(op="w_ref", inputs=("w_step1",)),
            "w_scaled_last": WeightRecipe(
                op="w_scale", inputs=("w_step2", "scale_last"), params={"axis": 1}
            ),
        }
    )
    attach_weight_recipes(model, table)
    base_weights = {
        "w_base": torch.eye(4, dtype=torch.float32),
        "w_shared": torch.eye(4, dtype=torch.float32),
        "scale_last": torch.ones((4,), dtype=torch.float32),
    }

    extracted = extract_choice_group_candidates(model, base_weights=base_weights)
    assert len(extracted["grp_edge"]) == 2
    init_names = {init.name for init in extracted["grp_edge"][0].graph.initializer}
    assert "w_shared" in init_names
    assert "w_scaled_last" in init_names
    assert "ext_ignored" not in init_names


def test_screener_feed_synthesis_and_materialization_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover bfloat16/bool/int64 synthesis, spec materialization, and feed dispatch."""
    import sys
    from markat.resolve.screener import (
        _materialize_spec_or_array,
        _resolve_candidate_feed,
        _synthesize_from_value_info,
    )

    rng = np.random.default_rng(0)
    vi_bf16 = helper.make_tensor_value_info("bf", TensorProto.BFLOAT16, [1, 4])
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    with pytest.raises(ValueError, match="ml_dtypes is required"):
        _synthesize_from_value_info(vi_bf16, rng)

    vi_bool = helper.make_tensor_value_info("fl", TensorProto.BOOL, [1, 4])
    out_bool = _synthesize_from_value_info(vi_bool, rng)
    assert out_bool.dtype == np.bool_ and out_bool.shape == (1, 4)

    vi_i64 = helper.make_tensor_value_info("ix", TensorProto.INT64, [1, 4])
    out_i64 = _synthesize_from_value_info(vi_i64, rng)
    assert out_i64.dtype == np.int64 and out_i64.shape == (1, 4)

    # _materialize_spec_or_array
    mf = _materialize_spec_or_array(((1, 4), np.float32), rng)
    assert mf.dtype == np.float32 and mf.shape == (1, 4)
    mb = _materialize_spec_or_array(((1, 4), np.bool_), rng)
    assert mb.dtype == np.bool_ and mb.shape == (1, 4)
    mi = _materialize_spec_or_array(((1, 4), np.int64), rng)
    assert mi.dtype == np.int64 and mi.shape == (1, 4)
    raw = np.ones((2,), dtype=np.float32)
    assert _materialize_spec_or_array(raw, rng) is raw

    # _resolve_candidate_feed
    cand_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])],
            "c",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    assert _resolve_candidate_feed("g", cand_m, lambda _m: {"x": raw}, 0) == {"x": raw}
    arr_feed = _resolve_candidate_feed("g", cand_m, raw, 0)
    assert isinstance(arr_feed, tuple) and arr_feed[0] is raw
    t_raw = torch.ones(4)
    t_feed = _resolve_candidate_feed("g", cand_m, t_raw, 0)
    assert isinstance(t_feed, tuple) and t_feed[0] is t_raw
    seq_feed = _resolve_candidate_feed("g", cand_m, [((1, 4), np.float32)], 0)
    assert isinstance(seq_feed, tuple) and seq_feed[0].shape == (1, 4)
    sentinel = object()
    assert _resolve_candidate_feed("g", cand_m, sentinel, 0) is sentinel
