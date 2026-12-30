# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for per-site sensitivity-guided mixed precision & strict monotonicity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
import torch

from markat.benchmark.oracle import LatencyStats, compute_latency_stats
from markat.ponnx import PONNX_DOMAIN, PONNX_OPSET_VERSION, make_choice_site_node
from markat.ponnx.external_data import write_torch_weights_external
from markat.resolve.screener import Stage1ScreeningResult
from markat.resolve.stage2 import (
    _find_parity_safe_fast_seed_with_site_overrides,
    _is_strictly_faster,
    _run_ort_outputs,
    _violates_monotonicity_floor,
    resolve_whole_graph,
)


def _make_multi_group_scale_ponnx(
    num_groups: int,
    outlier_indices: set[int],
    *,
    num_cands: int = 2,
    outlier_delta: float = 0.5,
    safe_delta: float = 1e-4,
    baseline_prec_idx: int | None = None,
    external_dir: Path | None = None,
) -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    """Build a sequential N-group .ponnx model with controllable per-site parity errors.

    Candidate 0 is exact Identity (FP32 baseline).
    Higher candidates add a deterministic constant bias:
      - Safe groups add ``safe_delta`` (high SQNR, >= 35 dB).
      - Outlier groups add ``outlier_delta`` (low SQNR, fails ``min_sqnr_db=35.0``).
    """
    in_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    ext_weights: dict[str, torch.Tensor] = {}

    prev_tensor = "x"
    if external_dir is not None:
        ext_weights["ext_eye"] = torch.eye(8, dtype=torch.float32)
        nodes.append(helper.make_node("MatMul", [prev_tensor, "ext_eye"], ["x_ext"], name="ext_mm"))
        prev_tensor = "x_ext"

    for i in range(num_groups):
        gid = f"g{i:02d}"
        sid = f"s{i:02d}"
        dst = "y" if i == num_groups - 1 else f"h{i:02d}"
        cands: list[onnx.GraphProto] = []
        meta: list[dict[str, Any]] = []

        for c in range(num_cands):
            cx = helper.make_tensor_value_info("cx", TensorProto.FLOAT, [1, 8])
            cy = helper.make_tensor_value_info("cy", TensorProto.FLOAT, [1, 8])
            if c == 0:
                g = helper.make_graph(
                    [helper.make_node("Identity", ["cx"], ["cy"], name=f"{sid}_c0_id")],
                    f"{sid}_c0",
                    [cx],
                    [cy],
                )
                meta.append({"precision": "fp32", "is_baseline": True})
            else:
                delta = outlier_delta if i in outlier_indices else safe_delta
                bias_name = f"{sid}_c{c}_bias"
                if external_dir is not None:
                    ext_weights[bias_name] = torch.full((1, 8), delta, dtype=torch.float32)
                else:
                    inits.append(
                        helper.make_tensor(
                            bias_name,
                            TensorProto.FLOAT,
                            [1, 8],
                            [delta] * 8,
                        )
                    )
                g = helper.make_graph(
                    [helper.make_node("Add", ["cx", bias_name], ["cy"], name=f"{sid}_c{c}_add")],
                    f"{sid}_c{c}",
                    [cx],
                    [cy],
                )
                entry: dict[str, Any] = {"precision": "fp16", "is_baseline": False}
                if baseline_prec_idx is not None and c == baseline_prec_idx:
                    entry["precision_source"] = "baseline"
                meta.append(entry)
            cands.append(g)

        nodes.append(
            make_choice_site_node(
                site_id=sid,
                choice_group_id=gid,
                candidates=cands,
                candidate_meta=meta,
                inputs=[prev_tensor],
                outputs=[dst],
            )
        )
        prev_tensor = dst

    if external_dir is not None:
        external_dir.mkdir(parents=True, exist_ok=True)
        inits.extend(write_torch_weights_external(ext_weights, external_dir / "weights.data"))

    graph = helper.make_graph(nodes, "mixprec_ponnx", [in_vi], [out_vi], initializer=inits)
    model = helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    feed = {"x": np.full((1, 8), 1.0, dtype=np.float32)}
    return model, feed


class _QuantCountOracle:
    """Deterministic latency oracle: more quantized (Add) sites => strictly faster latency."""

    ep_name = "CPUExecutionProvider"

    def __init__(self, *, base_ms: float = 20.0, gain_per_site_ms: float = 0.8) -> None:
        self.base_ms = base_ms
        self.gain_per_site_ms = gain_per_site_ms
        self.calls: list[int] = []

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 1,
        timed_iters: int = 6,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _ = (input_feed, warmup_iters, enable_profiling)
        model = (
            onnx.load(str(model_path_or_proto), load_external_data=False)
            if isinstance(model_path_or_proto, (Path, str))
            else model_path_or_proto
        )
        quant_count = sum(1 for node in model.graph.node if node.op_type == "Add")
        self.calls.append(quant_count)
        lat = max(0.5, self.base_ms - quant_count * self.gain_per_site_ms)
        return compute_latency_stats([lat] * max(3, timed_iters), seed=0)


def _sqnr_db(ref: np.ndarray, cand: np.ndarray) -> float:
    r = ref.astype(np.float64).reshape(-1)
    g = cand.astype(np.float64).reshape(-1)
    diff = float(np.linalg.norm(r - g))
    if diff == 0.0:
        return float("inf")
    return float(20.0 * np.log10(float(np.linalg.norm(r)) / diff))


@pytest.mark.parametrize("outlier_idx", [0, 7, 15])
def test_bisection_isolates_single_outlier_in_16_groups_within_10_probes(outlier_idx: int) -> None:
    """1 outlier out of 16 is isolated in <= 10 parity probes, keeping 15/16 quantized."""
    ponnx, feed = _make_multi_group_scale_ponnx(16, {outlier_idx}, num_cands=2)
    stage1 = Stage1ScreeningResult(
        winner_choices={f"g{i:02d}": 1 for i in range(16)},
        rankings={f"g{i:02d}": [1, 0] for i in range(16)},
        relative_latency_shares={f"g{i:02d}": 1.0 / 16.0 for i in range(16)},
    )
    oracle = _QuantCountOracle()

    res = resolve_whole_graph(
        ponnx,
        stage1,
        oracle,
        feed,
        max_evaluations=3,  # c_base, c_init (fails parity), c_parity_safe_fast (wins!)
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )

    expected = {f"g{i:02d}": (0 if i == outlier_idx else 1) for i in range(16)}
    assert res.winning_choices == expected
    assert sum(res.winning_choices.values()) == 15
    assert res.bisect_probes_used <= 10
    assert res.bisect_probes_used > 0
    assert res.evaluations_used == 3
    assert res.fell_back_to_baseline is False
    assert res.winning_stats.p50_ms < res.baseline_stats.p50_ms

    win_out = _run_ort_outputs(res.winning_model, feed)
    assert win_out is not None
    assert _sqnr_db(feed["x"], win_out[0]) >= 35.0


def test_bisection_isolates_two_outliers_in_8_groups() -> None:
    """2 outlier groups out of 8 are reverted to FP32 while 6/8 stay quantized."""
    ponnx, feed = _make_multi_group_scale_ponnx(8, {1, 6}, num_cands=2)
    stage1 = Stage1ScreeningResult(
        winner_choices={f"g{i:02d}": 1 for i in range(8)},
        rankings={f"g{i:02d}": [1, 0] for i in range(8)},
        relative_latency_shares={f"g{i:02d}": 1.0 / 8.0 for i in range(8)},
    )
    oracle = _QuantCountOracle()

    res = resolve_whole_graph(
        ponnx,
        stage1,
        oracle,
        feed,
        max_evaluations=3,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )

    expected = {f"g{i:02d}": (0 if i in {1, 6} else 1) for i in range(8)}
    assert res.winning_choices == expected
    assert sum(res.winning_choices.values()) == 6
    assert 0 < res.bisect_probes_used <= 24
    assert res.evaluations_used == 3
    assert res.fell_back_to_baseline is False
    assert res.winning_stats.p50_ms < res.baseline_stats.p50_ms

    win_out = _run_ort_outputs(res.winning_model, feed)
    assert win_out is not None
    assert _sqnr_db(feed["x"], win_out[0]) >= 35.0


def test_bisection_all_toxic_falls_back_without_wasting_latency_budget() -> None:
    """When every active group violates parity, bisection returns None and keeps c_base."""
    ponnx, feed = _make_multi_group_scale_ponnx(8, set(range(8)), num_cands=2)
    stage1 = Stage1ScreeningResult(
        winner_choices={f"g{i:02d}": 1 for i in range(8)},
        rankings={f"g{i:02d}": [1, 0] for i in range(8)},
        relative_latency_shares={f"g{i:02d}": 1.0 / 8.0 for i in range(8)},
    )
    oracle = _QuantCountOracle()

    res = resolve_whole_graph(
        ponnx,
        stage1,
        oracle,
        feed,
        max_evaluations=2,  # Only c_base and c_init; zero wasted latency evals on bisection
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )

    assert res.winning_choices == {f"g{i:02d}": 0 for i in range(8)}
    assert res.fell_back_to_baseline is True
    assert res.evaluations_used == 2
    assert res.bisect_probes_used > 0
    assert res.bisect_probes_used <= 24


def test_bisection_helper_caching_and_budget_boundaries() -> None:
    """Direct unit tests for _find_parity_safe_fast_seed_with_site_overrides edge cases and caching."""
    gids = [f"g{i}" for i in range(8)]
    c_base = {g: 0 for g in gids}
    seed = {g: 1 for g in gids}
    empty_sites: dict[str, list[str]] = {}

    # max_probes == 0 and single active group return (None, {}, 0).
    assert _find_parity_safe_fast_seed_with_site_overrides(
        seed, c_base, gids, empty_sites, lambda _c, _o: True, max_probes=0
    ) == (None, {}, 0)
    single_seed = {g: (1 if g == "g0" else 0) for g in gids}
    assert _find_parity_safe_fast_seed_with_site_overrides(
        single_seed, c_base, gids, empty_sites, lambda _c, _o: True, max_probes=5
    ) == (None, {}, 0)

    # Probe cache prevents re-probing identical canonical choice vectors.
    seen_calls: list[tuple[int, ...]] = []
    cache: dict[tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]], bool] = {}

    def _probe_outlier_7(cand: dict[str, int], _overrides: dict[str, int]) -> bool:
        seen_calls.append(tuple(cand[g] for g in gids))
        return cand["g7"] == 0

    found1, ov1, used1 = _find_parity_safe_fast_seed_with_site_overrides(
        seed, c_base, gids, empty_sites, _probe_outlier_7, max_probes=16, probe_cache=cache
    )
    assert found1 == {g: (0 if g == "g7" else 1) for g in gids}
    assert ov1 == {}
    assert used1 == 3
    calls_before = len(seen_calls)
    found2, ov2, used2 = _find_parity_safe_fast_seed_with_site_overrides(
        seed, c_base, gids, empty_sites, _probe_outlier_7, max_probes=16, probe_cache=cache
    )
    assert found2 == found1
    assert ov2 == {}
    assert used2 == 0
    assert len(seen_calls) == calls_before

    # Budget exhaustion before finding any passing subset returns (None, {}, max_probes).
    found_none, _, used_cap = _find_parity_safe_fast_seed_with_site_overrides(
        seed, c_base, gids, empty_sites, lambda _c, _o: False, max_probes=2
    )
    assert found_none is None
    assert used_cap == 2

    # Budget exhaustion after verifying left half keeps verified partial passing subset.
    found_partial, _, used_partial = _find_parity_safe_fast_seed_with_site_overrides(
        seed, c_base, gids, empty_sites, _probe_outlier_7, max_probes=1
    )
    assert used_partial == 1
    assert found_partial == {g: (1 if g in gids[:4] else 0) for g in gids}

    # Budget exhaustion while probing right-side unknown subset returns verified safe subset.
    def _probe_outliers_0_and_7(cand: dict[str, int], _overrides: dict[str, int]) -> bool:
        return cand["g0"] == 0 and cand["g7"] == 0

    found_mid, _, used_mid = _find_parity_safe_fast_seed_with_site_overrides(
        seed, c_base, gids, empty_sites, _probe_outliers_0_and_7, max_probes=3
    )
    assert found_mid is None
    assert used_mid == 3

    # Also verify non-monotonic budget cut inside right branch with known_fails=False.
    found_cut, _, used_cut = _find_parity_safe_fast_seed_with_site_overrides(
        seed,
        c_base,
        gids,
        empty_sites,
        lambda c, _o: c["g1"] == 0 and c["g6"] == 0,
        max_probes=4,
    )
    assert found_cut is not None
    assert used_cut == 4
    assert found_cut["g1"] == 0 and found_cut["g6"] == 0


def test_max_parity_bisect_probes_disabled_and_validation() -> None:
    """max_parity_bisect_probes=0 disables bisection; invalid values raise ValueError."""
    ponnx, feed = _make_multi_group_scale_ponnx(8, {3}, num_cands=2)
    stage1 = Stage1ScreeningResult(
        winner_choices={f"g{i:02d}": 1 for i in range(8)},
        rankings={f"g{i:02d}": [1, 0] for i in range(8)},
        relative_latency_shares={f"g{i:02d}": 1.0 / 8.0 for i in range(8)},
    )
    oracle = _QuantCountOracle()

    res_off = resolve_whole_graph(
        ponnx,
        stage1,
        oracle,
        feed,
        max_evaluations=2,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=0,
    )
    assert res_off.bisect_probes_used == 0
    assert res_off.winning_choices == {f"g{i:02d}": 0 for i in range(8)}
    assert res_off.fell_back_to_baseline is True

    for bad_val in (-1, -10, True, False, 1.5, "4"):
        with pytest.raises(ValueError, match="max_parity_bisect_probes"):
            resolve_whole_graph(
                ponnx,
                stage1,
                oracle,
                feed,
                max_parity_bisect_probes=bad_val,  # type: ignore[arg-type]
            )


def test_bisection_triggered_by_uniform_top_base_prec_and_extra_seed() -> None:
    """Bisection triggers on c_uniform_top, c_uniform_base_prec, and extra_seeds."""
    # Case 1: c_init == c_base, c_uniform_top (all 2) has outlier at g02.
    ponnx_top, feed = _make_multi_group_scale_ponnx(4, {2}, num_cands=3, baseline_prec_idx=1)
    s1_base = Stage1ScreeningResult(
        winner_choices={f"g{i:02d}": 0 for i in range(4)},
        rankings={f"g{i:02d}": [0, 1, 2] for i in range(4)},
        relative_latency_shares={f"g{i:02d}": 0.25 for i in range(4)},
    )
    res_top = resolve_whole_graph(
        ponnx_top,
        s1_base,
        _QuantCountOracle(),
        feed,
        max_evaluations=3,
        min_sqnr_db=35.0,
    )
    assert res_top.winning_choices == {"g00": 2, "g01": 2, "g02": 0, "g03": 2}
    assert res_top.bisect_probes_used > 0

    # Case 2: c_uniform_base_prec (all 1) triggers bisection when c_uniform_top (all 2) is slower.
    class _PreferCand1Oracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(
            self,
            model_path_or_proto: Path | str | onnx.ModelProto,
            input_feed: Any,
            warmup_iters: int = 1,
            timed_iters: int = 6,
            enable_profiling: bool = False,
        ) -> LatencyStats:
            _ = (input_feed, warmup_iters, enable_profiling)
            m = (
                onnx.load(str(model_path_or_proto), load_external_data=False)
                if isinstance(model_path_or_proto, (Path, str))
                else model_path_or_proto
            )
            c1 = sum(1 for n in m.graph.node if "_c1_" in n.name)
            c2 = sum(1 for n in m.graph.node if "_c2_" in n.name)
            lat = 20.0 - 2.0 * c1 + 1.0 * c2
            return compute_latency_stats([max(0.5, lat)] * max(3, timed_iters), seed=0)

    res_bp = resolve_whole_graph(
        ponnx_top,
        s1_base,
        _PreferCand1Oracle(),
        feed,
        max_evaluations=4,
        min_sqnr_db=35.0,
    )
    assert res_bp.winning_choices == {"g00": 1, "g01": 1, "g02": 0, "g03": 1}
    assert res_bp.bisect_probes_used > 0

    # Case 3: extra_seed triggers bisection when c_uniform_top/base_prec are skipped.
    ponnx_xs, feed_xs = _make_multi_group_scale_ponnx(4, {1}, num_cands=3)
    custom_seed = {"g00": 2, "g01": 2, "g02": 1, "g03": 1}
    res_xs = resolve_whole_graph(
        ponnx_xs,
        s1_base,
        _QuantCountOracle(),
        feed_xs,
        max_evaluations=3,
        min_sqnr_db=35.0,
        allowed_candidates_by_group={f"g{i:02d}": [0] for i in range(4)},
        extra_seeds=[custom_seed],
    )
    assert res_xs.winning_choices == {"g00": 2, "g01": 0, "g02": 1, "g03": 1}
    assert res_xs.bisect_probes_used > 0

    # Case 4: max_evaluations=2 hits safe_eval is None cleanly after bisection finds a subset.
    res_cap = resolve_whole_graph(
        ponnx_xs,
        Stage1ScreeningResult(
            winner_choices={f"g{i:02d}": 1 for i in range(4)},
            rankings={f"g{i:02d}": [1, 0] for i in range(4)},
            relative_latency_shares={f"g{i:02d}": 0.25 for i in range(4)},
        ),
        _QuantCountOracle(),
        feed_xs,
        max_evaluations=2,
        min_sqnr_db=35.0,
    )
    assert res_cap.winning_choices == {f"g{i:02d}": 0 for i in range(4)}
    assert res_cap.evaluations_used == 2
    assert res_cap.bisect_probes_used > 0

    # Case 5: repeated bisection candidate already present in eval_cache skips re-evaluation.
    already_safe = {"g00": 1, "g01": 0, "g02": 1, "g03": 1}
    ponnx_dup, feed_dup = _make_multi_group_scale_ponnx(4, {1}, num_cands=3)
    res_dup = resolve_whole_graph(
        ponnx_dup,
        Stage1ScreeningResult(
            winner_choices=already_safe,
            rankings={f"g{i:02d}": [1, 2, 0] for i in range(4)},
            relative_latency_shares={f"g{i:02d}": 0.25 for i in range(4)},
        ),
        _PreferCand1Oracle(),
        feed_dup,
        max_evaluations=4,
        min_sqnr_db=35.0,
        extra_seeds=[{"g00": 1, "g01": 1, "g02": 1, "g03": 1}],
    )
    assert res_dup.winning_choices == already_safe


def test_disk_backed_honors_extra_seeds_allowed_candidates_and_bisection(tmp_path: Path) -> None:
    """Disk-backed Stage-2 matches in-memory for extra_seeds, allowed pools, and bisection."""
    ext_dir = tmp_path / "ext_case"
    ponnx, feed = _make_multi_group_scale_ponnx(
        8, {5}, num_cands=3, baseline_prec_idx=1, external_dir=ext_dir
    )
    s1_all1 = Stage1ScreeningResult(
        winner_choices={f"g{i:02d}": 1 for i in range(8)},
        rankings={f"g{i:02d}": [1, 2, 0] for i in range(8)},
        relative_latency_shares={f"g{i:02d}": 0.125 for i in range(8)},
    )

    # 1) Sensitivity bisection isolates outlier group 5 in disk-backed mode.
    res_bisect = resolve_whole_graph(
        ponnx,
        s1_all1,
        _QuantCountOracle(),
        feed,
        max_evaluations=3,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
        base_dir=ext_dir,
        output_path=tmp_path / "bisect_out.onnx",
    )
    expected = {f"g{i:02d}": (0 if i == 5 else 1) for i in range(8)}
    assert res_bisect.winning_choices == expected
    assert 0 < res_bisect.bisect_probes_used <= 10
    assert res_bisect.fell_back_to_baseline is False
    assert (tmp_path / "bisect_out.onnx.data").is_file()
    win_out = _run_ort_outputs(tmp_path / "bisect_out.onnx", feed)
    assert win_out is not None
    assert _sqnr_db(feed["x"], win_out[0]) >= 35.0

    # 2) Disk-backed honors allowed_candidates_by_group and extra_seeds.
    ext_dir2 = tmp_path / "ext_case2"
    ponnx2, feed2 = _make_multi_group_scale_ponnx(
        4, {2}, num_cands=3, baseline_prec_idx=1, external_dir=ext_dir2
    )
    s1_base = Stage1ScreeningResult(
        winner_choices={f"g{i:02d}": 0 for i in range(4)},
        rankings={f"g{i:02d}": [0, 1, 2] for i in range(4)},
        relative_latency_shares={f"g{i:02d}": 0.25 for i in range(4)},
    )
    # Disallow candidate 2 in allowed pools; extra_seed proposes a mixed vector failing on g02.
    extra_seed = {"g00": 2, "g01": 1, "g02": 1, "g03": 2}
    res_xs = resolve_whole_graph(
        ponnx2,
        s1_base,
        _QuantCountOracle(),
        feed2,
        max_evaluations=3,
        min_sqnr_db=35.0,
        allowed_candidates_by_group={f"g{i:02d}": [0] for i in range(4)},
        extra_seeds=[extra_seed],
        base_dir=ext_dir2,
        output_path=tmp_path / "xs_out.onnx",
    )
    assert res_xs.winning_choices == {"g00": 2, "g01": 1, "g02": 0, "g03": 2}
    assert res_xs.bisect_probes_used > 0

    # 3) Disk-backed uniform_top and uniform_base_prec also trigger bisection.
    res_top_db = resolve_whole_graph(
        ponnx2,
        s1_base,
        _QuantCountOracle(),
        feed2,
        max_evaluations=3,
        min_sqnr_db=35.0,
        base_dir=ext_dir2,
        output_path=tmp_path / "top_db.onnx",
    )
    assert res_top_db.winning_choices == {"g00": 2, "g01": 2, "g02": 0, "g03": 2}

    class _PreferCand1DbOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(
            self,
            model_path_or_proto: Path | str | onnx.ModelProto,
            input_feed: Any,
            warmup_iters: int = 1,
            timed_iters: int = 6,
            enable_profiling: bool = False,
        ) -> LatencyStats:
            _ = (input_feed, warmup_iters, enable_profiling)
            m = onnx.load(str(model_path_or_proto), load_external_data=False)
            c1 = sum(1 for n in m.graph.node if "_c1_" in n.name)
            c2 = sum(1 for n in m.graph.node if "_c2_" in n.name)
            lat = 20.0 - 2.0 * c1 + 1.0 * c2
            return compute_latency_stats([max(0.5, lat)] * max(3, timed_iters), seed=0)

    res_bp_db = resolve_whole_graph(
        ponnx2,
        s1_base,
        _PreferCand1DbOracle(),
        feed2,
        max_evaluations=4,
        min_sqnr_db=35.0,
        base_dir=ext_dir2,
        output_path=tmp_path / "bp_db.onnx",
    )
    assert res_bp_db.winning_choices == {"g00": 1, "g01": 1, "g02": 0, "g03": 1}
    assert res_bp_db.bisect_probes_used > 0

    # Disk-backed: extra_seed wins directly without bisection; tight budget stops extra_seeds.
    good_seed = {"g00": 2, "g01": 1, "g02": 0, "g03": 2}
    res_xs_win_db = resolve_whole_graph(
        ponnx2,
        s1_base,
        _QuantCountOracle(),
        feed2,
        max_evaluations=3,
        min_sqnr_db=35.0,
        allowed_candidates_by_group={f"g{i:02d}": [0] for i in range(4)},
        extra_seeds=[good_seed, {"g00": 1, "g01": 1, "g02": 0, "g03": 1}],
        base_dir=ext_dir2,
        output_path=tmp_path / "xs_win_db.onnx",
    )
    assert res_xs_win_db.winning_choices == good_seed

    res_xs_cap_db = resolve_whole_graph(
        ponnx2,
        s1_base,
        _QuantCountOracle(),
        feed2,
        max_evaluations=1,
        min_sqnr_db=35.0,
        allowed_candidates_by_group={f"g{i:02d}": [0] for i in range(4)},
        extra_seeds=[good_seed],
        base_dir=ext_dir2,
        output_path=tmp_path / "xs_cap_db.onnx",
    )
    assert res_xs_cap_db.winning_choices == {f"g{i:02d}": 0 for i in range(4)}

    # Disk-backed: bisection disabled (remaining <= 0), safe_eval None (budget=2), and eval_cache hit.
    res_off_db = resolve_whole_graph(
        ponnx,
        s1_all1,
        _QuantCountOracle(),
        feed,
        max_evaluations=2,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=0,
        base_dir=ext_dir,
        output_path=tmp_path / "off_db.onnx",
    )
    assert res_off_db.bisect_probes_used == 0
    assert res_off_db.winning_choices == {f"g{i:02d}": 0 for i in range(8)}

    res_cap_db = resolve_whole_graph(
        ponnx,
        s1_all1,
        _QuantCountOracle(),
        feed,
        max_evaluations=2,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
        base_dir=ext_dir,
        output_path=tmp_path / "cap_db.onnx",
    )
    assert res_cap_db.evaluations_used == 2
    assert res_cap_db.bisect_probes_used > 0

    already_safe_db = {"g00": 1, "g01": 1, "g02": 0, "g03": 1}
    res_dup_db = resolve_whole_graph(
        ponnx2,
        Stage1ScreeningResult(
            winner_choices=already_safe_db,
            rankings={f"g{i:02d}": [1, 2, 0] for i in range(4)},
            relative_latency_shares={f"g{i:02d}": 0.25 for i in range(4)},
        ),
        _PreferCand1DbOracle(),
        feed2,
        max_evaluations=4,
        min_sqnr_db=35.0,
        extra_seeds=[{"g00": 1, "g01": 1, "g02": 1, "g03": 1}],
        base_dir=ext_dir2,
        output_path=tmp_path / "dup_db.onnx",
    )
    assert res_dup_db.winning_choices == already_safe_db

    # 4) Disk-backed validation errors propagate identically.
    with pytest.raises(ValueError, match="allowed_candidates_by_group"):
        resolve_whole_graph(
            ponnx2,
            s1_base,
            _QuantCountOracle(),
            feed2,
            allowed_candidates_by_group={"g00": [99]},
            base_dir=ext_dir2,
        )
    with pytest.raises(ValueError, match="extra_seeds choice"):
        resolve_whole_graph(
            ponnx2,
            s1_base,
            _QuantCountOracle(),
            feed2,
            extra_seeds=[{"g00": 99}],
            base_dir=ext_dir2,
        )
    # No workspace temp dirs leaked.
    assert not list(ext_dir.glob(".markat_resolve_*"))
    assert not list(ext_dir2.glob(".markat_resolve_*"))


def test_strict_monotonicity_rejects_equal_or_slower_p50_even_with_lower_mean() -> None:
    """Candidates with p50_ms >= baseline.p50_ms are rejected even if mean_ms is lower."""
    base = compute_latency_stats([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0], seed=0)
    # Lower mean (10.0 vs 14.0), identical p50 (10.0 == 10.0)
    cand_equal_p50 = compute_latency_stats([10.0] * 10, seed=0)
    assert cand_equal_p50.mean_ms < base.mean_ms
    assert cand_equal_p50.p50_ms == base.p50_ms
    assert _is_strictly_faster(cand_equal_p50, base, alpha=0.05) is False
    assert _violates_monotonicity_floor(cand_equal_p50, base, alpha=0.05) is True

    # Lower mean (10.1 vs 14.0), slightly slower p50 (10.1 > 10.0)
    cand_slower_p50 = compute_latency_stats([10.1] * 10, seed=0)
    assert cand_slower_p50.mean_ms < base.mean_ms
    assert cand_slower_p50.p50_ms > base.p50_ms
    assert _is_strictly_faster(cand_slower_p50, base, alpha=0.05) is False
    assert _violates_monotonicity_floor(cand_slower_p50, base, alpha=0.05) is True

    ponnx, feed = _make_multi_group_scale_ponnx(2, set(), num_cands=2)
    stage1 = Stage1ScreeningResult(
        winner_choices={"g00": 1, "g01": 1},
        rankings={"g00": [1, 0], "g01": [1, 0]},
        relative_latency_shares={"g00": 0.5, "g01": 0.5},
    )

    class _LowerMeanSameP50Oracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(
            self,
            model_path_or_proto: Any,
            input_feed: Any,
            warmup_iters: int = 1,
            timed_iters: int = 10,
            enable_profiling: bool = False,
        ) -> LatencyStats:
            _ = (input_feed, warmup_iters, timed_iters, enable_profiling)
            is_quant = any(n.op_type == "Add" for n in model_path_or_proto.graph.node)
            return cand_equal_p50 if is_quant else base

    res = resolve_whole_graph(
        ponnx,
        stage1,
        _LowerMeanSameP50Oracle(),
        feed,
        max_evaluations=6,
    )
    assert res.winning_choices == {"g00": 0, "g01": 0}
    assert res.fell_back_to_baseline is True
    assert res.winning_stats.p50_ms == base.p50_ms
