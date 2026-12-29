# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for Stage-2 per-site override drill-down and extra_seeds guarantee."""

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
    _canonical_site_overrides,
    _find_parity_safe_fast_seed_with_site_overrides,
    _run_ort_outputs,
    resolve_whole_graph,
)


def _make_shared_group_ponnx(
    num_sites: int,
    outlier_site_indices: set[int],
    *,
    group_id: str = "cg_repeated",
    num_cands: int = 2,
    outlier_delta: float = 0.5,
    safe_delta: float = 1e-4,
    cand_safe_override: dict[int, float] | None = None,
    external_dir: Path | None = None,
) -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    """Build a sequential graph where *num_sites* ChoiceSites share ONE *group_id*.

    Candidate 0 is exact Identity (baseline).
    Higher candidates add a constant bias per site:
      - Safe sites add ``safe_delta`` (high SQNR >= 35 dB).
      - Outlier sites add ``outlier_delta`` (SQNR collapse < 35 dB).
    Optional ``cand_safe_override`` sets a uniform delta for a specific candidate index
    across all sites (used to test extra_seeds).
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

    for i in range(num_sites):
        sid = f"site_{i:02d}"
        dst = "y" if i == num_sites - 1 else f"h_{i:02d}"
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
                if cand_safe_override is not None and c in cand_safe_override:
                    delta = cand_safe_override[c]
                else:
                    delta = outlier_delta if i in outlier_site_indices else safe_delta
                bias_name = f"{sid}_c{c}_bias"
                if external_dir is not None:
                    ext_weights[bias_name] = torch.full((1, 8), delta, dtype=torch.float32)
                else:
                    inits.append(
                        helper.make_tensor(bias_name, TensorProto.FLOAT, [1, 8], [delta] * 8)
                    )
                g = helper.make_graph(
                    [helper.make_node("Add", ["cx", bias_name], ["cy"], name=f"{sid}_c{c}_add")],
                    f"{sid}_c{c}",
                    [cx],
                    [cy],
                )
                meta.append({"precision": f"fast_c{c}", "is_baseline": False})
            cands.append(g)

        nodes.append(
            make_choice_site_node(
                site_id=sid,
                choice_group_id=group_id,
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

    graph = helper.make_graph(nodes, "shared_group_ponnx", [in_vi], [out_vi], initializer=inits)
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


def _make_mixed_single_and_repeated_ponnx(
    outlier_site_indices: set[int],
    *,
    num_repeated: int = 4,
) -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    """Build a 2-group graph: g_head (1 site, safe) -> g_blocks (N sites, outlier subset)."""
    in_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    out_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    def _add_site(
        sid: str, gid: str, src: str, dst: str, delta: float
    ) -> None:
        cx = helper.make_tensor_value_info("cx", TensorProto.FLOAT, [1, 8])
        cy = helper.make_tensor_value_info("cy", TensorProto.FLOAT, [1, 8])
        c0 = helper.make_graph(
            [helper.make_node("Identity", ["cx"], ["cy"], name=f"{sid}_c0_id")],
            f"{sid}_c0",
            [cx],
            [cy],
        )
        bias_name = f"{sid}_c1_bias"
        inits.append(helper.make_tensor(bias_name, TensorProto.FLOAT, [1, 8], [delta] * 8))
        c1 = helper.make_graph(
            [helper.make_node("Add", ["cx", bias_name], ["cy"], name=f"{sid}_c1_add")],
            f"{sid}_c1",
            [cx],
            [cy],
        )
        nodes.append(
            make_choice_site_node(
                site_id=sid,
                choice_group_id=gid,
                candidates=[c0, c1],
                candidate_meta=[
                    {"precision": "fp32", "is_baseline": True},
                    {"precision": "fp16", "is_baseline": False},
                ],
                inputs=[src],
                outputs=[dst],
            )
        )

    _add_site("head_00", "g_head", "x", "h_head", 1e-4)
    prev = "h_head"
    for i in range(num_repeated):
        dst = "y" if i == num_repeated - 1 else f"h_blk_{i:02d}"
        delta = 0.5 if i in outlier_site_indices else 1e-4
        _add_site(f"blk_{i:02d}", "g_blocks", prev, dst, delta)
        prev = dst

    graph = helper.make_graph(nodes, "mixed_groups_ponnx", [in_vi], [out_vi], initializer=inits)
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


class _FastSiteCountOracle:
    """Deterministic oracle: each fast (Add) site reduces latency by gain_per_site_ms."""

    ep_name = "CPUExecutionProvider"

    def __init__(self, *, base_ms: float = 20.0, gain_per_site_ms: float = 1.0) -> None:
        self.base_ms = base_ms
        self.gain_per_site_ms = gain_per_site_ms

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
        add_count = sum(1 for node in model.graph.node if node.op_type == "Add")
        lat = max(0.5, self.base_ms - add_count * self.gain_per_site_ms)
        return compute_latency_stats([lat] * max(3, timed_iters), seed=0)


def _sqnr_db(ref: np.ndarray, cand: np.ndarray) -> float:
    r = ref.astype(np.float64).reshape(-1)
    g = cand.astype(np.float64).reshape(-1)
    diff = float(np.linalg.norm(r - g))
    if diff == 0.0:
        return float("inf")
    return float(20.0 * np.log10(float(np.linalg.norm(r)) / diff))


def test_per_site_drilldown_isolates_single_outlier_in_shared_group() -> None:
    """4 sites share 1 choice_group_id with site_02 failing: keeps 3/4 fast via site_overrides."""
    ponnx, feed = _make_shared_group_ponnx(4, {2})
    stage1 = Stage1ScreeningResult(
        winner_choices={"cg_repeated": 1},
        rankings={"cg_repeated": [1, 0]},
        relative_latency_shares={"cg_repeated": 1.0},
    )

    # Confirm group-level bisection alone (without site list) cannot split a single shared group.
    grp_only, grp_ov, grp_probes = _find_parity_safe_fast_seed_with_site_overrides(
        {"cg_repeated": 1},
        {"cg_repeated": 0},
        ["cg_repeated"],
        {},
        lambda _c, _o: False,
        max_probes=24,
    )
    assert grp_only is None
    assert grp_ov == {}
    assert grp_probes == 0

    res = resolve_whole_graph(
        ponnx,
        stage1,
        _FastSiteCountOracle(),
        feed,
        max_evaluations=5,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )

    assert res.winning_choices == {"cg_repeated": 1}
    assert res.winning_site_overrides == {"site_02": 0}
    assert res.lockfile.choices == {"cg_repeated": 1}
    assert res.lockfile.site_overrides == {"site_02": 0}
    assert res.fell_back_to_baseline is False
    assert 0 < res.bisect_probes_used <= 24
    assert res.winning_stats.p50_ms < res.baseline_stats.p50_ms
    # 3 Add nodes (sites 0, 1, 3) + 1 Identity node (site 2)
    assert sum(1 for n in res.winning_model.graph.node if n.op_type == "Add") == 3
    assert sum(1 for n in res.winning_model.graph.node if n.op_type == "Identity") == 1

    win_out = _run_ort_outputs(res.winning_model, feed)
    assert win_out is not None
    assert _sqnr_db(feed["x"], win_out[0]) >= 35.0


def test_per_site_drilldown_isolates_1_of_12_repeated_blocks() -> None:
    """12 repeated blocks sharing 1 group with block 7 failing: keeps 11/12 fast in <= 10 probes."""
    ponnx, feed = _make_shared_group_ponnx(12, {7})
    stage1 = Stage1ScreeningResult(
        winner_choices={"cg_repeated": 1},
        rankings={"cg_repeated": [1, 0]},
        relative_latency_shares={"cg_repeated": 1.0},
    )

    res = resolve_whole_graph(
        ponnx,
        stage1,
        _FastSiteCountOracle(),
        feed,
        max_evaluations=4,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )

    assert res.winning_choices == {"cg_repeated": 1}
    assert res.winning_site_overrides == {"site_07": 0}
    assert res.lockfile.site_overrides == {"site_07": 0}
    assert 0 < res.bisect_probes_used <= 10
    assert res.winning_stats.p50_ms < res.baseline_stats.p50_ms
    assert sum(1 for n in res.winning_model.graph.node if n.op_type == "Add") == 11


def test_per_site_drilldown_respects_max_parity_bisect_probes_budget() -> None:
    """Probe count never exceeds max_parity_bisect_probes in helper or full resolution."""
    sites_by_group = {"cg": [f"s{i}" for i in range(8)]}

    # Direct helper check: budget=2 with failing site s5.
    probes_seen: list[tuple[dict[str, int], dict[str, int]]] = []

    def _probe_s5(choices: dict[str, int], overrides: dict[str, int]) -> bool:
        probes_seen.append((dict(choices), dict(overrides)))
        return "s5" in overrides

    cand, overrides, used = _find_parity_safe_fast_seed_with_site_overrides(
        {"cg": 1},
        {"cg": 0},
        ["cg"],
        sites_by_group,
        _probe_s5,
        max_probes=2,
    )
    assert used == 2
    assert len(probes_seen) == 2
    # Verified left half [s0..s3] passes while [s4..s7] are overridden to 0.
    assert cand == {"cg": 1}
    assert overrides == {"s4": 0, "s5": 0, "s6": 0, "s7": 0}

    # All-toxic with tight budget returns (None, {}, max_probes).
    cand_none, overrides_none, used_none = _find_parity_safe_fast_seed_with_site_overrides(
        {"cg": 1},
        {"cg": 0},
        ["cg"],
        sites_by_group,
        lambda _c, _o: False,
        max_probes=3,
    )
    assert cand_none is None
    assert overrides_none == {}
    assert used_none == 3

    # End-to-end check with max_parity_bisect_probes=1 on 4-site shared group (outlier site_02).
    ponnx, feed = _make_shared_group_ponnx(4, {2})
    stage1 = Stage1ScreeningResult(
        winner_choices={"cg_repeated": 1},
        rankings={"cg_repeated": [1, 0]},
        relative_latency_shares={"cg_repeated": 1.0},
    )
    res = resolve_whole_graph(
        ponnx,
        stage1,
        _FastSiteCountOracle(),
        feed,
        max_evaluations=4,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=1,
    )
    assert res.bisect_probes_used <= 1
    assert res.winning_choices == {"cg_repeated": 1}
    # First probe tests [site_00, site_01] fast with [site_02, site_03] reverted.
    assert res.winning_site_overrides == {"site_02": 0, "site_03": 0}
    win_out = _run_ort_outputs(res.winning_model, feed)
    assert win_out is not None
    assert _sqnr_db(feed["x"], win_out[0]) >= 35.0


def test_per_site_drilldown_mixed_single_and_repeated_groups() -> None:
    """Group-level keeps g_head fast and drills into g_blocks to revert only blk_02."""
    ponnx, feed = _make_mixed_single_and_repeated_ponnx({2}, num_repeated=4)
    stage1 = Stage1ScreeningResult(
        winner_choices={"g_head": 1, "g_blocks": 1},
        rankings={"g_head": [1, 0], "g_blocks": [1, 0]},
        relative_latency_shares={"g_head": 0.2, "g_blocks": 0.8},
    )

    res = resolve_whole_graph(
        ponnx,
        stage1,
        _FastSiteCountOracle(),
        feed,
        max_evaluations=6,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )

    assert res.winning_choices == {"g_head": 1, "g_blocks": 1}
    assert res.winning_site_overrides == {"blk_02": 0}
    assert res.lockfile.site_overrides == {"blk_02": 0}
    assert res.winning_stats.p50_ms < res.baseline_stats.p50_ms
    assert sum(1 for n in res.winning_model.graph.node if n.op_type == "Add") == 4
    win_out = _run_ort_outputs(res.winning_model, feed)
    assert win_out is not None
    assert _sqnr_db(feed["x"], win_out[0]) >= 35.0


def test_per_site_drilldown_disk_backed_path(tmp_path: Path) -> None:
    """Disk-backed resolution supports winning_site_overrides and writes valid .onnx + .data."""
    ext_dir = tmp_path / "ext_shared"
    ponnx, feed = _make_shared_group_ponnx(4, {2}, external_dir=ext_dir)
    stage1 = Stage1ScreeningResult(
        winner_choices={"cg_repeated": 1},
        rankings={"cg_repeated": [1, 0]},
        relative_latency_shares={"cg_repeated": 1.0},
    )
    out_path = tmp_path / "drilldown_out.onnx"

    res = resolve_whole_graph(
        ponnx,
        stage1,
        _FastSiteCountOracle(),
        feed,
        max_evaluations=5,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
        base_dir=ext_dir,
        output_path=out_path,
    )

    assert res.winning_choices == {"cg_repeated": 1}
    assert res.winning_site_overrides == {"site_02": 0}
    assert res.lockfile.choices == {"cg_repeated": 1}
    assert res.lockfile.site_overrides == {"site_02": 0}
    assert res.fell_back_to_baseline is False
    assert 0 < res.bisect_probes_used <= 24
    assert res.winning_stats.p50_ms < res.baseline_stats.p50_ms
    assert (tmp_path / "drilldown_out.onnx.data").is_file()

    win_out = _run_ort_outputs(out_path, feed)
    assert win_out is not None
    assert _sqnr_db(feed["x"], win_out[0]) >= 35.0
    assert not list(ext_dir.glob(".markat_resolve_*"))


def test_extra_seeds_evaluated_when_c_init_falls_back_single_and_disk_backed(
    tmp_path: Path,
) -> None:
    """extra_seeds are always evaluated even when c_init fails parity and len(group_ids) == 1."""
    # Candidate 1 fails parity on all sites; Candidate 2 (== c_uniform_top!) is safe and fast.
    ponnx, feed = _make_shared_group_ponnx(
        4,
        {0, 1, 2, 3},
        num_cands=3,
        outlier_delta=0.5,
        cand_safe_override={2: 1e-4},
    )
    stage1 = Stage1ScreeningResult(
        winner_choices={"cg_repeated": 1},
        rankings={"cg_repeated": [1, 0, 2]},
        relative_latency_shares={"cg_repeated": 1.0},
    )

    class _PreferCand2Oracle:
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
            lat = 20.0 - 1.0 * c1 - 2.0 * c2
            return compute_latency_stats([max(0.5, lat)] * max(3, timed_iters), seed=0)

    # max_evaluations=3: c_base (1), c_init (2, fails parity), extra_seed {cg: 2} (3, WINS!).
    res = resolve_whole_graph(
        ponnx,
        stage1,
        _PreferCand2Oracle(),
        feed,
        max_evaluations=3,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=0,
        extra_seeds=[{"cg_repeated": 2}],
    )
    assert res.winning_choices == {"cg_repeated": 2}
    assert res.winning_site_overrides == {}
    assert res.fell_back_to_baseline is False
    assert res.winning_stats.p50_ms < res.baseline_stats.p50_ms

    # Same guarantee on disk-backed path.
    ext_dir = tmp_path / "ext_xseed"
    ponnx_db, feed_db = _make_shared_group_ponnx(
        4,
        {0, 1, 2, 3},
        num_cands=3,
        outlier_delta=0.5,
        cand_safe_override={2: 1e-4},
        external_dir=ext_dir,
    )
    res_db = resolve_whole_graph(
        ponnx_db,
        stage1,
        _PreferCand2Oracle(),
        feed_db,
        max_evaluations=3,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=0,
        extra_seeds=[{"cg_repeated": 2}],
        base_dir=ext_dir,
        output_path=tmp_path / "xseed_out.onnx",
    )
    assert res_db.winning_choices == {"cg_repeated": 2}
    assert res_db.winning_site_overrides == {}
    assert res_db.fell_back_to_baseline is False
    assert res_db.winning_stats.p50_ms < res_db.baseline_stats.p50_ms


def test_boundary_single_site_no_drilldown_and_monotonic_guard_and_all_toxic() -> None:
    """Single-site group skips drill-down; slower site_overrides rejected; all-toxic reverts."""
    # 1. Single-site group does NOT trigger redundant drill-down.
    ponnx_single, feed_single = _make_shared_group_ponnx(1, {0})
    s1_single = Stage1ScreeningResult(
        winner_choices={"cg_repeated": 1},
        rankings={"cg_repeated": [1, 0]},
        relative_latency_shares={"cg_repeated": 1.0},
    )
    res_single = resolve_whole_graph(
        ponnx_single,
        s1_single,
        _FastSiteCountOracle(),
        feed_single,
        max_evaluations=4,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )
    assert res_single.bisect_probes_used == 0
    assert res_single.winning_choices == {"cg_repeated": 0}
    assert res_single.winning_site_overrides == {}
    assert res_single.fell_back_to_baseline is True

    # 2. Monotonic latency guard rejects parity-safe site_overrides slower than base.
    ponnx_4, feed_4 = _make_shared_group_ponnx(4, {2})
    s1_4 = Stage1ScreeningResult(
        winner_choices={"cg_repeated": 1},
        rankings={"cg_repeated": [1, 0]},
        relative_latency_shares={"cg_repeated": 1.0},
    )

    class _MixedSlowerThanBaseOracle:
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
            add_count = sum(1 for n in model_path_or_proto.graph.node if n.op_type == "Add")
            # All-fast (4) is faster (10ms), base (0) is 15ms, partial (3) is slower (18ms)!
            if add_count == 4:
                lat = 10.0
            elif add_count == 0:
                lat = 15.0
            else:
                lat = 18.0
            return compute_latency_stats([lat] * max(3, timed_iters), seed=0)

    res_slow = resolve_whole_graph(
        ponnx_4,
        s1_4,
        _MixedSlowerThanBaseOracle(),
        feed_4,
        max_evaluations=5,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )
    assert res_slow.winning_choices == {"cg_repeated": 0}
    assert res_slow.winning_site_overrides == {}
    assert res_slow.fell_back_to_baseline is True
    assert res_slow.winning_stats.p50_ms == res_slow.baseline_stats.p50_ms

    # 3. All-toxic multi-site group reverts cleanly to c_base with empty overrides.
    ponnx_toxic, feed_toxic = _make_shared_group_ponnx(4, {0, 1, 2, 3})
    res_toxic = resolve_whole_graph(
        ponnx_toxic,
        s1_4,
        _FastSiteCountOracle(),
        feed_toxic,
        max_evaluations=4,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )
    assert res_toxic.winning_choices == {"cg_repeated": 0}
    assert res_toxic.winning_site_overrides == {}
    assert res_toxic.fell_back_to_baseline is True

    # 4. Helper guards for empty / redundant / unknown overrides.
    assert _canonical_site_overrides({"g": 1}, {"s0": 1, "s1": 0, "unknown": 0}, {"s0": "g", "s1": "g"}) == {
        "s1": 0
    }
    assert _canonical_site_overrides({"g": 1}, None, {"s0": "g"}) == {}
    assert _find_parity_safe_fast_seed_with_site_overrides(
        {"g": 0}, {"g": 0}, ["g"], {"g": ["s0", "s1"]}, lambda _c, _o: True, max_probes=5
    ) == (None, {}, 0)
    assert _find_parity_safe_fast_seed_with_site_overrides(
        {"g": 1}, {"g": 0}, ["g"], {"g": ["s0", "s1"]}, lambda _c, _o: True, max_probes=0
    ) == (None, {}, 0)
    assert _find_parity_safe_fast_seed_with_site_overrides(
        {"g": 1}, {"g": 0}, ["g"], {"g": ["s0"]}, lambda _c, _o: True, max_probes=5
    ) == (None, {}, 0)


def test_per_site_drilldown_coordinate_descent_clears_or_keeps_overrides() -> None:
    """Coordinate descent preserves overrides on untouched groups and clears them on changed groups."""
    ponnx, feed = _make_mixed_single_and_repeated_ponnx({2}, num_repeated=4)
    # Start with c_init on g_blocks=1 only (g_head=0), so after drill-down g_blocks=1 has blk_02=0.
    # Then coordinate descent promotes g_head from 0 -> 1 while keeping blk_02=0 on g_blocks!
    stage1 = Stage1ScreeningResult(
        winner_choices={"g_head": 0, "g_blocks": 1},
        rankings={"g_head": [1, 0], "g_blocks": [1, 0]},
        relative_latency_shares={"g_head": 0.9, "g_blocks": 0.1},
    )

    res = resolve_whole_graph(
        ponnx,
        stage1,
        _FastSiteCountOracle(),
        feed,
        max_evaluations=10,
        min_sqnr_db=35.0,
        max_parity_bisect_probes=24,
    )
    assert res.winning_choices == {"g_head": 1, "g_blocks": 1}
    assert res.winning_site_overrides == {"blk_02": 0}
    assert res.lockfile.site_overrides == {"blk_02": 0}
    assert sum(1 for n in res.winning_model.graph.node if n.op_type == "Add") == 4
