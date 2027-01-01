# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for TensorRT EP .ponnx resolution (MKT-1868)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from markat.benchmark.oracle import LatencyStats, OrtEpOracle, compute_latency_stats, create_oracle
from markat.ponnx import PONNX_DOMAIN, PONNX_OPSET_VERSION, make_choice_site_node
from markat.resolve import (
    HardwareFingerprint,
    Stage1ScreeningResult,
    TimingCache,
    WarmStartPriors,
    build_trt_provider_options,
    extract_choice_group_candidates,
    extract_trt_boundary_seeds,
    is_trt_backend,
    prune_trt_candidates,
    replay_lock,
    resolve_ponnx,
    resolve_trt_cache_dir,
    resolve_whole_graph,
    score_trt_candidate,
    screen_choice_groups,
)


def _make_model(nodes: list[onnx.NodeProto], name: str = "g") -> onnx.ModelProto:
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    w = numpy_helper.from_array(np.eye(4, dtype=np.float32), "w")
    graph = helper.make_graph(nodes, name, [x_vi], [y_vi], initializer=[w])
    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )


def _cand_graph(
    nodes: list[onnx.NodeProto],
    tag: str,
    *,
    in_name: str = "x",
    out_name: str = "y",
    inits: list[onnx.TensorProto] | None = None,
) -> onnx.GraphProto:
    x_vi = helper.make_tensor_value_info(in_name, TensorProto.FLOAT, [1, 4])
    y_vi = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, 4])
    return helper.make_graph(nodes, f"cand_{tag}", [x_vi], [y_vi], initializer=inits or [])


def _make_two_group_trt_ponnx(
    *,
    include_fp16_meta: bool = True,
    bad_meta_json: bool = False,
) -> onnx.ModelProto:
    """Create a 2-group .ponnx model with 4 candidates per group for TRT tests.

    Candidate layout per group:
      0: baseline (Relu -> Tanh)
      1: Cast round-trip (Cast f16 -> Relu -> Cast f32)
      2: DynamicQuantizeLinear fallback (DynamicQuantizeLinear -> MatMulInteger -> Cast -> Mul)
      3: fast fused op (Relu) — lowest TRT structural cost
    """
    nodes: list[onnx.NodeProto] = []
    in_vi = helper.make_tensor_value_info("model_in", TensorProto.FLOAT, [1, 4])
    out_vi = helper.make_tensor_value_info("model_out", TensorProto.FLOAT, [1, 4])
    inits: list[onnx.TensorProto] = []

    for idx, (gid, sid, src, dst) in enumerate(
        [("grp_a", "site_a", "model_in", "mid"), ("grp_b", "site_b", "mid", "model_out")]
    ):
        w_q = numpy_helper.from_array(np.eye(4, dtype=np.int8), f"wq_{idx}")
        w_zp = numpy_helper.from_array(np.array(0, dtype=np.int8), f"wzp_{idx}")
        inits.extend([w_q, w_zp])

        c0 = _cand_graph(
            [
                helper.make_node("Relu", ["x"], ["t"], name=f"{sid}_c0_r"),
                helper.make_node("Tanh", ["t"], ["y"], name=f"{sid}_c0_t"),
            ],
            f"{sid}_c0",
        )
        c1 = _cand_graph(
            [
                helper.make_node("Cast", ["x"], ["x16"], name=f"{sid}_c1_c1", to=TensorProto.FLOAT16),
                helper.make_node("Relu", ["x16"], ["y16"], name=f"{sid}_c1_r"),
                helper.make_node("Cast", ["y16"], ["y"], name=f"{sid}_c1_c2", to=TensorProto.FLOAT),
            ],
            f"{sid}_c1",
        )
        c2 = _cand_graph(
            [
                helper.make_node(
                    "DynamicQuantizeLinear",
                    ["x"],
                    ["xq", "xs", "xzp"],
                    name=f"{sid}_c2_dql",
                ),
                helper.make_node(
                    "MatMulInteger",
                    ["xq", f"wq_{idx}", "xzp", f"wzp_{idx}"],
                    ["yi32"],
                    name=f"{sid}_c2_mmi",
                ),
                helper.make_node("Cast", ["yi32"], ["yf"], name=f"{sid}_c2_cast", to=TensorProto.FLOAT),
                helper.make_node("Mul", ["yf", "xs"], ["y"], name=f"{sid}_c2_mul"),
            ],
            f"{sid}_c2",
        )
        c3 = _cand_graph(
            [helper.make_node("Relu", ["x"], ["y"], name=f"{sid}_c3_r")],
            f"{sid}_c3",
        )

        if include_fp16_meta:
            meta: list[dict[str, Any]] = [
                {"precision": "fp32", "precision_source": "baseline"},
                {"precision": "fp16"},
                {"precision": "int8_dynamic"},
                {"precision": "fp16"},
            ]
        else:
            meta = [{"idx": i} for i in range(4)]

        choice_node = make_choice_site_node(
            site_id=sid,
            choice_group_id=gid,
            candidates=[c0, c1, c2, c3],
            candidate_meta=meta,
            inputs=[src],
            outputs=[dst],
        )
        if bad_meta_json:
            for attr in choice_node.attribute:
                if attr.name == "candidate_meta_json":
                    attr.strings[0] = b"{not-json"
                    attr.strings[1] = b"[]"
        nodes.append(choice_node)

    graph = helper.make_graph(nodes, "two_group_trt", [in_vi], [out_vi], initializer=inits)
    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )


class _FakeTrtOracle:
    """Deterministic fake oracle recording evaluated op sequences."""

    def __init__(self, latency_fn: Any | None = None) -> None:
        self.providers = [
            (
                "TensorrtExecutionProvider",
                {
                    "trt_timing_cache_enable": True,
                    "trt_engine_cache_enable": True,
                },
            )
        ]
        self.calls: list[tuple[str, ...]] = []
        self._latency_fn = latency_fn

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        model = (
            model_path_or_proto
            if isinstance(model_path_or_proto, onnx.ModelProto)
            else onnx.load(str(model_path_or_proto), load_external_data=False)
        )
        ops = tuple(node.op_type for node in model.graph.node)
        self.calls.append(ops)
        if self._latency_fn is not None:
            base = float(self._latency_fn(ops))
        else:
            base = 10.0 if "Tanh" in ops else (8.0 if "DynamicQuantizeLinear" in ops else 2.0)
            if "Cast" in ops:
                base += 4.0
        n = max(1, timed_iters)
        return compute_latency_stats([base for _ in range(n)])

    def run_outputs(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
    ) -> list[np.ndarray]:
        import onnxruntime as ort

        src = (
            model_path_or_proto.SerializeToString()
            if isinstance(model_path_or_proto, onnx.ModelProto)
            else str(model_path_or_proto)
        )
        sess = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
        return [np.asarray(o) for o in sess.run(None, dict(input_feed))]


def test_is_trt_backend_and_provider_options(tmp_path: Path) -> None:
    for alias in ("trt", "tensorrt", "gpu_trt", "TensorrtExecutionProvider"):
        assert is_trt_backend(alias) is True
    for alias in ("cpu", "cuda", "openvino", "tpu_xla"):
        assert is_trt_backend(alias) is False

    opts = build_trt_provider_options(tmp_path / "trt_shared", extra_options={"trt_max_workspace_size": 1024})
    assert opts["trt_fp16_enable"] is True
    assert opts["trt_timing_cache_enable"] is True
    assert opts["trt_engine_cache_enable"] is True
    assert Path(opts["trt_timing_cache_path"]).is_dir()
    assert Path(opts["trt_engine_cache_path"]).is_dir()
    assert opts["trt_max_workspace_size"] == 1024

    opts_disabled = build_trt_provider_options(
        tmp_path / "trt_off",
        fp16_enable=False,
        timing_cache_enable=False,
        engine_cache_enable=False,
    )
    assert opts_disabled == {
        "trt_fp16_enable": False,
        "trt_timing_cache_enable": False,
        "trt_engine_cache_enable": False,
    }


def test_resolve_trt_cache_dir_precedence(tmp_path: Path) -> None:
    explicit = tmp_path / "explicit_trt"
    resolved, handle = resolve_trt_cache_dir(tmp_path / "cache", explicit)
    assert resolved == explicit
    assert resolved.is_dir()
    assert handle is None

    derived, handle2 = resolve_trt_cache_dir(tmp_path / "cache2", None)
    assert derived == tmp_path / "cache2" / "trt"
    assert derived.is_dir()
    assert handle2 is None

    temp_dir, temp_handle = resolve_trt_cache_dir(None, None)
    assert temp_handle is not None
    assert temp_dir.is_dir()
    temp_handle.cleanup()
    assert not temp_dir.exists()


def test_create_oracle_trt_options_and_unavailable_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without options, preset preserves bare provider list for compatibility.
    plain = create_oracle("gpu_trt")
    assert isinstance(plain, OrtEpOracle)
    assert plain.providers == ["TensorrtExecutionProvider"]
    assert plain.require_provider is True

    # With trt_cache_dir, both alias and preset attach shared cache options.
    trt_dir = tmp_path / "trt_cache"
    trt_alias = create_oracle("trt", trt_cache_dir=trt_dir, trt_fp16_enable=True)
    assert isinstance(trt_alias, OrtEpOracle)
    assert trt_alias.require_provider is True
    assert isinstance(trt_alias.providers[0], tuple)
    assert trt_alias.providers[0][0] == "TensorrtExecutionProvider"
    assert trt_alias.providers[0][1]["trt_timing_cache_enable"] is True
    assert trt_alias.providers[0][1]["trt_engine_cache_enable"] is True
    assert trt_alias.providers[0][1]["trt_fp16_enable"] is True

    trt_preset = create_oracle(
        "gpu_trt",
        trt_cache_dir=trt_dir,
        provider_options={"trt_builder_optimization_level": 3},
    )
    assert isinstance(trt_preset, OrtEpOracle)
    assert trt_preset.providers[0][1]["trt_builder_optimization_level"] == 3

    # Unavailable TensorrtExecutionProvider raises clear RuntimeError when fallback_to_cpu=False.
    monkeypatch.setattr(
        "markat.benchmark.oracle.ort.get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    tiny_model = _make_model([helper.make_node("Relu", ["x"], ["y"])])
    feed = {"x": np.zeros((1, 4), dtype=np.float32)}
    with pytest.raises(RuntimeError, match="TensorrtExecutionProvider"):
        trt_alias.benchmark(tiny_model, feed, warmup_iters=0, timed_iters=1)

    # fallback_to_cpu=True is forbidden (strict no-EP-emulation).
    with pytest.raises(ValueError, match="fallback_to_cpu=True is forbidden"):
        create_oracle("trt", trt_cache_dir=trt_dir, fallback_to_cpu=True)


def test_hardware_fingerprint_detect_trt_device_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("markat.resolve.cache.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("markat.resolve.cache.torch.cuda.get_device_name", lambda _idx: "Tesla T4")
    fp_gpu = HardwareFingerprint.detect(ep_name="trt")
    assert fp_gpu.ep_name == "TensorrtExecutionProvider"
    assert fp_gpu.device_name == "Tesla T4"

    monkeypatch.setattr("markat.resolve.cache.torch.cuda.is_available", lambda: False)
    fp_cpu = HardwareFingerprint.detect(ep_name="trt")
    assert fp_cpu.device_name == "TensorrtExecutionProvider"


def test_score_and_prune_trt_candidates() -> None:
    fused_mm_relu = _make_model(
        [
            helper.make_node("MatMul", ["x", "w"], ["mm"]),
            helper.make_node("Relu", ["mm"], ["y"]),
        ]
    )
    unfused_mm_exp = _make_model(
        [
            helper.make_node("MatMul", ["x", "w"], ["mm"]),
            helper.make_node("Exp", ["mm"], ["y"]),
        ]
    )
    reformat_mm = _make_model(
        [
            helper.make_node("Transpose", ["x"], ["xt"]),
            helper.make_node("MatMul", ["xt", "w"], ["y"]),
        ]
    )
    cast_relu = _make_model(
        [
            helper.make_node("Cast", ["x"], ["x16"], to=TensorProto.FLOAT16),
            helper.make_node("Relu", ["x16"], ["y16"]),
            helper.make_node("Cast", ["y16"], ["y"], to=TensorProto.FLOAT),
        ]
    )
    dql_fallback = _make_model(
        [
            helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xzp"]),
            helper.make_node("Relu", ["x"], ["y"]),
        ]
    )
    plain_relu = _make_model([helper.make_node("Relu", ["x"], ["y"])])

    assert score_trt_candidate(fused_mm_relu) < score_trt_candidate(unfused_mm_exp)
    assert score_trt_candidate(reformat_mm) > score_trt_candidate(
        _make_model([helper.make_node("MatMul", ["x", "w"], ["y"])])
    )
    assert score_trt_candidate(cast_relu) > score_trt_candidate(plain_relu)
    assert score_trt_candidate(dql_fallback) > score_trt_candidate(cast_relu)
    # Structural score is pure (no ms + node-count unit mixing).
    assert score_trt_candidate(plain_relu, prior_latency_ms=5.0) == pytest.approx(
        score_trt_candidate(plain_relu)
    )
    assert score_trt_candidate(plain_relu, prior_latency_ms=float("inf")) == pytest.approx(
        score_trt_candidate(plain_relu)
    )

    cands = {"grp": [unfused_mm_exp, cast_relu, dql_fallback, plain_relu]}
    allowed, scores = prune_trt_candidates(cands, max_candidates_per_group=2)
    # U2R3-F-011: precision-family diversity always inspects candidate dtypes even
    # without metadata, keeping baseline FP32 (0) alongside FP16 cast_relu (1).
    assert allowed["grp"] == [0, 1]
    assert scores["grp"][3] < scores["grp"][2]

    # When all candidates share the same precision family, structural score wins.
    same_prec_cands = {"grp": [unfused_mm_exp, plain_relu, fused_mm_relu]}
    allowed_same, _ = prune_trt_candidates(same_prec_cands, max_candidates_per_group=2)
    assert allowed_same["grp"] == [0, 2]

    allowed_one, _ = prune_trt_candidates(cands, max_candidates_per_group=1)
    assert allowed_one["grp"] == [0]

    allowed_all, _ = prune_trt_candidates(cands, max_candidates_per_group=None)
    assert allowed_all["grp"][0] == 3
    assert len(allowed_all["grp"]) == 4

    allowed_empty, scores_empty = prune_trt_candidates({"empty": []})
    assert allowed_empty == {"empty": []}
    assert scores_empty == {"empty": {}}

    priors = WarmStartPriors(
        rankings={"grp": [1, 3, 0, 2]},
        predicted_latency_ms={"grp": {0: 10.0, 1: 0.1, 2: 50.0, 3: 10.0}},
        matched_groups={"grp": 4},
        total_matched=4,
    )
    allowed_with_priors, _ = prune_trt_candidates(
        cands, max_candidates_per_group=2, warm_start_priors=priors
    )
    assert allowed_with_priors["grp"] == [0, 1]

    with pytest.raises(ValueError, match="max_candidates_per_group"):
        prune_trt_candidates(cands, max_candidates_per_group=0)
    with pytest.raises(ValueError, match="max_candidates_per_group"):
        prune_trt_candidates(cands, max_candidates_per_group=True)  # type: ignore[arg-type]


def test_extract_trt_boundary_seeds_and_edge_cases() -> None:
    ponnx_valid = _make_two_group_trt_ponnx(include_fp16_meta=True, bad_meta_json=False)
    cands_valid = extract_choice_group_candidates(ponnx_valid)
    seeds_valid = extract_trt_boundary_seeds(ponnx_valid, cands_valid)
    # Candidate 3 is lowest structural cost; candidate 1 is first FP16 entry in meta.
    assert {"grp_a": 3, "grp_b": 3} in seeds_valid
    assert {"grp_a": 1, "grp_b": 1} in seeds_valid

    ponnx_bad = _make_two_group_trt_ponnx(include_fp16_meta=True, bad_meta_json=True)
    # Also exercise non-ChoiceSite node and missing candidate_meta_json branch.
    ponnx_bad.graph.node.insert(
        0, helper.make_node("Identity", ["model_in"], ["model_in_id"], name="id_pass")
    )
    cands_bad = extract_choice_group_candidates(ponnx_bad)
    seeds_bad = extract_trt_boundary_seeds(ponnx_bad, cands_bad)
    assert {"grp_a": 3, "grp_b": 3} in seeds_bad

    # Pruned pool where FP16 candidate 1 is excluded drops back to 0 cleanly.
    seeds_pruned = extract_trt_boundary_seeds(
        ponnx_valid,
        cands_valid,
        allowed_candidates_by_group={"grp_a": [0, 3], "grp_b": [0, 3]},
    )
    assert seeds_pruned == [{"grp_a": 3, "grp_b": 3}]

    # Pruned pool keeping candidate 1 still emits FP16 seed if it differs.
    seeds_with_fp16_allowed = extract_trt_boundary_seeds(
        ponnx_valid,
        cands_valid,
        allowed_candidates_by_group={"grp_a": [0, 1], "grp_b": [0, 1]},
    )
    assert {"grp_a": 1, "grp_b": 1} in seeds_with_fp16_allowed

    # Single-group TRT models emit seeds (lowest structural cost + FP16).
    single_seeds = extract_trt_boundary_seeds(ponnx_valid, {"grp_a": cands_valid["grp_a"]})
    assert {"grp_a": 3} in single_seeds
    assert {"grp_a": 1} in single_seeds

    # Missing candidate_meta_json + empty allowed list falls back cleanly to 0.
    ponnx_no_meta = _make_two_group_trt_ponnx(include_fp16_meta=False)
    for node in ponnx_no_meta.graph.node:
        for idx, attr in enumerate(list(node.attribute)):
            if attr.name == "candidate_meta_json":
                del node.attribute[idx]
    assert (
        extract_trt_boundary_seeds(
            ponnx_no_meta,
            extract_choice_group_candidates(ponnx_no_meta),
            allowed_candidates_by_group={"grp_a": [], "grp_b": []},
        )
        == []
    )


def test_screener_and_stage2_respect_allowed_candidates_and_extra_seeds() -> None:
    ponnx = _make_two_group_trt_ponnx()
    oracle = _FakeTrtOracle()
    feed = {"model_in": np.zeros((1, 4), dtype=np.float32)}

    stage1 = screen_choice_groups(
        ponnx,
        oracle,
        None,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
        candidate_indices_by_group={"grp_a": [0, 3, 3], "grp_b": [0, 3]},
    )
    assert set(stage1.candidate_stats["grp_a"].keys()) == {0, 3}
    assert stage1.winner_choices == {"grp_a": 3, "grp_b": 3}
    # DynamicQuantizeLinear (cand 2) and Cast (cand 1) must never be built.
    assert all("DynamicQuantizeLinear" not in ops and "Cast" not in ops for ops in oracle.calls)

    with pytest.raises(ValueError, match="out of range"):
        screen_choice_groups(
            ponnx, oracle, None, candidate_indices_by_group={"grp_a": [9]}
        )
    with pytest.raises(ValueError, match="at least one"):
        screen_choice_groups(
            ponnx, oracle, None, candidate_indices_by_group={"grp_a": []}
        )

    # Stage-2 extra_seeds adopts a distinct faster seed (not equal to c_base/c_init/c_uniform_top).
    stage1_base = Stage1ScreeningResult(
        winner_choices={"grp_a": 0, "grp_b": 0},
        rankings={"grp_a": [0, 1, 3], "grp_b": [0, 1, 3]},
        relative_latency_shares={"grp_a": 0.5, "grp_b": 0.5},
    )

    def _prefer_mixed(ops: tuple[str, ...]) -> float:
        # Make {"grp_a": 1, "grp_b": 3} fastest (has Cast + single Relu = 4 ops).
        if ops == ("Cast", "Relu", "Cast", "Relu"):
            return 0.5
        return 5.0

    oracle2 = _FakeTrtOracle(latency_fn=_prefer_mixed)
    stage2 = resolve_whole_graph(
        ponnx,
        stage1_base,
        oracle2,
        feed,
        max_evaluations=10,
        extra_seeds=[
            {"grp_a": 3, "grp_b": 3},
            {"grp_a": 1, "grp_b": 3},
            {"grp_a": 1, "grp_b": 3},
        ],
        allowed_candidates_by_group={"grp_a": [0, 1, 3, 3]},
    )
    assert stage2.winning_choices == {"grp_a": 1, "grp_b": 3}
    # grp_a excluded candidate 2 (DynamicQuantizeLinear), while unmentioned grp_b stayed unrestricted.
    assert all(
        ops[:4] != ("DynamicQuantizeLinear", "MatMulInteger", "Cast", "Mul")
        for ops in oracle2.calls
    )
    assert any("DynamicQuantizeLinear" in ops for ops in oracle2.calls)

    # Budget exhausted before extra_seed stops cleanly without raising.
    oracle_budget = _FakeTrtOracle()
    stage2_tight = resolve_whole_graph(
        ponnx,
        stage1_base,
        oracle_budget,
        feed,
        max_evaluations=2,
        extra_seeds=[{"grp_a": 1, "grp_b": 3}],
    )
    assert stage2_tight.evaluations_used == 2

    with pytest.raises(ValueError, match="allowed_candidates_by_group"):
        resolve_whole_graph(
            ponnx,
            stage1_base,
            oracle2,
            feed,
            allowed_candidates_by_group={"grp_a": [99]},
        )
    with pytest.raises(ValueError, match="at least one"):
        resolve_whole_graph(
            ponnx,
            stage1_base,
            oracle2,
            feed,
            allowed_candidates_by_group={"grp_a": []},
        )
    with pytest.raises(ValueError, match="extra_seeds choice"):
        resolve_whole_graph(
            ponnx,
            stage1_base,
            oracle2,
            feed,
            extra_seeds=[{"grp_a": 99, "grp_b": 0}],
        )


def test_resolve_ponnx_trt_end_to_end_pruning_cache_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ponnx = _make_two_group_trt_ponnx()
    ponnx_path = tmp_path / "trt_model.ponnx"
    onnx.save(ponnx, ponnx_path)

    captured_kwargs: list[dict[str, Any]] = []
    fake_oracle = _FakeTrtOracle()

    def _fake_create_oracle(backend: str, **kwargs: Any) -> Any:
        captured_kwargs.append({"backend": backend, **kwargs})
        return fake_oracle

    monkeypatch.setattr("markat.resolve.pipeline.create_oracle", _fake_create_oracle)

    out_onnx = tmp_path / "trt_resolved.onnx"
    out_lock = tmp_path / "trt_resolved.ponnx.lock.json"
    cache_dir = tmp_path / "shared_cache"
    result = resolve_ponnx(
        ponnx_path,
        backend="trt",
        budget=10,
        cache_dir=cache_dir,
        output_path=out_onnx,
        lock_path=out_lock,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
        trt_max_candidates_per_group=2,
    )

    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["backend"] == "trt"
    assert Path(captured_kwargs[0]["trt_cache_dir"]) == cache_dir / "trt"
    assert captured_kwargs[0]["trt_fp16_enable"] is True
    assert captured_kwargs[0]["fallback_to_cpu"] is False

    assert result.fingerprint.ep_name == "TensorrtExecutionProvider"
    assert result.lockfile.choices == {"grp_a": 3, "grp_b": 3}
    assert result.lockfile.metadata["trt_timing_cache_enabled"] is True
    assert result.lockfile.metadata["trt_engine_cache_enabled"] is True
    assert result.lockfile.metadata["legality_candidates_filtered"] == 2
    assert result.lockfile.metadata["trt_candidates_pruned"] == 2
    assert result.lockfile.metadata["trt_seeds_generated"] >= 1
    # Dominated DynamicQuantizeLinear / Cast candidates were pruned before any engine build.
    assert all("DynamicQuantizeLinear" not in ops and "Cast" not in ops for ops in fake_oracle.calls)

    # Lockfile replays cleanly without hardware.
    replayed_model, report = replay_lock(ponnx_path, out_lock)
    assert report.resolved_groups == {"grp_a": 3, "grp_b": 3}
    assert [n.op_type for n in replayed_model.graph.node] == ["Relu", "Relu"]

    # Explicit invalid trt_max_candidates_per_group raises ValueError.
    with pytest.raises(ValueError, match="trt_max_candidates_per_group"):
        resolve_ponnx(ponnx_path, backend="trt", trt_max_candidates_per_group=0)

    # fallback_to_cpu=True is rejected for all backends.
    with pytest.raises(ValueError, match="fallback_to_cpu=True is forbidden"):
        resolve_ponnx(ponnx_path, backend="trt", fallback_to_cpu=True)
    with pytest.raises(ValueError, match="fallback_to_cpu=True is forbidden"):
        resolve_ponnx(ponnx_path, backend="cuda", fallback_to_cpu=True)

    # Unpruned mode evaluates additional candidates when explicitly requested.
    fake_unpruned = _FakeTrtOracle()
    res_unpruned = resolve_ponnx(
        ponnx_path,
        backend="trt",
        oracle=fake_unpruned,
        cache=TimingCache(),
        trt_prune_candidates=False,
        budget=10,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
    )
    assert res_unpruned.lockfile.metadata["trt_candidates_pruned"] == 0
    assert any("Cast" in ops or "DynamicQuantizeLinear" in ops for ops in fake_unpruned.calls)

    # Non-TRT backend leaves TRT metadata absent and existing behavior unchanged.
    res_cpu = resolve_ponnx(
        ponnx_path,
        backend="cpu",
        budget=4,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
    )
    assert "trt_timing_cache_enabled" not in res_cpu.lockfile.metadata


def test_trt_int8_default_budget_auto_enable_and_fp16_bisect_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from markat.resolve.stage2 import _build_fp16_bisect_fallback
    from markat.resolve.trt import (
        DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP,
        ponnx_has_int8_qdq_candidates,
    )

    assert DEFAULT_TRT_MAX_CANDIDATES_PER_GROUP == 6
    opts_i8 = build_trt_provider_options(tmp_path / "trt_i8", int8_enable=True)
    assert opts_i8["trt_int8_enable"] is True

    # Build a 2-group .ponnx with fp32 (0), fp16 (1), int8_static_qdq (2).
    in_vi = helper.make_tensor_value_info("model_in", TensorProto.FLOAT, [1, 4])
    out_vi = helper.make_tensor_value_info("model_out", TensorProto.FLOAT, [1, 4])
    nodes = []
    for gid, sid, src, dst in [("g0", "s0", "model_in", "mid"), ("g1", "s1", "mid", "model_out")]:
        c0 = _cand_graph([helper.make_node("Relu", ["x"], ["y"], name=f"{sid}_c0")], f"{sid}_c0")
        c1 = _cand_graph([helper.make_node("Relu", ["x"], ["y"], name=f"{sid}_c1")], f"{sid}_c1")
        c2 = _cand_graph(
            [
                helper.make_node("QuantizeLinear", ["x", "s", "z"], ["xq"], name=f"{sid}_c2_q"),
                helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["y"], name=f"{sid}_c2_dq"),
            ],
            f"{sid}_c2",
            inits=[
                numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "z"),
            ],
        )
        nodes.append(
            make_choice_site_node(
                site_id=sid,
                choice_group_id=gid,
                candidates=[c0, c1, c2],
                candidate_meta=[
                    {"precision": "fp32", "precision_source": "baseline"},
                    {"precision": "fp16"},
                    {"precision": "int8_static_qdq"},
                ],
                inputs=[src],
                outputs=[dst],
            )
        )
    ponnx_qdq = helper.make_model(
        helper.make_graph(nodes, "qdq_trt", [in_vi], [out_vi]),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert ponnx_has_int8_qdq_candidates(ponnx_qdq) is True

    # Non-QDQ model returns False.
    assert ponnx_has_int8_qdq_candidates(_make_two_group_trt_ponnx()) is False

    # resolve_ponnx auto-passes trt_int8_enable=True when QDQ candidates exist.
    seen_kwargs: list[dict[str, Any]] = []

    def _spy_create_oracle(backend: str, **kwargs: Any) -> Any:
        seen_kwargs.append({"backend": backend, **kwargs})
        return _FakeTrtOracle()

    monkeypatch.setattr("markat.resolve.pipeline.create_oracle", _spy_create_oracle)
    resolve_ponnx(
        ponnx_qdq,
        backend="trt",
        budget=4,
        cache=TimingCache(),
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
    )
    assert seen_kwargs[0]["trt_int8_enable"] is True

    # _build_fp16_bisect_fallback prefers allowed FP16 candidate over FP32 base.
    prec_map = {
        "g0": {0: "fp32", 1: "fp16", 2: "int8_static_qdq"},
        "g1": {0: "fp32", 1: "fp16", 2: "int8_static_qdq"},
    }
    fb = _build_fp16_bisect_fallback(
        {"g0": 2, "g1": 2},
        {"g0": 0, "g1": 0},
        ["g0", "g1"],
        prec_map,
        {"g0": [0, 1, 2], "g1": [0, 1, 2]},
    )
    assert fb == {"g0": 1, "g1": 1}
    # Returns None when seed has no int8_static_qdq.
    assert _build_fp16_bisect_fallback({"g0": 1, "g1": 1}, {"g0": 0, "g1": 0}, ["g0", "g1"], prec_map, None) is None


def test_explicit_qdq_provider_adjustment_for_trt10(tmp_path: Path) -> None:
    from markat.resolve.trt import adjust_trt_providers_for_model, onnx_has_explicit_qdq

    fp_model = _make_model([helper.make_node("Relu", ["x"], ["y"])])
    dq_only_model = _make_model(
        [
            helper.make_node("DequantizeLinear", ["w", "s", "z"], ["wd"]),
            helper.make_node("Relu", ["x"], ["y"]),
        ]
    )
    qdq_model = _make_model(
        [
            helper.make_node("QuantizeLinear", ["x", "s", "z"], ["xq"]),
            helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["xd"]),
            helper.make_node("Relu", ["xd"], ["y"]),
        ]
    )
    assert onnx_has_explicit_qdq(fp_model) is False
    assert onnx_has_explicit_qdq(dq_only_model) is False
    assert onnx_has_explicit_qdq(qdq_model) is True
    assert onnx_has_explicit_qdq(qdq_model.SerializeToString()) is True
    assert onnx_has_explicit_qdq(tmp_path / "missing.onnx") is False

    base_providers = [
        (
            "TensorrtExecutionProvider",
            {
                "trt_fp16_enable": True,
                "trt_int8_enable": True,
                "trt_engine_cache_path": str(tmp_path / "eng"),
                "trt_timing_cache_path": str(tmp_path / "tim"),
            },
        ),
        "CPUExecutionProvider",
    ]
    adj_fp = adjust_trt_providers_for_model(base_providers, fp_model)
    assert adj_fp[0][1]["trt_int8_enable"] is False
    assert adj_fp[0][1]["trt_engine_cache_path"] == str(tmp_path / "eng")
    assert adj_fp[0][1]["trt_timing_cache_path"] == str(tmp_path / "tim")
    assert adj_fp[1] == "CPUExecutionProvider"

    adj_qdq = adjust_trt_providers_for_model(base_providers, qdq_model)
    assert adj_qdq[0][1]["trt_int8_enable"] is True
    assert Path(adj_qdq[0][1]["trt_engine_cache_path"]) == tmp_path / "eng" / "qdq"
    assert Path(adj_qdq[0][1]["trt_engine_cache_path"]).is_dir()
    assert adj_qdq[0][1]["trt_timing_cache_path"] == str(tmp_path / "tim")


def test_trt_erf_penalty_structural_diversity_and_seeds() -> None:
    from markat.resolve.trt import _extract_structural_precision_indices

    erf_model = _make_model([helper.make_node("Erf", ["x"], ["y"])])
    gelu_exact = _make_model([helper.make_node("Gelu", ["x"], ["y"])])
    gelu_tanh = _make_model([helper.make_node("Gelu", ["x"], ["y"], approximate="tanh")])
    # Pure Tanh GELU (even with 13 ops) outranks 1-node Erf / exact Gelu.
    tanh_expanded = _make_model([helper.make_node("Tanh", ["x"], ["t"]), *[helper.make_node("Identity", ["t"], [f"t{i}"]) for i in range(10)], helper.make_node("Identity", ["t9"], ["y"])])
    assert score_trt_candidate(erf_model) > score_trt_candidate(tanh_expanded)
    assert score_trt_candidate(gelu_exact) > score_trt_candidate(gelu_tanh)

    # Diversity pass preserves [fp32_base, fp32_struct, fp16_base, fp16_struct, int8_base, int8_struct].
    dummy = _make_model([helper.make_node("Relu", ["x"], ["y"])])
    meta_list = [
        {"precision": "fp32", "precision_source": "baseline"},
        {"trt_structural": "gelu_erf_to_tanh", "dialect": "fp32_struct"},
        {"precision": "fp16", "precision_source": "baseline"},
        {"precision": "int8_static_qdq", "precision_source": "baseline"},
        {"precision": "fp16", "precision_source": "structural"},
        {"precision": "int8_static_qdq", "precision_source": "structural"},
    ]
    allowed, _ = prune_trt_candidates(
        {"g": [dummy] * 6},
        max_candidates_per_group=6,
        candidate_meta_by_group={"g": meta_list},
    )
    assert set(allowed["g"]) == {0, 1, 2, 3, 4, 5}

    node = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[dummy.graph] * 6,
        candidate_meta=meta_list,
        inputs=["in0"],
        outputs=["out0"],
    )
    pm = helper.make_model(
        helper.make_graph(
            [node],
            "struct_seeds",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert _extract_structural_precision_indices(pm, "fp16") == {"g0": 4}
    assert _extract_structural_precision_indices(pm, "int8_static_qdq") == {"g0": 5}
    assert _extract_structural_precision_indices(pm, None) == {"g0": 1}
    seeds = extract_trt_boundary_seeds(pm, {"g0": [dummy] * 6})
    assert {"g0": 4} in seeds
    assert {"g0": 5} in seeds
    assert {"g0": 1} in seeds
    # Pure trt_structural seed is prioritized first ahead of precision seeds.
    assert seeds[0] == {"g0": 1}

    # Verify default trt_screen_stage1=False skips Stage-1 micro-subgraph builds.
    fake_s1_skip = _FakeTrtOracle()
    res_skip = resolve_ponnx(
        pm,
        backend="trt",
        oracle=fake_s1_skip,
        cache=TimingCache(),
        budget=6,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
    )
    assert res_skip.stage1_result.rounds_run == {}
    assert res_skip.stage1_result.winner_choices == {"g0": 0}
    assert res_skip.lockfile.metadata["evaluations_used"] >= 1

    # Opt-in trt_screen_stage1=True runs Stage-1 micro-subgraph screening.
    fake_s1_run = _FakeTrtOracle()
    res_run = resolve_ponnx(
        pm,
        backend="trt",
        oracle=fake_s1_run,
        cache=TimingCache(),
        budget=6,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
        trt_screen_stage1=True,
    )
    assert res_run.stage1_result.rounds_run.get("g0", 0) >= 1


def test_trt_structural_variants_survive_pruning_and_beat_generic_fp32_struct() -> None:
    """Profiler-targeted trt_structural candidates must never be evicted by generic fp32_struct."""
    from markat.resolve.trt import _extract_structural_precision_indices

    small = _make_model([helper.make_node("Relu", ["x"], ["y"])])
    larger = _make_model(
        [
            helper.make_node("Identity", ["x"], ["a"]),
            helper.make_node("Identity", ["a"], ["b"]),
            helper.make_node("Relu", ["b"], ["y"]),
        ]
    )
    meta_list = [
        {"is_baseline": True},
        {"dialect": "fp32_struct"},
        {"trt_structural": "gelu_erf_to_tanh", "dialect": "fp32_struct"},
        {"trt_structural": "grouped_depthwise_split", "dialect": "fp32_struct"},
        {"precision": "fp16", "precision_source": "baseline"},
        {"precision": "int8_static_qdq", "precision_source": "baseline"},
        {"precision": "fp16", "precision_source": "structural"},
        {"precision": "int8_static_qdq", "precision_source": "structural"},
    ]
    cands = [small, small, larger, larger, small, small, small, small]
    allowed, _ = prune_trt_candidates(
        {"g0": cands},
        max_candidates_per_group=6,
        candidate_meta_by_group={"g0": meta_list},
    )
    assert 0 in allowed["g0"]
    assert 2 in allowed["g0"]
    assert 3 in allowed["g0"]
    assert len(allowed["g0"]) == 6

    node = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[c.graph for c in cands],
        candidate_meta=meta_list,
        inputs=["in0"],
        outputs=["out0"],
    )
    pm = helper.make_model(
        helper.make_graph(
            [node],
            "trt_struct_prio",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert _extract_structural_precision_indices(pm, None) == {"g0": 2}
    seeds = extract_trt_boundary_seeds(
        pm,
        {"g0": cands},
        allowed_candidates_by_group=allowed,
    )
    assert seeds[0] == {"g0": 2}


def test_trt_qdq_helpers_adjust_providers_and_disk_backed_analytical_stage1(
    tmp_path: Path,
) -> None:
    """Cover Q/DQ detection, adjust_trt_providers_for_model, analytical Stage-1, and disk-backed TRT."""
    from markat.resolve.trt import (
        adjust_trt_providers_for_model,
        build_analytical_trt_stage1,
        onnx_has_explicit_qdq,
        ponnx_has_int8_qdq_candidates,
    )

    # onnx_has_explicit_qdq: bytes, missing path, Q-only, DQ-only, nested subgraph, function.
    q_only = _make_model([helper.make_node("QuantizeLinear", ["x", "s", "z"], ["y"])])
    assert onnx_has_explicit_qdq(q_only) is False
    assert onnx_has_explicit_qdq(q_only.SerializeToString()) is False
    assert onnx_has_explicit_qdq(tmp_path / "does_not_exist.onnx") is False

    dq_only = _make_model([helper.make_node("DequantizeLinear", ["x", "s", "z"], ["y"])])
    assert onnx_has_explicit_qdq(dq_only) is False

    sub_g = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["x", "s", "z"], ["qx"]),
            helper.make_node("DequantizeLinear", ["qx", "s", "z"], ["dx"]),
        ],
        "sub_qdq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("dx", TensorProto.FLOAT, [1, 4])],
    )
    if_qdq = _make_model([helper.make_node("If", ["cond"], ["y"], then_branch=sub_g, else_branch=sub_g)])
    assert onnx_has_explicit_qdq(if_qdq) is True

    func_qdq = helper.make_model(
        helper.make_graph(
            [helper.make_node("CustomOp", ["x"], ["y"], domain="custom.dom")],
            "func_qdq_g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.dom", 1)],
        functions=[
            helper.make_function(
                "custom.dom",
                "CustomOp",
                ["x"],
                ["y"],
                [
                    helper.make_node("QuantizeLinear", ["x", "s", "z"], ["qx"]),
                    helper.make_node("DequantizeLinear", ["qx", "s", "z"], ["y"]),
                ],
                [helper.make_opsetid("", 17)],
            )
        ],
    )
    assert onnx_has_explicit_qdq(func_qdq) is True

    # adjust_trt_providers_for_model with non-TRT entry, string TRT, and QDQ vs non-QDQ.
    passthru = adjust_trt_providers_for_model(
        ["TensorrtExecutionProvider", "CPUExecutionProvider"], q_only
    )
    assert passthru == ["TensorrtExecutionProvider", "CPUExecutionProvider"]

    from markat.ponnx.schema import CHOICE_SITE_OP

    # ponnx_has_int8_qdq_candidates: invalid JSON meta + QDQ graph op fallback.
    bad_meta_node = helper.make_node(
        CHOICE_SITE_OP,
        ["in0"],
        ["out0"],
        domain=PONNX_DOMAIN,
        site_id="s0",
        choice_group_id="g0",
        candidates=[sub_g],
        candidate_meta_json=[b"{not-json"],
    )
    pm_qdq_graph = helper.make_model(
        helper.make_graph(
            [bad_meta_node],
            "pm_qdq",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert ponnx_has_int8_qdq_candidates(pm_qdq_graph) is True

    # build_analytical_trt_stage1 fallback branches (candidates_by_group + empty pool).
    dummy = _make_model([helper.make_node("Relu", ["x"], ["y"])])
    s1_cb = build_analytical_trt_stage1(["g0", "g1"], None, None, candidates_by_group={"g0": [dummy, dummy]})
    assert s1_cb.rankings["g0"] == [0, 1]
    assert s1_cb.rankings["g1"] == [0]
    assert s1_cb.winner_choices == {"g0": 0, "g1": 0}

    # Disk-backed resolve_ponnx(..., backend="trt") hits analytical Stage-1 branch in pipeline.py.
    node_db = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[dummy.graph, dummy.graph],
        candidate_meta=[{"is_baseline": True}, {"precision": "fp16", "precision_source": "baseline"}],
        inputs=["in0"],
        outputs=["out0"],
    )
    pm_db = helper.make_model(
        helper.make_graph(
            [node_db],
            "pm_db",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    res_db = resolve_ponnx(
        pm_db,
        backend="trt",
        oracle=_FakeTrtOracle(),
        cache=TimingCache(),
        budget=4,
        initial_iters=1,
        max_iters=2,
        warmup_iters=0,
        disk_backed_threshold_bytes=0,
    )
    assert res_db.stage1_result.rounds_run == {}


def test_adjust_trt_providers_qdq_idempotent_and_strict_fp16_structural_pick(tmp_path: Path) -> None:
    """Calling adjust_trt_providers_for_model twice does not nest /qdq/qdq; strict fp16 skips FP32 trt_structural."""
    from markat.resolve.trt import (
        _extract_structural_precision_indices,
        adjust_trt_providers_for_model,
        ponnx_has_int8_qdq_candidates,
    )

    qdq_m = _make_model(
        [
            helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"]),
        ]
    )
    base_cache = tmp_path / "ec"
    p1 = adjust_trt_providers_for_model(
        [("TensorrtExecutionProvider", {"trt_int8_enable": True, "trt_engine_cache_path": str(base_cache)})],
        qdq_m,
    )
    p2 = adjust_trt_providers_for_model(p1, qdq_m)
    assert Path(p1[0][1]["trt_engine_cache_path"]).name == "qdq"
    assert Path(p2[0][1]["trt_engine_cache_path"]) == Path(p1[0][1]["trt_engine_cache_path"])

    # _extract_structural_precision_indices("fp16") must NOT pick an FP32 trt_structural candidate.
    dummy = _make_model([helper.make_node("Relu", ["x"], ["y"])])
    node = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[dummy.graph, dummy.graph, dummy.graph],
        candidate_meta=[
            {"is_baseline": True},
            {"trt_structural": "gelu_erf_to_tanh", "exact": False},
            {"precision": "fp16", "precision_source": "baseline"},
        ],
        inputs=["in0"],
        outputs=["out0"],
    )
    pm = helper.make_model(
        helper.make_graph(
            [node],
            "pm_strict_fp16",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert _extract_structural_precision_indices(pm, "fp16") == {"g0": 2}
    assert _extract_structural_precision_indices(pm, None) == {"g0": 1}

    # ponnx_has_int8_qdq_candidates requires Q AND DQ in a candidate (not just Q alone).
    q_only = _make_model([helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])])
    q_node = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[dummy.graph, q_only.graph],
        candidate_meta=[{}, {}],
        inputs=["in0"],
        outputs=["out0"],
    )
    pm_q_only = helper.make_model(
        helper.make_graph(
            [q_node],
            "pm_q_only",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert ponnx_has_int8_qdq_candidates(pm_q_only) is False


def test_trt_edge_guards_and_fallback_branches() -> None:
    """Cover malformed JSON metadata, functions unsupported ops, pruning bounds/Pass 2, and empty seeds."""
    from markat.resolve.trt import (
        _extract_structural_precision_indices,
        _has_trt_unsupported_op,
        ponnx_has_int8_qdq_candidates,
    )

    dummy = _make_model([helper.make_node("Relu", ["x"], ["y"])])

    # 1. Invalid JSON metadata in ponnx_has_int8_qdq_candidates -> False.
    bad_meta_node = helper.make_node(
        "ChoiceSite",
        ["in0"],
        ["out0"],
        domain=PONNX_DOMAIN,
        choice_group_id="g0",
        candidates=[dummy.graph],
        candidate_meta_json=[b"{bad"],
    )
    pm_bad = helper.make_model(
        helper.make_graph(
            [bad_meta_node],
            "pm_bad_meta",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert ponnx_has_int8_qdq_candidates(pm_bad) is False

    # 2. _has_trt_unsupported_op inside model.functions -> True.
    fn_proto = helper.make_function(
        domain="custom.fn",
        fname="dyn_q",
        inputs=["fx"],
        outputs=["fy", "fs", "fz"],
        nodes=[helper.make_node("DynamicQuantizeLinear", ["fx"], ["fy", "fs", "fz"])],
        opset_imports=[helper.make_opsetid("", 17)],
    )
    m_with_fn = helper.make_model(
        helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])],
            "fn_host",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom.fn", 1)],
        functions=[fn_proto],
    )
    assert _has_trt_unsupported_op(m_with_fn) is True

    # 3. prune_trt_candidates rejects invalid max_candidates_per_group.
    with pytest.raises(ValueError, match="max_candidates_per_group"):
        prune_trt_candidates({"g0": [dummy]}, max_candidates_per_group=0)
    with pytest.raises(ValueError, match="max_candidates_per_group"):
        prune_trt_candidates({"g0": [dummy]}, max_candidates_per_group=True)  # type: ignore[arg-type]

    # 4. Pass 2 fills remaining slots when candidates share the same diversity key.
    same_key_meta = [{"precision": "fp32"} for _ in range(5)]
    allowed, _ = prune_trt_candidates(
        {"g0": [dummy] * 5},
        max_candidates_per_group=3,
        candidate_meta_by_group={"g0": same_key_meta},
    )
    assert len(allowed["g0"]) == 3
    assert 0 in allowed["g0"]

    # 5. _extract_structural_precision_indices skips malformed JSON and non-dict JSON.
    mixed_meta_node = helper.make_node(
        "ChoiceSite",
        ["in0"],
        ["out0"],
        domain=PONNX_DOMAIN,
        choice_group_id="g0",
        candidates=[dummy.graph] * 3,
        candidate_meta_json=[b"{bad", b"[]", b'{"precision": "fp16"}'],
    )
    pm_mixed = helper.make_model(
        helper.make_graph(
            [mixed_meta_node],
            "pm_mixed_meta",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert _extract_structural_precision_indices(pm_mixed, "fp16") == {"g0": 2}

    # 6. extract_trt_boundary_seeds returns [] for empty candidates_by_group.
    assert extract_trt_boundary_seeds(pm_mixed, {}) == []

    # 7. _has_trt_unsupported_op inside attr.graphs (If/Loop) -> True, non-ChoiceSite skipped, empty IO -> False.
    from markat.resolve.trt import _is_pure_integer_shape_model

    sub_bad = helper.make_graph(
        [helper.make_node("DynamicQuantizeLinear", ["sx"], ["sy", "ss", "sz"])],
        "sub_bad",
        [],
        [helper.make_tensor_value_info("sy", TensorProto.UINT8, [1, 4])],
    )
    n_sub = helper.make_node("CustomOp", ["x"], ["y"])
    n_sub.attribute.append(helper.make_attribute("branches", [sub_bad]))
    m_sub = _make_model([n_sub])
    assert _has_trt_unsupported_op(m_sub) is True
    assert ponnx_has_int8_qdq_candidates(m_sub) is False

    empty_io_m = helper.make_model(
        helper.make_graph([], "empty_io", [], []),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    assert _is_pure_integer_shape_model(empty_io_m) is False

    # 8. _extract_structural_precision_indices skips ChoiceSite with missing group_id.
    no_gid_node = helper.make_node(
        "ChoiceSite",
        ["in0"],
        ["out0"],
        domain=PONNX_DOMAIN,
        candidates=[dummy.graph],
        candidate_meta_json=[b'{"precision": "fp16"}'],
    )
    pm_no_gid = helper.make_model(
        helper.make_graph(
            [no_gid_node],
            "pm_no_gid",
            [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    assert _extract_structural_precision_indices(pm_no_gid, "fp16") == {}

    # 9. prune_trt_candidates stops Pass 0 cleanly when max_candidates_per_group == 2.
    trt_meta = [
        {"is_baseline": True},
        {"trt_structural": "tag_a", "dialect": "fp32_struct"},
        {"trt_structural": "tag_b", "dialect": "fp32_struct"},
    ]
    allowed_p0, _ = prune_trt_candidates(
        {"g0": [dummy] * 3},
        max_candidates_per_group=2,
        candidate_meta_by_group={"g0": trt_meta},
    )
    assert len(allowed_p0["g0"]) == 2


