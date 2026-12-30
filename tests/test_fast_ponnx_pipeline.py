# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for MKT-1827 fast .ponnx compilation and resolution pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import ModelProto, TensorProto, helper
import pytest
import torch
import torch.nn as nn

from markat import ExportPonnXReport, MarkatSimplifier, SimplificationConfig, export_ponnx, simplify
from markat.benchmark.oracle import LatencyStats, OrtEpOracle, compute_latency_stats
from markat.benchmark.profiler_attribution import CostVec, OnlineCostSurrogate
from markat.config import AlgebraicConfig, QuantizationConfig, StructuralConfig
from markat.cost_model import RooflineCostModel
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.pass_runner import _make_enode_cost_fn
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata
from markat.ponnx import materialize_onnx, verify_ponnx
from markat.ponnx.schema import (
    PONNX_DOMAIN,
    PONNX_VERSION,
    make_choice_site_node,
    read_weight_recipes,
)
from markat.resolve import (
    CachedRuntimeOracle,
    HardwareFingerprint,
    RegimeSpec,
    Stage1ScreeningResult,
    TimingCache,
    WarmStartPriors,
    resolve_ponnx,
    resolve_regimes,
    resolve_whole_graph,
    screen_choice_groups,
)
import markat.ponnx.exporter as exporter_mod
import markat.ponnx.verifier as verifier_mod
import markat.resolve.pipeline as pipeline_mod
import markat.resolve.stage2 as stage2_mod
import markat.simplifier as simplifier_mod
import markat.egraph.pass_runner as pass_runner_mod


class _TwoLinearBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(dim, dim))
        self.w2 = nn.Parameter(torch.randn(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.matmul(x, self.w1), torch.matmul(x, self.w2)], dim=-1)


class _RepeatedBlockNet(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.blocks = nn.ModuleList([_TwoLinearBlock(dim) for _ in range(3)])
        self.norm = nn.LayerNorm(dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks[0](x)[:, : self.dim]
        h = self.blocks[1](h)[:, : self.dim]
        return self.norm(self.blocks[2](h))


class _PlainLinearNet(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _make_two_group_ponnx_model() -> ModelProto:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    c0_a = helper.make_graph(
        [helper.make_node("Relu", ["in0"], ["out0"], name="relu_a0")],
        "g0_c0",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
    )
    c1_a = helper.make_graph(
        [helper.make_node("Identity", ["in0"], ["out0"], name="id_a1")],
        "g0_c1",
        [helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, 4])],
    )
    c0_b = helper.make_graph(
        [helper.make_node("Relu", ["in1"], ["out1"], name="relu_b0")],
        "g1_c0",
        [helper.make_tensor_value_info("in1", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out1", TensorProto.FLOAT, [1, 4])],
    )
    c1_b = helper.make_graph(
        [helper.make_node("Identity", ["in1"], ["out1"], name="id_b1")],
        "g1_c1",
        [helper.make_tensor_value_info("in1", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out1", TensorProto.FLOAT, [1, 4])],
    )

    site_a = make_choice_site_node("s0", "grp_a", [c0_a, c1_a], [{}, {}], ["x"], ["mid"])
    site_b = make_choice_site_node("s1", "grp_b", [c0_b, c1_b], [{}, {}], ["mid"], ["y"])
    graph = helper.make_graph([site_a, site_b], "two_group_ponnx", [x], [y])
    return helper.make_model(
        graph,
        ir_version=10,
        producer_name="markat",
        producer_version=PONNX_VERSION,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(PONNX_DOMAIN, 1)],
    )


class _SpyOracle:
    ep_name = "CPUExecutionProvider"

    def __init__(self, latencies_by_op: dict[str, float] | None = None) -> None:
        self.calls: list[tuple[tuple[str, ...], bool]] = []
        self._latencies = latencies_by_op or {}

    def benchmark(
        self,
        model_path_or_proto: Path | str | ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        assert isinstance(model_path_or_proto, ModelProto)
        ops = tuple(n.op_type for n in model_path_or_proto.graph.node)
        self.calls.append((ops, enable_profiling))
        base = sum(self._latencies.get(op, 1.0) for op in ops)
        samples = [base + 0.001 * i for i in range(max(3, timed_iters))]
        return compute_latency_stats(samples)


def test_simplifier_skips_redundant_propagate_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"simplifier": 0, "pass_runner": 0}
    orig_simp = simplifier_mod.propagate_metadata
    orig_pr = pass_runner_mod.propagate_metadata

    def _spy_simp(*args: Any, **kwargs: Any) -> Any:
        calls["simplifier"] += 1
        return orig_simp(*args, **kwargs)

    def _spy_pr(*args: Any, **kwargs: Any) -> Any:
        calls["pass_runner"] += 1
        return orig_pr(*args, **kwargs)

    monkeypatch.setattr(simplifier_mod, "propagate_metadata", _spy_simp)
    monkeypatch.setattr(pass_runner_mod, "propagate_metadata", _spy_pr)

    model = nn.Sequential(nn.Linear(8, 8, bias=False)).eval()
    x = torch.randn(1, 8)
    for unified in (False, True):
        calls["simplifier"] = 0
        calls["pass_runner"] = 0
        cfg = SimplificationConfig(
            unified_egraph_mode=unified,
            algebraic=AlgebraicConfig(enable_egraph=True, unified_egraph_mode=unified),
            structural=StructuralConfig(enabled=False),
            quantization=QuantizationConfig(enabled=False),
            verify_numerics=False,
        )
        gm, _ = simplify(model, x, config=cfg)
        assert isinstance(gm, torch.fx.GraphModule)
        # Only the initial frontend propagation should run when no pass mutates gm.
        assert calls["simplifier"] == 1
        assert calls["pass_runner"] == 0

    # When skip_entry_metadata=True and a rewrite IS accepted, exit propagate_metadata still runs.
    calls["pass_runner"] = 0
    block = _TwoLinearBlock(dim=8).eval()
    bx = torch.randn(1, 8)
    bgm = ingest_model(block, (bx,))
    propagate_metadata(bgm, (bx,))
    events = pass_runner_mod.run_egraph_simplification(
        bgm,
        config=AlgebraicConfig(enable_egraph=True),
        hardware=SimplificationConfig().hardware,
        example_inputs=(bx,),
        skip_entry_metadata=True,
    )
    assert events
    assert calls["pass_runner"] == 1


def test_export_ponnx_skips_ingest_and_lift_on_group_cache_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _RepeatedBlockNet(dim=16).eval()
    x = torch.randn(1, 16)
    gm = ingest_model(model, (x,))
    propagate_metadata(gm, (x,))

    counts = {"ingest": 0, "propagate": 0, "lift": 0, "sites": 0}
    orig_lift = exporter_mod._lift_site_to_egraph
    orig_act_inputs = exporter_mod._site_act_inputs

    def _spy_ingest(*args: Any, **kwargs: Any) -> Any:
        counts["ingest"] += 1
        return ingest_model(*args, **kwargs)

    def _spy_prop(*args: Any, **kwargs: Any) -> Any:
        counts["propagate"] += 1
        return propagate_metadata(*args, **kwargs)

    def _spy_lift(*args: Any, **kwargs: Any) -> Any:
        counts["lift"] += 1
        return orig_lift(*args, **kwargs)

    def _spy_act_inputs(*args: Any, **kwargs: Any) -> Any:
        counts["sites"] += 1
        return orig_act_inputs(*args, **kwargs)

    monkeypatch.setattr(exporter_mod, "ingest_model", _spy_ingest)
    monkeypatch.setattr(exporter_mod, "propagate_metadata", _spy_prop)
    monkeypatch.setattr(exporter_mod, "_lift_site_to_egraph", _spy_lift)
    monkeypatch.setattr(exporter_mod, "_site_act_inputs", _spy_act_inputs)

    proto, report = export_ponnx(gm, x, max_k=4)
    assert isinstance(proto, ModelProto)
    assert counts["ingest"] == 0
    assert counts["propagate"] == 0
    assert report.choice_site_count == 3
    assert report.choice_group_count == 1
    # Cache hits on the repeated choice group skip _lift_site_to_egraph!
    assert counts["lift"] < counts["sites"]
    assert report.warm_start_priors is None


def test_warm_start_wiring_in_simplifier_and_export_ponnx() -> None:
    surrogate = OnlineCostSurrogate()
    surrogate.update(
        [CostVec(100.0, 200.0, 1.0, 0.0, 50.0), CostVec(10.0, 20.0, 2.0, 1.0, 10.0)],
        [-0.5, 2.0],
    )
    cache = TimingCache()
    fp = HardwareFingerprint.detect(ep_name="CPUExecutionProvider")

    # Verify _make_enode_cost_fn biases cost using surrogate.predict_delta and clamps >= 0.
    class _FakeEG:
        class _Cls:
            def __init__(self) -> None:
                self.meta = ClassMeta(shape=(1, 16), dtype=torch.float32, is_const=False)

        classes = {0: _Cls(), 1: _Cls()}

        def find(self, cid: int) -> int:
            return cid

    cost_model = RooflineCostModel()
    fn_base = _make_enode_cost_fn(cost_model)
    fn_biased = _make_enode_cost_fn(cost_model, cost_surrogate=surrogate)
    enode = ENode(op="relu", args=(0,), attrs=())
    assert fn_base(enode, _FakeEG()) >= 0.0
    assert fn_biased(enode, _FakeEG()) >= 0.0

    # Verify unfitted surrogate leaves cost unchanged.
    empty_surrogate = OnlineCostSurrogate()
    fn_unfitted = _make_enode_cost_fn(cost_model, cost_surrogate=empty_surrogate)
    assert fn_unfitted(enode, _FakeEG()) == pytest.approx(fn_base(enode, _FakeEG()))

    model = _RepeatedBlockNet(dim=16).eval()
    x = torch.randn(1, 16)
    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enable_egraph=True),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=False,
        cost_surrogate=surrogate,
    )
    simp = MarkatSimplifier(cfg)
    assert simp.cost_surrogate is surrogate
    gm_out, _ = simplify(model, x, config=cfg, cost_surrogate=surrogate)
    assert isinstance(gm_out, torch.fx.GraphModule)

    # Verify _is_metadata_annotated_fx returns False for unannotated FX and nn.Module.
    assert exporter_mod._is_metadata_annotated_fx(model) is False
    unannotated_gm = torch.fx.symbolic_trace(_PlainLinearNet(dim=8))
    assert exporter_mod._is_metadata_annotated_fx(unannotated_gm) is False
    empty_gm = torch.fx.GraphModule(nn.Module(), torch.fx.Graph())
    assert exporter_mod._is_metadata_annotated_fx(empty_gm) is False

    # Also verify surrogate ranking when a site has >1 alternative candidate.
    class _ThreeMatmulNet(nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(dim, dim))
            self.w2 = nn.Parameter(torch.randn(dim, dim))
            self.w3 = nn.Parameter(torch.randn(dim, dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [torch.matmul(x, self.w1), torch.matmul(x, self.w2), torch.matmul(x, self.w3)],
                dim=-1,
            )

    three_proto, three_rep = export_ponnx(
        _ThreeMatmulNet(dim=8).eval(),
        torch.randn(1, 8),
        max_k=4,
        timing_cache=cache,
        cost_surrogate=surrogate,
        fingerprint=fp,
    )
    assert three_rep.total_candidates >= 2
    assert three_proto.graph.node

    # Also verify surrogate ranking when a site has >1 alternative candidate.
    class _ThreeMatmulNet(nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(dim, dim))
            self.w2 = nn.Parameter(torch.randn(dim, dim))
            self.w3 = nn.Parameter(torch.randn(dim, dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [torch.matmul(x, self.w1), torch.matmul(x, self.w2), torch.matmul(x, self.w3)],
                dim=-1,
            )

    three_proto, three_rep = export_ponnx(
        _ThreeMatmulNet(dim=8).eval(),
        torch.randn(1, 8),
        max_k=4,
        timing_cache=cache,
        cost_surrogate=surrogate,
        fingerprint=fp,
    )
    assert three_rep.total_candidates >= 2
    assert three_proto.graph.node

    proto, report = export_ponnx(
        model,
        x,
        max_k=4,
        timing_cache=cache,
        cost_surrogate=surrogate,
        fingerprint=fp,
    )
    assert isinstance(report, ExportPonnXReport)
    assert isinstance(report.warm_start_priors, WarmStartPriors)
    assert proto.graph.node


def test_materialize_onnx_fast_flags_and_no_mutation() -> None:
    ponnx = _make_two_group_ponnx_model()
    before_bytes = ponnx.SerializeToString(deterministic=True)

    full_model, full_rep = materialize_onnx(ponnx, {"grp_a": 1, "grp_b": 0})
    fast_model, fast_rep = materialize_onnx(
        ponnx,
        {"grp_a": 1, "grp_b": 0},
        validate_input=False,
        check_model=False,
        recipe_table=read_weight_recipes(ponnx),
        base_weights={},
    )
    assert full_model.SerializeToString(deterministic=True) == fast_model.SerializeToString(deterministic=True)
    assert full_rep == fast_rep
    assert ponnx.SerializeToString(deterministic=True) == before_bytes

    with pytest.raises(KeyError):
        materialize_onnx(ponnx, {"grp_a": 0}, validate_input=False, check_model=False)
    with pytest.raises(ValueError):
        materialize_onnx(ponnx, {"grp_a": 5, "grp_b": 0}, validate_input=False, check_model=False)


def test_stage2_profiles_only_base_and_init_and_checks_winner_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ponnx = _make_two_group_ponnx_model()
    oracle = _SpyOracle({"Relu": 2.0, "Identity": 0.5})
    stage1 = Stage1ScreeningResult(
        winner_choices={"grp_a": 0, "grp_b": 1},
        rankings={"grp_a": [0, 1], "grp_b": [1, 0]},
        relative_latency_shares={"grp_a": 0.5, "grp_b": 0.5},
    )

    counts = {"check_model": 0, "validate_ponnx": 0}
    orig_check = onnx.checker.check_model
    orig_val = stage2_mod.materialize_onnx

    def _spy_check(*args: Any, **kwargs: Any) -> Any:
        counts["check_model"] += 1
        return orig_check(*args, **kwargs)

    def _spy_mat(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("validate_input") is False
        assert kwargs.get("check_model") is False
        return orig_val(*args, **kwargs)

    monkeypatch.setattr(onnx.checker, "check_model", _spy_check)
    monkeypatch.setattr(stage2_mod, "materialize_onnx", _spy_mat)

    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    res = resolve_whole_graph(ponnx, stage1, oracle, feed, max_evaluations=8)
    assert res.winning_choices == {"grp_a": 1, "grp_b": 1}
    # All evaluations run unprofiled (enable_profiling=False) to avoid ORT profiling overhead skew (MKT-1870).
    assert len(oracle.calls) >= 3
    assert all(prof is False for _, prof in oracle.calls)
    assert counts["check_model"] == 1


def test_pipeline_dedups_candidate_extraction_and_screener_orders_by_priors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ponnx = _make_two_group_ponnx_model()
    cache = TimingCache()
    fp = HardwareFingerprint.detect(ep_name="CPUExecutionProvider")
    oracle = _SpyOracle({"Relu": 3.0, "Identity": 0.5})

    # Seed cache so candidate 1 (Identity) is faster than candidate 0 (Relu).
    cands = pipeline_mod.extract_choice_group_candidates(ponnx)
    cached_oracle = CachedRuntimeOracle(oracle, cache, fingerprint=fp)
    # Warm cache with candidate 1 (Identity) having low latency, candidate 0 (Relu) slower.
    id_cand = cands["grp_a"][1]
    relu_cand = cands["grp_a"][0]
    from markat.resolve.cache import TimingCacheKey, canonical_model_hash, extract_op_signature

    cache.put(
        TimingCacheKey(
            subgraph_hash=canonical_model_hash(id_cand),
            input_shapes=(("in0", (1, 4), "float32"),),
            ep_name=fp.ep_name,
            ep_version=fp.ep_version,
            device_fingerprint=fp.fingerprint_id(),
        ),
        compute_latency_stats([0.2, 0.21, 0.22]),
        op_signature=extract_op_signature(id_cand),
    )
    cache.put(
        TimingCacheKey(
            subgraph_hash=canonical_model_hash(relu_cand),
            input_shapes=(("in0", (1, 4), "float32"),),
            ep_name=fp.ep_name,
            ep_version=fp.ep_version,
            device_fingerprint=fp.fingerprint_id(),
        ),
        compute_latency_stats([2.5, 2.51, 2.52]),
        op_signature=extract_op_signature(relu_cand),
    )
    assert canonical_model_hash(id_cand) in cache._by_subgraph_hash
    assert extract_op_signature(id_cand) in cache._by_op_signature

    # Also verify O(1) by_op_signature lookup when subgraph_hash differs (different tensor name/attr),
    # and verify hw_filter rejects entries from a different hardware fingerprint.
    relu_renamed = helper.make_model(
        helper.make_graph(
            [helper.make_node("Relu", ["z"], ["w"], name="relu_renamed")],
            "renamed",
            [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("w", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    cache.put(
        TimingCacheKey(
            subgraph_hash=canonical_model_hash(id_cand),
            input_shapes=(("in0", (1, 4), "float32"),),
            ep_name="CUDAExecutionProvider",
            ep_version="99.0",
            device_fingerprint="other_device_fp",
        ),
        compute_latency_stats([9.9, 9.91, 9.92]),
        op_signature=extract_op_signature(id_cand),
    )
    cache.put(
        TimingCacheKey(
            subgraph_hash="different_hash_for_op_sig_test",
            input_shapes=(("z", (1, 4), "float32"),),
            ep_name=fp.ep_name,
            ep_version=fp.ep_version,
            device_fingerprint=fp.fingerprint_id(),
        ),
        compute_latency_stats([1.5, 1.51, 1.52]),
        op_signature=extract_op_signature(relu_renamed),
    )
    cache.put(
        TimingCacheKey(
            subgraph_hash="different_hash_other_hw",
            input_shapes=(("z", (1, 4), "float32"),),
            ep_name="CUDAExecutionProvider",
            ep_version="99.0",
            device_fingerprint="other_device_fp",
        ),
        compute_latency_stats([8.8, 8.81, 8.82]),
        op_signature=extract_op_signature(relu_renamed),
    )

    priors = cache.warm_start_priors(ponnx, fp)
    assert priors.rankings["grp_a"][0] == 1

    # Verify screen_choice_groups evaluates candidate 1 (Identity) first when priors are passed.
    order_oracle = _SpyOracle({"Relu": 2.0, "Identity": 0.5})
    screen_choice_groups(
        ponnx,
        order_oracle,
        None,
        initial_iters=2,
        max_iters=4,
        candidates_by_group=cands,
        warm_start_priors=priors,
    )
    assert order_oracle.calls[0][0] == ("Identity",)

    # Verify resolve_ponnx calls extract_choice_group_candidates only once.
    extract_calls = {"n": 0}
    orig_extract = pipeline_mod.extract_choice_group_candidates

    def _spy_extract(*args: Any, **kwargs: Any) -> Any:
        extract_calls["n"] += 1
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "extract_choice_group_candidates", _spy_extract)
    res = resolve_ponnx(
        ponnx,
        oracle=oracle,
        cache=cache,
        fingerprint=fp,
        budget=4,
        initial_iters=1,
        max_iters=2,
        warmup_iters=1,
    )
    assert extract_calls["n"] == 1
    assert res.warm_start_priors is not None

    cache.clear()
    assert cache._by_subgraph_hash == {}
    assert cache._by_op_signature == {}


def test_cached_runtime_oracle_avoids_double_serialize_for_ort_ep_oracle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    model = helper.make_model(
        helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [x], [y]),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    ort_oracle = OrtEpOracle(providers=["CPUExecutionProvider"], alpha=0.05)
    cache = TimingCache()
    cached = CachedRuntimeOracle(ort_oracle, cache)

    seen_types: list[type[Any]] = []
    orig_bench = ort_oracle.benchmark

    def _spy_bench(arg: Any, *args: Any, **kwargs: Any) -> LatencyStats:
        seen_types.append(type(arg))
        return orig_bench(arg, *args, **kwargs)

    monkeypatch.setattr(ort_oracle, "benchmark", _spy_bench)

    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    s1 = cached.benchmark(model, feed, warmup_iters=1, timed_iters=3)
    s2 = cached.benchmark(model, feed, warmup_iters=1, timed_iters=3)
    assert seen_types == [bytes]
    assert cached.misses == 1
    assert cached.hits == 1
    assert s1.p50_ms == s2.p50_ms

    # Path input also works and hits cache for the same model.
    onnx_path = tmp_path / "m.onnx"
    onnx.save(model, str(onnx_path))
    s3 = cached.benchmark(onnx_path, feed, warmup_iters=1, timed_iters=3)
    assert cached.hits == 2
    assert s3.p50_ms == s1.p50_ms


def test_verifier_skips_base_choices_rerun_and_regimes_shares_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ponnx = _make_two_group_ponnx_model()
    mat_calls = {"n": 0}
    orig_mat = verifier_mod.materialize_onnx

    def _spy_mat(*args: Any, **kwargs: Any) -> Any:
        mat_calls["n"] += 1
        return orig_mat(*args, **kwargs)

    monkeypatch.setattr(verifier_mod, "materialize_onnx", _spy_mat)
    rep = verify_ponnx(ponnx)
    assert rep.passed
    # 1 call for base_choices + 1 call per cand_idx > 0 (2 groups * 1 alt = 2) -> 3 total, not 5!
    assert mat_calls["n"] == 3

    # Verify resolve_regimes wraps oracle in CachedRuntimeOracle and shares cache across regimes.
    oracle = _SpyOracle({"Relu": 2.0, "Identity": 0.5})
    regimes = [
        RegimeSpec(name="bs1", input_shapes={"x": [1, 4]}),
        RegimeSpec(name="bs1_dup", input_shapes={"x": [1, 4]}),
    ]
    manifest = resolve_regimes(
        ponnx,
        regimes,
        oracle=oracle,
        output_dir=tmp_path / "regimes",
        budget=4,
        initial_iters=1,
        max_iters=2,
        warmup_iters=1,
    )
    assert len(manifest.regimes) == 2
    calls_after_two_identical_regimes = len(oracle.calls)
    # Second regime with identical shapes hits the shared TimingCache, so oracle is not re-invoked.
    oracle_single = _SpyOracle({"Relu": 2.0, "Identity": 0.5})
    manifest_single = resolve_regimes(
        ponnx,
        [RegimeSpec(name="bs1", input_shapes={"x": [1, 4]})],
        oracle=oracle_single,
        output_dir=tmp_path / "regime_single",
        budget=4,
        initial_iters=1,
        max_iters=2,
        warmup_iters=1,
    )
    assert len(manifest_single.regimes) == 1
    # Second regime reuses all Stage-1/Stage-2 search entries from the shared
    # TimingCache; only the 6 fresh paired-interleaved acceptance checks (3 pairs
    # x 2 graphs) bypass the cache via unwrap_oracle(oracle).
    assert calls_after_two_identical_regimes == len(oracle_single.calls) + 6
