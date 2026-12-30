# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Unit & end-to-end tests for persistent timing cache, prior transfer, and ``markat resolve`` CLI."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest

from markat.benchmark import LatencyStats, compute_latency_stats
from markat.cli import main
from markat.ponnx import (
    PONNX_DOMAIN,
    PONNX_OPSET_VERSION,
    make_choice_site_node,
    read_lockfile,
)
from markat.resolve import (
    CachedRuntimeOracle,
    HardwareFingerprint,
    TimingCache,
    TimingCacheKey,
    canonical_ep_name,
    canonical_model_hash,
    extract_input_shapes,
    replay_lock,
    resolve_ponnx,
    synthesize_ponnx_input_feed,
)


def _cand_graph(op_types: list[str], tag: str, shape: list[int] | None = None) -> onnx.GraphProto:
    dims = shape or [1, 4]
    x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, dims)
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, dims)
    nodes: list[onnx.NodeProto] = []
    cur = "x"
    for idx, op in enumerate(op_types):
        out = "y" if idx == len(op_types) - 1 else f"tmp_{tag}_{idx}"
        nodes.append(helper.make_node(op, [cur], [out], name=f"{tag}_{idx}_{op}"))
        cur = out
    return helper.make_graph(nodes, f"cand_{tag}", [x_vi], [y_vi])


def _make_ponnx_model(
    *,
    group_id: str = "grp_act",
    site_id: str = "site_act",
    candidate_ops: list[list[str]] | None = None,
    shape: list[int] | None = None,
) -> onnx.ModelProto:
    dims = shape or [1, 4]
    ops_list = candidate_ops or [["Relu"], ["Sigmoid"], ["Tanh"]]
    cands = [_cand_graph(ops, f"c{idx}", shape=dims) for idx, ops in enumerate(ops_list)]
    choice_node = make_choice_site_node(
        site_id=site_id,
        choice_group_id=group_id,
        candidates=cands,
        candidate_meta=[{"idx": i} for i in range(len(cands))],
        inputs=["model_in"],
        outputs=["model_out"],
    )
    in_vi = helper.make_tensor_value_info("model_in", TensorProto.FLOAT, dims)
    out_vi = helper.make_tensor_value_info("model_out", TensorProto.FLOAT, dims)
    graph = helper.make_graph([choice_node], "ponnx_test_graph", [in_vi], [out_vi])
    return helper.make_model(
        graph,
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )


class _DeterministicCountingOracle:
    """Deterministic runtime oracle that counts benchmark calls."""

    ep_name = "CPUExecutionProvider"

    def __init__(self, latency_by_op: dict[str, float] | None = None) -> None:
        self.latency_by_op = latency_by_op or {
            "Relu": 1.0,
            "Tanh": 3.0,
            "Sigmoid": 5.0,
            "Identity": 2.0,
        }
        self.calls: int = 0

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: Any,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        self.calls += 1
        model = (
            model_path_or_proto
            if isinstance(model_path_or_proto, onnx.ModelProto)
            else onnx.load(str(model_path_or_proto), load_external_data=False)
        )
        total = 0.0
        for node in model.graph.node:
            total += self.latency_by_op.get(node.op_type, 4.0)
        if total <= 0.0:
            total = 1.0
        n = max(1, timed_iters)
        samples = [total + (i % 3) * 0.01 for i in range(n)]
        return compute_latency_stats(samples)


def test_hardware_fingerprint_and_cache_key_roundtrip() -> None:
    fp1 = HardwareFingerprint.detect(ep_name="cpu")
    fp2 = HardwareFingerprint.detect(ep_name="CPUExecutionProvider")
    assert fp1.ep_name == "CPUExecutionProvider"
    assert fp1.fingerprint_id() == fp2.fingerprint_id()
    assert HardwareFingerprint.from_dict(fp1.to_dict()) == fp1

    with pytest.raises(ValueError, match="non-empty string"):
        canonical_ep_name("   ")
    with pytest.raises(ValueError, match="non-empty string"):
        HardwareFingerprint(
            os_name="",
            arch="x86_64",
            cpu_model="cpu",
            ep_name="CPUExecutionProvider",
            ep_version="1.0",
        )
    with pytest.raises(ValueError, match="device_name must be a string"):
        HardwareFingerprint(
            os_name="Linux",
            arch="x86_64",
            cpu_model="cpu",
            ep_name="CPUExecutionProvider",
            ep_version="1.0",
            device_name=123,  # type: ignore[arg-type]
        )

    key_map = TimingCacheKey(
        subgraph_hash="abc123",
        input_shapes={"x": [1, 4]},
        ep_name="CPUExecutionProvider",
        ep_version="1.20.0",
        device_fingerprint=fp1.fingerprint_id(),
    )
    key_seq = TimingCacheKey(
        subgraph_hash="abc123",
        input_shapes=[("x", (1, 4))],
        ep_name="CPUExecutionProvider",
        ep_version="1.20.0",
        device_fingerprint=fp1.fingerprint_id(),
    )
    assert key_map.cache_id() == key_seq.cache_id()
    assert TimingCacheKey.from_dict(key_map.to_dict()) == key_map

    with pytest.raises(ValueError, match="subgraph_hash"):
        TimingCacheKey(
            subgraph_hash="",
            input_shapes={"x": (1, 4)},
            ep_name="CPU",
            ep_version="1.0",
            device_fingerprint="fp",
        )
    with pytest.raises(ValueError, match="Invalid shape dimension"):
        TimingCacheKey(
            subgraph_hash="h",
            input_shapes={"x": (True,)},
            ep_name="CPU",
            ep_version="1.0",
            device_fingerprint="fp",
        )
    with pytest.raises(ValueError, match="length 2 or 3"):
        TimingCacheKey(
            subgraph_hash="h",
            input_shapes=[("x",)],
            ep_name="CPU",
            ep_version="1.0",
            device_fingerprint="fp",
        )


def test_timing_cache_persistence_and_cached_oracle_hits(tmp_path: Path) -> None:
    cache_dir = tmp_path / "timing_cache"
    fp = HardwareFingerprint(
        os_name="Linux",
        arch="x86_64",
        cpu_model="test-cpu",
        ep_name="CPUExecutionProvider",
        ep_version="1.20.0",
        device_name="cpu",
    )
    cand_model = helper.make_model(
        _cand_graph(["Relu"], "r0"),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    feed = {"x": np.zeros((1, 4), dtype=np.float32)}

    oracle1 = _DeterministicCountingOracle()
    cache1 = TimingCache(cache_dir)
    cached1 = CachedRuntimeOracle(oracle1, cache1, fingerprint=fp)

    stats1 = cached1.benchmark(cand_model, feed, warmup_iters=1, timed_iters=5)
    assert oracle1.calls == 1
    assert cached1.misses == 1
    assert cached1.hits == 0
    assert cache1.size() == 1

    # Fresh TimingCache + CachedRuntimeOracle on same disk dir must hit bit-identically.
    oracle2 = _DeterministicCountingOracle()
    cache2 = TimingCache(cache_dir)
    cached2 = CachedRuntimeOracle(oracle2, cache2, fingerprint=fp)
    stats2 = cached2.benchmark(cand_model, feed, warmup_iters=1, timed_iters=5)
    assert oracle2.calls == 0
    assert cached2.hits == 1
    assert cached2.misses == 0
    assert stats2 == stats1

    # Different input shape must miss.
    other_feed = {"x": np.zeros((2, 4), dtype=np.float32)}
    cached2.benchmark(cand_model, other_feed, warmup_iters=1, timed_iters=5)
    assert oracle2.calls == 1
    assert cached2.misses == 1

    # Clear removes entries from memory and disk.
    cache2.clear()
    assert cache2.size() == 0
    assert TimingCache(cache_dir).size() == 0


def test_cross_model_warm_start_prior_transfer(tmp_path: Path) -> None:
    cache_dir = tmp_path / "warm_cache"
    fp_cpu = HardwareFingerprint(
        os_name="Linux",
        arch="x86_64",
        cpu_model="test-cpu",
        ep_name="CPUExecutionProvider",
        ep_version="1.20.0",
        device_name="cpu",
    )
    fp_cuda = HardwareFingerprint(
        os_name="Linux",
        arch="x86_64",
        cpu_model="test-cpu",
        ep_name="CUDAExecutionProvider",
        ep_version="1.20.0",
        device_name="gpu0",
    )

    model_a = _make_ponnx_model(
        group_id="grp_a",
        site_id="site_a",
        candidate_ops=[["Relu"], ["Sigmoid"], ["Tanh"]],
        shape=[1, 4],
    )
    oracle = _DeterministicCountingOracle({"Relu": 1.0, "Tanh": 3.0, "Sigmoid": 8.0})
    res_a = resolve_ponnx(
        model_a,
        backend="cpu",
        budget=5,
        oracle=oracle,
        cache_dir=cache_dir,
        fingerprint=fp_cpu,
    )
    assert res_a.stage2_result.winning_choices == {"grp_a": 0}

    # Model B has different shape, different group_id, and reordered candidates:
    # U2-F-017 forbids cross-shape/op-signature/Jaccard guesses, so exact (subgraph_hash, input_shapes)
    # matching returns 0 matches for mismatched shape [2, 8], while matching [1, 4] succeeds.
    model_b = _make_ponnx_model(
        group_id="grp_b",
        site_id="site_b",
        candidate_ops=[["Sigmoid"], ["Tanh"], ["Relu"]],
        shape=[2, 8],
    )
    cache = TimingCache(cache_dir)
    priors = cache.warm_start_priors(model_b, fp_cpu)
    assert priors.total_matched == 0

    model_exact = _make_ponnx_model(
        group_id="grp_exact",
        site_id="site_exact",
        candidate_ops=[["Sigmoid"], ["Tanh"], ["Relu"]],
        shape=[1, 4],
    )
    # Reordered candidate graphs have different internal node names (c0_0_Sigmoid vs
    # c1_0_Sigmoid), so strict canonical_model_hash matching yields 0 matches.
    exact_priors = cache.warm_start_priors(model_exact, fp_cpu)
    assert exact_priors.total_matched == 0
    assert exact_priors.rankings["grp_exact"] == [0, 1, 2]

    # Exact same candidate subgraphs match all 3 cached entries and preserve the
    # cached latency ranking (Relu=1.0 < Tanh=3.0 < Sigmoid=8.0).
    match_priors = cache.warm_start_priors(model_a, fp_cpu)
    assert match_priors.total_matched == 3
    assert match_priors.rankings["grp_a"] == [0, 2, 1]
    stage1_from_priors = match_priors.to_stage1_result()
    assert stage1_from_priors.winner_choices["grp_a"] == 0

    # Different hardware fingerprint must not receive CPU priors.
    cuda_priors = cache.warm_start_priors(model_b, fp_cuda)
    assert cuda_priors.total_matched == 0

    # End-to-end skip_stage1_with_priors=True runs cleanly on Model B.
    oracle_b = _DeterministicCountingOracle({"Relu": 1.0, "Tanh": 3.0, "Sigmoid": 8.0})
    res_b = resolve_ponnx(
        model_b,
        backend="cpu",
        budget=5,
        oracle=oracle_b,
        cache=cache,
        fingerprint=fp_cpu,
        skip_stage1_with_priors=True,
    )
    assert res_b.stage2_result.winning_choices == {"grp_b": 2}


def test_resolve_ponnx_and_replay_lock_determinism(tmp_path: Path) -> None:
    ponnx_model = _make_ponnx_model(
        group_id="grp_act",
        site_id="site_act",
        candidate_ops=[["Sigmoid"], ["Relu"], ["Tanh"]],
    )
    ponnx_path = tmp_path / "model.ponnx"
    onnx.save(ponnx_model, str(ponnx_path))

    out_onnx = tmp_path / "resolved.onnx"
    out_lock = tmp_path / "resolved.ponnx.lock.json"
    cache_dir = tmp_path / "cache"

    oracle = _DeterministicCountingOracle({"Relu": 1.0, "Tanh": 3.0, "Sigmoid": 6.0})
    res1 = resolve_ponnx(
        ponnx_path,
        backend="cpu",
        budget=6,
        oracle=oracle,
        cache_dir=cache_dir,
        output_path=out_onnx,
        lock_path=out_lock,
    )
    assert res1.stage2_result.winning_choices == {"grp_act": 1}
    assert out_onnx.is_file()
    assert out_lock.is_file()
    onnx.checker.check_model(onnx.load(str(out_onnx)))

    # Second run with same cache_dir hits cache for every Stage-1/Stage-2 evaluation
    # (cache_misses == 0); the 6 live calls are the 3 fresh interleaved acceptance pairs
    # inside Stage-2's monotonicity floor check (U2R2-F-001 unwraps CachedRuntimeOracle).
    oracle_second = _DeterministicCountingOracle({"Relu": 1.0, "Tanh": 3.0, "Sigmoid": 6.0})
    res2 = resolve_ponnx(
        ponnx_path,
        backend="cpu",
        budget=6,
        oracle=oracle_second,
        cache_dir=cache_dir,
    )
    assert oracle_second.calls == 6
    assert res2.cache_hits > 0
    assert res2.cache_misses == 0
    assert res2.lockfile.choices == res1.lockfile.choices

    # Replay lockfile deterministically without any oracle/hardware.
    replay_path_1 = tmp_path / "replayed1.onnx"
    replay_path_2 = tmp_path / "replayed2.onnx"
    m1, rep1 = replay_lock(ponnx_path, out_lock, output_path=replay_path_1)
    m2, _ = replay_lock(ponnx_path, out_lock, output_path=replay_path_2)
    assert rep1.resolved_groups == {"grp_act": 1}
    assert replay_path_1.read_bytes() == replay_path_2.read_bytes()
    assert canonical_model_hash(m1) == canonical_model_hash(m2)

    with pytest.raises(ValueError, match="budget"):
        resolve_ponnx(ponnx_path, budget=0)


def test_cli_resolve_and_replay_lock_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ponnx_model = _make_ponnx_model(
        group_id="grp_cli",
        site_id="site_cli",
        candidate_ops=[["Relu"], ["Sigmoid"]],
    )
    ponnx_path = tmp_path / "cli_model.ponnx"
    onnx.save(ponnx_model, str(ponnx_path))

    out_onnx = tmp_path / "cli_out.onnx"
    out_lock = tmp_path / "cli_out.ponnx.lock.json"
    cache_dir = tmp_path / "cli_cache"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "markat",
            "resolve",
            str(ponnx_path),
            "--backend",
            "cpu",
            "--budget",
            "4",
            "-o",
            str(out_onnx),
            "--lock",
            str(out_lock),
            "--cache-dir",
            str(cache_dir),
        ],
    )
    main()

    assert out_onnx.is_file()
    assert out_lock.is_file()
    lock = read_lockfile(out_lock)
    assert "grp_cli" in lock.choices

    # Verify materialized ONNX runs cleanly in ORT.
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    feed = synthesize_ponnx_input_feed(ponnx_model)
    outputs = sess.run(None, feed)
    assert len(outputs) == 1
    assert outputs[0].shape == (1, 4)

    # Replay mode must NOT instantiate OrtEpOracle.
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("OrtEpOracle must not be constructed in --replay-lock mode")

    monkeypatch.setattr("markat.benchmark.oracle.OrtEpOracle", _fail_if_called)

    replayed_onnx = tmp_path / "cli_replayed.onnx"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "markat",
            "resolve",
            str(ponnx_path),
            "--replay-lock",
            str(out_lock),
            "-o",
            str(replayed_onnx),
        ],
    )
    main()
    assert replayed_onnx.is_file()
    assert replayed_onnx.read_bytes() == out_onnx.read_bytes()


def test_cli_resolve_invalid_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing model path
    monkeypatch.setattr(sys, "argv", ["markat", "resolve"])
    with pytest.raises(SystemExit) as exc_missing:
        main()
    assert exc_missing.value.code == 2

    # Nonexistent .ponnx file
    monkeypatch.setattr(
        sys, "argv", ["markat", "resolve", str(tmp_path / "missing.ponnx")]
    )
    with pytest.raises(SystemExit) as exc_no_file:
        main()
    assert exc_no_file.value.code == 2

    # Nonexistent --replay-lock file
    ponnx_path = tmp_path / "valid.ponnx"
    onnx.save(_make_ponnx_model(), str(ponnx_path))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "markat",
            "resolve",
            str(ponnx_path),
            "--replay-lock",
            str(tmp_path / "missing.lock.json"),
        ],
    )
    with pytest.raises(SystemExit) as exc_no_lock:
        main()
    assert exc_no_lock.value.code == 2

    # Invalid --budget
    monkeypatch.setattr(
        sys,
        "argv",
        ["markat", "resolve", str(ponnx_path), "--budget", "0"],
    )
    with pytest.raises(SystemExit) as exc_budget:
        main()
    assert exc_budget.value.code == 2


def test_extract_input_shapes_variants() -> None:
    model = helper.make_model(
        _cand_graph(["Relu"], "r"),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    arr = np.zeros((1, 4), dtype=np.float32)
    assert extract_input_shapes(model, (arr,)) == (("x", (1, 4), "float32"),)
    assert extract_input_shapes(model, arr) == (("x", (1, 4), "float32"),)
    assert extract_input_shapes(model, None) == (("x", (1, 4), "float32"),)
    assert extract_input_shapes(None, None) == ()

    import torch

    t = torch.zeros((2, 3), dtype=torch.float32)
    assert extract_input_shapes(model, {"x": t}) == (("x", (2, 3), "float32"),)

    # Dynamic/symbolic dimensions in model graph.input
    dyn_in = helper.make_tensor_value_info("dyn_x", TensorProto.FLOAT, ["batch", None])
    dyn_out = helper.make_tensor_value_info("dyn_y", TensorProto.FLOAT, ["batch", 4])
    dyn_graph = helper.make_graph(
        [helper.make_node("Relu", ["dyn_x"], ["dyn_y"], name="dyn_r")],
        "dyn_g",
        [dyn_in],
        [dyn_out],
    )
    dyn_model = helper.make_model(
        dyn_graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)]
    )
    assert extract_input_shapes(dyn_model, None) == (("dyn_x", ("batch", "?"), "float32"),)


def test_cache_edge_cases_and_jaccard_warm_start(tmp_path: Path) -> None:
    # In-memory TimingCache + has() + _entries_dir guard
    mem_cache = TimingCache()
    key = TimingCacheKey(
        subgraph_hash="sub1",
        input_shapes=[("x", (1, 4), "float32")],
        ep_name="CPUExecutionProvider",
        ep_version="1.20.0",
        device_fingerprint="fp1",
    )
    assert not mem_cache.has(key)
    stats = compute_latency_stats([1.0, 1.2], profile_trace_opt=object())
    assert mem_cache.put(key, stats) is None
    assert mem_cache.has(key)

    with pytest.raises(ValueError, match="no cache_dir"):
        _ = mem_cache._entries_dir

    # Jaccard fallback warm-start transfer (partial op overlap, no exact match)
    fp = HardwareFingerprint(
        os_name="Linux",
        arch="x86_64",
        cpu_model="cpu",
        ep_name="CPUExecutionProvider",
        ep_version="1.20.0",
        device_name="cpu",
    )
    disk_cache = TimingCache(tmp_path / "jaccard_cache")
    disk_cache.put(
        TimingCacheKey(
            subgraph_hash="h_relu_sigmoid",
            input_shapes={"x": (1, 4)},
            ep_name=fp.ep_name,
            ep_version=fp.ep_version,
            device_fingerprint=fp.fingerprint_id(),
        ),
        compute_latency_stats([1.5, 1.5]),
        op_signature=("Relu", "Sigmoid"),
    )
    disk_cache.put(
        TimingCacheKey(
            subgraph_hash="h_tanh",
            input_shapes={"x": (1, 4)},
            ep_name=fp.ep_name,
            ep_version=fp.ep_version,
            device_fingerprint=fp.fingerprint_id(),
        ),
        compute_latency_stats([6.0, 6.0]),
        op_signature=("Tanh", "Softmax"),
    )
    model_jaccard = _make_ponnx_model(
        group_id="grp_j",
        site_id="site_j",
        candidate_ops=[["Tanh", "Identity"], ["Relu", "Identity"]],
    )
    # Jaccard / op-type guesses are disallowed (U2-F-017): only exact (subgraph_hash, input_shapes) match.
    priors = disk_cache.warm_start_priors(model_jaccard, fp.fingerprint_id())
    assert priors.total_matched == 0
    assert priors.rankings["grp_j"] == [0, 1]

    # Empty WarmStartPriors -> empty Stage1ScreeningResult
    empty_priors = disk_cache.warm_start_priors(model_jaccard, "unknown_fp")
    assert empty_priors.total_matched == 0
    empty_s1 = empty_priors.to_stage1_result()
    assert empty_s1.winner_choices == {"grp_j": 0}

    # Additional validation branches
    with pytest.raises(ValueError, match="ep_name"):
        TimingCacheKey("h", {"x": (1,)}, "", "1.0", "fp")
    with pytest.raises(ValueError, match="ep_version"):
        TimingCacheKey("h", {"x": (1,)}, "CPU", "", "fp")
    with pytest.raises(ValueError, match="device_fingerprint"):
        TimingCacheKey("h", {"x": (1,)}, "CPU", "1.0", "")
    with pytest.raises(ValueError, match="mapping or sequence"):
        TimingCacheKey("h", "bad", "CPU", "1.0", "fp")
    with pytest.raises(TypeError, match="Expected ModelProto"):
        canonical_model_hash(123)  # type: ignore[arg-type]

    # Non-CPU HardwareFingerprint.detect fallback
    fp_qnn = HardwareFingerprint.detect(ep_name="qnn")
    assert fp_qnn.ep_name == "QNNExecutionProvider"
    assert fp_qnn.device_name == "QNNExecutionProvider"

    # CachedRuntimeOracle auto-detects EP from OrtEpOracle, tuple providers, and plain oracles
    from markat.benchmark import OrtEpOracle
    from markat.resolve.cache import WarmStartPriors

    auto_cached = CachedRuntimeOracle(OrtEpOracle(providers=["cpu"]), mem_cache)
    assert auto_cached.fingerprint.ep_name == "CPUExecutionProvider"
    tuple_cached = CachedRuntimeOracle(
        OrtEpOracle(providers=[("cpu", {"arena_extend_strategy": "kSameAsRequested"})]),
        mem_cache,
    )
    assert tuple_cached.fingerprint.ep_name == "CPUExecutionProvider"
    plain_cached = CachedRuntimeOracle(_DeterministicCountingOracle(), mem_cache)
    assert plain_cached.fingerprint.ep_name == "CPUExecutionProvider"

    # Disk cache: unserializable profile_trace_opt + lazy disk read + empty op_signature + no-match Jaccard
    late_key = TimingCacheKey(
        subgraph_hash="h_late",
        input_shapes={"x": (1, 4)},
        ep_name=fp.ep_name,
        ep_version=fp.ep_version,
        device_fingerprint=fp.fingerprint_id(),
    )
    disk_reader = TimingCache(tmp_path / "jaccard_cache")
    disk_cache.put(
        late_key,
        compute_latency_stats([2.0, 2.2], profile_trace_opt=object()),
        op_signature=(),
    )
    loaded_late = disk_reader.get(late_key)
    assert loaded_late is not None
    assert loaded_late.profile_trace_opt is None

    no_match_model = _make_ponnx_model(
        group_id="grp_nomatch",
        site_id="site_nomatch",
        candidate_ops=[["Sqrt"]],
    )
    no_match_priors = disk_cache.warm_start_priors(no_match_model, fp.fingerprint_id())
    assert no_match_priors.total_matched == 0

    truly_empty = WarmStartPriors(
        rankings={"g": []},
        predicted_latency_ms={},
        matched_groups={},
        total_matched=0,
    ).to_stage1_result()
    assert truly_empty.winner_choices == {}


def test_cli_resolve_default_output_and_replay_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ponnx_model = _make_ponnx_model(
        group_id="grp_def",
        site_id="site_def",
        candidate_ops=[["Relu"], ["Sigmoid"]],
    )
    # Test default output naming when input ends with .onnx
    onnx_named_ponnx = tmp_path / "model.onnx"
    onnx.save(ponnx_model, str(onnx_named_ponnx))

    monkeypatch.setattr(
        sys,
        "argv",
        ["markat", "resolve", str(onnx_named_ponnx), "--budget", "3"],
    )
    main()

    expected_out = tmp_path / "model.resolved.onnx"
    expected_lock = tmp_path / "model.resolved.ponnx.lock.json"
    assert expected_out.is_file()
    assert expected_lock.is_file()

    # replay_lock without output_path returns (ModelProto, report)
    m_replayed, rep = replay_lock(onnx_named_ponnx, expected_lock)
    assert rep.resolved_groups == {"grp_def": read_lockfile(expected_lock).choices["grp_def"]}
    assert len(m_replayed.graph.node) >= 1

    # synthesize_ponnx_input_feed rejects unsupported elem_type
    bad_in = helper.make_tensor_value_info("bad", TensorProto.STRING, [1])
    bad_out = helper.make_tensor_value_info("out", TensorProto.STRING, [1])
    bad_g = helper.make_graph([], "bad_g", [bad_in], [bad_out])
    bad_m = helper.make_model(
        bad_g, ir_version=10, opset_imports=[helper.make_opsetid("", 17)]
    )
    with pytest.raises(ValueError, match="unsupported ONNX elem_type"):
        synthesize_ponnx_input_feed(bad_m)


def test_cache_symbolic_dims_jaccard_tie_and_edge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    # Symbolic dimension normalization & invalid entry sequence
    sym_key = TimingCacheKey(
        subgraph_hash="sym1",
        input_shapes={"x": ("batch", 4)},
        ep_name="CPUExecutionProvider",
        ep_version="1.20.0",
        device_fingerprint="fp_sym",
    )
    assert sym_key.to_dict()["input_shapes"] == [["x", ["batch", 4]]]
    bad_shapes: Any = ["not_a_pair"]
    with pytest.raises(ValueError, match="Invalid input_shapes entry"):
        TimingCacheKey("h", bad_shapes, "CPU", "1.0", "fp")

    # canonical_model_hash from Path on disk
    m = helper.make_model(
        _cand_graph(["Relu"], "disk"),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    m_path = tmp_path / "disk_model.onnx"
    onnx.save(m, str(m_path))
    assert canonical_model_hash(m_path) == canonical_model_hash(m)

    # extract_input_shapes fallback for Python list/sequence values
    assert extract_input_shapes(None, {"x": [[1.0, 2.0]]}) == (("x", (1, 2), "float64"),)

    # HardwareFingerprint.detect with CUDA available and explicit device_name
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: "MockGPU-0")
    fp_cuda = HardwareFingerprint.detect(ep_name="cuda")
    assert fp_cuda.device_name == "MockGPU-0"

    fp_custom = HardwareFingerprint.detect(ep_name="cpu", device_name="custom_cpu")
    assert fp_custom.device_name == "custom_cpu"

    # In-memory TimingCache.clear()
    mem_cache = TimingCache()
    mem_cache.put(sym_key, compute_latency_stats([1.0, 1.0]))
    assert mem_cache.size() == 1
    mem_cache.clear()
    assert mem_cache.size() == 0

    # Empty candidate op_signature + Jaccard tie averaging
    cache = TimingCache(tmp_path / "tie_cache")
    cache.put(
        TimingCacheKey("h1", {"x": (1, 4)}, fp_custom.ep_name, fp_custom.ep_version, fp_custom.fingerprint_id()),
        compute_latency_stats([2.0, 2.0]),
        op_signature=("Relu", "Sigmoid"),
    )
    cache.put(
        TimingCacheKey("h2", {"x": (1, 4)}, fp_custom.ep_name, fp_custom.ep_version, fp_custom.fingerprint_id()),
        compute_latency_stats([6.0, 6.0]),
        op_signature=("Relu", "Softmax"),
    )
    tie_model = _make_ponnx_model(
        group_id="grp_tie",
        site_id="site_tie",
        candidate_ops=[["Relu", "Identity"], []],
    )
    # Jaccard ties are never fabricated into warm-start priors (U2-F-017).
    priors = cache.warm_start_priors(tie_model, fp_custom)
    assert priors.predicted_latency_ms["grp_tie"][0] == float("inf")
    assert priors.predicted_latency_ms["grp_tie"][1] == float("inf")


def test_resolve_matrix_presets_uniformly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from markat.benchmark import JaxXlaOracle, MockRuntimeOracle
    from markat.cli import main as cli_main
    from markat.resolve import RegimeSpec, resolve_regimes

    ponnx_model = _make_ponnx_model()
    ponnx_path = tmp_path / "preset_model.ponnx"
    onnx.save(ponnx_model, ponnx_path)

    # 1. Real CPU MLAS preset through resolve_ponnx and resolve_regimes
    res_mlas = resolve_ponnx(
        ponnx_path,
        backend="cpu_mlas",
        budget=4,
        cache_dir=tmp_path / "cache_mlas",
        initial_iters=1,
        max_iters=2,
        warmup_iters=1,
    )
    assert res_mlas.fingerprint.ep_name == "CPUExecutionProvider"

    regimes = [RegimeSpec(name="bs1", input_shapes={"model_in": [1, 4]})]
    manifest = resolve_regimes(
        ponnx_path,
        regimes,
        output_dir=tmp_path / "regimes_mlas",
        backend="cpu_mlas",
        budget=4,
        initial_iters=1,
        max_iters=2,
        warmup_iters=1,
    )
    assert len(manifest.regimes) == 1

    # 2. tpu_xla preset routed through create_oracle in resolve_ponnx & CLI
    created_backends: list[str] = []

    def _fake_create_oracle(backend: str, **_kwargs: Any) -> Any:
        created_backends.append(backend)

        class _FakeTpuOracle:
            ep_name = "JaxXlaExecutionProvider"

            def benchmark(self, *_args: Any, **_kw: Any) -> Any:
                from markat.benchmark.oracle import compute_latency_stats

                return compute_latency_stats([1.0, 1.0, 1.0])

            def run_outputs(self, model_path_or_proto: Any, input_feed: Any) -> list[Any]:
                import numpy as np
                import onnxruntime as ort

                src = (
                    model_path_or_proto.SerializeToString()
                    if hasattr(model_path_or_proto, "SerializeToString")
                    else str(model_path_or_proto)
                )
                sess = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
                return [np.asarray(o) for o in sess.run(None, input_feed)]

        return _FakeTpuOracle()

    monkeypatch.setattr("markat.resolve.pipeline.create_oracle", _fake_create_oracle)
    out_onnx = tmp_path / "tpu_out.onnx"
    monkeypatch.setattr(
        "sys.argv",
        [
            "markat",
            "resolve",
            str(ponnx_path),
            "--backend",
            "tpu_xla",
            "--budget",
            "4",
            "--output",
            str(out_onnx),
            "--cache-dir",
            str(tmp_path / "cache_tpu"),
        ],
    )
    cli_main()
    assert created_backends == ["tpu_xla"]
    assert out_onnx.exists()
    lock_data = json.loads(out_onnx.with_suffix(".ponnx.lock.json").read_text(encoding="utf-8"))
    assert lock_data["metadata"]["ep_name"] == "JaxXlaExecutionProvider"
    assert isinstance(JaxXlaOracle(), object)


