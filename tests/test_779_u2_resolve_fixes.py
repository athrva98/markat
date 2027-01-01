# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Issue #779 U2 (resolve, oracle, cache, legality, TRT, gates)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types
from typing import Any
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest
import torch

from markat.backends.probe import EpProbeResult
from markat.backends.profiles import TargetBackendProfile
from markat.benchmark.oracle import (
    JaxXlaOracle,
    LatencyStats,
    OrtEpOracle,
    RemoteHilOracle,
    TrtexecOracle,
    _lower_unsupported_ops_for_jaxort,
    compute_latency_stats,
    create_oracle,
)
from markat.benchmark.runner import _artifact_bytes, benchmark_onnx_artifact
from markat.ponnx import PONNX_DOMAIN, PONNX_OPSET_VERSION, make_choice_site_node
from markat.resolve.cache import (
    CachedRuntimeOracle,
    HardwareFingerprint,
    TimingCache,
    TimingCacheKey,
)
from markat.resolve.legality import (
    _infer_tensor_elem_types,
    filter_candidates_for_backend,
)
from markat.resolve.pipeline import (
    resolve_ponnx,
    synthesize_ponnx_input_feed,
)
from markat.resolve.regimes import RegimeSpec, resolve_regimes
from markat.resolve.screener import (
    Stage1ScreeningResult,
    _standard_opset_imports,
    _to_tensor_proto,
)
from markat.resolve.stage2 import (
    _outputs_pass_parity_gate,
    _paired_interleaved_accept,
    _resolve_oracle_providers,
    _unwrap_inner_oracle,
    resolve_whole_graph,
)
from markat.resolve.trt import (
    _TRT_UNSUPPORTED_OR_FALLBACK_OPS,
    extract_trt_boundary_seeds,
    prune_trt_candidates,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_relu_model(name: str = "m", opset: int = 18) -> onnx.ModelProto:
    g = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        name,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    return helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", opset)])


def _make_simple_ponnx() -> onnx.ModelProto:
    c0 = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"], name="c0_relu")],
        "c0",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    c1 = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"], name="c1_id")],
        "c1",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    site = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[c0, c1],
        candidate_meta=[
            {"precision": "fp32", "precision_source": "baseline"},
            {"precision": "int8_static_qdq"},
        ],
        inputs=["x"],
        outputs=["y"],
    )
    g = helper.make_graph(
        [site],
        "p",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    return helper.make_model(
        g,
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 19),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )


def test_u2_f001_paired_interleaved_rejects_drifted_candidate() -> None:
    """Upward sequential drift + CachedRuntimeOracle must not let a slower candidate win."""

    class _DriftOracle:
        def __init__(self) -> None:
            self.call = 0
            self.seen_warmups: list[int] = []

        def benchmark(
            self,
            model_path_or_proto: Any,
            input_feed: Any,
            warmup_iters: int = 0,
            timed_iters: int = 1,
            enable_profiling: bool = False,
        ) -> LatencyStats:
            self.call += 1
            self.seen_warmups.append(warmup_iters)
            # Strong monotonic drift (+5 ms per call) PLUS candidate is 0.5 ms slower than base.
            drift = 5.0 * self.call
            m = model_path_or_proto
            ops = [n.op_type for n in m.graph.node]
            base_lat = 10.0 if "Relu" in ops else 10.5
            lat = base_lat + drift
            return compute_latency_stats([lat] * max(1, timed_iters))

    base_m = _tiny_relu_model()
    cand_m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "cand",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    raw = _DriftOracle()
    cached = CachedRuntimeOracle(raw, TimingCache())
    accepted, base_s, cand_s = _paired_interleaved_accept(
        cached,
        base_m,
        cand_m,
        {"x": np.ones((1, 4), dtype=np.float32)},
        pairs=4,
        warmup_iters=2,
        timed_iters=2,
    )
    assert accepted is False
    # Must unwrap CachedRuntimeOracle and call live oracle fresh for every pair (4 * 2 = 8).
    assert raw.call == 8
    assert cached.hits == 0
    assert raw.seen_warmups == [2] * 8
    assert base_s.p50_ms < cand_s.p50_ms


def test_u2_f002_unwrap_and_fail_closed_oracle_providers() -> None:
    class _Inner:
        ep_name = "CUDAExecutionProvider"

    class _W1:
        def __init__(self, o: Any) -> None:
            self.oracle = o

    class _W2:
        def __init__(self, o: Any) -> None:
            self._oracle = o

    inner = _Inner()
    nested = _W2(_W1(_W2(inner)))
    assert _unwrap_inner_oracle(nested) is inner
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        _resolve_oracle_providers(nested)


def test_u2_f003_parity_gate_nonfinite_and_nonfloat_checks() -> None:
    f_ok = np.array([1.0, 2.0], dtype=np.float32)
    f_nan = np.array([1.0, np.nan], dtype=np.float32)
    i_ok = np.array([1, 2], dtype=np.int64)
    i_bad = np.array([1, 3], dtype=np.int64)
    b_ok = np.array([True, False], dtype=np.bool_)

    assert _outputs_pass_parity_gate([f_nan], [f_ok], check_finite=True, min_cosine=0.9) is False
    assert _outputs_pass_parity_gate([f_ok], [f_nan], check_finite=True, min_cosine=0.9) is False
    assert _outputs_pass_parity_gate([f_ok], [i_ok], check_finite=True) is False
    assert _outputs_pass_parity_gate([i_ok], [i_ok], check_finite=True) is True
    assert _outputs_pass_parity_gate([i_ok], [i_bad], check_finite=True) is False
    assert _outputs_pass_parity_gate([b_ok], [i_ok], check_finite=True) is False
    assert _outputs_pass_parity_gate([b_ok], [b_ok], check_finite=True) is True


def test_u2_f004_cache_keys_atomic_corrupt_and_external_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    k1 = TimingCacheKey(
        "h", {"x": (1, 4)}, "CUDAExecutionProvider", "1.0", "dev",
        provider_options={"device_id": "0"}, warmup_iters=1, timed_iters=5, enable_profiling=False,
    )
    k2 = TimingCacheKey(
        "h", {"x": (1, 4)}, "CUDAExecutionProvider", "1.0", "dev",
        provider_options={"device_id": "1"}, warmup_iters=1, timed_iters=5, enable_profiling=False,
    )
    k3 = TimingCacheKey(
        "h", {"x": (1, 4)}, "CUDAExecutionProvider", "1.0", "dev",
        provider_options={"device_id": "0"}, warmup_iters=2, timed_iters=5, enable_profiling=False,
    )
    k4 = TimingCacheKey(
        "h", {"x": (1, 4)}, "CUDAExecutionProvider", "1.0", "dev",
        provider_options={"device_id": "0"}, warmup_iters=1, timed_iters=5, enable_profiling=True,
    )
    assert len({k1.cache_id(), k2.cache_id(), k3.cache_id(), k4.cache_id()}) == 4
    assert TimingCacheKey.from_dict(k1.to_dict()) == k1

    # Corrupt JSON entry emits warning and does not crash loader.
    cache_dir = tmp_path / "cache"
    entries = cache_dir / "entries"
    entries.mkdir(parents=True)
    (entries / "corrupt.json").write_text("{truncated", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="Skipping corrupt timing cache entry"):
        cache = TimingCache(cache_dir)
    cache.put(k1, compute_latency_stats([1.0, 1.0]))
    assert not list(entries.glob("*.tmp"))

    # TPU device kind distinguishes v5e1 vs v6e1.
    def _fake_jax_with_kind(kind: str) -> Any:
        return types.SimpleNamespace(
            devices=lambda _backend: [types.SimpleNamespace(device_kind=kind, platform="tpu")]
        )

    monkeypatch.setitem(sys.modules, "jax", _fake_jax_with_kind("TPU v5 lite"))
    fp_v5 = HardwareFingerprint.detect(ep_name="tpu_xla")
    monkeypatch.setitem(sys.modules, "jax", _fake_jax_with_kind("TPU v6 lite"))
    fp_v6 = HardwareFingerprint.detect(ep_name="tpu_xla")
    assert fp_v5.fingerprint_id() != fp_v6.fingerprint_id()

    # External-data ModelProto without base_dir bypasses cache.
    ext_model = _tiny_relu_model()
    init = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "w")
    init.ClearField("raw_data")
    init.ClearField("float_data")
    init.data_location = TensorProto.EXTERNAL
    init.external_data.add(key="location", value="w.bin")
    ext_model.graph.initializer.append(init)
    calls = {"n": 0}

    class _CountingOracle:
        def benchmark(self, *_args: Any, **_kwargs: Any) -> LatencyStats:
            calls["n"] += 1
            return compute_latency_stats([1.0])

    cached = CachedRuntimeOracle(_CountingOracle(), TimingCache())
    cached.benchmark(ext_model, {"x": np.ones((1, 4), dtype=np.float32)}, warmup_iters=0, timed_iters=1)
    cached.benchmark(ext_model, {"x": np.ones((1, 4), dtype=np.float32)}, warmup_iters=0, timed_iters=1)
    assert calls["n"] == 2
    assert cached.hits == 0


def test_u2_f007_and_f018_ort_oracle_options_and_mixed_providers() -> None:
    import onnxruntime as ort

    with pytest.raises(ValueError, match="Mixed CPU-first"):
        OrtEpOracle(["CPUExecutionProvider", "CUDAExecutionProvider"])

    so = ort.SessionOptions()
    so.enable_profiling = False
    oracle = OrtEpOracle(["CPUExecutionProvider"], session_options=so)
    stats = oracle.benchmark(
        _tiny_relu_model(),
        {"x": np.ones((1, 4), dtype=np.float32)},
        warmup_iters=0,
        timed_iters=1,
        enable_profiling=True,
    )
    assert so.enable_profiling is False
    assert isinstance(stats.profile_trace_opt, list)

    # TrtexecOracle & RemoteHilOracle reject external-data ModelProto directly.
    ext_model = _tiny_relu_model()
    ext_t = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "w")
    ext_t.ClearField("raw_data")
    ext_t.ClearField("float_data")
    ext_t.data_location = TensorProto.EXTERNAL
    ext_t.external_data.add(key="location", value="sidecar.bin")
    ext_model.graph.initializer.append(ext_t)
    with pytest.raises(ValueError, match="external data"):
        TrtexecOracle(runner=lambda *a, **k: subprocess.CompletedProcess([], 0, "", "")).benchmark(
            ext_model, None
        )
    with pytest.raises(ValueError, match="external data"):
        RemoteHilOracle(transport=lambda req: compute_latency_stats([1.0])).benchmark(
            ext_model, None
        )


def test_u2_f008_jax_oracle_aliases_config_restore_and_dtype_lowering() -> None:
    for alias in ("jax", "xla", "jax_xla"):
        with pytest.raises(ValueError, match="Ambiguous JAX/XLA"):
            create_oracle(alias)

    ln_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("LayerNormalization", ["x", "s", "b"], ["y"], axis=-1, epsilon=1e-5)],
            "ln_f16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 4])],
            initializer=[
                numpy_helper.from_array(np.ones(4, dtype=np.float16), "s"),
                numpy_helper.from_array(np.zeros(4, dtype=np.float16), "b"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    lowered = _lower_unsupported_ops_for_jaxort(ln_model)
    eps_init = next(i for i in lowered.graph.initializer if i.name.endswith("_eps"))
    assert eps_init.data_type == TensorProto.FLOAT16

    class _Cfg:
        def __init__(self) -> None:
            self.jaxort_only_allow_initializers_as_static_args = True

        def update(self, k: str, v: Any) -> None:
            setattr(self, k, v)

    cfg = _Cfg()
    conv_mod = types.SimpleNamespace(
        config=cfg,
        call_onnx_model=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    oracle = JaxXlaOracle(backend=None, converter="jaxonnxruntime", converter_module=conv_mod)
    with pytest.raises(RuntimeError, match="boom"):
        oracle._lower_onnx_to_jax(_tiny_relu_model(), "jaxonnxruntime", conv_mod, [])
    assert cfg.jaxort_only_allow_initializers_as_static_args is True


def test_u2_f012_legality_opset_symmetry_qoperator_and_probe_inactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prof = TargetBackendProfile.mlas_cpu()
    old_ops_model = _tiny_relu_model(opset=22)
    ponnx = _make_simple_ponnx()
    allowed, rep = filter_candidates_for_backend(
        ponnx, {"g0": [_tiny_relu_model(), old_ops_model]}, "cpu", target_profile=prof
    )
    assert allowed["g0"] == [0]
    assert "opset_version" in rep["rejected_reasons"]["g0"][1]

    q_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("QuantizeLinear", ["x", "s"], ["xq"])],
            "q",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("xq", TensorProto.UINT8, [1, 4])],
            initializer=[numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    assert _infer_tensor_elem_types(q_model)["xq"] == TensorProto.UINT8

    monkeypatch.setattr(
        "markat.resolve.legality.probe_ep_capabilities",
        lambda ep_name, **_kw: EpProbeResult(ep_name=ep_name, active=False),
    )
    with pytest.raises(RuntimeError, match="is not active"):
        filter_candidates_for_backend(
            ponnx, {"g0": [_tiny_relu_model()]}, "cpu", probe_ep=True
        )


def test_u2_f013_trt_expanded_ops_and_int8_seed() -> None:
    for op in ("QLinearAdd", "QLinearSigmoid", "QLinearGlobalAveragePool", "Scan", "Loop", "ConvInteger"):
        assert op in _TRT_UNSUPPORTED_OR_FALLBACK_OPS
    ponnx = _make_simple_ponnx()
    c0 = _tiny_relu_model()
    c1 = _tiny_relu_model()
    seeds = extract_trt_boundary_seeds(ponnx, {"g0": [c0, c1]})
    assert {"g0": 1} in seeds
    allowed, _ = prune_trt_candidates({"g0": [c0, c1, _tiny_relu_model()]}, max_candidates_per_group=2)
    assert len(allowed["g0"]) == 2


def test_u2_f015_and_f019_and_f020_pipeline_runner_screener() -> None:
    m = _tiny_relu_model()
    feed = synthesize_ponnx_input_feed(m, seed=7)
    assert not np.all(feed["x"] == 0.0)
    raw = m.SerializeToString()
    assert _artifact_bytes(raw, raw) == len(raw)
    assert _artifact_bytes(bytearray(raw), raw) == len(raw)
    with pytest.raises(RuntimeError, match="is not active first"):
        benchmark_onnx_artifact(
            m,
            feed,
            providers=("NonExistentEP", "CPUExecutionProvider"),
            warmup=0,
            iters=1,
        )
    empty_proto = onnx.ModelProto()
    empty_proto.graph.CopyFrom(helper.make_graph([], "e", [], []))
    assert _standard_opset_imports(empty_proto)[0].version == 19
    t_proto = _to_tensor_proto("w", torch.ones((2, 2), dtype=torch.bfloat16))
    assert t_proto.data_type == TensorProto.BFLOAT16

    class _CudaStub:
        ep_name = "CUDAExecutionProvider"

        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            return compute_latency_stats([1.0])

    with pytest.raises(ValueError, match="does not match requested backend EP"):
        resolve_ponnx(_make_simple_ponnx(), backend="cpu", oracle=_CudaStub())


def test_u2_f009_f010_and_u4_release_registry_gate_fixes(tmp_path: Path) -> None:
    gate = _load_script_module("reg_gate_u2", "scripts/release_registry_gate.py")
    assert "G4" in gate.VALID_COLAB_GPUS and "H100" in gate.VALID_COLAB_GPUS
    assert gate._parse_args([]).out is None

    # Per-output parity catches collapsed head even if first head dominates flat norm.
    big_ok = np.ones(1000, dtype=np.float32)
    small_ref = np.ones(4, dtype=np.float32)
    small_bad = -np.ones(4, dtype=np.float32)
    sqnr, cos, finite = gate._compute_parity([big_ok, small_ref], [big_ok, small_bad])
    assert finite is True
    assert cos < 0.0
    assert sqnr < 0.0
    assert gate._compute_parity([np.array([1], dtype=np.int64)], [np.array([2], dtype=np.int64)])[2] is False
    assert gate._compute_parity([big_ok], [np.array([1], dtype=np.int64)])[2] is False

    # Reject unknown model, hybrid CPU EP, non-40-hex SHA, mismatched speedup, out-of-range cos.
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: ma\n"
        "    repo: org/ma\n"
        "    domain: vision\n"
        "    loader: timm\n"
        "    input_shape: [1, 3, 224, 224]\n"
        "    min_sqnr_db: 30.0\n"
        "    min_cosine: 0.99\n"
        "    required_backends: [cuda]\n"
        "    colab_gpu: T4\n"
        "    notes: test\n",
        encoding="utf-8",
    )

    def _base_proof() -> dict[str, Any]:
        return {
            "schema": gate.PROOF_SCHEMA,
            "markat_version": "1.2.0",
            "git_sha": "a" * 40,
            "manifest_sha256": gate.manifest_sha256(manifest_path),
            "results": [
                {
                    "model": "ma",
                    "backend": "cuda",
                    "status": "ok",
                    "emulated": False,
                    "fallback_to_cpu": False,
                    "eps_active": ["CUDAExecutionProvider"],
                    "baseline_p50_ms": 10.0,
                    "resolved_p50_ms": 5.0,
                    "speedup": 2.0,
                    "sqnr_db": 40.0,
                    "cos": 0.999,
                    "finite": True,
                }
            ],
        }

    # U2R2-F-002: real ORT appends CPUExecutionProvider after non-CPU primary EP.
    p = _base_proof()
    p["results"][0]["eps_active"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    p = _base_proof()
    p["results"][0]["eps_active"] = ["CPUExecutionProvider", "CUDAExecutionProvider"]
    with pytest.raises(gate.ReleaseProofValidationError, match="missing required native EP"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    p = _base_proof()
    p["git_sha"] = "unknown"
    with pytest.raises(gate.ReleaseProofValidationError, match="40-character hex SHA"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    p = _base_proof()
    p["results"][0]["cos"] = 1.5
    with pytest.raises(gate.ReleaseProofValidationError, match="cos must be a finite number"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    p = _base_proof()
    p["results"].append({**p["results"][0], "model": "ghost_model"})
    with pytest.raises(gate.ReleaseProofValidationError, match="not listed in manifest"):
        gate.verify_release_registry_proof(p, manifest_path=manifest_path)

    # render_docs fails closed when docs file or markers are missing.
    proof_path = tmp_path / "proof.json"
    proof_path.write_text(json.dumps(_base_proof()), encoding="utf-8")
    with pytest.raises(gate.ReleaseProofValidationError, match="not found"):
        gate.render_docs(proof_path, manifest_path=manifest_path, docs_path=tmp_path / "missing.md")
    no_markers = tmp_path / "nomarkers.md"
    no_markers.write_text("# empty\n", encoding="utf-8")
    with pytest.raises(gate.ReleaseProofValidationError, match="missing valid"):
        gate.render_docs(proof_path, manifest_path=manifest_path, docs_path=no_markers)

    # Colab runner script checks Rust, builds maturin, asserts extension, exports before local.
    script = gate._render_colab_runner_script(
        "gpu",
        ["python", "scripts/release_registry_gate.py", "--mode", "local"],
        export_cmd=["python", "scripts/release_registry_gate.py", "--mode", "export"],
    )
    assert "rustup.rs" in script
    assert "maturin" in script
    assert "from markat.egraph._rs_bridge import rust_extension_available" in script
    assert "timm" in script and "transformers" in script
    assert script.index("'export'") < script.index("'local'")


def test_u2_f011_hw_speedup_gate_mock_strict_and_colab_stop_preserves_error(
    tmp_path: Path,
) -> None:
    hw = _load_script_module("hw_gate_u2", "scripts/hw_speedup_gate.py")

    def _runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["colab", "exec"]:
            return subprocess.CompletedProcess(cmd, 2, "", "exec boom")
        if cmd[:2] == ["colab", "stop"]:
            return subprocess.CompletedProcess(cmd, 3, "", "stop boom")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    with pytest.raises(RuntimeError, match="Colab exec command failed"):
        hw.dispatch_colab(
            gpu="T4",
            tpu=None,
            backends=["gpu_cuda"],
            models=["av_trajectory"],
            local_json=tmp_path / "j.json",
            local_md=tmp_path / "m.md",
            runner=_runner,
        )

    assert hw._compute_output_parity(
        [np.ones(100, dtype=np.float32), np.array([1.0], dtype=np.float32)],
        [np.ones(100, dtype=np.float32), np.array([np.nan], dtype=np.float32)],
    )[2] is False


def test_u2_f006_regimes_rejects_fallback_to_cpu_and_records_real_fingerprint(
    tmp_path: Path,
) -> None:
    ponnx = _make_simple_ponnx()
    regime = RegimeSpec("s1", {"x": (1, 4)})
    with pytest.raises(ValueError, match="fallback_to_cpu=True is forbidden"):
        resolve_regimes(ponnx, [regime], output_dir=tmp_path / "r", fallback_to_cpu=True)

    class _CpuOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            return compute_latency_stats([1.0, 1.0])

    manifest = resolve_regimes(
        ponnx, [regime], oracle=_CpuOracle(), output_dir=tmp_path / "r_ok", budget=2
    )
    fp = manifest.get_regime("s1").hardware_fingerprint
    assert fp is not None and len(fp) == 64


def test_u2_f009_cmd_export_and_local_and_loader_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = _load_script_module("reg_gate_u2_exec", "scripts/release_registry_gate.py")
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: dummy_timm\n"
        "    repo: timm/dummy\n"
        "    domain: vision\n"
        "    loader: timm\n"
        "    input_shape: [1, 3, 8, 8]\n"
        "    min_sqnr_db: 35.0\n"
        "    min_cosine: 0.999\n"
        "    required_backends: [cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: test\n",
        encoding="utf-8",
    )

    class _TinyMod(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x)

    fake_timm = types.SimpleNamespace(create_model=lambda *_a, **_k: _TinyMod())
    monkeypatch.setitem(sys.modules, "timm", fake_timm)
    m, ins = gate._load_real_model_and_inputs(
        {"key": "dummy_timm", "repo": "timm/dummy", "loader": "timm", "input_shape": [1, 3, 8, 8]}
    )
    assert isinstance(m, torch.nn.Module)
    assert ins[0].shape == (1, 3, 8, 8)

    ponnx_dir = tmp_path / "ponnx"
    rc_exp = gate._cmd_export(
        gate._parse_args(
            ["--mode", "export", "--manifest", str(manifest_path), "--out-dir", str(ponnx_dir)]
        )
    )
    assert rc_exp == 0
    assert (ponnx_dir / "dummy_timm.ponnx").is_file()
    assert (ponnx_dir / "dummy_timm_feed.npz").is_file()

    # _cmd_local writes non-ok status and returns 1 when a non-baseline winner regresses (< 1.00x).
    import onnx
    from markat.ponnx import materialize_onnx

    pm_u2 = onnx.load(str(ponnx_dir / "dummy_timm.ponnx"), load_external_data=False)
    base_c_u2 = gate._collect_base_choices(pm_u2)
    win_m_u2, _ = materialize_onnx(pm_u2, base_c_u2, base_dir=ponnx_dir)
    out_json = tmp_path / "shard.json"
    fake_res_u2 = types.SimpleNamespace(
        winning_model=win_m_u2,
        stage2_result=types.SimpleNamespace(
            winning_choices={"non_baseline_group": 1},
            winning_site_overrides={},
            fell_back_to_baseline=False,
        ),
    )
    with patch("markat.resolve.resolve_ponnx", return_value=fake_res_u2), patch.object(
        gate, "_paired_interleaved_p50", return_value=(5.0, 10.0)
    ):
        rc_local = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode",
                    "local",
                    "--manifest",
                    str(manifest_path),
                    "--ponnx-dir",
                    str(ponnx_dir),
                    "--backends",
                    "cpu",
                    "--out",
                    str(out_json),
                ]
            )
        )
    assert rc_local == 1
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["results"][0]["status"] == "failed"
    assert doc["results"][0]["speedup"] == pytest.approx(0.5)


def test_u2r2_paired_interleaved_p50_unmocked_and_ep_tail() -> None:
    """Direct unmocked test for _paired_interleaved_p50 (unwrap + full warmup) and ORT EP tail."""
    gate = _load_script_module("reg_gate_u2r2_p50", "scripts/release_registry_gate.py")

    # U2R2-F-002: real ORT appends CPUExecutionProvider on non-CPU sessions.
    assert gate._ep_matches_backend("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]) is True
    assert gate._ep_matches_backend("cuda", ["CPUExecutionProvider", "CUDAExecutionProvider"]) is False
    assert gate._ep_matches_backend("trt", ["TensorrtExecutionProvider", "CPUExecutionProvider"]) is True
    assert gate._ep_matches_backend("tpu", ["TPU:0"]) is True
    assert gate._ep_matches_backend("tpu", ["TPU:0", "CPUExecutionProvider"]) is False
    assert gate._ep_matches_backend("cpu", []) is False

    class _CountingOracle:
        def __init__(self) -> None:
            self.calls = 0
            self.warmups: list[int] = []

        def benchmark(
            self,
            src: Any,
            feed: Any,
            warmup_iters: int = 0,
            timed_iters: int = 1,
            enable_profiling: bool = False,
        ) -> LatencyStats:
            self.calls += 1
            self.warmups.append(warmup_iters)
            lat = 10.0 if src == "base" else 4.0
            return compute_latency_stats([lat + 0.01 * self.calls] * timed_iters)

    raw = _CountingOracle()

    class _Wrapper:
        def __init__(self, inner: Any) -> None:
            self.oracle = inner

    base_p50, win_p50 = gate._paired_interleaved_p50(
        _Wrapper(raw), "base", "win", {"x": np.ones((1, 4), dtype=np.float32)}, pairs=3, warmup_iters=2, timed_iters=2
    )
    assert raw.calls == 6
    assert raw.warmups == [2] * 6
    assert base_p50 > win_p50
    assert base_p50 == pytest.approx(10.035, abs=0.05)
    assert win_p50 == pytest.approx(4.035, abs=0.05)


def test_u2r2_resolve_oracle_providers_fails_closed_for_trtexec_and_hil() -> None:
    with pytest.raises(RuntimeError, match="TrtexecOracle"):
        _resolve_oracle_providers(TrtexecOracle())
    with pytest.raises(RuntimeError, match="RemoteHilOracle"):
        _resolve_oracle_providers(RemoteHilOracle(transport=lambda req: compute_latency_stats([1.0])))

    class _UnknownOracle:
        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            return compute_latency_stats([1.0])

    with pytest.raises(RuntimeError, match="UnknownOracle"):
        _resolve_oracle_providers(_UnknownOracle())


def test_u2r2_hw_speedup_gate_strict_validation_and_paired_warmup() -> None:
    hw = _load_script_module("hw_gate_u2r2", "scripts/hw_speedup_gate.py")

    def _base_payload() -> dict[str, Any]:
        bs = compute_latency_stats([10.0, 10.1, 9.9])
        ls = compute_latency_stats([12.0, 12.1, 11.9])
        rs = compute_latency_stats([7.0, 7.1, 6.9])
        from markat.benchmark.oracle import compare_latencies

        vb = compare_latencies(bs, rs, bootstrap_resamples=50, seed=0)
        vl = compare_latencies(ls, rs, bootstrap_resamples=50, seed=0)
        row = {
            "model": "av_trajectory",
            "family": "av_trajectory",
            "backend": "cpu_mlas",
            "ep_name": "CPUExecutionProvider",
            "baseline": hw._stats_to_dict(bs),
            "legacy_aot": hw._stats_to_dict(ls),
            "resolved": hw._stats_to_dict(rs),
            "vs_baseline": hw._comparison_to_dict(vb),
            "vs_legacy_aot": hw._comparison_to_dict(vl),
            "sqnr_db": 40.0,
            "cos": 0.999,
            "finite": True,
            "parity_ok": True,
            "regressed_vs_baseline": False,
            "fell_back_to_baseline": False,
        }
        return hw.build_proof_payload(
            [row], backends=["cpu_mlas"], models=["av_trajectory"], git_sha="a" * 40
        )

    hw.validate_proof_payload(_base_payload(), expected_sha="A" * 40, strict=True)

    for bad_mode in (None, "mock", "MOCK", "unknown"):
        p = _base_payload()
        if bad_mode is None:
            p.pop("oracle_mode")
        else:
            p["oracle_mode"] = bad_mode
        with pytest.raises(hw.ProofValidationError, match="oracle_mode"):
            hw.validate_proof_payload(p, strict=True)

    p = _base_payload()
    p["git_sha"] = "not-a-sha"
    with pytest.raises(hw.ProofValidationError, match="40-character hex"):
        hw.validate_proof_payload(p, strict=True)

    p = _base_payload()
    p["results"][0]["finite"] = False
    with pytest.raises(hw.ProofValidationError, match="finite"):
        hw.validate_proof_payload(p, strict=True)

    p = _base_payload()
    p["results"][0]["parity_ok"] = False
    with pytest.raises(hw.ProofValidationError, match="parity_ok"):
        hw.validate_proof_payload(p, strict=True)

    p = _base_payload()
    p["results"][0]["sqnr_db"] = float("nan")
    with pytest.raises(hw.ProofValidationError, match="sqnr_db"):
        hw.validate_proof_payload(p, strict=True)

    p = _base_payload()
    p["results"][0]["cos"] = -1.5
    with pytest.raises(hw.ProofValidationError, match="cos"):
        hw.validate_proof_payload(p, strict=True)

    seen_warmups: list[int] = []

    class _WarmupOracle:
        def benchmark(self, target: Any, feed: Any, warmup_iters: int = 0, timed_iters: int = 1) -> LatencyStats:
            seen_warmups.append(warmup_iters)
            return compute_latency_stats([5.0 if target == "b" else 3.0])

    hw._paired_interleaved_benchmark(
        _WarmupOracle(), "b", "c", {}, warmup_iters=3, timed_iters=3, alpha=0.05, seed=0
    )
    assert seen_warmups == [3] * 6


def test_u2r2_trt_prior_remap_and_skip_stage1_filter(tmp_path: Path) -> None:
    """U2R2-F-003 & F-023: priors remap past illegal candidate; skip_stage1 filters disallowed."""
    from markat.resolve.cache import WarmStartPriors
    from markat.resolve.pipeline import _apply_legality_and_trt_filters, _filter_priors_to_allowed
    from markat.backends.profiles import TargetBackendProfile

    def _cand(op: str, tag: str) -> onnx.GraphProto:
        return helper.make_graph(
            [helper.make_node(op, ["x"], ["y"], name=f"{tag}_{op}")],
            f"c_{tag}",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        )

    # idx 0: Relu (baseline, legal)
    # idx 1: DynamicQuantizeLinear (illegal on TRT)
    # idx 2: Tanh (legal, slow prior 9.0ms)
    # idx 3: Sigmoid (legal, fast prior 1.0ms)
    w_q = numpy_helper.from_array(np.eye(4, dtype=np.int8), "wq")
    w_zp = numpy_helper.from_array(np.array(0, dtype=np.int8), "wzp")
    c_illegal = helper.make_graph(
        [
            helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xzp"], name="dql"),
            helper.make_node("MatMulInteger", ["xq", "wq", "xzp", "wzp"], ["yi32"], name="mmi"),
            helper.make_node("Cast", ["yi32"], ["yf"], name="cst", to=TensorProto.FLOAT),
            helper.make_node("Mul", ["yf", "xs"], ["y"], name="ml"),
        ],
        "c_ill",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    site = make_choice_site_node(
        site_id="s0",
        choice_group_id="g0",
        candidates=[_cand("Relu", "0"), c_illegal, _cand("Tanh", "2"), _cand("Sigmoid", "3")],
        candidate_meta=[
            {"precision": "fp32"},
            {"precision": "int8_dynamic"},
            {"precision": "fp32"},
            {"precision": "fp32"},
        ],
        inputs=["model_in"],
        outputs=["model_out"],
    )
    ponnx = helper.make_model(
        helper.make_graph(
            [site],
            "remap",
            [helper.make_tensor_value_info("model_in", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("model_out", TensorProto.FLOAT, [1, 4])],
            initializer=[w_q, w_zp],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    from markat.resolve.screener import extract_choice_group_candidates

    cands_by_grp = extract_choice_group_candidates(ponnx)
    priors = WarmStartPriors(
        rankings={"g0": [3, 1, 2, 0]},
        predicted_latency_ms={"g0": {0: 5.0, 1: 0.5, 2: 9.0, 3: 1.0}},
        matched_groups={"g0": 4},
        total_matched=4,
    )
    trt_profile = TargetBackendProfile.for_backend("TensorrtExecutionProvider")
    allowed, _seeds, leg_filt, _bseed, pruned, _tseed, _tscores = _apply_legality_and_trt_filters(
        ponnx,
        cands_by_grp,
        canonical_ep="TensorrtExecutionProvider",
        active_profile=trt_profile,
        probe_ep=False,
        use_trt=True,
        trt_prune_candidates=True,
        trt_max_candidates_per_group=2,
        priors=priors,
    )
    assert leg_filt == 1
    assert pruned == 1
    # Must keep baseline 0 AND original index 3 (fastest legal prior 1.0ms), NOT index 2!
    assert allowed["g0"] == [0, 3]

    # F-023: filter priors against allowed indices before skip_stage1.
    filt_priors, ok = _filter_priors_to_allowed(priors, {"g0": [0, 2]})
    assert ok is True
    assert filt_priors.rankings["g0"] == [2, 0]
    assert filt_priors.to_stage1_result().winner_choices["g0"] == 2


def test_u2r2_cache_provider_opts_sparse_and_no_wildcard_shape() -> None:
    """U2R2-F-010 & F-022: provider_options match, no empty-shape wildcard, sparse/fn/meta hash."""
    from markat.resolve.cache import (
        _extract_provider_options_from_oracle,
        _stream_model_hash,
        canonical_model_hash,
    )

    assert _extract_provider_options_from_oracle(TrtexecOracle(trtexec_bin="trt_bin"))
    assert _extract_provider_options_from_oracle(RemoteHilOracle(transport=lambda r: r, target="orin"))

    m1 = _tiny_relu_model()
    m2 = _tiny_relu_model()
    p = m2.metadata_props.add()
    p.key = "k"
    p.value = "v"
    assert _stream_model_hash(m1) != _stream_model_hash(m2)

    cache = TimingCache()
    fp = HardwareFingerprint.detect("CPUExecutionProvider")
    g_no_shape = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "ns",
        [],
        [],
    )
    m_no_shape = helper.make_model(g_no_shape, ir_version=10, opset_imports=[helper.make_opsetid("", 19)])
    key = TimingCacheKey(
        subgraph_hash=canonical_model_hash(m_no_shape),
        input_shapes={"x": (1, 4)},
        ep_name=fp.ep_name,
        ep_version=fp.ep_version,
        device_fingerprint=fp.fingerprint_id(),
        provider_options={"threads": "2"},
    )
    cache.put(key, compute_latency_stats([1.0]))
    from markat.resolve.cache import _predict_candidate_latency

    assert _predict_candidate_latency(m_no_shape, list(cache._records.values()), by_subgraph_hash=cache._by_subgraph_hash) is None


def test_u2r2_release_manifest_duplicate_blocker_and_sha_case(tmp_path: Path) -> None:
    gate = _load_script_module("reg_gate_u2r2_meta", "scripts/release_registry_gate.py")
    manifest_path = tmp_path / "m.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: m1\n"
        "    repo: r/m1\n"
        "    domain: v\n"
        "    loader: timm\n"
        "    input_shape: [1, 3, 8, 8]\n"
        "    min_sqnr_db: 30.0\n"
        "    min_cosine: 0.99\n"
        "    required_backends: [cpu]\n"
        "    colab_gpu: T4\n"
        "    notes: n\n"
        "excluded_known_blockers:\n"
        "  - key: dup_b\n"
        "    repo: r/b1\n"
        "    domain: v\n"
        "    blocker_type: op\n"
        "    reason: one\n"
        "  - key: dup_b\n"
        "    repo: r/b2\n"
        "    domain: v\n"
        "    blocker_type: op\n"
        "    reason: two\n",
        encoding="utf-8",
    )
    with pytest.raises(gate.ReleaseProofValidationError, match="Duplicate excluded_known_blockers"):
        gate.load_manifest(manifest_path)


# ---------------------------------------------------------------------------
# Round-3 regression suite (U2R3-F-001 .. U2R3-F-015)
# ---------------------------------------------------------------------------


def test_u2r3_f001_bytes_support_and_cmd_local_tpu_path_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U2R3-F-001: bytes supported in JaxXla/Trtexec/RemoteHil; _cmd_local saves .onnx path for TPU."""
    m = _tiny_relu_model()
    raw = m.SerializeToString()

    # JaxXlaOracle._load_model_proto accepts bytes/bytearray and rejects external data bytes.
    jax_oracle = JaxXlaOracle(backend="cpu")
    loaded = jax_oracle._load_model_proto(raw)
    assert loaded.graph.node[0].op_type == "Relu"
    loaded_ba = jax_oracle._load_model_proto(bytearray(raw))
    assert loaded_ba.graph.node[0].op_type == "Relu"

    ext_m = _tiny_relu_model()
    ext_t = numpy_helper.from_array(np.array([1.0], dtype=np.float32), "w")
    ext_t.ClearField("raw_data")
    ext_t.ClearField("float_data")
    ext_t.data_location = TensorProto.EXTERNAL
    ext_t.external_data.add(key="location", value="w.bin")
    ext_m.graph.initializer.append(ext_t)
    with pytest.raises(ValueError, match="external data"):
        jax_oracle._load_model_proto(ext_m.SerializeToString())

    # TrtexecOracle materializes bytes to temp .onnx file.
    seen_cmd: list[str] = []

    def _fake_runner(cmd: list[str], **_k: Any) -> subprocess.CompletedProcess[str]:
        seen_cmd.extend(cmd)
        onnx_arg = next(a.split("=", 1)[1] for a in cmd if a.startswith("--onnx="))
        assert Path(onnx_arg).is_file()
        assert Path(onnx_arg).read_bytes() == raw
        return subprocess.CompletedProcess(cmd, 0, "mean = 1.5 ms, median = 1.5 ms", "")

    trt_stats = TrtexecOracle(runner=_fake_runner).benchmark(raw, None, warmup_iters=0, timed_iters=1)
    assert trt_stats.p50_ms == pytest.approx(1.5)
    assert any(a.startswith("--onnx=") for a in seen_cmd)

    # RemoteHilOracle materializes bytes to temp .onnx file and cleans up afterwards.
    seen_req: dict[str, Any] = {}

    def _fake_transport(req: dict[str, Any]) -> LatencyStats:
        seen_req.update(req)
        assert Path(req["model_path"]).is_file()
        assert Path(req["model_path"]).read_bytes() == raw
        return compute_latency_stats([2.0])

    hil_stats = RemoteHilOracle(transport=_fake_transport).benchmark(raw, None, warmup_iters=0, timed_iters=1)
    assert hil_stats.p50_ms == pytest.approx(2.0)
    assert not Path(seen_req["model_path"]).exists()

    # _cmd_local with mocked <2 GiB TPU model saves .onnx file path under tmp_path.
    gate = _load_script_module("reg_gate_u2r3_tpu", "scripts/release_registry_gate.py")
    manifest_path = tmp_path / "m_tpu.yaml"
    manifest_path.write_text(
        "schema: markat-registry-manifest/v1\n"
        "models:\n"
        "  - key: tiny_tpu\n"
        "    repo: r/tiny_tpu\n"
        "    domain: v\n"
        "    loader: timm\n"
        "    input_shape: [1, 4]\n"
        "    min_sqnr_db: 30.0\n"
        "    min_cosine: 0.99\n"
        "    required_backends: [tpu]\n"
        "    colab_gpu: T4\n"
        "    notes: test\n",
        encoding="utf-8",
    )
    ponnx_dir = tmp_path / "ponnx_tpu"
    ponnx_dir.mkdir()
    ponnx_model = _make_simple_ponnx()
    onnx.save(ponnx_model, ponnx_dir / "tiny_tpu.ponnx")
    np.savez(ponnx_dir / "tiny_tpu_feed.npz", x=np.ones((1, 4), dtype=np.float32))

    seen_tpu_run_outputs: list[Any] = []
    seen_tpu_timing: list[Any] = []

    class _FakeTpuOracle:
        ep_name = "JaxXlaExecutionProvider"

        def run_outputs(self, src: Any, feed: Any) -> list[np.ndarray]:
            seen_tpu_run_outputs.append(src)
            assert not isinstance(src, (bytes, bytearray))
            return [np.maximum(feed["x"], 0.0)]

        def benchmark(self, src: Any, _feed: Any, **_k: Any) -> LatencyStats:
            seen_tpu_timing.append(src)
            assert not isinstance(src, (bytes, bytearray))
            return compute_latency_stats([1.0])

    fake_jax = types.SimpleNamespace(
        devices=lambda *_a, **_k: [types.SimpleNamespace(platform="tpu", id=0)]
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    out_json = tmp_path / "tpu_shard.json"
    with patch("markat.benchmark.oracle.create_oracle", return_value=_FakeTpuOracle()), patch(
        "markat.resolve.legality.probe_ep_capabilities",
        return_value=EpProbeResult(ep_name="JaxXlaExecutionProvider", active=True),
    ):
        rc = gate._cmd_local(
            gate._parse_args(
                [
                    "--mode", "local",
                    "--manifest", str(manifest_path),
                    "--ponnx-dir", str(ponnx_dir),
                    "--backends", "tpu",
                    "--out", str(out_json),
                ]
            )
        )
    assert rc == 0
    assert any(
        isinstance(s, str) and s.endswith(".onnx") and "tiny_tpu_tpu_win.onnx" in s
        for s in seen_tpu_run_outputs
    )
    assert any(
        isinstance(s, str) and s.endswith(".onnx") and "tiny_tpu_base_path.onnx" in s
        for s in seen_tpu_timing
    )
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["results"][0]["status"] == "ok"
    assert doc["results"][0]["eps_active"] == ["TPU:0"]


def test_u2r3_f002_mock_oracle_rejected_for_non_cpu_backends(tmp_path: Path) -> None:
    """U2R3-F-002: MockRuntimeOracle rejected on non-CPU resolve_ponnx, resolve_regimes, and stage2."""
    from markat.benchmark.oracle import MockRuntimeOracle
    from markat.resolve.regimes import RegimeSpec, resolve_regimes

    ponnx = _make_simple_ponnx()
    mock = MockRuntimeOracle(base_latency_ms=1.0, jitter_ms=0.0, seed=0)

    with pytest.raises(ValueError, match="MockRuntimeOracle"):
        resolve_ponnx(ponnx, backend="cuda", oracle=mock)

    with pytest.raises(ValueError, match="MockRuntimeOracle"):
        resolve_regimes(
            ponnx,
            [RegimeSpec(name="bs1", input_shapes={"x": [1, 4]})],
            oracle=mock,
            output_dir=tmp_path / "reg",
            backend="cuda",
        )

    class _CudaMismatch:
        ep_name = "CUDAExecutionProvider"

        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            return compute_latency_stats([1.0])

    with pytest.raises(ValueError, match="does not match requested backend EP"):
        resolve_regimes(
            ponnx,
            [RegimeSpec(name="bs1", input_shapes={"x": [1, 4]})],
            oracle=_CudaMismatch(),
            output_dir=tmp_path / "reg2",
            backend="cpu",
        )

    fp_cuda = HardwareFingerprint(
        os_name="Linux", arch="x86_64", cpu_model="x", ep_name="CUDAExecutionProvider", ep_version="1.0"
    )
    wrapped_mock = CachedRuntimeOracle(mock, TimingCache(), fingerprint=fp_cuda)
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        _resolve_oracle_providers(wrapped_mock)


def test_u2r3_f003_provider_options_exact_match_and_dedup() -> None:
    """U2R3-F-003: pipeline reuses cache extractor returning (); warm_start_priors does not wildcard."""
    import markat.resolve.pipeline as pipe_mod
    from markat.resolve.cache import _extract_provider_options_from_oracle, canonical_model_hash

    assert not hasattr(pipe_mod, "_extract_provider_options")

    class _NoOpts:
        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            return compute_latency_stats([1.0])

    assert _extract_provider_options_from_oracle(_NoOpts()) == ()

    from markat.resolve.cache import extract_input_shapes
    from markat.resolve.screener import extract_choice_group_candidates

    ponnx = _make_simple_ponnx()
    m0 = extract_choice_group_candidates(ponnx)["g0"][0]
    cache = TimingCache()
    fp = HardwareFingerprint.detect("CPUExecutionProvider")
    cache.put(
        TimingCacheKey(
            subgraph_hash=canonical_model_hash(m0),
            input_shapes=extract_input_shapes(m0, None),
            ep_name=fp.ep_name,
            ep_version=fp.ep_version,
            device_fingerprint=fp.fingerprint_id(),
            provider_options={"threads": "4"},
        ),
        compute_latency_stats([1.5]),
    )
    # Default provider_options=() MUST NOT wildcard match {"threads": "4"}.
    assert cache.warm_start_priors(ponnx, fp).total_matched == 0
    # Mismatched provider_options yields 0 matches.
    assert cache.warm_start_priors(ponnx, fp, provider_options={"threads": "2"}).total_matched == 0
    # Exact match succeeds.
    assert cache.warm_start_priors(ponnx, fp, provider_options={"threads": "4"}).total_matched >= 1
    # Explicit wildcard opt-in succeeds.
    assert cache.warm_start_priors(ponnx, fp, match_any_provider_options=True).total_matched >= 1


def test_u2r3_f004_disable_cpu_ep_fallback_and_hw_unwrap(monkeypatch: pytest.MonkeyPatch) -> None:
    """U2R3-F-004: session.disable_cpu_ep_fallback='1' set on non-CPU sessions; config entries replayed."""
    from markat.benchmark.runner import _clone_session_options

    recorded_entries: list[tuple[str, str]] = []

    class _FakeSO:
        def __init__(self) -> None:
            self.enable_profiling = False

        def add_session_config_entry(self, k: str, v: str) -> None:
            recorded_entries.append((k, v))

    monkeypatch.setattr("markat.benchmark.runner.ort.SessionOptions", _FakeSO)
    cloned = _clone_session_options(
        None, session_config_entries={"custom.k": "v1"}, disable_cpu_ep_fallback=True
    )
    assert isinstance(cloned, _FakeSO)
    assert ("custom.k", "v1") in recorded_entries
    assert ("session.disable_cpu_ep_fallback", "1") in recorded_entries

    # OrtEpOracle replays explicit session_config_entries and sets disable_cpu_ep_fallback on non-CPU EP.
    recorded_entries.clear()
    captured_providers: list[Any] = []

    class _FakeSess:
        def get_providers(self) -> list[str]:
            return ["OpenVINOExecutionProvider"]

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="x")]

        def run(self, *_a: Any, **_k: Any) -> list[np.ndarray]:
            return [np.ones((1, 4), dtype=np.float32)]

    def _fake_sess_factory(_src: Any, sess_options: Any = None, providers: Any = None, **_k: Any) -> Any:
        captured_providers.append(providers)
        return _FakeSess()

    monkeypatch.setattr("markat.benchmark.oracle.ort.get_available_providers", lambda: ["OpenVINOExecutionProvider"])
    monkeypatch.setattr("markat.benchmark.oracle.ort.InferenceSession", _fake_sess_factory)
    monkeypatch.setattr("markat.backends.probe.maybe_add_openvino_win_libs", lambda _p: None)
    ov_oracle = OrtEpOracle(
        [("OpenVINOExecutionProvider", {"device_type": "CPU_FP32"})],
        session_config_entries={"ov.opt": "2"},
    )
    ov_oracle.benchmark(_tiny_relu_model(), {"x": np.ones((1, 4), dtype=np.float32)}, warmup_iters=0, timed_iters=1)
    assert ("ov.opt", "2") in recorded_entries
    assert ("session.disable_cpu_ep_fallback", "1") in recorded_entries

    # hw_speedup_gate._run_outputs_strict unwraps CachedRuntimeOracle, preserves provider_options,
    # calls maybe_add_openvino_win_libs, and sets disable_cpu_ep_fallback.
    hw = _load_script_module("hw_gate_u2r3_f004", "scripts/hw_speedup_gate.py")
    recorded_entries.clear()
    captured_providers.clear()
    ov_lib_calls: list[Any] = []
    monkeypatch.setattr("markat.backends.probe.maybe_add_openvino_win_libs", lambda p: ov_lib_calls.append(list(p)))
    monkeypatch.setattr("onnxruntime.SessionOptions", _FakeSO)
    monkeypatch.setattr("onnxruntime.InferenceSession", _fake_sess_factory)
    wrapped_ov = CachedRuntimeOracle(ov_oracle, TimingCache())
    hw._run_outputs_strict(_tiny_relu_model(), {"x": np.ones((1, 4), dtype=np.float32)}, wrapped_ov, "cpu_openvino")
    assert ov_lib_calls == [["OpenVINOExecutionProvider"]]
    assert ("session.disable_cpu_ep_fallback", "1") in recorded_entries
    assert captured_providers == [[("OpenVINOExecutionProvider", {"device_type": "CPU_FP32"})]]


def test_u2r3_f005_unwrap_oracle_deep_chain_and_cycle_detection() -> None:
    """U2R3-F-005: centralized unwrap_oracle handles >4 layers and raises ValueError on cycles."""
    from markat.benchmark.oracle import unwrap_oracle

    class _W:
        def __init__(self, inner: Any = None, *, private: bool = False) -> None:
            if private:
                self._oracle = inner
            else:
                self.oracle = inner

    leaf = object()
    chain = _W(_W(_W(_W(_W(leaf), private=True)), private=True))
    assert unwrap_oracle(chain) is leaf

    a = _W()
    b = _W(a)
    a.oracle = b
    with pytest.raises(ValueError, match="Cycle detected"):
        unwrap_oracle(a)

    self_ref = _W()
    self_ref._oracle = self_ref
    with pytest.raises(ValueError, match="Cycle detected"):
        unwrap_oracle(self_ref)


def test_u2r3_f006_and_f010_external_data_and_stream_hash_fields(tmp_path: Path) -> None:
    """U2R3-F-006 & F-010: sparse_initializer, model.functions, traversal rejection, length-prefixed hash."""
    from markat.benchmark.oracle import _collect_external_data_files
    from markat.benchmark.runner import _has_external_data
    from markat.resolve.cache import _stream_model_hash

    def _make_ext_tensor(name: str, loc: str) -> TensorProto:
        t = TensorProto()
        t.name = name
        t.data_type = TensorProto.FLOAT
        t.dims.append(1)
        t.data_location = TensorProto.EXTERNAL
        t.external_data.add(key="location", value=loc)
        return t

    # External sparse_initializer detected by _has_external_data and _collect_external_data_files.
    sp = onnx.SparseTensorProto()
    sp.dims.append(1)
    sp.values.CopyFrom(_make_ext_tensor("sv", "sparse.bin"))
    sp.indices.CopyFrom(numpy_helper.from_array(np.array([0], dtype=np.int64), "si"))
    m_sp = _tiny_relu_model()
    m_sp.graph.sparse_initializer.append(sp)
    assert _has_external_data(m_sp) is True
    p_sp = tmp_path / "sp.onnx"
    onnx.save(m_sp, p_sp)
    assert any(f.endswith("sparse.bin") for f in _collect_external_data_files(p_sp))

    # External tensor inside model.functions detected.
    fn = onnx.FunctionProto()
    fn.domain = "custom.dom"
    fn.name = "ext_fn"
    fn.input.append("x")
    fn.output.append("y")
    fn_node = helper.make_node("Constant", [], ["y"], domain="", value=_make_ext_tensor("fv", "fn.bin"))
    fn.node.append(fn_node)
    m_fn = _tiny_relu_model()
    m_fn.functions.append(fn)
    assert _has_external_data(m_fn) is True

    # Traversal rejected in _collect_external_data_files and release_registry_gate._collect_external_locations.
    m_trav = _tiny_relu_model()
    m_trav.graph.initializer.append(_make_ext_tensor("bad", "../escape.bin"))
    p_trav = tmp_path / "trav.onnx"
    onnx.save(m_trav, p_trav)
    with pytest.raises(ValueError, match="unsafe location"):
        _collect_external_data_files(p_trav)
    gate = _load_script_module("reg_gate_u2r3_f006", "scripts/release_registry_gate.py")
    with pytest.raises(ValueError, match="unsafe location"):
        gate._collect_external_locations(m_trav, set())

    # Length-prefix prevents concatenation collisions and hashes all metadata/graph fields.
    m_a = _tiny_relu_model()
    p1 = m_a.metadata_props.add()
    p1.key, p1.value = "ab", "c"
    m_b = _tiny_relu_model()
    p2 = m_b.metadata_props.add()
    p2.key, p2.value = "a", "bc"
    assert _stream_model_hash(m_a) != _stream_model_hash(m_b)

    m_p1 = _tiny_relu_model()
    m_p1.producer_name = "p1"
    m_p2 = _tiny_relu_model()
    m_p2.producer_name = "p2"
    assert _stream_model_hash(m_p1) != _stream_model_hash(m_p2)

    m_gn = _tiny_relu_model()
    m_gn.graph.name = "other_name"
    assert _stream_model_hash(_tiny_relu_model()) != _stream_model_hash(m_gn)

    m_qa = _tiny_relu_model()
    qa = m_qa.graph.quantization_annotation.add()
    qa.tensor_name = "x"
    assert _stream_model_hash(_tiny_relu_model()) != _stream_model_hash(m_qa)

    assert _stream_model_hash(_tiny_relu_model()) != _stream_model_hash(m_sp)
    assert _stream_model_hash(_tiny_relu_model()) != _stream_model_hash(m_fn)


def test_u2r3_f007_legality_qdq_and_inferred_precision_probes() -> None:
    """U2R3-F-007: per-channel/asymmetric QDQ checks + inferred graph precision probing."""
    from markat.resolve.legality import (
        _check_candidate_legality,
        _graph_has_asymmetric_qdq,
        _graph_has_per_channel_qdq,
    )
    from markat.backends.profiles import TargetBackendProfile

    # Scalar scale WITH axis attr is per-tensor, NOT per-channel!
    m_scalar_axis = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["xq"], axis=1),
                helper.make_node("DequantizeLinear", ["xq", "s", "zp"], ["y"], axis=1),
            ],
            "g_scalar_axis",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[
                numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "zp"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    assert _graph_has_per_channel_qdq(m_scalar_axis.graph) is False

    # Outer initializer vector scale / non-zero zp referenced from inside If subgraph IS detected!
    sub_g = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s_vec", "zp_nz"], ["xq"])],
        "sub_qdq",
        [],
        [helper.make_tensor_value_info("xq", TensorProto.INT8, [1, 4])],
    )
    m_outer_sub = helper.make_model(
        helper.make_graph(
            [helper.make_node("If", ["cond"], ["y"], then_branch=sub_g, else_branch=sub_g)],
            "g_outer_sub",
            [
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.INT8, [1, 4])],
            initializer=[
                numpy_helper.from_array(np.array([0.1, 0.2], dtype=np.float32), "s_vec"),
                numpy_helper.from_array(np.array(3, dtype=np.int8), "zp_nz"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    assert _graph_has_per_channel_qdq(m_outer_sub.graph) is True
    assert _graph_has_asymmetric_qdq(m_outer_sub.graph) is True

    # Constant-node scale/zp also detected.
    m_const_qdq = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Constant", [], ["cs"], value=numpy_helper.from_array(np.array([0.1, 0.2], dtype=np.float32), "cs_t")),
                helper.make_node("Constant", [], ["czp"], value=numpy_helper.from_array(np.array(5, dtype=np.int8), "czp_t")),
                helper.make_node("QuantizeLinear", ["x", "cs", "czp"], ["y"]),
            ],
            "g_const_qdq",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.INT8, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    assert _graph_has_per_channel_qdq(m_const_qdq.graph) is True
    assert _graph_has_asymmetric_qdq(m_const_qdq.graph) is True

    # Asymmetric meta value matching profile naming is rejected when supports_int8_asymmetric_qdq=False.
    prof = TargetBackendProfile.mlas_cpu()
    prof.qdq_symmetry = "asymmetric_static"
    probe_no_asym = EpProbeResult(
        ep_name="CPUExecutionProvider", active=True, supports_int8_asymmetric_qdq=False
    )
    reason = _check_candidate_legality(
        _tiny_relu_model(),
        {"qdq_symmetry": "asymmetric_static"},
        prof,
        probed_precisions=frozenset(),
        probe_res=probe_no_asym,
    )
    assert reason is not None and "asymmetric" in reason

    # Inferred graph precision checked against probed_precisions even when meta omits "precision".
    m_fp16_mm = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Cast", ["x"], ["x16"], to=TensorProto.FLOAT16),
                helper.make_node("MatMul", ["x16", "w16"], ["y16"]),
                helper.make_node("Cast", ["y16"], ["y"], to=TensorProto.FLOAT),
            ],
            "mm_fp16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[numpy_helper.from_array(np.ones((4, 4), dtype=np.float16), "w16")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18)],
    )
    trt_prof = TargetBackendProfile.for_backend("TensorrtExecutionProvider")
    reason_fp16 = _check_candidate_legality(
        m_fp16_mm, {}, trt_prof, probed_precisions=frozenset({"fp32"})
    )
    assert reason_fp16 is not None and "fp16" in reason_fp16


def test_u2r3_f008_jaxort_lowering_dtypes_and_subnormal_eps() -> None:
    """U2R3-F-008: Clip->LayerNorm FP16, Where, Split, Constant scalar/list attrs, subnormal eps."""
    m = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Constant", [], ["c_lo"], value_float=0.0),
                helper.make_node("Constant", [], ["c_hi"], value_float=6.0),
                helper.make_node("Cast", ["c_lo"], ["c_lo16"], to=TensorProto.FLOAT16),
                helper.make_node("Cast", ["c_hi"], ["c_hi16"], to=TensorProto.FLOAT16),
                helper.make_node("Clip", ["x", "c_lo16", "c_hi16"], ["xc"]),
                helper.make_node("LayerNormalization", ["xc", "s", "b"], ["ln_out"], axis=-1, epsilon=1e-12),
                helper.make_node("Split", ["ln_out"], ["sp0", "sp1"], axis=-1),
                helper.make_node("IsNaN", ["sp0"], ["is_nan"]),
                helper.make_node("GreaterOrEqual", ["sp0", "sp1"], ["ge_out"]),
                helper.make_node("LessOrEqual", ["sp0", "sp1"], ["le_out"]),
                helper.make_node("Where", ["ge_out", "sp0", "sp1"], ["w_out"]),
            ],
            "clip_ln_fp16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 4])],
            [helper.make_tensor_value_info("w_out", TensorProto.FLOAT16, [1, 2])],
            initializer=[
                numpy_helper.from_array(np.ones(4, dtype=np.float16), "s"),
                numpy_helper.from_array(np.zeros(4, dtype=np.float16), "b"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    lowered = _lower_unsupported_ops_for_jaxort(m)
    eps_init = next(i for i in lowered.graph.initializer if i.name.endswith("_eps"))
    assert eps_init.data_type == TensorProto.FLOAT16
    eps_val = float(numpy_helper.to_array(eps_init))
    assert eps_val > 0.0
    assert eps_val == float(np.nextafter(np.float16(0.0), np.float16(1.0)))


def test_u2r3_f009_and_f014_stage2_profiling_and_external_cost_vecs() -> None:
    """U2R3-F-009 & F-014: dedicated profiling call keeps timing unprofiled; external byte count + site_overrides."""
    from markat.resolve.stage2 import _build_group_cost_vecs
    from markat.resolve.screener import Stage1ScreeningResult

    c0_a = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["h"], name="c0_a_relu")],
        "c0_a",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 4])],
    )
    c1_a = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["h"], name="c1_a_id")],
        "c1_a",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 4])],
    )
    c0_b = helper.make_graph(
        [helper.make_node("Relu", ["h"], ["y"], name="c0_b_relu")],
        "c0_b",
        [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    c1_b = helper.make_graph(
        [helper.make_node("Identity", ["h"], ["y"], name="c1_b_id")],
        "c1_b",
        [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    s0 = make_choice_site_node(
        site_id="s0", choice_group_id="g0", candidates=[c0_a, c1_a], candidate_meta=[{}, {}], inputs=["x"], outputs=["h"]
    )
    s1_node = make_choice_site_node(
        site_id="s1", choice_group_id="g1", candidates=[c0_b, c1_b], candidate_meta=[{}, {}], inputs=["h"], outputs=["y"]
    )
    ponnx = helper.make_model(
        helper.make_graph(
            [s0, s1_node],
            "p2",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[
            helper.make_opsetid("", 19),
            helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION),
        ],
    )
    calls: list[tuple[bool, int]] = []

    class _ProfOracle:
        ep_name = "CPUExecutionProvider"
        supports_profiling = True

        def benchmark(
            self,
            _m: Any,
            _feed: Any,
            warmup_iters: int = 0,
            timed_iters: int = 1,
            enable_profiling: bool = False,
        ) -> LatencyStats:
            calls.append((enable_profiling, timed_iters))
            if enable_profiling:
                return compute_latency_stats([999.0], profile_trace_opt=[])
            return compute_latency_stats([2.0] * timed_iters)

    s1 = Stage1ScreeningResult(
        winner_choices={"g0": 0, "g1": 0},
        rankings={"g0": [0, 1], "g1": [0, 1]},
        relative_latency_shares={"g0": 0.5, "g1": 0.5},
    )
    res = resolve_whole_graph(
        ponnx,
        s1,
        _ProfOracle(),
        {"x": np.ones((1, 4), dtype=np.float32)},
        max_evaluations=4,
        warmup_iters=0,
        timed_iters=2,
    )
    # Every timed evaluation MUST be enable_profiling=False; exactly 1 dedicated profiling call discards 999.0ms.
    assert sum(1 for flag, _ in calls if flag is True) == 1
    assert all(flag is False for flag, ti in calls if ti == 2)
    assert res.baseline_stats.p50_ms == pytest.approx(2.0)

    # F-014: external tensor byte count computed from dims + dtype, and site_overrides applied per site.
    ext_w = TensorProto()
    ext_w.name = "w"
    ext_w.data_type = TensorProto.FLOAT16
    ext_w.dims.extend([64, 64])
    ext_w.data_location = TensorProto.EXTERNAL
    ext_w.external_data.add(key="location", value="weights.bin")

    cand_small = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "cs",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    cand_heavy = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["mm"]),
            helper.make_node("Cast", ["mm"], ["y"], to=TensorProto.FLOAT),
        ],
        "ch",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        initializer=[ext_w],
    )
    site0 = make_choice_site_node(
        site_id="s0", choice_group_id="g0", candidates=[cand_small, cand_heavy],
        candidate_meta=[{}, {}], inputs=["x"], outputs=["h"],
    )
    site1 = make_choice_site_node(
        site_id="s1", choice_group_id="g0", candidates=[cand_small, cand_heavy],
        candidate_meta=[{}, {}], inputs=["h"], outputs=["y"],
    )
    graph = helper.make_graph([site0, site1], "g_ext_cv", [], [])
    s1_stats = Stage1ScreeningResult(
        winner_choices={"g0": 0},
        rankings={"g0": [0, 1]},
        relative_latency_shares={"g0": 1.0},
        candidate_stats={"g0": {0: compute_latency_stats([3.5]), 1: compute_latency_stats([1.5])}},
    )
    gstats = _build_group_cost_vecs(
        ["g0"], s1_stats, graph, selected_choices={"g0": 0}, site_overrides={"s1": 1}
    )
    vec = gstats["g0"]["cost_vec"]
    assert vec.memory_bytes == 64 * 64 * 2
    assert vec.compute == 1.0
    assert vec.launch_overhead == 3.0  # 1 (Relu) + 2 (MatMul + Cast) — non-collinear!
    assert vec.fusion_penalty == 1.0
    assert vec.latency_ms == pytest.approx(3.5)
    assert gstats["g0"]["latency_ms"] == pytest.approx(3.5)


def test_u2r3_f011_trt_subgraph_scoring_bf16_and_bool_prior() -> None:
    """U2R3-F-011: subgraph recursion in TRT scoring/precision tags; BF16 vs FP16; bool prior rejected."""
    from markat.resolve.trt import (
        _candidate_precision_tag,
        _graph_has_trt_unsupported_op,
        prune_trt_candidates,
        score_trt_candidate,
    )

    sub_dql = helper.make_graph(
        [helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xzp"])],
        "sub_dql",
        [],
        [helper.make_tensor_value_info("xq", TensorProto.UINT8, [1, 4])],
    )
    m_if_dql = helper.make_model(
        helper.make_graph(
            [helper.make_node("If", ["cond"], ["y"], then_branch=sub_dql, else_branch=sub_dql)],
            "if_dql",
            [helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
            [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    assert _graph_has_trt_unsupported_op(m_if_dql.graph) is True
    assert score_trt_candidate(m_if_dql) > 100.0

    m_fp16 = helper.make_model(
        helper.make_graph(
            [helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT16)],
            "c_fp16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    m_bf16 = helper.make_model(
        helper.make_graph(
            [helper.make_node("Cast", ["x"], ["y"], to=TensorProto.BFLOAT16)],
            "c_bf16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    assert _candidate_precision_tag(m_fp16) == "fp16"
    assert _candidate_precision_tag(m_bf16) == "bf16"

    priors = types.SimpleNamespace(predicted_latency_ms={"g": {1: True, 2: 0.5}})
    allowed, _ = prune_trt_candidates(
        {"g": [_tiny_relu_model(), _tiny_relu_model(), _tiny_relu_model()]},
        max_candidates_per_group=2,
        warm_start_priors=priors,
    )
    # bool prior True for idx 1 MUST be rejected; valid prior 0.5 for idx 2 wins!
    assert allowed["g"] == [0, 2]


def test_u2r3_f012_gate_nits_ambiguous_onnx_even_median_strict_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U2R3-F-012: ambiguous .onnx error, even median averaging, strict missing json_out fails closed."""
    reg = _load_script_module("reg_gate_u2r3_f012", "scripts/release_registry_gate.py")
    hw = _load_script_module("hw_gate_u2r3_f012", "scripts/hw_speedup_gate.py")

    fake_hf = types.SimpleNamespace(
        list_repo_files=lambda _r: ["sub/my_model_a.onnx", "sub/my_model_b.onnx"],
        hf_hub_download=lambda **_k: "",
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    with pytest.raises(RuntimeError, match="Ambiguous .onnx files"):
        reg._load_external_onnx_adapter({"key": "my_model", "repo": "org/repo"})

    # Even-length median averages the two middle values (10.0 and 20.0 -> 15.0).
    # Paired interleaved order is: (base, win), (win, base).
    class _EvenOracle:
        def __init__(self) -> None:
            self.seq = iter([10.0, 2.0, 4.0, 20.0])

        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            return compute_latency_stats([next(self.seq)])

    b_med, w_med = reg._paired_interleaved_p50(_EvenOracle(), "b", "w", {}, pairs=2, warmup_iters=0, timed_iters=1)
    assert b_med == pytest.approx(15.0)
    assert w_med == pytest.approx(3.0)

    # hw_speedup_gate --dispatch colab --strict fails closed when json_out is missing.
    missing_json = tmp_path / "missing_proof.json"
    monkeypatch.setattr(hw, "dispatch_colab", lambda **_k: {})
    rc = hw.main(["--dispatch", "colab", "--strict", "--json-out", str(missing_json)])
    assert rc == 1


def test_u2r3_f013_bool_validators_bfloat16_and_positive_priors() -> None:
    """U2R3-F-013: bool rejected everywhere, BF16 synthesized, screener ints >= 1, positive priors."""
    from markat.benchmark.oracle import _validate_iters
    from markat.resolve.cache import WarmStartPriors
    from markat.resolve.pipeline import _filter_priors_to_allowed
    from markat.resolve.regimes import RegimeSpec, _specialize_model_for_regime
    from markat.resolve.screener import Stage1ScreeningResult, _synthesize_from_value_info, screen_choice_groups

    with pytest.raises(ValueError, match="warmup_iters"):
        _validate_iters(True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timed_iters"):
        _validate_iters(0, True)  # type: ignore[arg-type]

    ponnx = _make_simple_ponnx()
    with pytest.raises(ValueError, match="timed_iters"):
        resolve_ponnx(ponnx, backend="cpu", timed_iters=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        resolve_ponnx(ponnx, backend="cpu", seed=True)  # type: ignore[arg-type]

    class _CpuStub:
        ep_name = "CPUExecutionProvider"

        def benchmark(self, *_a: Any, **_k: Any) -> LatencyStats:
            return compute_latency_stats([1.0])

    with pytest.raises(ValueError, match="initial_iters"):
        screen_choice_groups(ponnx, _CpuStub(), None, initial_iters=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warmup_iters"):
        resolve_whole_graph(
            ponnx,
            Stage1ScreeningResult({}, {}, {}),
            _CpuStub(),
            {"x": np.ones((1, 4), dtype=np.float32)},
            warmup_iters=True,  # type: ignore[arg-type]
        )

    # BF16 synthesis works in pipeline, regimes, and screener; screener ints stay in [1, 4).
    bf16_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "bf16_id",
            [helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    assert str(synthesize_ponnx_input_feed(bf16_model, seed=3)["x"].dtype) == "bfloat16"
    _, reg_feed = _specialize_model_for_regime(
        bf16_model, RegimeSpec(name="r", input_shapes={"x": [1, 4]}), seed=3
    )
    assert str(reg_feed["x"].dtype) == "bfloat16"
    assert str(_synthesize_from_value_info(bf16_model.graph.input[0], np.random.default_rng(3)).dtype) == "bfloat16"
    int_vi = helper.make_tensor_value_info("i", TensorProto.INT64, [100])
    int_arr = _synthesize_from_value_info(int_vi, np.random.default_rng(0))
    assert int(int_arr.min()) >= 1 and int(int_arr.max()) < 4

    # _filter_priors_to_allowed rejects 0.0 / negative latencies as matched.
    priors = WarmStartPriors(
        rankings={"g0": [0, 1]},
        predicted_latency_ms={"g0": {0: 0.0, 1: -1.0}},
        matched_groups={"g0": 2},
        total_matched=2,
    )
    filt, ok = _filter_priors_to_allowed(priors, {"g0": [0, 1]})
    assert ok is False
    assert filt.total_matched == 0


def test_u2r3_f015_additional_round2_branches() -> None:
    """U2R3-F-015: site_timings priority and JaxXla config non-mutation when had_prev=False."""
    from markat.benchmark.profiler_attribution import CostVec, rank_groups_with_optional_profile

    trace = [
        {"cat": "Node", "name": "n_slow_kernel_time", "dur": 5000.0, "args": {"op_name": "Conv", "provider": "CPU"}},
        {"cat": "Node", "name": "n_fast_kernel_time", "dur": 100.0, "args": {"op_name": "Relu", "provider": "CPU"}},
    ]
    gstats = {
        "g_fast": {"latency_ms": 10.0, "cost_vec": CostVec(latency_ms=10.0)},
        "g_slow": {"latency_ms": 1.0, "cost_vec": CostVec(latency_ms=1.0)},
    }
    ordered = rank_groups_with_optional_profile(
        gstats,
        profile_trace_opt=trace,
        node_to_site_map={"n_slow": "g_slow", "n_fast": "g_fast"},
    )
    # Measured site_timings overrides stale Stage-1 latency ordering.
    assert ordered[0] == "g_slow"

    # JaxXlaOracle does not mutate converter config when key is absent (had_prev=False).
    class _EmptyCfg:
        def __init__(self) -> None:
            self.updated = False

        def update(self, _k: str, _v: Any) -> None:
            self.updated = True

    cfg = _EmptyCfg()
    conv = types.SimpleNamespace(
        config=cfg,
        call_onnx_model=lambda _m, _a: (lambda _p, _xs: _xs[0], {}),
    )
    oracle = JaxXlaOracle(backend=None, converter="jaxonnxruntime", converter_module=conv)
    oracle._lower_onnx_to_jax(_tiny_relu_model(), "jaxonnxruntime", conv, [])
    assert cfg.updated is False


def test_u2r4_f001_nested_cached_non_cpu_oracle_fails_closed() -> None:
    """U2R4-F-001: _resolve_oracle_providers walks full iter_oracle_chain and fails closed."""
    from markat.benchmark.oracle import MockRuntimeOracle

    fp_cuda = HardwareFingerprint(
        os_name="Linux", arch="x86_64", cpu_model="cpu",
        ep_name="CUDAExecutionProvider", ep_version="1.0", device_name="gpu0",
    )
    cached_cuda = CachedRuntimeOracle(MockRuntimeOracle(), TimingCache(), fingerprint=fp_cuda)
    nested = types.SimpleNamespace(oracle=cached_cuda)
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        _resolve_oracle_providers(nested)


def test_u2r4_f002_session_config_entries_keyed_and_replayed(monkeypatch: pytest.MonkeyPatch) -> None:
    """U2R4-F-002: session_config_entries are namespaced in cache keys and replayed in parity/runner."""
    import onnxruntime as ort
    from markat.benchmark.runner import _clone_session_options
    from markat.resolve.cache import _extract_provider_options_from_oracle
    from markat.resolve.stage2 import _run_parity_outputs

    # _clone_session_options preserves known config keys from src SessionOptions.
    src_so = ort.SessionOptions()
    src_so.add_session_config_entry("session.use_env_allocators", "1")
    cloned = _clone_session_options(src_so, session_config_entries={"session.set_denormal_as_zero": "1"})
    assert cloned.get_session_config_entry("session.use_env_allocators") == "1"
    assert cloned.get_session_config_entry("session.set_denormal_as_zero") == "1"

    # Distinct session_config_entries produce distinct TimingCacheKeys and do not collide with EP options.
    o_a = OrtEpOracle(
        providers=[("CPUExecutionProvider", {"intra_op_num_threads": "1"})],
        session_config_entries={"session.set_denormal_as_zero": "1"},
    )
    o_b = OrtEpOracle(
        providers=[("CPUExecutionProvider", {"intra_op_num_threads": "1"})],
        session_config_entries={"session.set_denormal_as_zero": "0"},
    )
    o_collide = OrtEpOracle(
        providers=[("CPUExecutionProvider", {"session.set_denormal_as_zero": "1"})],
    )
    opts_a = _extract_provider_options_from_oracle(o_a)
    opts_b = _extract_provider_options_from_oracle(o_b)
    opts_c = _extract_provider_options_from_oracle(o_collide)
    assert ("__session_config__:session.set_denormal_as_zero", "1") in opts_a
    assert opts_a != opts_b
    assert opts_a != opts_c

    k_a = TimingCacheKey("h", {"x": (1, 4)}, "CPUExecutionProvider", "1.0", "dev", provider_options=opts_a)
    k_b = TimingCacheKey("h", {"x": (1, 4)}, "CPUExecutionProvider", "1.0", "dev", provider_options=opts_b)
    k_c = TimingCacheKey("h", {"x": (1, 4)}, "CPUExecutionProvider", "1.0", "dev", provider_options=opts_c)
    assert len({k_a.cache_id(), k_b.cache_id(), k_c.cache_id()}) == 3

    # Also extracted when set directly on OrtEpOracle.session_options.
    o_so = OrtEpOracle(providers=["CPUExecutionProvider"], session_options=src_so)
    assert ("__session_config__:session.use_env_allocators", "1") in _extract_provider_options_from_oracle(o_so)

    # Parity session replay (_run_parity_outputs).
    seen_cfg: dict[str, str] = {}
    orig_sess = ort.InferenceSession

    def _spy_sess(src: Any, sess_options: Any = None, providers: Any = None) -> Any:
        if sess_options is not None and hasattr(sess_options, "get_session_config_entry"):
            for key in ("session.set_denormal_as_zero", "session.use_env_allocators"):
                try:
                    seen_cfg[key] = sess_options.get_session_config_entry(key)
                except RuntimeError:
                    pass
        return orig_sess(src, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(ort, "InferenceSession", _spy_sess)
    o_parity = OrtEpOracle(
        providers=["CPUExecutionProvider"],
        session_options=src_so,
        session_config_entries={"session.set_denormal_as_zero": "1"},
    )
    outs = _run_parity_outputs(
        _tiny_relu_model(),
        {"x": np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)},
        providers=["CPUExecutionProvider"],
        oracle=o_parity,
    )
    assert outs is not None
    assert np.allclose(outs[0], [[0.0, 2.0, 0.0, 4.0]])
    assert seen_cfg.get("session.set_denormal_as_zero") == "1"
    assert seen_cfg.get("session.use_env_allocators") == "1"

    # hw_speedup_gate._run_outputs_strict replays session_config_entries.
    gate = _load_script_module("hw_speedup_gate_r4", "scripts/hw_speedup_gate.py")
    seen_cfg.clear()
    g_outs = gate._run_outputs_strict(
        _tiny_relu_model(),
        {"x": np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)},
        o_parity,
        "cpu_mlas",
    )
    assert np.allclose(g_outs[0], [[0.0, 2.0, 0.0, 4.0]])
    assert seen_cfg.get("session.set_denormal_as_zero") == "1"
    assert seen_cfg.get("session.use_env_allocators") == "1"

    # runner.benchmark_onnx_artifact replays session_config_entries.
    seen_cfg.clear()
    bres = benchmark_onnx_artifact(
        _tiny_relu_model(),
        {"x": np.ones((1, 4), dtype=np.float32)},
        warmup=0,
        iters=1,
        session_options=src_so,
        session_config_entries={"session.set_denormal_as_zero": "1"},
    )
    assert bres.latency_ms_p50 >= 0.0
    assert seen_cfg.get("session.set_denormal_as_zero") == "1"
    assert seen_cfg.get("session.use_env_allocators") == "1"


def test_u2r4_f003_and_u3r4_f003_legality_qdq_fail_closed() -> None:
    """U2R4-F-003 & U3R4-F-003: unreadable/dynamic/derived QDQ scale & unresolved zp fail closed."""
    from markat.resolve.legality import (
        _graph_has_asymmetric_qdq,
        _graph_has_per_channel_qdq,
        _tensor_numel,
    )

    # Unreadable scale tensor fails closed (None -> per-channel True).
    bad_tensor = TensorProto()
    bad_tensor.name = "bad_s"
    bad_tensor.data_type = TensorProto.FLOAT
    bad_tensor.raw_data = b"\x01\x02"  # invalid length for float32
    assert _tensor_numel(bad_tensor) is None

    # Zero/negative dim in scale tensor fails closed.
    bad_dim = TensorProto()
    bad_dim.name = "bad_d"
    bad_dim.data_type = TensorProto.FLOAT
    bad_dim.dims.extend([0])
    assert _tensor_numel(bad_dim) is None

    g_bad_scale = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "bad_s", "zp"], ["xq"])],
        "bad_scale",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("xq", TensorProto.INT8, [1, 4])],
        initializer=[bad_tensor, numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")],
    )
    assert _graph_has_per_channel_qdq(g_bad_scale) is True

    # Declared scale input with dim > 1 -> per-channel True.
    g_dyn_scale_vec = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s_vec", "zp"], ["xq"])],
        "dyn_scale_vec",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("s_vec", TensorProto.FLOAT, [4]),
        ],
        [helper.make_tensor_value_info("xq", TensorProto.INT8, [1, 4])],
        initializer=[numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")],
    )
    assert _graph_has_per_channel_qdq(g_dyn_scale_vec) is True

    # Declared scale input with dynamic dim -> fail closed True.
    g_dyn_scale_sym = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s_sym", "zp"], ["xq"])],
        "dyn_scale_sym",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("s_sym", TensorProto.FLOAT, ["C"]),
        ],
        [helper.make_tensor_value_info("xq", TensorProto.INT8, [1, 4])],
        initializer=[numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")],
    )
    assert _graph_has_per_channel_qdq(g_dyn_scale_sym) is True

    # Scalar declared scale input -> allowed (False).
    g_scalar_scale = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s_sc", "zp"], ["xq"])],
        "scalar_scale",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("s_sc", TensorProto.FLOAT, []),
        ],
        [helper.make_tensor_value_info("xq", TensorProto.INT8, [1, 4])],
        initializer=[numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")],
    )
    assert _graph_has_per_channel_qdq(g_scalar_scale) is False

    # Unresolved scale with axis attribute -> fail closed True.
    g_axis_scale = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "derived_s", "zp"], ["xq"], axis=1)],
        "axis_scale",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("xq", TensorProto.INT8, [1, 4])],
        initializer=[numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")],
    )
    assert _graph_has_per_channel_qdq(g_axis_scale) is True

    # Unresolved y_zero_point -> fail closed True (cannot prove all-zero).
    g_dyn_zp = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s", "dyn_zp"], ["xq"])],
        "dyn_zp",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("dyn_zp", TensorProto.INT8, [1]),
        ],
        [helper.make_tensor_value_info("xq", TensorProto.INT8, [1, 4])],
        initializer=[numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s")],
    )
    assert _graph_has_asymmetric_qdq(g_dyn_zp) is True


def test_u2r4_f004_jaxort_layernorm_three_outputs() -> None:
    """U2R4-F-004: 3-output LayerNormalization lowers with Y, Mean, and InvStdDev bound."""
    import onnxruntime as ort

    g = helper.make_graph(
        [helper.make_node("LayerNormalization", ["x", "g", "b"], ["y", "mean_o", "inv_std_o"], axis=-1, epsilon=1e-5)],
        "ln3",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4]),
            helper.make_tensor_value_info("mean_o", TensorProto.FLOAT, [2, 1]),
            helper.make_tensor_value_info("inv_std_o", TensorProto.FLOAT, [2, 1]),
        ],
        initializer=[
            numpy_helper.from_array(np.array([1.0, 1.5, 0.5, 2.0], dtype=np.float32), "g"),
            numpy_helper.from_array(np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32), "b"),
        ],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 19)])
    lowered = _lower_unsupported_ops_for_jaxort(m)
    onnx.checker.check_model(lowered)
    produced = {out for n in lowered.graph.node for out in n.output}
    assert {"y", "mean_o", "inv_std_o"}.issubset(produced)
    assert any(n.op_type == "Reciprocal" and n.output[0] == "inv_std_o" for n in lowered.graph.node)

    x_np = np.array([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 2.0, 4.0]], dtype=np.float32)
    ref = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x_np})
    got = ort.InferenceSession(lowered.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x_np})
    for r, g_arr in zip(ref, got):
        assert np.allclose(r, g_arr, atol=1e-5, rtol=1e-5)


def test_u2r4_f005_no_group_unprofiled_and_cache_excludes_profiled(tmp_path: Path) -> None:
    """U2R4-F-005: no-group fast paths run enable_profiling=False; warm-start excludes profiled/non-positive."""
    from markat.resolve.cache import _CacheRecord, _predict_candidate_latency, canonical_model_hash, extract_input_shapes

    # Both in-memory and disk-backed no-group fast paths call oracle with enable_profiling=False.
    flags: list[bool] = []

    class _NoGroupOracle:
        ep_name = "CPUExecutionProvider"

        def benchmark(
            self, _m: Any, _f: Any, warmup_iters: int = 0, timed_iters: int = 1, enable_profiling: bool = False
        ) -> LatencyStats:
            flags.append(enable_profiling)
            return compute_latency_stats([1.5] * max(1, timed_iters))

    plain = _tiny_relu_model()
    s1_empty = Stage1ScreeningResult({}, {}, {})
    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    resolve_whole_graph(plain, s1_empty, _NoGroupOracle(), feed, warmup_iters=0, timed_iters=1)
    ext_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "w"], ["y"])],
            "ext_no_grp",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
            initializer=[numpy_helper.from_array(np.ones((1, 4), dtype=np.float32), "w")],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    from markat.ponnx.external_data import DiskBackedWorkspace

    with DiskBackedWorkspace() as ws:
        resolve_whole_graph(
            ext_model, s1_empty, _NoGroupOracle(), feed,
            warmup_iters=0, timed_iters=1, disk_workspace=ws,
        )
    assert flags == [False, False]

    # Cache warm-start & _predict_candidate_latency exclude enable_profiling=True and non-positive/non-finite.
    fp = HardwareFingerprint(
        os_name="Linux", arch="x86_64", cpu_model="cpu",
        ep_name="CPUExecutionProvider", ep_version="1.0", device_name="d0",
    )
    from markat.resolve.screener import extract_choice_group_candidates

    ponnx = _make_simple_ponnx()
    c0 = extract_choice_group_candidates(ponnx)["g0"][0]
    c_hash = canonical_model_hash(c0)
    c_shapes = extract_input_shapes(c0, None)
    k_prof = TimingCacheKey(c_hash, c_shapes, fp.ep_name, fp.ep_version, fp.fingerprint_id(), enable_profiling=True)
    k_zero = TimingCacheKey(c_hash, c_shapes, fp.ep_name, fp.ep_version, fp.fingerprint_id(), warmup_iters=1, enable_profiling=False)
    k_ok = TimingCacheKey(c_hash, c_shapes, fp.ep_name, fp.ep_version, fp.fingerprint_id(), warmup_iters=2, enable_profiling=False)

    cache = TimingCache(cache_dir=tmp_path / "c")
    cache.put(k_prof, compute_latency_stats([999.0]))
    cache.put(k_zero, LatencyStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1))
    priors_empty = cache.warm_start_priors(ponnx, fp)
    assert priors_empty.total_matched == 0

    # Direct _predict_candidate_latency call also excludes profiled and zero records.
    rec_prof = _CacheRecord(k_prof, compute_latency_stats([999.0]), (), {})
    rec_zero = _CacheRecord(k_zero, LatencyStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1), (), {})
    rec_ok = _CacheRecord(k_ok, compute_latency_stats([3.0]), (), {})
    assert _predict_candidate_latency(c0, [rec_prof, rec_zero]) is None
    assert _predict_candidate_latency(c0, [rec_prof, rec_zero, rec_ok]) == pytest.approx(3.0)

    cache.put(k_ok, compute_latency_stats([3.0]))
    priors_ok = cache.warm_start_priors(ponnx, fp)
    assert priors_ok.predicted_latency_ms["g0"][0] == pytest.approx(3.0)


def test_u2r4_f006_trtexec_and_hil_reject_external_data_bytes() -> None:
    """U2R4-F-006: TrtexecOracle and RemoteHilOracle reject serialized bytes with external data."""
    ext_t = TensorProto()
    ext_t.name = "w"
    ext_t.data_type = TensorProto.FLOAT
    ext_t.dims.extend([4])
    ext_t.data_location = TensorProto.EXTERNAL
    ext_t.external_data.add(key="location", value="w.data")
    m_ext = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "w"], ["y"])],
            "ext_m",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
            initializer=[ext_t],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    raw = m_ext.SerializeToString()

    trt = TrtexecOracle(trtexec_bin="trtexec")
    with pytest.raises(ValueError, match="external data"):
        trt.benchmark(raw, {"x": np.ones(4, dtype=np.float32)}, warmup_iters=0, timed_iters=1)

    hil = RemoteHilOracle(transport=lambda req: compute_latency_stats([1.0]))
    with pytest.raises(ValueError, match="external data"):
        hil.benchmark(raw, {"x": np.ones(4, dtype=np.float32)}, warmup_iters=0, timed_iters=1)


def test_u2r4_f007_trt_recurses_model_functions_and_outputs() -> None:
    """U2R4-F-007: TRT helpers recurse model.functions and scan graph.output precision signals."""
    from markat.resolve.trt import (
        _candidate_precision_tag,
        _has_trt_unsupported_op,
        score_trt_candidate,
    )

    fn_scan = helper.make_function(
        domain="local",
        fname="WrapScan",
        inputs=["x"],
        outputs=["y"],
        nodes=[helper.make_node("Scan", ["x"], ["y"])],
        opset_imports=[helper.make_opsetid("", 19)],
    )
    m_fn_unsup = helper.make_model(
        helper.make_graph(
            [helper.make_node("WrapScan", ["x"], ["y"], domain="local")],
            "m_fn",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid("local", 1)],
        functions=[fn_scan],
    )
    assert _has_trt_unsupported_op(m_fn_unsup) is True
    assert score_trt_candidate(m_fn_unsup) >= 100.0

    # Precision tag reads model.functions ops (QDQ inside function) and graph.output dtypes (FP16 output).
    fn_qdq = helper.make_function(
        domain="local",
        fname="WrapQdq",
        inputs=["x", "s", "z"],
        outputs=["y"],
        nodes=[helper.make_node("QuantizeLinear", ["x", "s", "z"], ["y"])],
        opset_imports=[helper.make_opsetid("", 19)],
    )
    m_fn_qdq = helper.make_model(
        helper.make_graph(
            [helper.make_node("WrapQdq", ["x", "s", "z"], ["y"], domain="local")],
            "m_fn_qdq",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.INT8, [1, 4])],
            initializer=[
                numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "z"),
            ],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid("local", 1)],
        functions=[fn_qdq],
    )
    assert _candidate_precision_tag(m_fn_qdq) == "int8_static_qdq"

    m_out_fp16 = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "m_out_fp16",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 19)],
    )
    assert _candidate_precision_tag(m_out_fp16) == "fp16"


def test_u2r4_f008_bool_rejections() -> None:
    """U2R4-F-008: reject bool in pipeline priors, runner warmup/iters, and TimingCacheKey.from_dict."""
    from markat.resolve.cache import WarmStartPriors
    from markat.resolve.pipeline import _apply_legality_and_trt_filters, _filter_priors_to_allowed

    bad_priors = WarmStartPriors(
        rankings={"g0": [0, 1]},
        predicted_latency_ms={"g0": {0: True, 1: False}},  # type: ignore[dict-item]
        matched_groups={"g0": 2},
        total_matched=2,
    )
    filt, ok = _filter_priors_to_allowed(bad_priors, {"g0": [0, 1]})
    assert ok is False
    assert filt.total_matched == 0

    filt_none, ok_none = _filter_priors_to_allowed(bad_priors, None)
    assert ok_none is False
    assert filt_none.matched_groups["g0"] == 2

    # local_matched in _apply_legality_and_trt_filters rejects bool and non-positive.
    ponnx = _make_simple_ponnx()
    c0 = _tiny_relu_model()
    seen_priors: list[Any] = []
    with patch("markat.resolve.pipeline.prune_trt_candidates") as mock_prune:
        mock_prune.side_effect = lambda _c, **kw: (seen_priors.append(kw["warm_start_priors"]) or ({"g0": [0]}, {"g0": {0: 1.0}}))
        _apply_legality_and_trt_filters(
            ponnx,
            {"g0": [c0, c0]},
            canonical_ep="TensorrtExecutionProvider",
            active_profile=None,
            probe_ep=False,
            use_trt=True,
            trt_prune_candidates=True,
            trt_max_candidates_per_group=1,
            priors=WarmStartPriors(
                rankings={"g0": [0, 1]},
                predicted_latency_ms={"g0": {0: True, 1: 0.0}},  # type: ignore[dict-item]
                matched_groups={"g0": 2},
                total_matched=2,
            ),
        )
    assert seen_priors[0].matched_groups["g0"] == 0

    with pytest.raises(ValueError, match="warmup"):
        benchmark_onnx_artifact(c0, {"x": np.ones((1, 4), dtype=np.float32)}, warmup=True, iters=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="iters"):
        benchmark_onnx_artifact(c0, {"x": np.ones((1, 4), dtype=np.float32)}, warmup=0, iters=True)  # type: ignore[arg-type]

    base_d = TimingCacheKey("h", {"x": (1, 4)}, "CPUExecutionProvider", "1.0", "dev").to_dict()
    for field_name, bad_val in [("warmup_iters", True), ("timed_iters", False), ("enable_profiling", "false")]:
        bad_d = dict(base_d)
        bad_d[field_name] = bad_val
        with pytest.raises(ValueError, match=field_name):
            TimingCacheKey.from_dict(bad_d)


def test_u2r4_f009_f010_infer_ep_chain_and_exports() -> None:
    """U2R4-F-009 & F-010: _infer_ep_from_oracle walks chain; oracle.__all__ exports chain helpers."""
    import markat.benchmark.oracle as oracle_mod
    from markat.resolve.cache import _infer_ep_from_oracle

    assert "iter_oracle_chain" in oracle_mod.__all__
    assert "unwrap_oracle" in oracle_mod.__all__

    inner = types.SimpleNamespace(providers=["CUDAExecutionProvider"])
    nested = types.SimpleNamespace(oracle=types.SimpleNamespace(_oracle=inner))
    assert _infer_ep_from_oracle(nested) == "CUDAExecutionProvider"

    fp_trt = HardwareFingerprint("Linux", "x86_64", "cpu", "TensorrtExecutionProvider", "1.0", "g0")
    cached_trt = CachedRuntimeOracle(oracle_mod.MockRuntimeOracle(), TimingCache(), fingerprint=fp_trt)
    assert _infer_ep_from_oracle(types.SimpleNamespace(oracle=cached_trt)) == "TensorrtExecutionProvider"


def test_u2r4_f011_profiling_gated_on_multi_group_and_budget() -> None:
    """U2R4-F-011: dedicated profiling call is skipped for 1-group or exhausted budget (mem & disk)."""
    ponnx = _make_simple_ponnx()
    calls_1g: list[bool] = []

    class _ProfOracle:
        ep_name = "CPUExecutionProvider"
        supports_profiling = True

        def benchmark(
            self, _m: Any, _f: Any, warmup_iters: int = 0, timed_iters: int = 1, enable_profiling: bool = False
        ) -> LatencyStats:
            calls_1g.append(enable_profiling)
            return compute_latency_stats([1.0] * max(1, timed_iters), profile_trace_opt=None)

    s1 = Stage1ScreeningResult({"g0": 0}, {"g0": [0, 1]}, {"g0": 1.0})
    feed = {"x": np.ones((1, 4), dtype=np.float32)}
    resolve_whole_graph(ponnx, s1, _ProfOracle(), feed, max_evaluations=4, warmup_iters=0, timed_iters=1)
    assert True not in calls_1g

    from markat.ponnx.external_data import DiskBackedWorkspace

    calls_1g.clear()
    with DiskBackedWorkspace() as ws:
        resolve_whole_graph(
            ponnx, s1, _ProfOracle(), feed,
            max_evaluations=4, warmup_iters=0, timed_iters=1, disk_workspace=ws,
        )
    assert True not in calls_1g

    # 2-group ponnx with exhausted budget (max_evaluations=1 -> only baseline runs).
    c0_a = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["h"], name="c0a")], "c0a",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 4])],
    )
    c0_b = helper.make_graph(
        [helper.make_node("Relu", ["h"], ["y"], name="c0b")], "c0b",
        [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    s0 = make_choice_site_node("s0", "g0", [c0_a], [{}], inputs=["x"], outputs=["h"])
    s1_n = make_choice_site_node("s1", "g1", [c0_b], [{}], inputs=["h"], outputs=["y"])
    ponnx_2g = helper.make_model(
        helper.make_graph(
            [s0, s1_n], "p2b",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    s1_2g = Stage1ScreeningResult({"g0": 0, "g1": 0}, {"g0": [0], "g1": [0]}, {"g0": 0.5, "g1": 0.5})
    calls_1g.clear()
    resolve_whole_graph(ponnx_2g, s1_2g, _ProfOracle(), feed, max_evaluations=1, warmup_iters=0, timed_iters=1)
    assert True not in calls_1g

    calls_1g.clear()
    with DiskBackedWorkspace() as ws:
        resolve_whole_graph(
            ponnx_2g, s1_2g, _ProfOracle(), feed,
            max_evaluations=1, warmup_iters=0, timed_iters=1, disk_workspace=ws,
        )
    assert True not in calls_1g


def test_u2r4_f012_resolve_regimes_shares_resolved_trt_cache_dir(tmp_path: Path) -> None:
    """U2R4-F-012: resolve_regimes uses resolve_trt_cache_dir and passes it to create_oracle & resolve_ponnx."""
    from markat.resolve.regimes import resolve_regimes as rr_fn

    c0 = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "c0",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    c1 = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])], "c1",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    ponnx = helper.make_model(
        helper.make_graph(
            [make_choice_site_node("s0", "g0", [c0, c1], [{}, {}], inputs=["x"], outputs=["y"])],
            "p_reg",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 4])],
        ),
        ir_version=10,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
    )
    seen_create_dir: list[Any] = []
    seen_resolve_dir: list[Any] = []

    class _TrtStub:
        ep_name = "TensorrtExecutionProvider"
        providers = [("TensorrtExecutionProvider", {})]

        def run_outputs(self, _m: Any, feed: Any) -> list[np.ndarray]:
            return [np.maximum(0.0, feed["x"])]

        def benchmark(self, _m: Any, _f: Any, **_kw: Any) -> LatencyStats:
            return compute_latency_stats([1.0])

    def _fake_create_oracle(*_a: Any, **kw: Any) -> Any:
        seen_create_dir.append(kw.get("trt_cache_dir"))
        return _TrtStub()

    def _fake_resolve_ponnx(*_a: Any, **kw: Any) -> Any:
        seen_resolve_dir.append(kw.get("trt_cache_dir"))
        return types.SimpleNamespace(
            winning_model=_tiny_relu_model(),
            stage2_result=types.SimpleNamespace(winning_stats=compute_latency_stats([1.0])),
            fingerprint=HardwareFingerprint("Linux", "x86_64", "cpu", "TensorrtExecutionProvider", "1.0", "g0"),
        )

    cache_dir = tmp_path / "shared_cache"
    with (
        patch("markat.resolve.regimes.create_oracle", side_effect=_fake_create_oracle),
        patch("markat.resolve.regimes.resolve_ponnx", side_effect=_fake_resolve_ponnx),
    ):
        rr_fn(
            ponnx,
            [RegimeSpec(name="b1", input_shapes={"x": [1, 4]})],
            output_dir=tmp_path / "out",
            backend="trt",
            cache_dir=cache_dir,
        )
    expected = cache_dir / "trt"
    assert expected.is_dir()
    assert seen_create_dir == [expected]
    assert seen_resolve_dir == [expected]


def test_u2r4_post_pass_qdq_scale_fail_closed_session_cfg_and_complex_latency() -> None:
    """Cover final U2 diff-scoped findings: unresolved/corrupt QDQ scale, cfg precedence, complex128."""
    import onnxruntime as ort
    from markat.benchmark.runner import _extract_session_config_entries
    from markat.resolve.cache import _extract_provider_options_from_oracle
    from markat.resolve.legality import _graph_has_per_channel_qdq, _tensor_numel
    from markat.resolve.pipeline import _is_valid_positive_latency
    from markat.resolve.stage2 import _run_parity_outputs

    # F-001: unresolved QDQ scale without value_info and without explicit axis fails closed.
    g_unres = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s_dyn"], ["y"])],
        "g_unres_no_axis",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.INT8, [1, 4])],
    )
    assert _graph_has_per_channel_qdq(g_unres) is True

    # F-002: corrupt scale tensor with non-empty dims=[1] and truncated raw_data fails closed.
    bad_scale = TensorProto()
    bad_scale.name = "s_bad"
    bad_scale.data_type = TensorProto.FLOAT
    bad_scale.dims.append(1)
    bad_scale.raw_data = b"\x01\x02"
    assert _tensor_numel(bad_scale) is None
    g_corrupt = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s_bad"], ["y"])],
        "g_corrupt_scale",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.INT8, [1, 4])],
        initializer=[bad_scale],
    )
    assert _graph_has_per_channel_qdq(g_corrupt) is True

    # F-004: outer session_options overrides inner session_config_entries consistently.
    so_outer = ort.SessionOptions()
    so_outer.add_session_config_entry("session.use_env_allocators", "1")
    inner_o = types.SimpleNamespace(
        providers=["CPUExecutionProvider"],
        session_config_entries={
            "session.use_env_allocators": "0",
            "session.intra_op.allow_spinning": "0",
        },
    )
    outer_o = types.SimpleNamespace(oracle=inner_o, session_options=so_outer)
    expected_cfg = {
        "session.use_env_allocators": "1",
        "session.intra_op.allow_spinning": "0",
    }
    assert _extract_session_config_entries(outer_o) == expected_cfg
    opts = dict(_extract_provider_options_from_oracle(outer_o))
    assert opts["__session_config__:session.use_env_allocators"] == "1"
    assert opts["__session_config__:session.intra_op.allow_spinning"] == "0"
    captured_kw: list[dict[str, Any]] = []
    with patch(
        "markat.resolve.stage2._run_ort_outputs",
        side_effect=lambda *_a, **kw: (captured_kw.append(kw) or [np.zeros((1, 4), dtype=np.float32)]),
    ):
        _run_parity_outputs(_tiny_relu_model(), {"x": np.zeros((1, 4), dtype=np.float32)}, ["CPUExecutionProvider"], oracle=outer_o)
    assert captured_kw[0]["session_config_entries"] == expected_cfg

    # F-005: np.complexfloating rejected cleanly without raising TypeError.
    assert _is_valid_positive_latency(np.complex128(1 + 0j)) is False
    assert _is_valid_positive_latency(np.float32(1.5)) is True


def test_jaxort_hardswish_lowering_matches_torch_parity() -> None:
    import onnxruntime as ort
    from markat.benchmark.oracle import _lower_unsupported_ops_for_jaxort

    x_np = np.linspace(-6.0, 6.0, 17, dtype=np.float32).reshape(1, 17)
    g = helper.make_graph(
        [helper.make_node("HardSwish", ["x"], ["y"], name="hs0")],
        "hs_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 17])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 17])],
    )
    m = helper.make_model(g, ir_version=10, opset_imports=[helper.make_opsetid("", 18)])
    lowered = _lower_unsupported_ops_for_jaxort(m)
    assert all(n.op_type != "HardSwish" for n in lowered.graph.node)
    sess = ort.InferenceSession(lowered.SerializeToString(), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": x_np})[0]
    ref = torch.nn.functional.hardswish(torch.from_numpy(x_np)).numpy()
    assert np.allclose(got, ref, atol=1e-6, rtol=1e-6)



