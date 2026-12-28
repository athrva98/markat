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


def _tiny_relu_model(name: str = "m", opset: int = 19) -> onnx.ModelProto:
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
    assert "rust_extension_available" in script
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

    # _cmd_local writes non-ok status and returns 1 when speedup < 1.00x.
    out_json = tmp_path / "shard.json"
    with patch("markat.resolve.legality.probe_ep_capabilities") as mock_probe, patch.object(
        gate, "_paired_interleaved_p50", return_value=(5.0, 10.0)
    ):
        mock_probe.return_value = EpProbeResult(ep_name="CPUExecutionProvider", active=True)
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
        opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid(PONNX_DOMAIN, PONNX_OPSET_VERSION)],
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
    allowed, _seeds, leg_filt, _bseed, pruned, _tseed = _apply_legality_and_trt_filters(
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
