# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free CI tests for MKT-1823 AV Trajectory Prediction Benchmark & Zero-Regression Proof."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "suite_av_trajectory", _ROOT / "benchmarks" / "suite_av_trajectory.py"
)
assert _spec is not None and _spec.loader is not None
_suite = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _suite
_spec.loader.exec_module(_suite)

AvAgentMapCrossAttention = _suite.AvAgentMapCrossAttention
AvBenchmarkResult = _suite.AvBenchmarkResult
AvMultiModeTrajectoryDecoder = _suite.AvMultiModeTrajectoryDecoder
AvPolylineMapEncoder = _suite.AvPolylineMapEncoder
AvTrajectoryPredictor = _suite.AvTrajectoryPredictor
av_benchmark_main = _suite.main
make_av_example_inputs = _suite.make_av_example_inputs
run_av_trajectory_benchmark = _suite.run_av_trajectory_benchmark
from markat.benchmark.oracle import (
    LatencyStats,
    MockRuntimeOracle,
    OrtEpOracle,
    compute_latency_stats,
)
from markat.ponnx import (
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    export_ponnx,
    materialize_onnx,
    validate_ponnx,
)
from markat.resolve import RegimeSpec, resolve_regimes


class _AotRegressionMockOracle:
    """Deterministic oracle where legacy AOT's choice regresses while Option 0 is fast."""

    ep_name = "CPUExecutionProvider"

    def __init__(self, baseline_ms: float = 4.0, regressed_ms: float = 9.5) -> None:
        self.baseline_ms = baseline_ms
        self.regressed_ms = regressed_ms

    def benchmark(
        self,
        model_path_or_proto: Path | str | onnx.ModelProto,
        input_feed: object,
        warmup_iters: int = 10,
        timed_iters: int = 50,
        enable_profiling: bool = False,
    ) -> LatencyStats:
        _ = (input_feed, warmup_iters, enable_profiling)
        model = (
            onnx.load(str(model_path_or_proto))
            if isinstance(model_path_or_proto, (str, Path))
            else model_path_or_proto
        )
        # Non-baseline candidates in this e-graph introduce extra Reshape/Transpose/Gemm
        # nodes or different node counts; penalize any deviation from baseline node count.
        node_count = len(model.graph.node)
        if not hasattr(self, "_baseline_nodes"):
            self._baseline_nodes = node_count
        latency = self.baseline_ms if node_count == self._baseline_nodes else self.regressed_ms
        samples = np.full(max(timed_iters, 2), latency, dtype=np.float64)
        return compute_latency_stats(samples, seed=0)


def _baseline_choices(ponnx_model: onnx.ModelProto) -> dict[str, int]:
    """Return ``{group_id: 0}`` for every ChoiceSite group in ``ponnx_model``."""
    choices: dict[str, int] = {}
    for node in ponnx_model.graph.node:
        if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN:
            for attr in node.attribute:
                if attr.name == "choice_group_id":
                    choices[attr.s.decode("utf-8")] = 0
    return choices


def _assert_ort_matches_pytorch(
    pt_model: torch.nn.Module,
    onnx_model: onnx.ModelProto,
    inputs: tuple[torch.Tensor, ...],
    *,
    atol: float = 1e-4,
) -> None:
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(*inputs)
    pt_tensors = list(pt_out) if isinstance(pt_out, (tuple, list)) else [pt_out]

    sess = ort.InferenceSession(
        onnx_model.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    feed = {
        inp.name: t.detach().cpu().numpy()
        for inp, t in zip(onnx_model.graph.input, inputs)
    }
    ort_outs = sess.run(None, feed)
    assert len(ort_outs) == len(pt_tensors)
    for pt_t, ort_arr in zip(pt_tensors, ort_outs):
        np.testing.assert_allclose(
            ort_arr,
            pt_t.detach().cpu().numpy(),
            rtol=1e-4,
            atol=atol,
        )


def test_av_component_models_export_and_validate_ponnx() -> None:
    """Each AV sub-architecture exports a valid .ponnx with ChoiceSite candidates."""
    torch.manual_seed(0)

    poly_enc = AvPolylineMapEncoder(in_dim=8, hidden_dim=32).eval()
    poly_in = (torch.randn(1, 6, 8, 8),)
    poly_ponnx, poly_report = export_ponnx(poly_enc, poly_in, max_k=4)
    assert validate_ponnx(poly_ponnx).valid
    assert poly_report.choice_site_count >= 1
    poly_base, _ = materialize_onnx(poly_ponnx, _baseline_choices(poly_ponnx))
    _assert_ort_matches_pytorch(poly_enc, poly_base, poly_in)

    cross_attn = AvAgentMapCrossAttention(hidden_dim=32, num_heads=4).eval()
    attn_in = (
        torch.randn(1, 4, 32),
        torch.randn(1, 6, 32),
        torch.zeros(1, 1, 4, 6),
    )
    attn_ponnx, attn_report = export_ponnx(cross_attn, attn_in, max_k=4)
    assert validate_ponnx(attn_ponnx).valid
    assert attn_report.choice_site_count >= 1
    attn_base, _ = materialize_onnx(attn_ponnx, _baseline_choices(attn_ponnx))
    _assert_ort_matches_pytorch(cross_attn, attn_base, attn_in)

    decoder = AvMultiModeTrajectoryDecoder(hidden_dim=32, num_modes=6, horizon=12).eval()
    dec_in = (torch.randn(1, 4, 32),)
    dec_ponnx, dec_report = export_ponnx(decoder, dec_in, max_k=4)
    assert validate_ponnx(dec_ponnx).valid
    assert dec_report.choice_site_count >= 1
    dec_base, _ = materialize_onnx(dec_ponnx, _baseline_choices(dec_ponnx))
    _assert_ort_matches_pytorch(decoder, dec_base, dec_in)


def test_av_predictor_candidate_branches_execute_on_ort_cpu() -> None:
    """Every candidate branch in AvTrajectoryPredictor .ponnx executes cleanly on ORT CPU."""
    torch.manual_seed(1)
    model = AvTrajectoryPredictor(
        agent_in_dim=10,
        map_in_dim=8,
        hidden_dim=32,
        num_heads=4,
        num_layers=2,
        num_modes=4,
        horizon=10,
    ).eval()
    inputs = make_av_example_inputs(
        batch=1,
        num_agents=4,
        num_polylines=6,
        points_per_polyline=5,
        agent_in_dim=10,
        map_in_dim=8,
        seed=1,
    )
    ponnx_model, report = export_ponnx(model, inputs, max_k=3)
    assert validate_ponnx(ponnx_model).valid
    assert report.choice_site_count >= 2
    assert report.choice_group_count <= report.choice_site_count

    max_cands = 0
    for node in ponnx_model.graph.node:
        if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN:
            for attr in node.attribute:
                if attr.name == "candidates":
                    max_cands = max(max_cands, len(attr.graphs))
    assert max_cands >= 2

    for cand_idx in range(min(max_cands, 3)):
        mat_model, _ = materialize_onnx(
            ponnx_model,
            {
                attr.s.decode("utf-8"): min(cand_idx, len(cands_attr.graphs) - 1)
                for node in ponnx_model.graph.node
                if node.op_type == CHOICE_SITE_OP and node.domain == PONNX_DOMAIN
                for attr in node.attribute
                if attr.name == "choice_group_id"
                for cands_attr in node.attribute
                if cands_attr.name == "candidates"
            },
        )
        _assert_ort_matches_pytorch(model, mat_model, inputs)


def test_av_zero_regression_proof_mock_oracle_and_aot_regression() -> None:
    """MockRuntimeOracle and AOT-regression oracle prove Stage-2 zero regression."""
    torch.manual_seed(2)
    model = AvTrajectoryPredictor(
        hidden_dim=32,
        num_heads=4,
        num_layers=2,
        num_modes=4,
        horizon=8,
    ).eval()
    inputs = make_av_example_inputs(
        batch=1,
        num_agents=4,
        num_polylines=6,
        points_per_polyline=5,
        seed=2,
    )

    mock_res = run_av_trajectory_benchmark(
        model,
        inputs,
        oracle=MockRuntimeOracle(base_latency_ms=5.0, jitter_ms=0.0, seed=0),
        max_k=3,
        budget=6,
        initial_iters=2,
        max_iters=3,
        warmup_iters=1,
    )
    assert isinstance(mock_res, AvBenchmarkResult)
    assert mock_res.ponnx_valid is True
    assert mock_res.resolved_p50_ms <= mock_res.baseline_p50_ms
    assert mock_res.ort_max_abs_diff < 1e-4

    # When legacy AOT picks a candidate that regresses on target, markat resolve
    # recovers via Stage-2 monotonicity floor and records speedup > 1.0 vs AOT.
    aot_reg_res = run_av_trajectory_benchmark(
        model,
        inputs,
        oracle=_AotRegressionMockOracle(baseline_ms=4.0, regressed_ms=9.5),
        max_k=3,
        budget=6,
        initial_iters=2,
        max_iters=3,
        warmup_iters=1,
    )
    assert aot_reg_res.resolved_p50_ms <= aot_reg_res.baseline_p50_ms
    assert aot_reg_res.legacy_aot_p50_ms >= aot_reg_res.resolved_p50_ms
    assert aot_reg_res.speedup_vs_legacy_aot >= 1.0
    assert aot_reg_res.ort_max_abs_diff < 1e-4


def test_av_zero_regression_proof_ort_ep_oracle() -> None:
    """Real OrtEpOracle CPU execution proves resolved_p50 <= baseline_p50 and ORT parity."""
    torch.manual_seed(3)
    model = AvTrajectoryPredictor(
        hidden_dim=32,
        num_heads=4,
        num_layers=1,
        num_modes=4,
        horizon=8,
    ).eval()
    inputs = make_av_example_inputs(
        batch=1,
        num_agents=4,
        num_polylines=6,
        points_per_polyline=4,
        seed=3,
    )
    ort_oracle = OrtEpOracle(
        providers=["CPUExecutionProvider"],
        adaptive_warmup=False,
        warmup_cv_threshold=0.5,
    )
    res = run_av_trajectory_benchmark(
        model,
        inputs,
        oracle=ort_oracle,
        max_k=3,
        budget=4,
        initial_iters=2,
        max_iters=3,
        warmup_iters=1,
    )
    assert res.ponnx_valid is True
    assert res.choice_site_count >= 1
    assert res.resolved_p50_ms <= res.baseline_p50_ms
    assert res.speedup_vs_baseline >= 1.0
    assert res.ort_max_abs_diff < 1e-4


def test_av_multi_regime_dispatch_integration(tmp_path: Path) -> None:
    """AvTrajectoryPredictor .ponnx resolves across multiple AV traffic regimes."""
    torch.manual_seed(4)
    model = AvTrajectoryPredictor(
        hidden_dim=32,
        num_heads=4,
        num_layers=1,
        num_modes=4,
        horizon=8,
    ).eval()
    inputs = make_av_example_inputs(
        batch=1,
        num_agents=4,
        num_polylines=6,
        points_per_polyline=4,
        seed=4,
    )
    ponnx_model, _ = export_ponnx(model, inputs, max_k=3)
    input_names = [inp.name for inp in ponnx_model.graph.input]
    regimes = [
        RegimeSpec(
            name="urban_dense",
            input_shapes={
                input_names[0]: (1, 4, 10),
                input_names[1]: (1, 6, 4, 8),
                input_names[2]: (1, 1, 4, 6),
            },
        ),
        RegimeSpec(
            name="highway_sparse",
            input_shapes={
                input_names[0]: (1, 4, 10),
                input_names[1]: (1, 6, 4, 8),
                input_names[2]: (1, 1, 4, 6),
            },
        ),
    ]
    manifest = resolve_regimes(
        ponnx_model,
        regimes,
        oracle=MockRuntimeOracle(base_latency_ms=3.0, jitter_ms=0.0, seed=0),
        output_dir=tmp_path / "regimes",
        model_name="av_pred",
        budget=4,
        initial_iters=2,
        max_iters=3,
        warmup_iters=1,
    )
    assert manifest.default_regime == "urban_dense"
    assert len(manifest.regimes) == 2
    for artifact in manifest.regimes:
        assert Path(artifact.onnx_path).exists()
        assert Path(artifact.lock_path).exists()
        loaded = onnx.load(str(artifact.onnx_path))
        _assert_ort_matches_pytorch(model, loaded, inputs)


def test_av_benchmark_cli_and_invalid_inputs(tmp_path: Path) -> None:
    """CLI entrypoint writes JSON and invalid parameters raise ValueError."""
    with pytest.raises(ValueError, match="divisible by num_heads"):
        AvAgentMapCrossAttention(hidden_dim=32, num_heads=5)

    with pytest.raises(ValueError, match="max_k must be >= 1"):
        run_av_trajectory_benchmark(max_k=0)

    with pytest.raises(ValueError, match="budget must be an integer >= 1"):
        run_av_trajectory_benchmark(
            oracle=MockRuntimeOracle(base_latency_ms=5.0, jitter_ms=0.0),
            budget=0,
        )

    json_out = tmp_path / "av_bench.json"
    rc = av_benchmark_main(
        [
            "--oracle",
            "mock",
            "--budget",
            "4",
            "--max-k",
            "2",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["ponnx_valid"] is True
    assert payload["resolved_p50_ms"] <= payload["baseline_p50_ms"]
