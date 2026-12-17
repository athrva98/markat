# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1823: End-to-End AV Trajectory Prediction Benchmark Suite & Zero-Regression Proof.

Implements representative Autonomous Vehicle (AV) trajectory prediction
architectures and a hardware-in-the-loop resolution benchmark harness:

* :class:`AvPolylineMapEncoder` — VectorNet/PointNet-style polyline MLP encoder
  with LayerNorm and point-axis max pooling.
* :class:`AvAgentMapCrossAttention` — Masked multi-agent / map cross-attention
  block with scaled dot-product attention and feed-forward network.
* :class:`AvMultiModeTrajectoryDecoder` — K-mode trajectory & mode-probability
  decoder head, launch-bound at ``batch=1``.
* :class:`AvTrajectoryPredictor` — End-to-end predictor combining the polyline
  map encoder, stacked agent-map cross-attention blocks, and K-mode decoder.
* :func:`run_av_trajectory_benchmark` — Compares Baseline ``.onnx`` (Option 0),
  Legacy AOT scalar-cost ``.onnx``, and ``markat resolve`` ``.onnx`` over
  ``.ponnx`` using :class:`~markat.benchmark.oracle.OrtEpOracle` or
  :class:`~markat.benchmark.oracle.MockRuntimeOracle`, asserting zero regression
  (``resolved_p50 <= baseline_p50``) via Stage-2's monotonicity floor and
  recording speedup vs. legacy AOT when legacy AOT regresses.

Run from the repository root::

    python benchmarks/suite_av_trajectory.py [--oracle mock|ort] [--budget 12]
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT / "src", ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from markat.backends.profiles import TargetBackendProfile  # noqa: E402
from markat.benchmark.oracle import (  # noqa: E402
    MockRuntimeOracle,
    OrtEpOracle,
    RuntimeOracle,
)
from markat.ponnx import (  # noqa: E402
    CHOICE_SITE_OP,
    PONNX_DOMAIN,
    export_ponnx,
    materialize_onnx,
    validate_ponnx,
)
from markat.resolve import resolve_ponnx  # noqa: E402


class _DualMatmulBranch(nn.Module):
    """Parallel matmul projections concatenated along the feature axis."""

    def __init__(self, in_dim: int, out_a: int, out_b: int) -> None:
        super().__init__()
        self.w_a = nn.Parameter(torch.randn(in_dim, out_a) * 0.02)
        self.w_b = nn.Parameter(torch.randn(in_dim, out_b) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [torch.matmul(x, self.w_a), torch.matmul(x, self.w_b)],
            dim=-1,
        )


class AvPolylineMapEncoder(nn.Module):
    """PointNet/polyline MLP encoder + LayerNorm + point-axis max pooling."""

    def __init__(self, in_dim: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        half = hidden_dim // 2
        self.mlp1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.dual_branch = _DualMatmulBranch(hidden_dim, half, half)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, polyline_feats: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, P, N, in_dim)`` polylines into ``(B, P, hidden_dim)`` tokens."""
        h = self.mlp1(polyline_feats)
        dual = self.dual_branch(h)
        encoded = F.relu(self.norm2(dual))
        pooled = encoded.amax(dim=-2)
        return self.proj(pooled)


class AvAgentMapCrossAttention(nn.Module):
    """Masked multi-agent / map cross-attention + FFN block."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_heads: int = 4,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.ffn_expand = _DualMatmulBranch(hidden_dim, hidden_dim, hidden_dim)
        self.ffn_act = nn.GELU()
        self.ffn_out = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        agent_tokens: torch.Tensor,
        map_tokens: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-attend ``agent_tokens`` ``(B, A, D)`` onto ``map_tokens`` ``(B, P, D)``."""
        q = (
            self.q_proj(agent_tokens)
            .unflatten(-1, (self.num_heads, self.head_dim))
            .transpose(1, 2)
        )
        k = (
            self.k_proj(map_tokens)
            .unflatten(-1, (self.num_heads, self.head_dim))
            .transpose(1, 2)
        )
        v = (
            self.v_proj(map_tokens)
            .unflatten(-1, (self.num_heads, self.head_dim))
            .transpose(1, 2)
        )

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        attn_weights = F.softmax(scores + attn_mask, dim=-1)
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().flatten(-2)
        h = self.norm1(agent_tokens + self.out_proj(attn_out))
        ffn_hidden = self.ffn_act(self.ffn_expand(h))
        return self.norm2(h + self.ffn_out(ffn_hidden))


class AvMultiModeTrajectoryDecoder(nn.Module):
    """K-mode trajectory decoder head, launch-bound at ``batch=1``."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_modes: int = 6,
        horizon: int = 30,
        coord_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.horizon = horizon
        self.coord_dim = coord_dim

        self.mode_embed = nn.Parameter(torch.zeros(1, 1, num_modes, hidden_dim))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head_proj = _DualMatmulBranch(hidden_dim, horizon * coord_dim, 1)

    def forward(
        self,
        context_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode ``(B, A, D)`` into ``trajectories`` ``(B, A, K, T, 2)`` and ``mode_probs`` ``(B, A, K)``."""
        mode_ctx = self.mlp(context_tokens.unsqueeze(-2) + self.mode_embed)
        head_out = self.head_proj(mode_ctx)
        traj_dim = self.horizon * self.coord_dim
        trajectories = head_out[:, :, :, :traj_dim].unflatten(
            -1, (self.horizon, self.coord_dim)
        )
        mode_logits = head_out[:, :, :, traj_dim]
        mode_probs = F.softmax(mode_logits, dim=-1)
        return trajectories, mode_probs


class AvTrajectoryPredictor(nn.Module):
    """End-to-end AV trajectory predictor combining map encoder, cross-attention, and K-mode decoder."""

    def __init__(
        self,
        agent_in_dim: int = 10,
        map_in_dim: int = 8,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_modes: int = 6,
        horizon: int = 30,
    ) -> None:
        super().__init__()
        self.agent_encoder = nn.Sequential(
            nn.Linear(agent_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.agent_dual = _DualMatmulBranch(hidden_dim, hidden_dim // 2, hidden_dim // 2)
        self.map_encoder = AvPolylineMapEncoder(in_dim=map_in_dim, hidden_dim=hidden_dim)
        self.cross_attn_layers = nn.ModuleList(
            [
                AvAgentMapCrossAttention(hidden_dim=hidden_dim, num_heads=num_heads)
                for _ in range(num_layers)
            ]
        )
        self.context_dual = _DualMatmulBranch(hidden_dim, hidden_dim // 2, hidden_dim // 2)
        self.decoder = AvMultiModeTrajectoryDecoder(
            hidden_dim=hidden_dim,
            num_modes=num_modes,
            horizon=horizon,
        )

    def forward(
        self,
        agent_feats: torch.Tensor,
        polyline_feats: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict K-mode future trajectories and mode probabilities."""
        agent_tokens = self.agent_dual(self.agent_encoder(agent_feats))
        map_tokens = self.map_encoder(polyline_feats)
        for layer in self.cross_attn_layers:
            agent_tokens = layer(agent_tokens, map_tokens, attn_mask)
        return self.decoder(self.context_dual(agent_tokens))


@dataclass(frozen=True)
class AvBenchmarkResult:
    """Structured result from :func:`run_av_trajectory_benchmark`."""

    model_name: str
    ponnx_valid: bool
    choice_site_count: int
    choice_group_count: int
    total_candidates: int
    baseline_p50_ms: float
    legacy_aot_p50_ms: float
    resolved_p50_ms: float
    speedup_vs_baseline: float
    speedup_vs_legacy_aot: float
    legacy_aot_regressed: bool
    fell_back_to_baseline: bool
    winning_choices: dict[str, int]
    legacy_aot_choices: dict[str, int]
    ort_max_abs_diff: float


def make_av_example_inputs(
    *,
    batch: int = 1,
    num_agents: int = 8,
    num_polylines: int = 16,
    points_per_polyline: int = 10,
    agent_in_dim: int = 10,
    map_in_dim: int = 8,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create deterministic launch-bound AV example inputs."""
    gen = torch.Generator().manual_seed(seed)
    agent_feats = torch.randn(batch, num_agents, agent_in_dim, generator=gen)
    polyline_feats = torch.randn(
        batch, num_polylines, points_per_polyline, map_in_dim, generator=gen
    )
    attn_mask = torch.zeros(batch, 1, num_agents, num_polylines, dtype=torch.float32)
    return (agent_feats, polyline_feats, attn_mask)


def _select_legacy_aot_choices(ponnx_model: onnx.ModelProto) -> dict[str, int]:
    """Pick the legacy AOT scalar-cost choice per group from ``ChoiceSite`` metadata."""
    choices: dict[str, int] = {}
    for node in ponnx_model.graph.node:
        if node.op_type != CHOICE_SITE_OP or node.domain != PONNX_DOMAIN:
            continue
        group_id = ""
        num_cands = 0
        meta_json = ""
        for attr in node.attribute:
            if attr.name == "choice_group_id":
                group_id = attr.s.decode("utf-8")
            elif attr.name == "candidates":
                num_cands = len(attr.graphs)
            elif attr.name == "candidate_meta_json":
                meta_json = attr.s.decode("utf-8")
        if not group_id or group_id in choices or num_cands == 0:
            continue

        best_idx = 1 if num_cands > 1 else 0
        if meta_json:
            try:
                parsed = json.loads(meta_json)
            except ValueError:
                parsed = []
            if isinstance(parsed, list) and len(parsed) == num_cands:
                # Legacy AOT minimizes scalar cost sum(cost_vec) and prefers
                # transformed candidates (idx > 0) on ties.
                scored = [
                    (
                        sum(float(x) for x in item.get("cost_vec", (0.0,))),
                        0 if idx > 0 else 1,
                        idx,
                    )
                    for idx, item in enumerate(parsed)
                    if isinstance(item, Mapping)
                ]
                if scored:
                    best_idx = min(scored)[2]
        choices[group_id] = best_idx
    return choices


def _build_ort_input_feed(
    onnx_model: onnx.ModelProto,
    example_inputs: tuple[torch.Tensor, ...],
) -> dict[str, np.ndarray]:
    """Bind PyTorch example tensors to ONNX graph input names."""
    return {
        inp.name: tensor.detach().cpu().numpy()
        for inp, tensor in zip(onnx_model.graph.input, example_inputs)
    }


def _verify_ort_parity(
    pt_model: nn.Module,
    onnx_model: onnx.ModelProto,
    example_inputs: tuple[torch.Tensor, ...],
) -> float:
    """Execute ``onnx_model`` on ORT CPU EP and return max abs diff vs PyTorch."""
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(*example_inputs)
    pt_tensors = list(pt_out) if isinstance(pt_out, (tuple, list)) else [pt_out]

    sess = ort.InferenceSession(
        onnx_model.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    feed = _build_ort_input_feed(onnx_model, example_inputs)
    ort_outs = sess.run(None, feed)
    if len(ort_outs) != len(pt_tensors):
        raise AssertionError(
            f"Output count mismatch: PyTorch={len(pt_tensors)}, ORT={len(ort_outs)}"
        )
    max_diff = 0.0
    for pt_t, ort_arr in zip(pt_tensors, ort_outs):
        diff = float(np.max(np.abs(pt_t.detach().cpu().numpy() - ort_arr)))
        max_diff = max(max_diff, diff)
    return max_diff


def run_av_trajectory_benchmark(
    model: nn.Module | None = None,
    example_inputs: tuple[torch.Tensor, ...] | None = None,
    *,
    model_name: str = "AvTrajectoryPredictor",
    oracle: RuntimeOracle | None = None,
    target_profile: TargetBackendProfile | None = None,
    max_k: int = 4,
    budget: int = 12,
    initial_iters: int = 2,
    max_iters: int = 4,
    warmup_iters: int = 1,
    seed: int = 0,
    legacy_aot_choices: Mapping[str, int] | None = None,
) -> AvBenchmarkResult:
    """Run the end-to-end AV trajectory ``.ponnx`` benchmark & zero-regression proof."""
    torch.manual_seed(seed)
    av_model = AvTrajectoryPredictor().eval() if model is None else model.eval()
    inputs = make_av_example_inputs(seed=seed) if example_inputs is None else example_inputs

    ponnx_model, export_report = export_ponnx(
        av_model,
        inputs,
        target_profile=target_profile,
        max_k=max_k,
    )
    val_report = validate_ponnx(ponnx_model)
    if not val_report.valid:
        raise ValueError(f"Exported .ponnx failed validation: {val_report.issues}")

    auto_legacy_choices = _select_legacy_aot_choices(ponnx_model)
    baseline_choices = {gid: 0 for gid in auto_legacy_choices}
    aot_choices = (
        dict(legacy_aot_choices)
        if legacy_aot_choices is not None
        else auto_legacy_choices
    )

    baseline_onnx, _ = materialize_onnx(ponnx_model, baseline_choices)
    legacy_aot_onnx, _ = materialize_onnx(ponnx_model, aot_choices)
    feed = _build_ort_input_feed(baseline_onnx, inputs)

    active_oracle: RuntimeOracle = (
        oracle
        if oracle is not None
        else OrtEpOracle(
            providers=["CPUExecutionProvider"],
            adaptive_warmup=False,
            warmup_cv_threshold=0.5,
        )
    )

    resolve_result = resolve_ponnx(
        ponnx_model,
        backend="cpu",
        budget=budget,
        input_feed=feed,
        oracle=active_oracle,
        initial_iters=initial_iters,
        max_iters=max_iters,
        warmup_iters=warmup_iters,
        seed=seed,
    )

    baseline_p50 = float(resolve_result.stage2_result.baseline_stats.p50_ms)
    resolved_p50 = float(resolve_result.stage2_result.winning_stats.p50_ms)
    legacy_stats = active_oracle.benchmark(
        legacy_aot_onnx,
        feed,
        warmup_iters=warmup_iters,
        timed_iters=max_iters,
    )
    legacy_aot_p50 = float(legacy_stats.p50_ms)

    # Stage-2 monotonicity floor invariant: resolved model never regresses vs Option 0.
    if resolved_p50 > baseline_p50 + 1.0e-9:
        raise AssertionError(
            f"Zero-regression invariant violated: resolved_p50 ({resolved_p50:.6f} ms) "
            f"> baseline_p50 ({baseline_p50:.6f} ms)"
        )

    ort_max_abs_diff = _verify_ort_parity(
        av_model, resolve_result.winning_model, inputs
    )

    return AvBenchmarkResult(
        model_name=model_name,
        ponnx_valid=val_report.valid,
        choice_site_count=export_report.choice_site_count,
        choice_group_count=export_report.choice_group_count,
        total_candidates=export_report.total_candidates,
        baseline_p50_ms=baseline_p50,
        legacy_aot_p50_ms=legacy_aot_p50,
        resolved_p50_ms=resolved_p50,
        speedup_vs_baseline=baseline_p50 / max(resolved_p50, 1.0e-9),
        speedup_vs_legacy_aot=legacy_aot_p50 / max(resolved_p50, 1.0e-9),
        legacy_aot_regressed=legacy_aot_p50 > baseline_p50,
        fell_back_to_baseline=resolve_result.stage2_result.fell_back_to_baseline,
        winning_choices=dict(resolve_result.lockfile.choices),
        legacy_aot_choices=aot_choices,
        ort_max_abs_diff=ort_max_abs_diff,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the MKT-1823 AV Trajectory Prediction .ponnx benchmark suite.",
    )
    parser.add_argument(
        "--oracle",
        choices=("mock", "ort"),
        default="ort",
        help="Runtime oracle backend to use (default: ort).",
    )
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--max-k", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the AV trajectory prediction benchmark suite."""
    args = _parse_args(argv)
    oracle: RuntimeOracle = (
        MockRuntimeOracle(base_latency_ms=5.0, jitter_ms=0.0, seed=0)
        if args.oracle == "mock"
        else OrtEpOracle(
            providers=["CPUExecutionProvider"],
            adaptive_warmup=False,
            warmup_cv_threshold=0.5,
        )
    )
    result = run_av_trajectory_benchmark(
        oracle=oracle,
        max_k=args.max_k,
        budget=args.budget,
        warmup_iters=args.warmup,
        max_iters=args.iters,
    )
    payload = asdict(result)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
