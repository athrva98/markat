# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface for Markat (Transformer + Multi-Camera DiT/VLA Robotics & ONNX/QDQ)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import onnx
from onnx import TensorProto
from rich.console import Console
from rich.table import Table
import torch
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.benchmark import benchmark_onnx_artifact
from markat.calibration.profiler import _extract_primary_tensor
from markat.config import QuantizationConfig, SimplificationConfig
from markat.diagnostics.bisect import bisect_regression
from markat.exporter.onnx_export import export_hoisted_bundle
from markat.ponnx.verifier import verify_ponnx
from markat.report import FidelityMetrics
from markat.resolve import RegimeSpec, replay_lock, resolve_ponnx, resolve_regimes
from markat.robotics.loop_hoister import hoist_loop_invariant_conditioning
from markat.simplifier import simplify


def _build_demo_block_sparse_mask(seq_len: int, block_size: int = 32) -> torch.Tensor:
    """Create a local sliding-block + global-first-block attention mask (bool True = masked out for MHA)."""
    block_ids = torch.arange(seq_len) // block_size
    row_block = block_ids.unsqueeze(1)
    col_block = block_ids.unsqueeze(0)
    # Global + adjacent-block window; handles a final partial block without all-masked rows.
    attend = (col_block == 0) | ((row_block - col_block).abs() <= 1)
    return ~attend


class _DemoUnoptimizedBlock(nn.Module):
    """Representative unoptimized Transformer block containing algebraic, structural & quant opportunities."""

    def __init__(self, seq_len: int = 512, d_model: int = 256, n_heads: int = 8) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.register_buffer("attn_mask", _build_demo_block_sparse_mask(seq_len, block_size=32))

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn_base = nn.Linear(d_model, d_model * 2)
        self.lora_a = nn.Linear(d_model, 16, bias=False)
        self.lora_b = nn.Linear(16, d_model * 2, bias=False)
        self.act = nn.GELU()

        self.ffn_out = nn.Linear(d_model * 2, d_model)
        with torch.no_grad():
            u = torch.randn(d_model, 16) * 0.1
            v = torch.randn(16, d_model * 2) * 0.1
            self.ffn_out.weight.copy_(u @ v)

        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clean = x.transpose(1, 2).transpose(1, 2) * 1.0 + 0.0
        h = self.ln1(x_clean)
        attn_out, _ = self.attn(h, h, h, attn_mask=self.attn_mask)
        x = x_clean + self.drop(attn_out)

        h2 = self.ln2(x)
        ffn_hidden = self.ffn_base(h2) + self.lora_b(self.lora_a(h2))
        return x + self.ffn_out(self.act(ffn_hidden))


class _DemoMultiCamDiTPolicy(nn.Module):
    """Representative 4-Camera Vision + Flow-Matching DiT Action Policy (Batch=1 real-time robotics)."""

    def __init__(self, d_model: int = 128, action_horizon: int = 16, action_dim: int = 7) -> None:
        super().__init__()
        # Shared camera Conv+BN stem invoked across 4 surround/wrist cameras
        self.cam_conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
        self.cam_bn1 = nn.BatchNorm2d(32)
        self.cam_conv2 = nn.Conv2d(32, d_model, kernel_size=3, stride=2, padding=1)
        self.cam_bn2 = nn.BatchNorm2d(d_model)
        self.scene_proj = nn.Linear(d_model, d_model)

        # Step-varying DiT action conditioning + cross-attention onto 4-camera scene tokens
        self.action_in = nn.Linear(action_dim, d_model)
        self.time_mlp = nn.Linear(1, d_model)
        self.adaln_1 = nn.Linear(d_model, d_model * 2)
        self.adaln_2 = nn.Linear(d_model, d_model * 2)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.ffn1 = nn.Linear(d_model, d_model * 2)
        self.ffn2 = nn.Linear(d_model * 2, d_model)
        # Safety-critical 7-DoF robot joint/gripper velocity head!
        self.action_head = nn.Linear(d_model, action_dim)

    def _encode_single_cam(self, img: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.cam_bn1(self.cam_conv1(img)))
        h = F.relu(self.cam_bn2(self.cam_conv2(h)))
        # [B, D, H', W'] -> [B, H'*W', D]
        return self.scene_proj(h.flatten(2).transpose(1, 2))

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        cam0: torch.Tensor,
        cam1: torch.Tensor,
        cam2: torch.Tensor,
        cam3: torch.Tensor,
    ) -> torch.Tensor:
        # Unoptimized: encodes 4 cameras separately AND recomputes scene tokens on EVERY denoising step!
        t0 = self._encode_single_cam(cam0)
        t1 = self._encode_single_cam(cam1)
        t2 = self._encode_single_cam(cam2)
        t3 = self._encode_single_cam(cam3)
        scene_tokens = torch.cat([t0, t1, t2, t3], dim=1)

        t_emb = F.silu(self.time_mlp(timestep.unsqueeze(-1)))
        s1, b1 = self.adaln_1(t_emb).unsqueeze(1).chunk(2, dim=-1)
        s2, b2 = self.adaln_2(t_emb).unsqueeze(1).chunk(2, dim=-1)

        a = self.action_in(noisy_action)
        a_mod = a * (1.0 + s1) + b1
        ca, _ = self.cross_attn(a_mod, scene_tokens, scene_tokens)
        a = a + ca
        a_mod2 = a * (1.0 + s2) + b2
        a = a + self.ffn2(F.gelu(self.ffn1(a_mod2)))
        return self.action_head(a)


def _format_speedup(baseline_ms: float, candidate_ms: float) -> str:
    """Format a measured latency ratio honestly, flagging parity and regressions."""
    if (
        not math.isfinite(baseline_ms)
        or not math.isfinite(candidate_ms)
        or baseline_ms < 0.0
        or candidate_ms <= 0.0
    ):
        return "n/a"
    ratio = baseline_ms / candidate_ms
    rounded = round(ratio, 2)
    if rounded == 1.0:
        return "1.00x (parity)"
    if rounded < 1.0:
        return f"{ratio:.2f}x (slower)"
    return f"{ratio:.2f}x faster"


def run_demo(seq_len: int = 512, min_sqnr_db: float = 28.0) -> None:
    console = Console()
    torch.manual_seed(0)

    model = _DemoUnoptimizedBlock(seq_len=seq_len, d_model=256, n_heads=8).eval()
    cal_batches = [torch.randn(2, seq_len, 256) for _ in range(4)]

    cfg = SimplificationConfig(
        quantization=QuantizationConfig(min_sqnr_db=min_sqnr_db),
    )
    simplified_gm, report = simplify(
        model,
        example_inputs=cal_batches[0],
        calibration_data=cal_batches,
        config=cfg,
    )

    x_bench = cal_batches[0]
    with torch.no_grad():
        for _ in range(3):
            _ = model(x_bench)
            _ = simplified_gm(x_bench)

        iters = 20
        orig_times: list[float] = []
        simp_times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x_bench)
            orig_times.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            _ = simplified_gm(x_bench)
            simp_times.append((time.perf_counter() - t1) * 1000.0)
        orig_ms = sum(orig_times) / iters
        simp_ms = sum(simp_times) / iters

    table = Table(title=f"Markat Simplification Benchmark (seq_len={seq_len})")
    table.add_column("Metric", style="cyan")
    table.add_column("Original Model", justify="right")
    table.add_column("Simplified Model", justify="right", style="green")
    table.add_column("Improvement", justify="right", style="bold yellow")

    table.add_row(
        "FX Call Ops",
        str(report.before.num_call_ops),
        str(report.after.num_call_ops),
        f"{report.before.num_call_ops - report.after.num_call_ops} fewer ops",
    )
    table.add_row(
        "Estimated FLOPs",
        f"{report.before.estimated_flops:,.0f}",
        f"{report.after.estimated_flops:,.0f}",
        f"{report.flop_reduction_ratio * 100:.1f}% reduction",
    )
    table.add_row(
        "Parameter Footprint",
        f"{report.before.parameter_bytes / 1024:.1f} KB",
        f"{report.after.parameter_bytes / 1024:.1f} KB",
        f"{report.memory_compression_ratio:.2f}x smaller",
    )
    table.add_row(
        "Measured Wall-Clock",
        f"{orig_ms:.2f} ms",
        f"{simp_ms:.2f} ms",
        _format_speedup(orig_ms, simp_ms),
    )
    if report.fidelity is not None:
        table.add_row(
            "Output SQNR / CosSim",
            "Reference (FP32)",
            f"{report.fidelity.sqnr_db:.2f} dB / {report.fidelity.cosine_similarity:.6f}",
            f"RelL2={report.fidelity.relative_l2_error:.4f}",
        )

    console.print(table)


def run_robotics_demo(num_steps: int = 10) -> None:
    console = Console()
    torch.manual_seed(7)

    policy = _DemoMultiCamDiTPolicy(d_model=128, action_horizon=16, action_dim=7).eval()
    act0 = torch.randn(1, 16, 7)
    t0 = torch.zeros(1)
    cams = [torch.randn(1, 3, 64, 64) for _ in range(4)]

    cfg = SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_orin(),
        quantization=QuantizationConfig(min_sqnr_db=28.0),
    )
    rollout_mod, hoist_rep = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act0, t0, *cams),
        varying_inputs=(0, 1),
        num_steps=num_steps,
        config=cfg,
    )

    # Benchmark 10-step Batch=1 control tick latency: original unhoisted vs Markat hoisted + vectorized!
    with torch.no_grad():
        dt = 1.0 / num_steps
        for _ in range(3):
            x = act0.clone()
            for k in range(num_steps):
                x = x + dt * policy(x, torch.full((1,), k * dt), *cams)
            _ = rollout_mod.rollout_euler(act0.clone(), *cams, num_steps=num_steps)

        iters = 15
        orig_times: list[float] = []
        opt_times: list[float] = []
        for _ in range(iters):
            s0 = time.perf_counter()
            x = act0.clone()
            for k in range(num_steps):
                x = x + dt * policy(x, torch.full((1,), k * dt), *cams)
            orig_times.append((time.perf_counter() - s0) * 1000.0)

            s1 = time.perf_counter()
            _ = rollout_mod.rollout_euler(act0.clone(), *cams, num_steps=num_steps)
            opt_times.append((time.perf_counter() - s1) * 1000.0)
        orig_tick_ms = sum(orig_times) / iters
        opt_tick_ms = sum(opt_times) / iters

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle = export_hoisted_bundle(
            rollout_mod,
            init_action=act0,
            invariant_scene_inputs=cams,
            output_dir=tmpdir,
            target_backend=cfg.target_backend,
        )

    ver = f"v{markat.__version__}"
    table = Table(title=f"Markat {ver} Robotics 4-Camera DiT Policy (Batch=1, K={num_steps} Denoising Steps, Orin Target)")
    table.add_column("Metric", style="cyan")
    table.add_column("Baseline PyTorch", justify="right")
    table.add_column(f"Markat {ver} + ONNX/QDQ", justify="right", style="green")
    table.add_column("Gain", justify="right", style="bold yellow")

    table.add_row(
        f"{num_steps}-Step Tick FLOPs",
        f"{hoist_rep.unhoisted_rollout_flops:,.0f}",
        f"{hoist_rep.hoisted_rollout_flops:,.0f}",
        f"{hoist_rep.rollout_flop_reduction_ratio * 100:.1f}% reduction",
    )
    table.add_row(
        "Batch=1 Control Tick Latency",
        f"{orig_tick_ms:.2f} ms",
        f"{opt_tick_ms:.2f} ms",
        _format_speedup(orig_tick_ms, opt_tick_ms),
    )
    table.add_row(
        "ONNX Scene + Step EP Partitions",
        "N/A",
        f"Scene={bundle.scene_export_report.estimated_ep_partitions}, Step={bundle.step_export_report.estimated_ep_partitions}",
        "Zero CPU Fallbacks"
        if (
            bundle.scene_export_report.is_zero_fallback_single_partition
            and bundle.step_export_report.is_zero_fallback_single_partition
        )
        else "Partitioned",
    )
    if bundle.ort_rollout_fidelity is not None:
        table.add_row(
            "ONNX Runtime K-Step Parity",
            "PyTorch Rollout",
            f"SQNR={bundle.ort_rollout_fidelity.sqnr_db:.2f} dB",
            f"MaxAbs={bundle.ort_rollout_fidelity.max_abs_error:.2e}",
        )
    if hoist_rep.rollout_fidelity is not None:
        table.add_row(
            "7-DoF Action Trajectory Fidelity",
            "FP32 Reference",
            f"SQNR={hoist_rep.rollout_fidelity.sqnr_db:.2f} dB",
            f"CosSim={hoist_rep.rollout_fidelity.cosine_similarity:.6f}",
        )
    console.print(table)


def _parse_example_inputs(specs: list[str] | None) -> tuple[torch.Tensor, ...]:
    """Parse ``--example-inputs 2,8 4,8`` into random tensors."""
    tensors: list[torch.Tensor] = []
    for spec in specs or []:
        try:
            dims = [int(part) for part in spec.split(",") if part.strip()]
        except ValueError as exc:
            raise ValueError(f"Invalid example-input shape {spec!r}; use comma-separated integers") from exc
        if not dims or any(dim <= 0 for dim in dims):
            raise ValueError(f"Invalid example-input shape {spec!r}; dimensions must be positive")
        tensors.append(torch.randn(*dims))
    return tuple(tensors)


def _load_bisect_model(path: str) -> nn.Module:
    """Load a torch-saved full ``nn.Module`` checkpoint."""
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError as exc:
        raise ValueError(f"model checkpoint not found: {path}") from exc
    if isinstance(loaded, nn.Module):
        model = loaded
    elif isinstance(loaded, dict) and isinstance(loaded.get("model"), nn.Module):
        model = loaded["model"]
    else:
        raise ValueError(
            "bisect expects a full nn.Module checkpoint (torch.save(model, path)); "
            "a bare state_dict has no architecture to re-run"
        )
    model.eval()
    return model


def run_bisect(
    model_path: str,
    threshold: float,
    example_inputs: tuple[torch.Tensor, ...],
    max_evaluations: int | None = None,
) -> None:
    """Run the built-in SQNR-vs-reference fault isolator and print the culprit."""
    console = Console()
    model = _load_bisect_model(model_path)
    if not example_inputs:
        raise ValueError("bisect requires at least one --example-inputs shape")

    with torch.no_grad():
        reference_raw = model(*example_inputs)
    reference = _extract_primary_tensor(reference_raw)
    if reference is None:
        raise ValueError("the reference model did not return a tensor")
    reference = reference.detach().float().reshape(-1).cpu()

    def _sqnr(gm: torch.nn.Module) -> float:
        with torch.no_grad():
            raw = gm(*example_inputs)
        candidate = _extract_primary_tensor(raw)
        if candidate is None:
            return 0.0
        return FidelityMetrics.compute(
            reference, candidate.detach().float().reshape(-1).cpu()
        ).sqnr_db

    result = bisect_regression(
        model,
        _sqnr,
        threshold,
        example_inputs=example_inputs,
        calibration_data=[example_inputs],
        max_evaluations=max_evaluations,
    )
    table = Table(title="Markat Fault Bisect")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Items", str(result.items_total))
    table.add_row("Evaluations", str(result.evaluations_used))
    table.add_row("Culprit", result.culprit or "none")
    table.add_row("Message", result.message)
    console.print(table)


def _benchmark_example_inputs(onnx_path: str) -> tuple[np.ndarray, ...]:
    """Synthesize deterministic session inputs from declared ONNX graph inputs without loading external weights."""
    dtype_by_elem: dict[int, Any] = {
        TensorProto.FLOAT: np.float32,
        TensorProto.DOUBLE: np.float64,
        TensorProto.FLOAT16: np.float16,
        TensorProto.INT64: np.int64,
        TensorProto.INT32: np.int32,
        TensorProto.INT16: np.int16,
        TensorProto.INT8: np.int8,
        TensorProto.UINT8: np.uint8,
        TensorProto.BOOL: np.bool_,
    }
    rng = np.random.default_rng(0)
    model = onnx.load(str(onnx_path), load_external_data=False)
    init_names = {init.name for init in model.graph.initializer}
    inputs: list[np.ndarray] = []
    for vi in model.graph.input:
        if vi.name in init_names:
            continue
        tt = vi.type.tensor_type
        shape = [
            int(dim.dim_value) if dim.HasField("dim_value") and dim.dim_value > 0 else 1
            for dim in tt.shape.dim
        ]
        if tt.elem_type == TensorProto.BFLOAT16:
            try:
                import ml_dtypes
            except ImportError as exc:
                raise ValueError(
                    f"cannot synthesize bfloat16 input {vi.name!r}: ml_dtypes is required"
                ) from exc
            inputs.append(rng.standard_normal(shape).astype(ml_dtypes.bfloat16))
            continue
        dtype = dtype_by_elem.get(tt.elem_type)
        if dtype is None:
            type_label = (
                TensorProto.DataType.Name(tt.elem_type)
                if tt.elem_type in TensorProto.DataType.values()
                else tt.elem_type
            )
            raise ValueError(
                f"cannot synthesize input {vi.name!r}: "
                f"unsupported ONNX input type {type_label!r}"
            )
        if np.issubdtype(dtype, np.floating):
            inputs.append(rng.standard_normal(shape).astype(dtype))
        elif dtype is np.bool_:
            inputs.append(rng.integers(0, 2, size=shape).astype(np.bool_))
        else:
            inputs.append(rng.integers(0, 2, size=shape, dtype=dtype))
    return tuple(inputs)


def run_benchmark(onnx_path: str, warmup: int, iters: int) -> None:
    """Load a written ONNX artifact and print a measured latency distribution."""
    console = Console()
    # Check before ONNX Runtime opens a session: its native error is not a
    # ``ValueError``/``FileNotFoundError``, so the CLI would otherwise crash.
    if not Path(onnx_path).is_file():
        raise ValueError(f"ONNX artifact not found: {onnx_path}")
    example_inputs = _benchmark_example_inputs(onnx_path)
    result = benchmark_onnx_artifact(
        onnx_path, example_inputs, warmup=warmup, iters=iters
    )

    table = Table(title="Markat Measured ONNX Runtime Benchmark")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Provider", result.provider)
    table.add_row("Warmup / Timed", f"{result.warmup_iters} / {result.timed_iters}")
    table.add_row("Latency p50", f"{result.latency_ms_p50:.3f} ms")
    table.add_row("Latency p95", f"{result.latency_ms_p95:.3f} ms")
    table.add_row("Latency p99", f"{result.latency_ms_p99:.3f} ms")
    table.add_row("Latency mean", f"{result.latency_ms_mean:.3f} ms")
    table.add_row("Artifact Size", f"{result.artifact_bytes / 1024:.2f} KiB")
    table.add_row("CPU", result.device_meta["processor"])
    table.add_row(
        "Versions",
        f"markat {result.markat_version}, torch {result.torch_version}, "
        f"onnxruntime {result.ort_version}",
    )
    table.add_row("Timestamp (UTC)", result.timestamp)
    console.print(table)


def _parse_regimes_spec(spec_or_path: str) -> tuple[list[RegimeSpec], str | None]:
    """Parse ``--regimes`` from a JSON file path or inline JSON string."""
    stripped = spec_or_path.lstrip()
    if stripped.startswith(("[", "{")):
        raw_text = spec_or_path
    else:
        candidate_path = Path(spec_or_path)
        try:
            is_file = candidate_path.is_file()
        except OSError:
            is_file = False
        raw_text = (
            candidate_path.read_text(encoding="utf-8")
            if is_file
            else spec_or_path
        )
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid --regimes JSON or file not found: {spec_or_path}"
        ) from exc

    default_regime: str | None = None
    if isinstance(payload, list):
        raw_regimes = payload
    elif isinstance(payload, dict):
        raw_regimes = payload.get("regimes")
        default_regime = payload.get("default_regime")
        if default_regime is not None and not isinstance(default_regime, str):
            raise ValueError("--regimes 'default_regime' must be a string")
    else:
        raise ValueError(
            "--regimes JSON must be a list of regime objects or an object with 'regimes'"
        )

    if not isinstance(raw_regimes, list) or not raw_regimes:
        raise ValueError("--regimes must contain at least one regime entry")
    return [RegimeSpec.from_dict(item) for item in raw_regimes], default_regime


def run_resolve(
    ponnx_path: str,
    *,
    backend: str = "cpu",
    budget: int = 20,
    output_path: str | None = None,
    lock_path: str | None = None,
    cache_dir: str | None = None,
    replay_lock_path: str | None = None,
    regimes: str | None = None,
    probe_ep: bool = False,
    min_sqnr_db: float | None = None,
    min_cosine: float | None = None,
) -> None:
    """Resolve a ``.ponnx`` model to ``.onnx`` + ``.ponnx.lock.json`` or replay a lockfile."""
    console = Console()
    src_path = Path(ponnx_path)
    if not src_path.is_file():
        raise ValueError(f"PONNX artifact not found: {ponnx_path}")

    if regimes is not None:
        if replay_lock_path is not None:
            raise ValueError("--regimes cannot be combined with --replay-lock")
        if lock_path is not None:
            raise ValueError("--lock is not supported with --regimes")
        if budget < 1:
            raise ValueError(f"--budget must be >= 1, got {budget}")
        regime_specs, default_regime = _parse_regimes_spec(regimes)
        if output_path is not None:
            out_p = Path(output_path)
            if out_p.suffix == ".onnx":
                out_dir = out_p.parent
                model_name = out_p.stem
            else:
                out_dir = out_p
                model_name = src_path.stem
        else:
            out_dir = src_path.parent
            model_name = src_path.stem

        manifest_file = out_dir / "regimes.manifest.json"
        manifest = resolve_regimes(
            src_path,
            regime_specs,
            output_dir=out_dir,
            model_name=model_name,
            default_regime=default_regime,
            backend=backend,
            budget=budget,
            cache_dir=cache_dir,
            probe_ep=probe_ep,
            min_sqnr_db=min_sqnr_db,
            min_cosine=min_cosine,
            manifest_path=manifest_file,
        )
        table = Table(title="Markat PONNX Multi-Regime Resolution")
        table.add_column("Regime", style="cyan")
        table.add_column("ONNX Output", style="green")
        table.add_column("Lockfile", style="green")
        table.add_column("Latency (p50)", justify="right")
        for art in manifest.regimes:
            lat_str = (
                f"{art.measured_latency_ms:.3f} ms"
                if art.measured_latency_ms is not None
                else "n/a"
            )
            table.add_row(art.spec.name, art.onnx_path, art.lock_path, lat_str)
        console.print(table)
        console.print(f"[dim]Manifest written to {manifest_file}[/dim]")
        return

    if output_path is not None:
        resolved_out = Path(output_path)
    elif src_path.suffix != ".onnx":
        resolved_out = src_path.with_suffix(".onnx")
    else:
        resolved_out = src_path.with_name(f"{src_path.stem}.resolved.onnx")

    if replay_lock_path is not None:
        if cache_dir is not None:
            raise ValueError("--cache-dir is not supported with --replay-lock")
        if probe_ep:
            raise ValueError("--probe-ep is not supported with --replay-lock")
        if min_sqnr_db is not None:
            raise ValueError("--min-sqnr is not supported with --replay-lock")
        if min_cosine is not None:
            raise ValueError("--min-cosine is not supported with --replay-lock")
        lock_file = Path(replay_lock_path)
        if not lock_file.is_file():
            raise ValueError(f"Lockfile not found: {replay_lock_path}")
        _, report = replay_lock(
            src_path,
            lock_file,
            output_path=resolved_out,
        )
        table = Table(title="Markat PONNX Lockfile Replay")
        table.add_column("Field", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Input", str(src_path))
        table.add_row("Lockfile", str(lock_file))
        table.add_row("Output", str(resolved_out))
        table.add_row("Resolved Groups", str(len(report.resolved_groups)))
        table.add_row("Evaluated Recipes", str(len(report.evaluated_recipes)))
        table.add_row("Pruned Initializers", str(len(report.pruned_initializers)))
        console.print(table)
        return

    if budget < 1:
        raise ValueError(f"--budget must be >= 1, got {budget}")

    resolved_lock = (
        Path(lock_path)
        if lock_path is not None
        else resolved_out.with_suffix(".ponnx.lock.json")
    )
    result = resolve_ponnx(
        src_path,
        backend=backend,
        budget=budget,
        cache_dir=cache_dir,
        output_path=resolved_out,
        lock_path=resolved_lock,
        probe_ep=probe_ep,
        min_sqnr_db=min_sqnr_db,
        min_cosine=min_cosine,
    )
    table = Table(title="Markat PONNX Resolution")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Backend", result.fingerprint.ep_name)
    table.add_row(
        "EP Probed",
        "yes (--probe-ep)" if probe_ep else "no (unprobed; pass --probe-ep to probe)",
    )
    table.add_row("Output", str(resolved_out))
    table.add_row("Lockfile", str(resolved_lock))
    table.add_row(
        "Winning Latency (p50)",
        f"{result.stage2_result.winning_stats.p50_ms:.3f} ms",
    )
    table.add_row("Evaluations Used", str(result.stage2_result.evaluations_used))
    table.add_row("Cache Hits / Misses", f"{result.cache_hits} / {result.cache_misses}")
    table.add_row("Fingerprint", result.fingerprint.fingerprint_id()[:16])
    console.print(table)


def run_verify_ponnx(
    ponnx_path: str,
    *,
    min_sqnr_db: float = 45.0,
    max_abs_err: float = 1e-3,
    min_cosine: float = 0.999,
    json_output: bool = False,
) -> bool:
    """Verify a ``.ponnx`` artifact on CPU and print a structured report."""
    report = verify_ponnx(
        ponnx_path,
        min_sqnr_db=min_sqnr_db,
        max_abs_err=max_abs_err,
        min_cosine=min_cosine,
    )
    if json_output:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
        return report.passed

    console = Console()
    summary = Table(title="Markat PonnX Verification")
    summary.add_column("Field", style="cyan")
    summary.add_column("Value", style="green")
    summary.add_row("Schema Valid", str(report.schema_valid))
    summary.add_row("Deterministic Hash", report.deterministic_hash or "N/A")
    summary.add_row("Branches Checked", str(len(report.branch_results)))
    summary.add_row("Overall", "PASS" if report.passed else "FAIL")
    console.print(summary)

    if report.branch_results:
        branches = Table(title="Branch Equivalence Results")
        branches.add_column("Group", style="cyan")
        branches.add_column("Candidate")
        branches.add_column("Valid ONNX")
        branches.add_column("SQNR (dB)")
        branches.add_column("Max Abs Err")
        branches.add_column("Cosine")
        branches.add_column("Status")
        branches.add_column("Reason")
        for res in report.branch_results:
            branches.add_row(
                res.choice_group_id,
                str(res.candidate_idx),
                str(res.valid_onnx),
                f"{res.sqnr_db:.2f}",
                f"{res.max_abs_err:.3e}",
                f"{res.cosine_sim:.6f}",
                "PASS" if res.passed else "FAIL",
                res.reason,
            )
        console.print(branches)

    return report.passed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Markat v{markat.__version__}: Robotics/AV PyTorch-to-ONNX/QDQ Simplifier"
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("bisect", "benchmark", "resolve", "verify-ponnx"),
        help="Optional subcommand",
    )
    parser.add_argument(
        "model_path",
        nargs="?",
        help="Model path (.pt for bisect, .onnx for benchmark, .ponnx for resolve or verify-ponnx)",
    )
    parser.add_argument("--demo", action="store_true", help="Run Transformer simplification benchmark")
    parser.add_argument("--demo-robotics", action="store_true", help="Run 4-camera DiT Robotics policy + ONNX bundle benchmark")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length for Transformer benchmark")
    parser.add_argument("--steps", type=int, default=10, help="Number of denoising steps for Robotics demo")
    parser.add_argument("--min-sqnr", type=float, default=None, help="Minimum target SQNR in dB")
    parser.add_argument("--max-abs", type=float, default=1e-3, help="Maximum allowed absolute error for verify-ponnx")
    parser.add_argument("--min-cosine", type=float, default=None, help="Minimum allowed cosine similarity (default 0.999 for verify-ponnx)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output for verify-ponnx")
    parser.add_argument("--threshold", type=float, default=26.0, help="Fault-bisect SQNR threshold in dB")
    parser.add_argument(
        "--example-inputs",
        nargs="*",
        metavar="SHAPE",
        help="Bisect input shapes as comma-separated integers, e.g. 2,8",
    )
    parser.add_argument(
        "--max-evaluations",
        type=int,
        default=None,
        help="Optional cap on fault-bisect pipeline evaluations",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Warmup iterations before timing a benchmark",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=50,
        help="Timed iterations in a benchmark",
    )
    parser.add_argument(
        "--backend",
        default="cpu",
        help=(
            "Target execution provider or matrix preset for resolve "
            "(e.g. cpu, cpu_mlas, cpu_openvino, gpu_cuda, gpu_trt, tpu_xla, cuda, trt, qnn, openvino)"
        ),
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=20,
        help="Maximum Stage-2 whole-graph evaluations for resolve",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        default=None,
        help="Output .onnx path (or directory/--regimes prefix) for resolve",
    )
    parser.add_argument(
        "--lock",
        dest="lock_path",
        default=None,
        help="Output .ponnx.lock.json path for resolve",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Persistent hardware timing cache directory for resolve",
    )
    parser.add_argument(
        "--replay-lock",
        default=None,
        help="Replay a .ponnx.lock.json file deterministically without hardware benchmarking",
    )
    parser.add_argument(
        "--regimes",
        default=None,
        help="JSON file path or inline JSON specifying multi-regime shape buckets for resolve",
    )
    parser.add_argument(
        "--probe-ep",
        action="store_true",
        help="Run live Execution Provider capability micro-probe during resolve",
    )
    args = parser.parse_args()

    if args.command == "bisect":
        if not args.model_path:
            parser.error("bisect requires a model checkpoint path")
        torch.manual_seed(0)
        try:
            example_inputs = _parse_example_inputs(args.example_inputs)
        except ValueError as exc:
            parser.error(str(exc))
        try:
            run_bisect(
                args.model_path,
                args.threshold,
                example_inputs,
                max_evaluations=args.max_evaluations,
            )
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    elif args.command == "benchmark":
        if not args.model_path:
            parser.error("benchmark requires an ONNX artifact path")
        try:
            run_benchmark(args.model_path, args.warmup, args.iters)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            parser.error(str(exc))
    elif args.command == "resolve":
        if not args.model_path:
            parser.error("resolve requires a .ponnx model path")
        try:
            run_resolve(
                args.model_path,
                backend=args.backend,
                budget=args.budget,
                output_path=args.output_path,
                lock_path=args.lock_path,
                cache_dir=args.cache_dir,
                replay_lock_path=args.replay_lock,
                regimes=args.regimes,
                probe_ep=args.probe_ep,
                min_sqnr_db=args.min_sqnr,
                min_cosine=args.min_cosine,
            )
        except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
            parser.error(str(exc))
    elif args.command == "verify-ponnx":
        if not args.model_path:
            parser.error("verify-ponnx requires a .ponnx artifact path")
        try:
            passed = run_verify_ponnx(
                args.model_path,
                min_sqnr_db=45.0 if args.min_sqnr is None else args.min_sqnr,
                max_abs_err=args.max_abs,
                min_cosine=0.999 if args.min_cosine is None else args.min_cosine,
                json_output=args.json,
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            parser.error(str(exc))
        raise SystemExit(0 if passed else 1)
    elif args.demo_robotics:
        run_robotics_demo(num_steps=args.steps)
    else:
        run_demo(
            seq_len=args.seq_len,
            min_sqnr_db=28.0 if args.min_sqnr is None else args.min_sqnr,
        )


if __name__ == "__main__":
    main()
