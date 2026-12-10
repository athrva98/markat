# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-402: Diffusion Policy benchmark suite (stand-ins; see feasibility note).

Ticket intent: integrate real Diffusion Policy checkpoints -- a 1D-UNet FiLM
action head with a ResNet-18 multi-camera vision encoder, and a Transformer
(DiT) action head -- on PushT and ALOHA TransferCube/Insertion in ``lerobot``
format, apply loop-invariant hoisting + isomorphic-stream vectorization +
hoisted-bundle export at K=10 DDIM / flow-matching steps, and show
closed-loop PushT/MuJoCo success within +/-1.0% of the FP32 baseline at
>=3.0x Batch=1 control-tick speedup.

Feasibility verdict (measured in the MKT-402 worktree, 2026-12-10; network
reachability and artifact metadata probed timeboxed, nothing downloaded
into the repo):

* A real PushT checkpoint does exist publicly: ``lerobot/diffusion_pusht``
  (Apache-2.0) whose config is a UNet-FiLM head (``down_dims``
  [512, 1024, 2048], ``use_film_scale_modulation``) over a ResNet-18 vision
  backbone, horizon 16, DDPM with 100 train timesteps; its
  ``model.safetensors`` is 1,050,861,472 bytes. The ``lerobot`` package is
  not installed and is not a project dependency, and the ticket scope is
  one new benchmarks file with network-free tests, so the checkpoint
  cannot be committed or loaded reproducibly here.
* No matching pretrained ALOHA TransferCube/Insertion *diffusion*
  checkpoint was identified in the timeboxed Hugging Face search
  (``lerobot/aloha_sim_*`` datasets and ACT sim checkpoints exist).
* Closed-loop environments are absent: ``mujoco``, ``gymnasium``, the
  pymunk-based PushT env, and ``diffusion_policy`` are not installed and
  not in ``pyproject.toml``. Upstream PushT is pymunk-based, not MuJoCo.
  The ticket's closed-loop success criterion is therefore blocked on
  external artifacts (AGENTS.md HALT 0.6 territory), and this suite does
  NOT claim it. What remains blocked is itemized in ``EXTERNAL_BLOCKED``
  and in every record payload this harness writes.

What this suite does instead (explicitly labeled stand-ins, following the
``benchmarks/acceleration_report.py`` MKT-401 conventions):

* ``pusht_unet_film_resnet18_standin`` -- a faithful-shape, reduced-width
  stand-in: a ResNet-18-topology shared camera encoder (4 stages x 2
  residual blocks, stem 7x7 stride-2 + maxpool, widths halved vs
  torchvision, randomly initialized) feeding a 1D UNet FiLM action head
  (Conv1d down/up with skip connections, GroupNorm, FiLM scale/shift from
  timestep + scene + state conditioning), PushT-like shapes
  (action_dim 2, horizon 16, 2 cameras, state 2).
* ``aloha_dit_standin`` -- the repo's existing demo DiT builder
  (``markat.cli._DemoMultiCamDiTPolicy``, the same builder exercised by
  ``tests/test_v02_robotics_onnx.py``) with 4 cameras and cross-attention
  onto scene tokens, ALOHA-like action_dim 14, horizon 16, d_model 128,
  48x48 cameras. Randomly initialized.

Both stand-ins run the real production path at K=10: 
``markat.hoist_loop_invariant_conditioning`` (which simplifies both
subgraphs through ``MarkatSimplifier``, whose Phase 0 already applies
``markat.vectorize_isomorphic_streams`` to the shared multi-camera stems
when ``RoboticsConfig.enable_multistream_batching`` is on -- the ticket
names map to real APIs exactly this way; ``export_hoisted_bundle`` lives
in ``markat.exporter.onnx_export``, re-exported as
``markat.export_hoisted_bundle``), an explicit idempotent
``vectorize_isomorphic_streams`` re-application on the hoisted scene
graph (recorded honestly; the zippering already happened inside the
hoist simplification), and ``markat.export_hoisted_bundle`` with
ONNX Runtime verification of the full K-step rollout.

Deterministic observables per fixture: bundle structure (scene/step ONNX
node counts, cache shapes, schedule ``num_steps``), artifact bytes,
hoisted-vs-unhoisted PyTorch open-loop action MSE/SQNR, and executed
ONNX bundle (fresh independent ORT sessions) vs FP32 PyTorch MSE/SQNR.
Latency is measured and recorded for the benchmark record only
(warmup-excluded, individually timed ticks, median reported) and is
never asserted by tests. SQNR here is output fidelity of the export
path on randomly initialized stand-ins, not trained-model task success.

Run from the repository root::

    python benchmarks/suite_diffusion_policy.py [--fixtures NAME ...]
        [--warmup 10] [--iters 25] [--steps 10]
        [--markdown-out docs/diffusion_policy_suite.md]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import socket
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT / "src", ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import markat  # noqa: E402
from markat.cli import _DemoMultiCamDiTPolicy  # noqa: E402
from markat.config import QuantizationConfig, SimplificationConfig  # noqa: E402
from markat.report import FidelityMetrics  # noqa: E402

K_STEPS = 10
MIN_REPORT_ITERS = 20  # the report protocol: median of at least 20 timed ticks

#: External artifacts whose absence blocks the ticket's closed-loop
#: acceptance element. Recorded verbatim in every payload; nothing here
#: is downloaded by this harness or its tests.
EXTERNAL_BLOCKED = (
    "lerobot/diffusion_pusht checkpoint exists publicly (Apache-2.0, "
    "model.safetensors 1050861472 bytes, UNet-FiLM + ResNet18 config) but "
    "the lerobot package is not installed or declared in pyproject.toml "
    "and a ~1GB external artifact cannot be committed under ticket scope "
    "(one new benchmarks file, network-free tests)",
    "no pretrained ALOHA TransferCube/Insertion diffusion checkpoint was "
    "identified in the timeboxed Hugging Face search (aloha_sim_* datasets "
    "and ACT checkpoints exist; no diffusion-policy equivalent found)",
    "closed-loop environments absent: mujoco, gymnasium, the pymunk-based "
    "PushT env and diffusion_policy are not installed or declared; upstream "
    "PushT is pymunk-based, not MuJoCo, so the +/-1.0% closed-loop success "
    "criterion is blocked on external runtime artifacts (HALT 0.6)",
    "stand-in weights are randomly initialized (weights=None convention): "
    "reported SQNR/MSE is export-path output fidelity on seeded inputs, "
    "not trained Diffusion Policy task success",
)


# --- stand-in models -------------------------------------------------------
# Reduced-width shapes of the ticket architectures. These are benchmark
# fixtures only (benchmarks/ is outside the coverage source), defined here
# because the repo has no 1D-UNet FiLM diffusion-policy builder; the DiT
# fixture reuses the existing demo builder from markat.cli.


class _ResidualBlock(nn.Module):
    """One ResNet basic block (conv/bn/relu x2, optional 1x1 downsample)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class StandinUNetFiLMPolicy(nn.Module):
    """PushT-like stand-in: shared ResNet-18-shaped encoder + 1D UNet FiLM head.

    ``forward(noisy_action, timestep, cam0, cam1, state)`` maps
    ``(B, action_dim, horizon)`` + ``(B,)`` + two ``(B, 3, H, W)`` cameras +
    ``(B, state_dim)`` to a velocity of the same shape as ``noisy_action``.
    The scene/state conditioning is tick-invariant; the hoister cuts it out
    as the scene cache. Widths are halved vs torchvision ResNet-18
    (64/128/256/512 -> 32/64/128/256) and the UNet channels are reduced vs
    the lerobot config (512/1024/2048 -> 32/64/128).
    """

    def __init__(
        self,
        action_dim: int = 2,
        state_dim: int = 2,
        horizon: int = 16,
        cond_dim: int = 64,
        resnet_widths: tuple[int, ...] = (32, 64, 128, 256),
        unet_channels: tuple[int, ...] = (32, 64, 128),
    ) -> None:
        super().__init__()
        w0, w1, w2, w3 = resnet_widths
        self.stem_conv = nn.Conv2d(3, w0, 7, stride=2, padding=3, bias=False)
        self.stem_bn = nn.BatchNorm2d(w0)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.stage1 = nn.Sequential(_ResidualBlock(w0, w0), _ResidualBlock(w0, w0))
        self.stage2 = nn.Sequential(_ResidualBlock(w0, w1, 2), _ResidualBlock(w1, w1))
        self.stage3 = nn.Sequential(_ResidualBlock(w1, w2, 2), _ResidualBlock(w2, w2))
        self.stage4 = nn.Sequential(_ResidualBlock(w2, w3, 2), _ResidualBlock(w3, w3))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.scene_proj = nn.Linear(w3, cond_dim)
        self.state_proj = nn.Linear(state_dim, cond_dim)
        self.time_mlp = nn.Linear(1, cond_dim)

        c1, c2, c3 = unet_channels
        self.in_conv = nn.Conv1d(action_dim, c1, 3, padding=1)
        self.d1_conv = nn.Conv1d(c1, c1, 3, padding=1)
        self.d1_norm = nn.GroupNorm(8, c1)
        self.d1_film = nn.Linear(cond_dim, c1 * 2)
        self.down1 = nn.Conv1d(c1, c2, 3, stride=2, padding=1)
        self.d2_conv = nn.Conv1d(c2, c2, 3, padding=1)
        self.d2_norm = nn.GroupNorm(8, c2)
        self.d2_film = nn.Linear(cond_dim, c2 * 2)
        self.down2 = nn.Conv1d(c2, c3, 3, stride=2, padding=1)
        self.mid_conv = nn.Conv1d(c3, c3, 3, padding=1)
        self.mid_norm = nn.GroupNorm(8, c3)
        self.mid_film = nn.Linear(cond_dim, c3 * 2)
        self.u1_conv = nn.Conv1d(c3 + c2, c2, 3, padding=1)
        self.u1_norm = nn.GroupNorm(8, c2)
        self.u1_film = nn.Linear(cond_dim, c2 * 2)
        self.u2_conv = nn.Conv1d(c2 + c1, c1, 3, padding=1)
        self.u2_norm = nn.GroupNorm(8, c1)
        self.u2_film = nn.Linear(cond_dim, c1 * 2)
        self.out_conv = nn.Conv1d(c1, action_dim, 3, padding=1)

    def _encode_cam(self, img: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem_bn(self.stem_conv(img)))
        x = self.maxpool(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.scene_proj(self.pool(x).flatten(1))

    @staticmethod
    def _film(hidden: torch.Tensor, film: nn.Linear, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = film(cond).unsqueeze(-1).chunk(2, dim=1)
        return hidden * (1.0 + scale) + shift

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        cam0: torch.Tensor,
        cam1: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        cond_scene = (self._encode_cam(cam0) + self._encode_cam(cam1)) * 0.5
        cond_base = cond_scene + self.state_proj(state)
        cond = F.silu(self.time_mlp(timestep.unsqueeze(-1))) + cond_base

        h = F.silu(self.in_conv(noisy_action))
        skip1 = self._film(F.silu(self.d1_norm(self.d1_conv(h))), self.d1_film, cond)
        h = F.silu(self.down1(skip1))
        skip2 = self._film(F.silu(self.d2_norm(self.d2_conv(h))), self.d2_film, cond)
        h = F.silu(self.down2(skip2))
        mid = self._film(F.silu(self.mid_norm(self.mid_conv(h))), self.mid_film, cond)
        up = F.interpolate(mid, size=skip2.shape[-1], mode="linear", align_corners=False)
        level2 = self._film(
            F.silu(self.u1_norm(self.u1_conv(torch.cat([up, skip2], dim=1)))),
            self.u1_film,
            cond,
        )
        up = F.interpolate(level2, size=skip1.shape[-1], mode="linear", align_corners=False)
        level1 = self._film(
            F.silu(self.u2_norm(self.u2_conv(torch.cat([up, skip1], dim=1)))),
            self.u2_film,
            cond,
        )
        return self.out_conv(level1)


@dataclass(frozen=True)
class DiffusionFixture:
    """One stand-in diffusion policy: builder, shapes, and provenance labels."""

    name: str
    head_kind: str  # "unet_film_resnet18" or "dit_cross_attention"
    task_label: str  # "pusht_like" or "aloha_transfer_cube_like"
    seed: int
    build: Callable[[], nn.Module]
    input_shapes: tuple[tuple[int, ...], ...]
    notes: str


def fixture_registry() -> dict[str, DiffusionFixture]:
    """Every suite fixture (stand-ins only; see module docstring)."""
    return {
        "pusht_unet_film_resnet18_standin": DiffusionFixture(
            name="pusht_unet_film_resnet18_standin",
            head_kind="unet_film_resnet18",
            task_label="pusht_like",
            seed=4021,
            build=lambda: StandinUNetFiLMPolicy(
                action_dim=2, state_dim=2, horizon=16
            ).eval(),
            input_shapes=((1, 2, 16), (1,), (1, 3, 48, 48), (1, 3, 48, 48), (1, 2)),
            notes=(
                "stand-in: ResNet-18 topology at halved widths + reduced 1D UNet "
                "FiLM (channels 32/64/128 vs lerobot 512/1024/2048), randomly "
                "initialized, 48x48 cameras (lerobot PushT uses 96x96)"
            ),
        ),
        "aloha_dit_standin": DiffusionFixture(
            name="aloha_dit_standin",
            head_kind="dit_cross_attention",
            task_label="aloha_transfer_cube_like",
            seed=4022,
            build=lambda: _DemoMultiCamDiTPolicy(
                d_model=128, action_horizon=16, action_dim=14
            ).eval(),
            input_shapes=((1, 16, 14), (1,), (1, 3, 48, 48), (1, 3, 48, 48), (1, 3, 48, 48), (1, 3, 48, 48)),
            notes=(
                "stand-in: repo demo builder markat.cli._DemoMultiCamDiTPolicy "
                "(4 shared-stem cameras + cross-attention DiT), randomly "
                "initialized, no state/proprioception input"
            ),
        ),
    }


DEFAULT_FIXTURE_NAMES = tuple(fixture_registry())


def resolve_fixtures(names: Sequence[str] | None) -> list[DiffusionFixture]:
    """Resolve fixture names (default: all), preserving order, rejecting unknowns."""
    registry = fixture_registry()
    selected = list(names) if names else list(DEFAULT_FIXTURE_NAMES)
    resolved: list[DiffusionFixture] = []
    seen: set[str] = set()
    for name in selected:
        if name not in registry:
            raise ValueError(
                f"unknown diffusion suite fixture {name!r}; available: {sorted(registry)}"
            )
        if name not in seen:
            seen.add(name)
            resolved.append(registry[name])
    return resolved


def markat_config() -> SimplificationConfig:
    """Suite config: the robotics-demo profile (Orin target, 28 dB floor).

    Mirrors ``markat.cli.run_robotics_demo`` and
    ``tests/test_v02_robotics_onnx.py`` so the suite measures the same
    production hoist path those gates pin. Multistream vectorization
    stays at its production default (enabled).
    """
    return SimplificationConfig(
        target_backend=markat.TargetBackendProfile.tensorrt_orin(),
        quantization=QuantizationConfig(min_sqnr_db=28.0),
    )


def _fresh_model(fixture: DiffusionFixture) -> nn.Module:
    torch.manual_seed(fixture.seed)
    return fixture.build().eval()


def _fresh_inputs(fixture: DiffusionFixture) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator()
    generator.manual_seed(fixture.seed)
    return tuple(torch.randn(shape, generator=generator) for shape in fixture.input_shapes)


def rollout_unhoisted_torch(
    policy: nn.Module,
    init_action: torch.Tensor,
    invariant_inputs: Sequence[torch.Tensor],
    *,
    num_steps: int = K_STEPS,
) -> torch.Tensor:
    """FP32 PyTorch reference: K Euler velocity steps through the unsplit policy.

    Same integration ``HoistedDiffusionRollout.rollout_euler`` performs
    (``x += dt * v_theta(x, t_k, scene)``), executed through the original
    step model so every observation is re-encoded at every step.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}")
    x = init_action.clone()
    dt = 1.0 / num_steps
    bsz = x.shape[0]
    with torch.no_grad():
        for k in range(num_steps):
            t_k = torch.full((bsz,), float(k) * dt, dtype=x.dtype, device=x.device)
            x = x + dt * policy(x, t_k, *invariant_inputs)
    return x


def _fidelity_record(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    """JSON-safe fidelity of ``candidate`` vs FP32 ``reference`` (MSE + SQNR family)."""
    ref = reference.detach().float()
    cand = candidate.detach().float()
    if ref.shape != cand.shape:
        raise ValueError(f"fidelity shape mismatch: {tuple(ref.shape)} vs {tuple(cand.shape)}")
    metrics = FidelityMetrics.compute(ref, cand)
    mse = float((ref - cand).pow(2).mean().item()) if ref.numel() > 0 else 0.0
    return {
        "mse": mse,
        "sqnr_db": float(metrics.sqnr_db),
        "max_abs_error": float(metrics.max_abs_error),
        "mean_abs_error": float(metrics.mean_abs_error),
        "relative_l2_error": float(metrics.relative_l2_error),
        "cosine_similarity": float(metrics.cosine_similarity),
    }


def _session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    options.inter_op_num_threads = 1
    return options


def _ort_bundle_rollout(
    scene_path: Path,
    step_path: Path,
    init_action: torch.Tensor,
    invariant_inputs: Sequence[torch.Tensor],
    *,
    num_steps: int = K_STEPS,
) -> torch.Tensor:
    """Execute the exported bundle in fresh ORT sessions (scene once, step K times)."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}")
    options = _session_options()
    sess_scene = ort.InferenceSession(
        str(scene_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    sess_step = ort.InferenceSession(
        str(step_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    scene_feed = {
        meta.name: tensor.detach().cpu().numpy()
        for meta, tensor in zip(sess_scene.get_inputs(), invariant_inputs)
    }
    cache = sess_scene.run(None, scene_feed)
    dt = 1.0 / num_steps
    x_np = init_action.detach().cpu().numpy().copy()
    bsz = x_np.shape[0]
    step_metas = sess_step.get_inputs()
    for k in range(num_steps):
        feed: dict[str, Any] = {
            step_metas[0].name: x_np,
            step_metas[1].name: np.full((bsz,), float(k) * dt, dtype=np.float32),
        }
        for idx, cached in enumerate(cache):
            feed[step_metas[2 + idx].name] = cached
        x_np = x_np + dt * sess_step.run(None, feed)[0]
    return torch.from_numpy(x_np)


def _artifact_bytes(path: Path) -> int:
    """Artifact bytes on disk, including an external-data sidecar if present."""
    total = path.stat().st_size
    sidecar = path.with_name(f"{path.name}.data")
    if sidecar.exists():
        total += sidecar.stat().st_size
    return total


def _multistream_events(report: Any) -> list[dict[str, str]]:
    """Robotics multistream rewrite events recorded by a simplification report."""
    events: list[dict[str, str]] = []
    for rewrite in getattr(report, "rewrites", []):
        if rewrite.phase == "robotics_multistream":
            events.append(
                {"rule_name": rewrite.rule_name, "description": rewrite.description}
            )
    return events


def _median_tick_ms(
    run_tick: Callable[[], Any], *, warmup: int, iters: int
) -> float:
    """Median per-tick latency (ms) of ``run_tick``; recording only, never gated."""
    for _ in range(warmup):
        run_tick()
    samples: list[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        run_tick()
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(statistics.median(samples))


def _ort_tick_runner(
    scene_path: Path,
    step_path: Path,
    init_action: torch.Tensor,
    invariant_inputs: Sequence[torch.Tensor],
    *,
    num_steps: int,
) -> Callable[[], torch.Tensor]:
    """A callable performing one full ORT bundle control tick (scene 1x + step Kx)."""
    options = _session_options()
    sess_scene = ort.InferenceSession(
        str(scene_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    sess_step = ort.InferenceSession(
        str(step_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    scene_feed = {
        meta.name: tensor.detach().cpu().numpy()
        for meta, tensor in zip(sess_scene.get_inputs(), invariant_inputs)
    }
    step_metas = sess_step.get_inputs()
    init_np = init_action.detach().cpu().numpy().copy()
    bsz = init_np.shape[0]
    dt = 1.0 / num_steps

    def run_tick() -> torch.Tensor:
        cache = sess_scene.run(None, scene_feed)
        x_np = init_np.copy()
        for k in range(num_steps):
            feed: dict[str, Any] = {
                step_metas[0].name: x_np,
                step_metas[1].name: np.full((bsz,), float(k) * dt, dtype=np.float32),
            }
            for idx, cached in enumerate(cache):
                feed[step_metas[2 + idx].name] = cached
            x_np = x_np + dt * sess_step.run(None, feed)[0]
        return torch.from_numpy(x_np)

    return run_tick


def measure_fixture(
    fixture: DiffusionFixture,
    workdir: Path,
    *,
    warmup: int = 2,
    iters: int = 5,
    num_steps: int = K_STEPS,
) -> dict[str, Any]:
    """Run one stand-in fixture through hoist -> vectorize -> bundle export.

    Deterministic outputs (structure, bytes, MSE/SQNR) are computed from
    executed artifacts. Latency fields are recorded measurements only.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if iters < 1:
        raise ValueError(f"iters must be at least 1, got {iters}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}")
    workdir = Path(workdir)
    bundle_dir = workdir / fixture.name / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    inputs = _fresh_inputs(fixture)
    init_action = inputs[0]
    invariant_inputs = inputs[2:]
    policy = _fresh_model(fixture)
    reference = rollout_unhoisted_torch(
        policy, init_action, invariant_inputs, num_steps=num_steps
    )

    cfg = markat_config()
    rollout, hoist_report = markat.hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=inputs,
        varying_inputs=(0, 1),
        num_steps=num_steps,
        config=cfg,
    )
    with torch.no_grad():
        hoisted_out = rollout.rollout_euler(
            init_action.clone(), *invariant_inputs, num_steps=num_steps
        )
    hoisted_fidelity = _fidelity_record(reference, hoisted_out)

    # Vectorization already ran inside the hoist simplification (Phase 0);
    # record those events, then re-apply explicitly as the ticket's step
    # and record that (idempotent) call's events honestly.
    scene_multistream = _multistream_events(hoist_report.scene_encoder_report)
    step_multistream = _multistream_events(hoist_report.denoise_step_report)
    post_events = markat.vectorize_isomorphic_streams(rollout.scene_encoder)

    bundle = markat.export_hoisted_bundle(
        rollout,
        init_action=init_action,
        invariant_scene_inputs=invariant_inputs,
        output_dir=bundle_dir,
        target_backend=cfg.target_backend,
    )
    if not (
        bundle.scene_export_report.onnx_checker_passed
        and bundle.step_export_report.onnx_checker_passed
    ):
        raise RuntimeError(f"bundle export for {fixture.name} failed the ONNX checker")

    schedule = json.loads(bundle.schedule_json_path.read_text(encoding="utf-8"))
    if schedule.get("num_steps") != num_steps:
        raise RuntimeError(
            f"bundle schedule num_steps={schedule.get('num_steps')!r}, expected {num_steps}"
        )

    ort_out = _ort_bundle_rollout(
        bundle.scene_onnx_path,
        bundle.step_onnx_path,
        init_action,
        invariant_inputs,
        num_steps=num_steps,
    )
    ort_fidelity = _fidelity_record(reference, ort_out)
    internal_fidelity = (
        _fidelity_record(hoisted_out, ort_out)
        if bundle.ort_rollout_fidelity is not None
        else None
    )

    # Recorded latency only (harness output; tests never assert these).
    unhoisted_ms = _median_tick_ms(
        lambda: rollout_unhoisted_torch(
            policy, init_action, invariant_inputs, num_steps=num_steps
        ),
        warmup=warmup,
        iters=iters,
    )
    hoisted_ms = _median_tick_ms(
        lambda: rollout.rollout_euler(
            init_action.clone(), *invariant_inputs, num_steps=num_steps
        ),
        warmup=warmup,
        iters=iters,
    )
    ort_ms = _median_tick_ms(
        _ort_tick_runner(
            bundle.scene_onnx_path,
            bundle.step_onnx_path,
            init_action,
            invariant_inputs,
            num_steps=num_steps,
        ),
        warmup=warmup,
        iters=iters,
    )

    def _speedup(slower_ms: float, faster_ms: float) -> float | None:
        return round(slower_ms / faster_ms, 6) if faster_ms > 0 else None

    return {
        "fixture": fixture.name,
        "head_kind": fixture.head_kind,
        "task_label": fixture.task_label,
        "stand_in": True,
        "notes": fixture.notes,
        "seed": fixture.seed,
        "num_steps": num_steps,
        "input_shapes": [list(shape) for shape in fixture.input_shapes],
        "action_shape": list(init_action.shape),
        "output_shape": list(reference.shape),
        "hoisted_scene_ops": hoist_report.hoisted_call_ops,
        "hoisted_step_ops": hoist_report.step_call_ops,
        "unhoisted_rollout_flops": float(hoist_report.unhoisted_rollout_flops),
        "hoisted_rollout_flops": float(hoist_report.hoisted_rollout_flops),
        "rollout_flop_reduction_ratio": float(hoist_report.rollout_flop_reduction_ratio),
        "multistream_events_scene": scene_multistream,
        "multistream_events_step": step_multistream,
        "post_hoist_vectorize_events": [
            {"rule_name": event.rule_name, "description": event.description}
            for event in post_events
        ],
        "schedule_num_steps": schedule["num_steps"],
        "scene_cache_tensors": [
            {"name": entry["step_input"], "shape": entry["shape"]}
            for entry in schedule["scene_cache_tensors"]
        ],
        "scene_nodes": bundle.scene_export_report.total_nodes,
        "step_nodes": bundle.step_export_report.total_nodes,
        "scene_bytes": _artifact_bytes(bundle.scene_onnx_path),
        "step_bytes": _artifact_bytes(bundle.step_onnx_path),
        "bundle_bytes": (
            _artifact_bytes(bundle.scene_onnx_path)
            + _artifact_bytes(bundle.step_onnx_path)
        ),
        "scene_checker_passed": bool(bundle.scene_export_report.onnx_checker_passed),
        "step_checker_passed": bool(bundle.step_export_report.onnx_checker_passed),
        "hoisted_vs_unhoisted": hoisted_fidelity,
        "ort_bundle_vs_fp32": ort_fidelity,
        "ort_bundle_vs_hoisted_torch_internal": internal_fidelity,
        "bundle_ort_rollout_fidelity_present": bundle.ort_rollout_fidelity is not None,
        # Recorded measurements (benchmark harness only; never asserted):
        "unhoisted_torch_ms": round(unhoisted_ms, 6),
        "hoisted_torch_ms": round(hoisted_ms, 6),
        "ort_bundle_ms": round(ort_ms, 6),
        "speedup_hoisted_torch_vs_unhoisted": _speedup(unhoisted_ms, hoisted_ms),
        "speedup_ort_bundle_vs_unhoisted_torch": _speedup(unhoisted_ms, ort_ms),
        "warmup_iters": warmup,
        "timed_iters": iters,
        "intra_op_threads": torch.get_num_threads(),
        "external_blocked": list(EXTERNAL_BLOCKED),
    }


def _engine_name() -> str:
    from markat.egraph import _rs_bridge

    requested = _rs_bridge.requested_engine()
    if requested == "python":
        return "python"
    if requested == "rust" or _rs_bridge.require_rust_extension():
        return "rust"
    return "rust" if _rs_bridge.rust_extension_available() else "python"


def provenance() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", ""),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "markat": markat.__version__,
        "engine": _engine_name(),
        "hash_seed": os.environ.get("PYTHONHASHSEED", ""),
        "measured_on": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build_payload(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": "markat.diffusion_policy_suite/1",
        "ticket": "MKT-402",
        "scope": (
            "stand-in Diffusion Policy bundle export path (hoist + "
            "vectorize + export_hoisted_bundle) at K=10; open-loop "
            "fidelity on randomly initialized stand-ins; latency recorded, "
            "never asserted; no trained-checkpoint or closed-loop claims"
        ),
        "acceptance": {
            "closed_loop_pusht_mujoco_success_within_1pct": (
                "blocked_external: no lerobot/diffusion_policy/mujoco/pymunk "
                "runtime in this environment (see external_blocked)"
            ),
            "batch1_control_tick_speedup_ge_3x": (
                "recorded_only: per-fixture speedup fields in each entry; "
                "no wall-clock assertion anywhere"
            ),
            "hoist_vectorize_bundle_k10": "measured per fixture entry",
        },
        "external_blocked": list(EXTERNAL_BLOCKED),
        "config": (
            "tensorrt_orin target, min_sqnr_db=28.0, multistream batching "
            "default-on; export_hoisted_bundle(verify_ort_rollout=True)"
        ),
        "provenance": provenance(),
        "entries": entries,
    }


def write_record(entries: list[dict[str, Any]], records_dir: Path | None = None) -> Path:
    """Write one ``diffusion-policy-<utc>-<pid>.json`` record; return its path."""
    records_dir = records_dir or (ROOT / "_bench_records")
    records_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = records_dir / f"diffusion-policy-{stamp}-{os.getpid()}.json"
    text = json.dumps(build_payload(entries), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def render_markdown(payload: dict[str, Any]) -> str:
    """Render the measured suite report from a record payload."""
    prov = payload["provenance"]
    lines = [
        "# Diffusion Policy suite (MKT-402 stand-ins, measured)",
        "",
        "Measured by `benchmarks/suite_diffusion_policy.py` on this machine:",
        "",
        f"- Host: `{prov['hostname']}`; platform: {prov['platform']}",
        f"- Versions: python {prov['python']}, torch {prov['torch']}, "
        f"onnxruntime {prov['onnxruntime']}, markat {prov['markat']} "
        f"(e-graph engine: {prov['engine']})",
        f"- Measured on: {prov['measured_on']} (UTC). Record schema: `{payload['schema']}`.",
        "",
        "Both fixtures are **stand-ins with randomly initialized weights** "
        "(reduced widths/resolution vs the real Diffusion Policy "
        "configurations; see per-fixture notes). SQNR/MSE below is "
        "open-loop output fidelity of the hoisted/exported bundle against "
        "the FP32 PyTorch unsplit rollout on one seeded input -- not "
        "trained-model task success. Latency columns are recorded "
        "measurements from this run only and are never asserted.",
        "",
        "| Fixture | Head | K | Scene nodes | Step nodes | Bundle bytes | "
        "Hoisted SQNR dB | ORT vs FP32 SQNR dB | ORT MSE | FLOP reduction | "
        "Recorded ORT speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in payload["entries"]:
        speedup = entry["speedup_ort_bundle_vs_unhoisted_torch"]
        speedup_text = "n/a" if speedup is None else f"{speedup:.2f}x"
        lines.append(
            f"| {entry['fixture']} | {entry['head_kind']} | {entry['num_steps']} "
            f"| {entry['scene_nodes']} | {entry['step_nodes']} "
            f"| {entry['bundle_bytes']:,} "
            f"| {entry['hoisted_vs_unhoisted']['sqnr_db']:.2f} "
            f"| {entry['ort_bundle_vs_fp32']['sqnr_db']:.2f} "
            f"| {entry['ort_bundle_vs_fp32']['mse']:.6g} "
            f"| {entry['rollout_flop_reduction_ratio'] * 100:.1f}% "
            f"| {speedup_text} |"
        )
    lines += [
        "",
        "Blocked on external artifacts (not measured, not claimed):",
        "",
    ]
    for item in payload["external_blocked"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "Reproduce: `python benchmarks/suite_diffusion_policy.py "
        "--markdown-out docs/diffusion_policy_suite.md` from the repository "
        "root. Each run writes a fresh record under `_bench_records/`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures",
        nargs="*",
        choices=sorted(fixture_registry()),
        default=None,
        help="fixtures to measure (default: all)",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--steps", type=int, default=K_STEPS)
    parser.add_argument("--records-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters < MIN_REPORT_ITERS:
        parser.error(f"--iters must be at least {MIN_REPORT_ITERS} for the report protocol")
    if args.steps < 1:
        parser.error("--steps must be at least 1")

    fixtures = resolve_fixtures(args.fixtures)
    entries: list[dict[str, Any]] = []

    def run_all(workdir: Path) -> None:
        for fixture in fixtures:
            entry = measure_fixture(
                fixture,
                workdir,
                warmup=args.warmup,
                iters=args.iters,
                num_steps=args.steps,
            )
            entries.append(entry)
            print(
                f"{entry['fixture']}: K={entry['num_steps']}, "
                f"hoisted SQNR {entry['hoisted_vs_unhoisted']['sqnr_db']:.2f} dB, "
                f"ORT SQNR {entry['ort_bundle_vs_fp32']['sqnr_db']:.2f} dB, "
                f"bundle {entry['bundle_bytes']:,} bytes, "
                f"recorded ORT tick {entry['ort_bundle_ms']:.3f} ms",
                flush=True,
            )

    if args.work_dir is not None:
        run_all(args.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="markat-diffusion-suite-") as tmp:
            run_all(Path(tmp))

    record_path = write_record(entries, args.records_dir)
    print(f"record: {record_path}")
    if args.markdown_out is not None:
        payload = json.loads(record_path.read_text(encoding="utf-8"))
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(payload), encoding="utf-8", newline="\n")
        print(f"markdown: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
