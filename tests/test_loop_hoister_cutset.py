"""Regression tests for MKT-257: hoist cut-set boundary dedupe and constant promotion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig
from markat.exporter.onnx_export import export_hoisted_bundle
from markat.robotics.loop_hoister import (
    _dedupe_identical_expression_cuts,
    _expression_structural_key,
    hoist_loop_invariant_conditioning,
)


class _PerLayerRotaryEmbedding(nn.Module):
    """Per-layer RoPE module owning its own ``inv_freq`` buffer."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = pos_ids.unsqueeze(-1).float() * self.inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()


class _MultiLayerAttentionBlock(nn.Module):
    """Single transformer-style layer with per-layer RoPE and causal+pad mask."""

    def __init__(self, seq_len: int, dim: int) -> None:
        super().__init__()
        self.rotary = _PerLayerRotaryEmbedding(dim)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.seq_len = seq_len

    def forward(
        self,
        x: torch.Tensor,
        scene: torch.Tensor,
        pos_ids: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        cos, sin = self.rotary(pos_ids)
        k_raw = self.k_proj(scene)
        k = k_raw * cos + k_raw * sin
        v = self.v_proj(scene)
        q_raw = self.q_proj(x)
        q = q_raw * cos + q_raw * sin
        mask = torch.tril(torch.ones(self.seq_len, self.seq_len)) * pad_mask.unsqueeze(1)
        attn = q @ k.transpose(-1, -2) + mask
        return attn @ v


class _MultiLayerRopeMaskPolicy(nn.Module):
    """Synthetic multi-layer VLA policy reproducing MKT-257 boundary bloat.

    Each layer owns an identical-valued ``inv_freq`` buffer and builds an
    identical causal+padding mask from ``pad_mask``, while a float64 constant
    tensor also feeds into the step computation.
    """

    def __init__(self, n_layers: int = 4, seq_len: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_MultiLayerAttentionBlock(seq_len, dim) for _ in range(n_layers)]
        )
        self.register_buffer(
            "f64_scale", torch.arange(1, dim + 1, dtype=torch.float64) * 0.01
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        scene: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        pos_ids = pad_mask.cumsum(-1) - 1
        f64_const = torch.cos(self.f64_scale)
        out = x + t.unsqueeze(-1) * 0.0 + f64_const.to(dtype=x.dtype)
        for layer in self.layers:
            out = out + layer(out, scene, pos_ids, pad_mask)
        return out


def _eager_rollout(
    model: nn.Module,
    init_action: torch.Tensor,
    scene: torch.Tensor,
    pad_mask: torch.Tensor,
    num_steps: int,
) -> torch.Tensor:
    x = init_action.clone()
    dt = 1.0 / float(num_steps)
    bsz = x.shape[0]
    with torch.no_grad():
        for step in range(num_steps):
            t = torch.full((bsz,), float(step) * dt, dtype=x.dtype, device=x.device)
            v = model(x, t, scene, pad_mask)
            x = x + dt * v.to(dtype=x.dtype)
    return x


@pytest.mark.parametrize("fold_constants", [True, False])
def test_hoist_dedupes_per_layer_rope_masks_and_promotes_f64_constant(
    fold_constants: bool,
) -> None:
    """MKT-257: identical per-layer RoPE/masks collapse and constants promote."""
    torch.manual_seed(257)
    n_layers = 4
    policy = _MultiLayerRopeMaskPolicy(n_layers=n_layers, seq_len=4, dim=16).eval()
    x = torch.randn(1, 4, 16)
    t = torch.zeros(1)
    scene = torch.randn(1, 4, 16)
    pad_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

    cfg = (
        SimplificationConfig(
            quantization=QuantizationConfig(enabled=False),
            verify_numerics=False,
        )
        if fold_constants
        else SimplificationConfig(
            algebraic=AlgebraicConfig(enabled=False),
            quantization=QuantizationConfig(enabled=False),
            verify_numerics=False,
        )
    )
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(x, t, scene, pad_mask),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
    )

    # Raw cut-set per layer: cos, sin, k, mask, v (5 * 4 = 20).
    # After dedupe:
    # - 4 cos -> 1 cos
    # - 4 sin -> 1 sin
    # - 4 mask -> 1 mask
    # - 4 k + 4 v = 8 scene-dependent KV tensors
    # Total crossing = 8 + 3 = 11.
    assert report.boundary_cache_tensors_before == 20
    assert report.boundary_cache_tensors_after == 11
    assert report.boundary_dedupe is not None
    assert report.boundary_dedupe.nodes_before == 20
    assert report.boundary_dedupe.nodes_after == 11

    for test_scene, test_mask in (
        (scene, pad_mask),
        (torch.randn(1, 4, 16), torch.tensor([[1.0, 1.0, 0.0, 0.0]])),
    ):
        with torch.no_grad():
            cache = rollout.encode_scene(test_scene, test_mask)
            assert len(cache) == 11
            actual = rollout.rollout_euler(
                x.clone(), test_scene, test_mask, num_steps=3
            )
            expected = _eager_rollout(policy, x, test_scene, test_mask, num_steps=3)
            assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_export_hoisted_bundle_reflects_mkt257_dedupe_and_promotion(
    tmp_path: Path,
) -> None:
    """MKT-257: exported schedule and ONNX step inputs reflect dedupe + promotion."""
    torch.manual_seed(257)
    policy = _MultiLayerRopeMaskPolicy(n_layers=4, seq_len=4, dim=16).eval()
    x = torch.randn(1, 4, 16)
    t = torch.zeros(1)
    scene = torch.randn(1, 4, 16)
    pad_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

    cfg = SimplificationConfig(verify_numerics=False)
    rollout, _report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(x, t, scene, pad_mask),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
    )
    bundle = export_hoisted_bundle(
        rollout,
        init_action=x,
        invariant_scene_inputs=(scene, pad_mask),
        output_dir=tmp_path / "bundle_257",
        verify_ort_rollout=False,
    )

    schedule = json.loads((tmp_path / "bundle_257" / "markat_schedule.json").read_text())
    assert len(schedule["scene_cache_tensors"]) == 11
    assert rollout.scene_encoder is not None
    assert _report.boundary_cache_tensors_before == 20
    assert _report.boundary_cache_tensors_after == 11
    assert bundle.scene_onnx_path.exists()
    assert bundle.step_onnx_path.exists()


def test_expression_dedupe_distinguishes_unequal_buffers_and_tainted_buffers() -> None:
    """Buffers with different values or scene-side mutations never dedupe."""
    root = nn.Module()
    root.register_buffer("buf_a", torch.tensor([1.0, 2.0, 3.0, 4.0]))
    root.register_buffer("buf_b_same", torch.tensor([1.0, 2.0, 3.0, 4.0]))
    root.register_buffer("buf_c_diff", torch.tensor([1.0, 2.0, 3.0, 5.0]))
    root.register_buffer("buf_d_tainted", torch.tensor([1.0, 2.0, 3.0, 4.0]))

    scene_graph = torch.fx.Graph()
    pos = scene_graph.placeholder("pos")
    a = scene_graph.call_function(torch.mul, (pos, scene_graph.get_attr("buf_a")))
    b = scene_graph.call_function(torch.mul, (pos, scene_graph.get_attr("buf_b_same")))
    c = scene_graph.call_function(torch.mul, (pos, scene_graph.get_attr("buf_c_diff")))
    tainted_buf = scene_graph.get_attr("buf_d_tainted")
    scene_graph.call_function(torch.Tensor.add_, (tainted_buf, 0.0))
    d = scene_graph.call_function(torch.mul, (pos, tainted_buf))
    scene_graph.output((a, b, c, d))
    scene_gm = torch.fx.GraphModule(root, scene_graph)

    step_graph = torch.fx.Graph()
    _x = step_graph.placeholder("x")
    ca = step_graph.placeholder("cached_scene_0")
    cb = step_graph.placeholder("cached_scene_1")
    cc = step_graph.placeholder("cached_scene_2")
    cd = step_graph.placeholder("cached_scene_3")
    sum_ab = step_graph.call_function(torch.add, (ca, cb))
    sum_abc = step_graph.call_function(torch.add, (sum_ab, cc))
    sum_abcd = step_graph.call_function(torch.add, (sum_abc, cd))
    step_graph.output(sum_abcd)
    step_gm = torch.fx.GraphModule(nn.Module(), step_graph)

    ex_pos = torch.ones(1, 4)
    with torch.no_grad():
        cache = scene_gm(ex_pos)

    # Default _expression_structural_key keeps distinct buffer names apart.
    assert _expression_structural_key(scene_gm, a) != _expression_structural_key(
        scene_gm, b
    )

    # _dedupe_identical_expression_cuts collapses (a, b) -> a, while keeping c (diff value)
    # and d (scene-tainted buffer) separate: 4 -> 3.
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 2, 3)
    assert event is not None
    assert event.nodes_before == 4
    assert event.nodes_after == 3
