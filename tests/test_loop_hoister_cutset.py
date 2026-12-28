# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for #257 hoisted scene->step cut-set dedupe and promotion."""

from __future__ import annotations

import json
import operator

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import (
    AlgebraicConfig,
    QuantizationConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.exporter.onnx_export import export_hoisted_bundle
from markat.robotics.loop_hoister import (
    _dedupe_identical_constant_cuts,
    _dedupe_identical_expression_cuts,
    _expression_structural_key,
    _node_target_name,
    _promote_constant_cuts_to_step_initializers,
    hoist_loop_invariant_conditioning,
)


def _export_cfg(*, folded: bool) -> SimplificationConfig:
    return SimplificationConfig(
        frontend="export",
        algebraic=AlgebraicConfig(
            enabled=folded,
            enable_egraph=False,
            enable_horizontal_fusion=False,
        ),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=False,
    )


class _MultiLayerRopeMaskPolicy(nn.Module):
    """SmolVLA-like multi-layer policy with per-layer RoPE, masks, and a constant."""

    def __init__(self, num_layers: int = 4, seq_len: int = 6, head_dim: int = 4) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.scene_proj = nn.Linear(head_dim, head_dim)
        self.step_proj = nn.Linear(head_dim, head_dim)
        # Distinct per-layer buffers with identical values (mimics per-layer RoPE/masks).
        inv_freq = torch.tensor([1.0, 0.5, 0.25, 0.125])
        for layer_idx in range(num_layers):
            self.register_buffer(f"inv_freq_{layer_idx}", inv_freq.clone())
        # Input-independent folded constant table that should be promoted to step initializer.
        self.register_buffer("const_bias", torch.linspace(0.1, 0.4, head_dim))
        self.register_buffer(
            "causal_base",
            torch.tril(torch.ones((1, seq_len, seq_len), dtype=torch.bool)),
        )

    def forward(
        self,
        act: torch.Tensor,
        t: torch.Tensor,
        scene: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        scene_h = self.scene_proj(scene)
        pos_ids = torch.cumsum(
            torch.ops.prims.convert_element_type.default(pad_mask, torch.float32),
            dim=1,
        )
        pos_ids = pos_ids - 1.0
        h = self.step_proj(act) + t.unsqueeze(-1)
        const_term = self.const_bias * 2.0
        for layer_idx in range(self.num_layers):
            inv_freq = getattr(self, f"inv_freq_{layer_idx}")
            angles = pos_ids.unsqueeze(-1) * inv_freq
            cos_tbl = torch.cos(angles)
            sin_tbl = torch.sin(angles)
            pair_mask = pad_mask.unsqueeze(1) & pad_mask.unsqueeze(2)
            attn_mask = torch.bitwise_and(self.causal_base, pair_mask)
            mask_scale = attn_mask.float().mean(dim=-1, keepdim=True)
            h = h + scene_h + cos_tbl + sin_tbl + mask_scale + const_term
        return h


@pytest.mark.parametrize("folded", [True, False])
def test_hoist_collapses_rope_cumsum_masks_and_promotes_constant(folded: bool) -> None:
    torch.manual_seed(257)
    policy = _MultiLayerRopeMaskPolicy(num_layers=4, seq_len=6, head_dim=4).eval()
    act = torch.randn(1, 6, 4)
    t = torch.zeros(1, 1)
    scene = torch.randn(1, 6, 4)
    pad_mask = torch.tensor([[True, True, True, True, False, False]])

    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene, pad_mask),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_export_cfg(folded=folded),
    )

    # 4 layers * (cos, sin, mask) = 12 duplicate cuts -> collapse to 3 (cos, sin, mask)
    # + 1 scene_h + 1 const_term (promoted to step initializer) = 14 -> 4 crossed!
    assert report.boundary_cache_tensors_before == 14
    assert report.boundary_cache_tensors_after == 4
    assert report.boundary_dedupe is not None
    assert report.boundary_dedupe.rule_name == "identical_expression_cut"
    assert report.boundary_dedupe.nodes_before == 14
    assert report.boundary_dedupe.nodes_after == 5
    assert report.boundary_promotion is not None
    assert report.boundary_promoted_count == 1

    # Verify numerical parity across two distinct (scene, pad_mask) inputs.
    for s_in, m_in in (
        (scene, pad_mask),
        (torch.randn(1, 6, 4), torch.tensor([[True, True, False, False, False, False]])),
    ):
        with torch.no_grad():
            cache = rollout.encode_scene(s_in, m_in)
            assert len(cache) == 4
            got = rollout.forward_single_step(act, t, s_in, m_in)
            expected = policy(act, t, s_in, m_in)
        assert torch.allclose(got, expected, atol=1e-6, rtol=1e-5)


def test_hoist_dedupe_reflected_in_exported_bundle_schedule(tmp_path) -> None:
    torch.manual_seed(257)
    policy = _MultiLayerRopeMaskPolicy(num_layers=4, seq_len=6, head_dim=4).eval()
    act = torch.randn(1, 6, 4)
    t = torch.zeros(1, 1)
    scene = torch.randn(1, 6, 4)
    pad_mask = torch.tensor([[True, True, True, True, True, False]])

    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene, pad_mask),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_export_cfg(folded=True),
    )
    bundle = export_hoisted_bundle(
        rollout,
        init_action=act,
        invariant_scene_inputs=(scene, pad_mask),
        output_dir=tmp_path / "bundle_257",
        verify_ort_rollout=False,
    )
    schedule = json.loads(bundle.schedule_json_path.read_text(encoding="utf-8"))
    assert report.boundary_cache_tensors_before == 14
    assert report.boundary_cache_tensors_after == 4
    assert len(schedule["scene_cache_tensors"]) == 4
    assert len(schedule["promoted_constant_tensors"]) == 1
    assert bundle.scene_onnx_path.exists()
    assert bundle.step_onnx_path.exists()


def test_node_target_name_handles_prims_namespace() -> None:
    assert (
        _node_target_name(torch.ops.prims.convert_element_type.default)
        == "convert_element_type"
    )
    assert _node_target_name(torch.ops.aten.cumsum.default) == "cumsum"
    assert _node_target_name(torch.ops.aten.bitwise_and.Tensor) == "bitwise_and"


def test_expression_dedupe_collapses_same_node_even_for_opaque_or_large_producers() -> None:
    """Two outputs referencing the exact same fx.Node always produce one tensor."""
    root = nn.Module()
    root.add_module("proj", nn.Linear(4, 4).eval())

    scene_graph = fx.Graph()
    x = scene_graph.placeholder("x")
    # Opaque call_module: structural key returns None, yet same node still dedupes.
    proj_out = scene_graph.call_module("proj", (x,))
    # Distinct rand_like nodes must NOT dedupe.
    rand_a = scene_graph.call_function(torch.rand_like, (x,))
    rand_b = scene_graph.call_function(torch.rand_like, (x,))
    scene_graph.output((proj_out, proj_out, rand_a, rand_b, proj_out))
    scene_gm = fx.GraphModule(root, scene_graph)

    step_graph = fx.Graph()
    _a = step_graph.placeholder("a")
    cs = [step_graph.placeholder(f"cached_scene_{i}") for i in range(5)]
    acc = step_graph.call_function(operator.add, (cs[0], cs[1]))
    acc = step_graph.call_function(operator.add, (acc, cs[2]))
    acc = step_graph.call_function(operator.add, (acc, cs[3]))
    acc = step_graph.call_function(operator.add, (acc, cs[4]))
    step_graph.output(acc)
    step_gm = fx.GraphModule(nn.Module(), step_graph)

    ex = torch.randn(2, 4)
    with torch.no_grad():
        cache = scene_gm(ex)

    assert _expression_structural_key(scene_gm, proj_out) is None
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 2, 3)
    assert event is not None
    assert event.nodes_before == 5
    assert event.nodes_after == 3
    with torch.no_grad():
        assert torch.equal(
            step_gm(ex, cache[0], cache[2], cache[3]),
            cache[0] + cache[0] + cache[2] + cache[3] + cache[0],
        )


def test_expression_dedupe_distinguishes_unequal_tainted_and_unmaterializable() -> None:
    root = nn.Module()
    root.register_buffer("buf_a", torch.tensor([1.0, 2.0, 3.0, 4.0]))
    root.register_buffer("buf_b_same", torch.tensor([1.0, 2.0, 3.0, 4.0]))
    root.register_buffer("buf_c_diff", torch.tensor([1.0, 2.0, 3.0, 5.0]))
    root.register_buffer("buf_d_tainted", torch.tensor([1.0, 2.0, 3.0, 4.0]))

    scene_graph = fx.Graph()
    pos = scene_graph.placeholder("pos")
    a = scene_graph.call_function(torch.mul, (pos, scene_graph.get_attr("buf_a")))
    b = scene_graph.call_function(torch.mul, (pos, scene_graph.get_attr("buf_b_same")))
    c = scene_graph.call_function(torch.mul, (pos, scene_graph.get_attr("buf_c_diff")))
    tainted_buf = scene_graph.get_attr("buf_d_tainted")
    scene_graph.call_function(torch.Tensor.add_, (tainted_buf, 0.0))
    d = scene_graph.call_function(torch.mul, (pos, tainted_buf))
    # Third identical expression pointing to node b tests chaining via same_node_survivors.
    scene_graph.output((a, b, b, c, d))
    scene_gm = fx.GraphModule(root, scene_graph)

    step_graph = fx.Graph()
    _x = step_graph.placeholder("x")
    cs = [step_graph.placeholder(f"cached_scene_{i}") for i in range(5)]
    acc = step_graph.call_function(operator.add, (cs[0], cs[1]))
    acc = step_graph.call_function(operator.add, (acc, cs[2]))
    acc = step_graph.call_function(operator.add, (acc, cs[3]))
    acc = step_graph.call_function(operator.add, (acc, cs[4]))
    step_graph.output(acc)
    step_gm = fx.GraphModule(nn.Module(), step_graph)

    ex_pos = torch.ones(1, 4)
    with torch.no_grad():
        cache = scene_gm(ex_pos)

    # Default structural key preserves name-based distinction.
    assert _expression_structural_key(scene_gm, a) != _expression_structural_key(
        scene_gm, b
    )
    # Opt-in value-based key matches equal static buffers.
    assert _expression_structural_key(
        scene_gm, a, key_buffers_by_value=True
    ) == _expression_structural_key(scene_gm, b, key_buffers_by_value=True)

    # (a, b, b) collapse to a; c (unequal) and d (scene-tainted) stay distinct.
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 3, 4)
    assert event is not None
    assert event.nodes_before == 5
    assert event.nodes_after == 3


def test_expression_dedupe_skips_unmaterializable_cache_and_sparse_buffer() -> None:
    class _UnloadableTensor(torch.Tensor):
        @staticmethod
        def _make(values: torch.Tensor) -> _UnloadableTensor:
            return torch.Tensor._make_subclass(_UnloadableTensor, values, False)

        def detach(self) -> torch.Tensor:
            raise RuntimeError("unmaterializable")

    root = nn.Module()
    root.register_buffer("sparse_a", torch.tensor([1.0, 2.0]).to_sparse())
    root.register_buffer("sparse_b", torch.tensor([1.0, 2.0]).to_sparse())

    scene_graph = fx.Graph()
    pos = scene_graph.placeholder("pos")
    sa = scene_graph.call_function(torch.add, (pos, scene_graph.get_attr("sparse_a")))
    sb = scene_graph.call_function(torch.add, (pos, scene_graph.get_attr("sparse_b")))
    scene_graph.output((sa, sb))
    scene_gm = fx.GraphModule(root, scene_graph)

    # Sparse get_attr falls back to target name when key_buffers_by_value=True.
    assert _expression_structural_key(
        scene_gm, sa, key_buffers_by_value=True
    ) != _expression_structural_key(scene_gm, sb, key_buffers_by_value=True)

    step_graph = fx.Graph()
    _x = step_graph.placeholder("x")
    c0 = step_graph.placeholder("cached_scene_0")
    c1 = step_graph.placeholder("cached_scene_1")
    step_graph.output((c0, c1))
    step_gm = fx.GraphModule(nn.Module(), step_graph)

    bad_cache = (
        _UnloadableTensor._make(torch.tensor([1.0, 2.0])),
        _UnloadableTensor._make(torch.tensor([1.0, 2.0])),
    )
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, bad_cache, varying_count=1
    )
    assert kept == (0, 1)
    assert event is None


def test_boundary_helpers_handle_empty_cutset() -> None:
    scene_graph = fx.Graph()
    scene_graph.placeholder("scene")
    scene_graph.output(())
    scene_gm = fx.GraphModule(nn.Module(), scene_graph)

    step_graph = fx.Graph()
    x = step_graph.placeholder("x")
    step_graph.output(x)
    step_gm = fx.GraphModule(nn.Module(), step_graph)

    assert _dedupe_identical_constant_cuts(scene_gm, step_gm, (), varying_count=1) == (
        (),
        None,
    )
    assert _dedupe_identical_expression_cuts(scene_gm, step_gm, (), varying_count=1) == (
        (),
        None,
    )
    assert _promote_constant_cuts_to_step_initializers(
        scene_gm, step_gm, (), varying_count=1
    ) == ((), None, ())
