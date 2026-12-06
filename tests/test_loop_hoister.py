"""Tests for diffusion loop hoisting, the dual-rate rollout wrapper, and cross-attention expansion."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn

import markat
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.report import FidelityMetrics
from markat.robotics.loop_hoister import (
    HoistedDiffusionRollout,
    LoopHoistReport,
    _clone_referenced_state_into_module,
    _expand_cross_attention_for_hoisting,
    hoist_loop_invariant_conditioning,
)


class _Step(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
    ) -> torch.Tensor:
        return self.proj(x) + cache + t.unsqueeze(1)


class _TinyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
        self.head = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        return self.head(act + self.scene(scene) + t.unsqueeze(1))


def _rollout() -> HoistedDiffusionRollout:
    torch.manual_seed(100)
    scene = fx.symbolic_trace(nn.Linear(4, 4).eval())
    step = fx.symbolic_trace(_Step().eval())
    return HoistedDiffusionRollout(
        scene_encoder=scene,
        denoise_step=step,
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=3,
    ).eval()


def test_rollout_wrapper_entry_points() -> None:
    rollout = _rollout()
    x = torch.randn(2, 4)
    t = torch.randn(2)
    c = torch.randn(2, 4)

    with torch.no_grad():
        encoded = rollout.encode_scene(c)
        assert isinstance(encoded, tuple) and len(encoded) == 1
        assert torch.allclose(encoded[0], rollout.scene_encoder(c))
        step_out = rollout.step_with_cache(x, t, scene_cache=encoded)
        single = rollout.forward_single_step(x, t, c)
        rolled = rollout.rollout_euler(x, c, num_steps=2)
        forward_out = rollout.forward(x, c)
        default_rolled = rollout.rollout_euler(x, c)

    assert step_out.shape == x.shape
    assert torch.allclose(step_out, single)
    assert rolled.shape == x.shape
    assert torch.allclose(forward_out, default_rolled)


def test_loop_hoist_report_summary_and_zero_ratio() -> None:
    report = LoopHoistReport(
        num_steps=4,
        hoisted_call_ops=2,
        step_call_ops=5,
        unhoisted_rollout_flops=0.0,
        hoisted_rollout_flops=0.0,
    )
    assert report.rollout_flop_reduction_ratio == 0.0
    assert "K=4" in report.summary()

    report.rollout_fidelity = FidelityMetrics(
        max_abs_error=0.1,
        mean_abs_error=0.01,
        relative_l2_error=0.02,
        cosine_similarity=0.999,
        sqnr_db=40.0,
    )
    report.unhoisted_rollout_flops = 100.0
    report.hoisted_rollout_flops = 25.0
    assert report.rollout_flop_reduction_ratio == 0.75
    assert "Rollout Fidelity" in report.summary()


class _CrossAttention(nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(32, 4, batch_first=kwargs.pop("batch_first", True), **kwargs)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(q, k, v, need_weights=False)
        return out


def _trace_mha(model: nn.Module, *shapes: tuple[int, ...]) -> tuple[fx.GraphModule, list[fx.Node]]:
    gm = fx.symbolic_trace(model)
    sample = tuple(torch.randn(*shape) for shape in shapes)
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(gm, sample)
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    return gm, placeholders


def test_cross_attention_expansion_creates_separate_projections() -> None:
    gm, placeholders = _trace_mha(
        _CrossAttention(), (2, 8, 32), (2, 8, 32), (2, 8, 32)
    )
    _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
    for name in ("_cross_q_0", "_cross_k_0", "_cross_v_0", "_cross_out_0"):
        assert hasattr(gm, name)


def test_cross_attention_expansion_skips_unsupported_variants() -> None:
    q = torch.randn(2, 8, 32)

    # Self-attention: K/V are also step-varying.
    gm, placeholders = _trace_mha(_CrossAttention(), q.shape, q.shape, q.shape)
    _expand_cross_attention_for_hoisting(gm, set(placeholders))
    assert not hasattr(gm, "_cross_q_0")

    # add_zero_attn and non-batch-first variants.
    for model in (_CrossAttention(add_zero_attn=True), _CrossAttention(batch_first=False)):
        shapes = ((8, 2, 32),) * 3 if not model.mha.batch_first else ((2, 8, 32),) * 3
        gm, placeholders = _trace_mha(model, *shapes)
        _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
        assert not hasattr(gm, "_cross_q_0")

    # Explicit attention mask prevents the split.
    class Masked(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(32, 4, batch_first=True)

        def forward(
            self, qq: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            out, _ = self.mha(qq, kk, vv, attn_mask=mask, need_weights=False)
            return out

    gm, placeholders = _trace_mha(
        Masked(), (2, 8, 32), (2, 8, 32), (2, 8, 32), (8, 8)
    )
    _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
    assert not hasattr(gm, "_cross_q_0")

    # Consuming attention weights blocks the rewrite.
    class Weighted(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(32, 4, batch_first=True)

        def forward(self, qq: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
            out, weights = self.mha(qq, kk, vv)
            return out + weights.mean()

    gm, placeholders = _trace_mha(
        Weighted(), (2, 8, 32), (2, 8, 32), (2, 8, 32)
    )
    _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
    assert not hasattr(gm, "_cross_q_0")


def test_cross_attention_expansion_avoids_name_collisions() -> None:
    gm, placeholders = _trace_mha(
        _CrossAttention(), (2, 8, 32), (2, 8, 32), (2, 8, 32)
    )
    gm.add_submodule("_cross_q_0", nn.Identity())
    gm.add_submodule("_cross_k_0", nn.Identity())
    _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
    assert hasattr(gm, "_cross_q_1")
    assert hasattr(gm, "_cross_k_1")


def test_clone_referenced_state_handles_nested_modules_and_attrs() -> None:
    class Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class Outer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = Inner()
            self.scale = nn.Parameter(torch.randn(4))
            self.register_buffer("offset", torch.randn(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x) * self.scale + self.offset

    src = fx.symbolic_trace(Outer().eval())
    sub = fx.Graph()
    x = sub.placeholder("x")
    call = sub.call_module("block.proj", (x,))
    weight = sub.get_attr("block.proj.weight")
    scale = sub.get_attr("scale")
    offset = sub.get_attr("offset")
    sub.output((call, weight, scale, offset))

    cloned = _clone_referenced_state_into_module(src, sub)
    with torch.no_grad():
        out, w, s, o = cloned(torch.randn(2, 4))
    assert out.shape == (2, 4)
    assert w.shape == (4, 4) and s.shape == (4,) and o.shape == (4,)
    assert isinstance(cloned.block.proj.weight, nn.Parameter)
    assert isinstance(cloned.scale, nn.Parameter)
    assert "offset" in cloned._buffers


def test_hoist_threads_dynamic_shapes_through_both_subgraphs() -> None:
    """A declared batch axis stays symbolic in the hoisted scene and step graphs.

    The hoister splits one step graph into two and simplifies each; the
    ``dynamic_shapes`` declaration must reach both so the emitted artifacts are
    not pinned to the example batch extent, and pricing must resolve the symbol
    at its declared typical binding.
    """
    import sympy
    from torch.export import Dim

    torch.manual_seed(102)
    policy = _TinyPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.zeros(2)
    scene = torch.randn(2, 4)
    batch = Dim("batch", min=1, max=8)
    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=False,
    )
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
        dynamic_shapes={"act": {0: batch}, "t": {0: batch}, "scene": {0: batch}},
    )

    symbol = sympy.Symbol("batch", integer=True, positive=True)
    declared = {
        "scene_encoder": (rollout.scene_encoder, {"scene"}),
        "denoise_step": (rollout.denoise_step, {"act", "t"}),
    }
    for module, names in declared.values():
        shapes = {
            node.name: node.meta["markat_shape"]
            for node in module.graph.nodes
            if node.op == "placeholder"
        }
        for name in names:
            assert shapes[name][0] == symbol, name
        assert module.meta["markat_dim_bounds"]["batch"] == (1, 2, 8)

    # The cut value is concrete by construction and stays that way.
    cached = next(
        node
        for node in rollout.denoise_step.graph.nodes
        if node.name.startswith("cached_scene_")
    )
    assert cached.meta["markat_shape"] == (2, 4)

    # Pricing saw the symbols (typical binding 2) instead of dropping them.
    assert 0.0 < report.hoisted_rollout_flops < report.unhoisted_rollout_flops

    # The symbolic artifacts still execute at a batch extent never seen during
    # hoisting, proving the declaration was not reduced to a constant.
    with torch.no_grad():
        out = rollout.rollout_euler(torch.randn(5, 4), torch.randn(5, 4), num_steps=2)
    assert out.shape == (5, 4)


def test_hoist_without_numerical_verification() -> None:
    torch.manual_seed(101)
    policy = _TinyPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.zeros(2)
    scene = torch.randn(2, 4)
    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=False,
    )
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
    )
    assert report.rollout_fidelity is None
    assert "K=3" in report.summary()
    with torch.no_grad():
        out = rollout.rollout_euler(act, scene, num_steps=3)
    assert out.shape == act.shape
