"""Unit and behavioral tests for MKT-1712: shared get_attr grid_sample and expert MLP tail batching."""

from __future__ import annotations

import copy

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.robotics.multistream import vectorize_isomorphic_streams


def _trace_with_shapes(mod: nn.Module, *xs: torch.Tensor) -> fx.GraphModule:
    gm = fx.symbolic_trace(mod.eval())
    fx.passes.shape_prop.ShapeProp(gm).propagate(*xs)
    return gm


def test_grid_sample_shared_getattr_buffer_batches_without_window_closure() -> None:
    class MultiCamSharedGrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cams = nn.ModuleList([nn.Conv2d(3, 8, 3, padding=1) for _ in range(4)])
            self.register_buffer("grid", torch.linspace(-0.5, 0.5, 32).view(1, 4, 4, 2).clone())

        def forward(
            self, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor
        ) -> torch.Tensor:
            feats = [cam(c) for cam, c in zip(self.cams, (c0, c1, c2, c3))]
            return sum(F.grid_sample(f, self.grid, align_corners=False) for f in feats)

    xs = tuple(torch.randn(1, 3, 6, 6) for _ in range(4))
    ref = MultiCamSharedGrid().eval()
    gm = _trace_with_shapes(copy.deepcopy(ref), *xs)
    events = vectorize_isomorphic_streams(gm)
    assert [e.rule_name for e in events] == ["isomorphic_grid_sample_vectorization"]
    assert torch.allclose(gm(*xs), ref(*xs), atol=1e-5, rtol=1e-5)


def test_grid_sample_duplicate_non_getattr_grid_declines() -> None:
    class MultiCamNonAttrGrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cams = nn.ModuleList([nn.Conv2d(3, 4, 3, padding=1) for _ in range(2)])

        def forward(self, c0: torch.Tensor, c1: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            g_scaled = g * 0.5
            return F.grid_sample(self.cams[0](c0), g_scaled, align_corners=False) + F.grid_sample(
                self.cams[1](c1), g_scaled, align_corners=False
            )

    c0, c1 = torch.randn(1, 3, 4, 4), torch.randn(1, 3, 4, 4)
    g = torch.zeros(1, 4, 4, 2)
    gm = _trace_with_shapes(MultiCamNonAttrGrid(), c0, c1, g)
    assert vectorize_isomorphic_streams(gm) == []


def test_split_expert_silu_and_linear_tails_batch_with_stack_bmm_unbind() -> None:
    class SplitExperts(nn.Module):
        def __init__(self, has_bias: bool = True, mixed_bias: bool = False) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 32)
            self.acts = nn.ModuleList([nn.SiLU() for _ in range(4)])
            self.tails = nn.ModuleList(
                [
                    nn.Linear(8, 6, bias=(i % 2 == 0) if mixed_bias else has_bias)
                    for i in range(4)
                ]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            chunks = torch.split(self.proj(x), 8, dim=-1)
            outs = [
                tail(act(chunks[i]))
                for i, (act, tail) in enumerate(zip(self.acts, self.tails))
            ]
            return torch.stack(outs, dim=-2)

    x = torch.randn(1, 4, 8)
    for has_bias, mixed_bias in ((True, False), (False, False), (True, True)):
        ref = SplitExperts(has_bias=has_bias, mixed_bias=mixed_bias).eval()
        gm = _trace_with_shapes(copy.deepcopy(ref), x)
        events = vectorize_isomorphic_streams(gm)
        assert [e.rule_name for e in events] == ["isomorphic_stream_batch_vectorization"]
        assert torch.allclose(gm(x), ref(x), atol=1e-5, rtol=1e-5)
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        if not mixed_bias:
            assert torch.bmm in targets
            assert torch.unbind in targets


def test_rank2_split_linear_tails_and_hook_guard() -> None:
    class Rank2SplitLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 16)
            self.tails = nn.ModuleList([nn.Linear(8, 4) for _ in range(2)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = torch.chunk(self.proj(x), 2, dim=-1)
            return self.tails[0](a) + self.tails[1](b)

    x = torch.randn(3, 8)
    ref = Rank2SplitLinear().eval()
    gm = _trace_with_shapes(copy.deepcopy(ref), x)
    events = vectorize_isomorphic_streams(gm)
    assert [e.rule_name for e in events] == ["isomorphic_stream_batch_vectorization"]
    assert torch.allclose(gm(x), ref(x), atol=1e-5, rtol=1e-5)

    # Hook on one expert tail blocks batching
    gm_hook = _trace_with_shapes(copy.deepcopy(ref), x)
    gm_hook.get_submodule("tails.1").register_forward_hook(lambda m, i, o: o)
    hook_events = vectorize_isomorphic_streams(gm_hook)
    assert [e.rule_name for e in hook_events] == ["near_miss_stream_batching_not_applied"]


def test_act_linear_fanout_expert_tails_batch() -> None:
    class FanoutExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.ModuleList(
                [nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8)) for _ in range(4)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.stack([e(x) for e in self.experts], dim=-2)

    x = torch.randn(1, 3, 8)
    ref = FanoutExperts().eval()
    gm = _trace_with_shapes(copy.deepcopy(ref), x)
    events = vectorize_isomorphic_streams(gm)
    assert [e.rule_name for e in events] == ["isomorphic_stream_batch_vectorization"]
    assert torch.allclose(gm(x), ref(x), atol=1e-5, rtol=1e-5)
