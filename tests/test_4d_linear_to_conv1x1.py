# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1705: Lower 4D flatten-transpose-Linear-transpose-reshape chains to 1x1 Conv2d."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import AlgebraicConfig, SimplificationConfig
from markat.frontend.metadata import propagate_metadata
from markat.passes.fusion import (
    _extract_linear_weights,
    _is_flatten_2_3,
    _is_reshape_or_view,
    _is_transpose_1_2,
    lower_4d_linear_to_conv1x1,
)
from markat.simplifier import MarkatSimplifier


class _MixFFNBlock(nn.Module):
    def __init__(self, c_in: int = 8, c_out: int = 16, *, bias: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(c_in, c_out, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        t = self.proj(t).transpose(1, 2).view(b, -1, h, w)
        return t


def _count_conv1x1(gm: fx.GraphModule) -> int:
    modules = dict(gm.named_modules())
    return sum(
        1
        for n in gm.graph.nodes
        if n.op == "call_module"
        and isinstance(modules.get(str(n.target)), nn.Conv2d)
        and modules[str(n.target)].kernel_size == (1, 1)
    )


def test_lower_4d_linear_to_conv1x1_happy_paths_and_simplifier() -> None:
    torch.manual_seed(1705)
    x = torch.randn(2, 8, 4, 6)

    for bias in (True, False):
        gm = fx.symbolic_trace(_MixFFNBlock(8, 16, bias=bias).eval())
        # Pre-seed an existing conv1x1_0 name to exercise collision avoidance.
        gm.add_submodule("conv1x1_0", nn.Identity())
        for n in gm.graph.nodes:
            if n.op == "call_module" and n.target == "proj":
                n.meta["markat_lineage"] = ("proj", "unit")
        propagate_metadata(gm, (x,))
        with torch.no_grad():
            ref = gm(x)

        events = lower_4d_linear_to_conv1x1(gm)
        assert len(events) == 1
        assert events[0].rule_name == "linear_4d_to_conv1x1"
        assert events[0].carried_lineage == (("proj", "unit"),)
        assert _count_conv1x1(gm) == 1
        assert "conv1x1_1" in dict(gm.named_modules())
        with torch.no_grad():
            torch.testing.assert_close(gm(x), ref, atol=1e-6, rtol=1e-5)

        # Second pass is a no-op.
        assert lower_4d_linear_to_conv1x1(gm) == []

    # Functional F.linear with keyword bias= and negative dims.
    class _FuncMixFFN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(12, 8))
            self.b = nn.Parameter(torch.randn(12))

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            t = torch.flatten(inp, 2, -1).transpose(-2, -1)
            t = F.linear(t, self.w, bias=self.b)
            return torch.reshape(torch.transpose(t, 2, 1), (2, 12, 4, 6))

    gm_fn = fx.symbolic_trace(_FuncMixFFN().eval())
    propagate_metadata(gm_fn, (x,))
    with torch.no_grad():
        ref_fn = gm_fn(x)
    events_fn = lower_4d_linear_to_conv1x1(gm_fn)
    assert len(events_fn) == 1
    assert _count_conv1x1(gm_fn) == 1
    with torch.no_grad():
        torch.testing.assert_close(gm_fn(x), ref_fn, atol=1e-6, rtol=1e-5)

    # Full MarkatSimplifier pipeline + skip_rewrites bisection.
    model = _MixFFNBlock(8, 16, bias=True).eval()
    cfg = SimplificationConfig(algebraic=AlgebraicConfig(enabled=True, enable_egraph=False))
    gm_simp, rep = MarkatSimplifier(cfg).simplify(model, (x,))
    assert any(e.rule_name == "linear_4d_to_conv1x1" for e in rep.rewrites)
    assert _count_conv1x1(gm_simp) == 1

    gm_skip = fx.symbolic_trace(_MixFFNBlock(8, 16, bias=True).eval())
    propagate_metadata(gm_skip, (x,))
    first_key = lower_4d_linear_to_conv1x1(
        fx.symbolic_trace(_MixFFNBlock(8, 16, bias=True).eval())
        if False
        else gm_skip,
        skip_rewrites={"algebraic:linear_4d_to_conv1x1:0"},
    )
    assert first_key == []


def test_lower_4d_linear_guards_and_fallbacks() -> None:
    torch.manual_seed(1705)
    x = torch.randn(2, 8, 4, 6)

    # 1. Protected module pattern leaves chain untouched.
    gm_prot = fx.symbolic_trace(_MixFFNBlock(8, 16).eval())
    propagate_metadata(gm_prot, (x,))
    assert lower_4d_linear_to_conv1x1(gm_prot, protected_module_patterns=("proj",)) == []
    assert _count_conv1x1(gm_prot) == 0

    # 2. Multi-user intermediate nodes decline.
    class _SharedTOut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 16)

        def forward(self, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            t = inp.flatten(2).transpose(1, 2)
            t_out = self.proj(t).transpose(1, 2)
            return t_out.reshape(2, 16, 4, 6), t_out

    gm_multi = fx.symbolic_trace(_SharedTOut().eval())
    propagate_metadata(gm_multi, (x,))
    assert lower_4d_linear_to_conv1x1(gm_multi) == []

    # 3. Non-matching spatial H/W reshape (e.g. swaps H and W -> 6, 4) declines.
    class _SwappedHW(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 16)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            t = inp.flatten(2).transpose(1, 2)
            return self.proj(t).transpose(1, 2).reshape(2, 16, 6, 4)

    gm_hw = fx.symbolic_trace(_SwappedHW().eval())
    propagate_metadata(gm_hw, (x,))
    assert lower_4d_linear_to_conv1x1(gm_hw) == []

    # 4. Dtype mismatch between input and weight declines.
    gm_dt = fx.symbolic_trace(_MixFFNBlock(8, 16).eval())
    propagate_metadata(gm_dt, (x,))
    for n in gm_dt.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_dtype"] = torch.float16
    assert lower_4d_linear_to_conv1x1(gm_dt) == []

    # 5. Helper boundary checks for _is_transpose_1_2, _is_flatten_2_3, _is_reshape_or_view, _extract_linear_weights.
    g = fx.Graph()
    xp = g.placeholder("x")
    t_bad_len = g.call_function(torch.transpose, (xp, 1))
    t_bad_bool = g.call_function(torch.transpose, (xp, True, 2))
    t_bad_dims = g.call_function(torch.transpose, (xp, 0, 1))
    f_bad_kw = g.call_function(torch.flatten, (xp,), {"foo": 1})
    f_bad_start_bool = g.call_function(torch.flatten, (xp, True, 3))
    f_bad_end_bool = g.call_function(torch.flatten, (xp, 2, False))
    f_bad_dims = g.call_function(torch.flatten, (xp, 1, 3))
    r_good = g.call_method("reshape", (xp, 2, 4))
    g.output((t_bad_len, t_bad_bool, t_bad_dims, f_bad_kw, f_bad_start_bool, f_bad_end_bool, f_bad_dims, r_good))
    gm_h = fx.GraphModule(nn.Module(), g)
    assert _is_transpose_1_2(xp) is False
    assert _is_transpose_1_2(t_bad_len) is False
    assert _is_transpose_1_2(t_bad_bool) is False
    assert _is_transpose_1_2(t_bad_dims) is False
    assert _is_flatten_2_3(xp) is False
    assert _is_flatten_2_3(g.call_function(torch.flatten, (1.0,))) is False
    assert _is_flatten_2_3(f_bad_kw) is False
    assert _is_flatten_2_3(f_bad_start_bool) is False
    assert _is_flatten_2_3(f_bad_end_bool) is False
    assert _is_flatten_2_3(f_bad_dims) is False
    assert _is_reshape_or_view(r_good) is True

    # _extract_linear_weights declines on hooked/non-Linear modules and malformed F.linear.
    mod_hook = nn.Linear(8, 8)
    mod_hook.register_forward_hook(lambda m, i, o: o)
    gm_hook = fx.GraphModule(nn.Module(), fx.Graph())
    gm_hook.add_submodule("lin", mod_hook)
    gm_hook.add_submodule("id", nn.Identity())
    gm_hook.register_buffer("w3", torch.randn(2, 2, 2))
    gm_hook.register_buffer("w2", torch.randn(4, 8))
    gm_hook.register_buffer("b2", torch.randn(2, 4))
    xh = gm_hook.graph.placeholder("x")
    w3_n = gm_hook.graph.get_attr("w3")
    w2_n = gm_hook.graph.get_attr("w2")
    b2_n = gm_hook.graph.get_attr("b2")
    lin_h = gm_hook.graph.call_module("lin", (xh,))
    id_h = gm_hook.graph.call_module("id", (xh,))
    flin_short = gm_hook.graph.call_function(F.linear, (xh,))
    flin_bad_kw = gm_hook.graph.call_function(F.linear, (xh, w2_n), {"extra": 1})
    flin_non_attr = gm_hook.graph.call_function(F.linear, (xh, xh))
    flin_w3 = gm_hook.graph.call_function(F.linear, (xh, w3_n))
    flin_b_non_attr = gm_hook.graph.call_function(F.linear, (xh, w2_n, xh))
    flin_b2 = gm_hook.graph.call_function(F.linear, (xh, w2_n, b2_n))
    gm_hook.graph.output((lin_h, id_h, flin_short, flin_bad_kw, flin_non_attr, flin_w3, flin_b_non_attr, flin_b2, xh))
    mods = dict(gm_hook.named_modules())
    assert _extract_linear_weights(lin_h, mods, gm_hook) is None
    assert _extract_linear_weights(id_h, mods, gm_hook) is None
    assert _extract_linear_weights(flin_short, mods, gm_hook) is None
    assert _extract_linear_weights(flin_bad_kw, mods, gm_hook) is None
    assert _extract_linear_weights(flin_non_attr, mods, gm_hook) is None
    assert _extract_linear_weights(flin_w3, mods, gm_hook) is None
    assert _extract_linear_weights(flin_b_non_attr, mods, gm_hook) is None
    assert _extract_linear_weights(flin_b2, mods, gm_hook) is None
    assert _extract_linear_weights(xh, mods, gm_hook) is None

    # 6. Structural mismatches in lower_4d_linear_to_conv1x1 decline cleanly.
    g_struct = fx.Graph()
    xs = g_struct.placeholder("x")
    xs.meta["markat_shape"] = (2, 8, 4)  # 3D, not 4D
    xs.meta["markat_dtype"] = torch.float32
    r_no_t = g_struct.call_function(torch.reshape, (g_struct.call_function(torch.relu, (xs,)), (2, 8, 4)))
    lin_only = g_struct.call_module("proj", (xs,))
    r_no_tin = g_struct.call_function(torch.reshape, (g_struct.call_function(torch.transpose, (lin_only, 1, 2)), (2, 16, 4)))
    r_no_flat = g_struct.call_function(
        torch.reshape,
        (
            g_struct.call_function(
                torch.transpose,
                (g_struct.call_module("proj", (g_struct.call_function(torch.transpose, (xs, 1, 2)),)), 1, 2),
            ),
            (2, 16, 4),
        ),
    )
    f3 = g_struct.call_function(torch.flatten, (xs, 2, 3))
    r_3d = g_struct.call_function(
        torch.reshape,
        (
            g_struct.call_function(
                torch.transpose,
                (g_struct.call_module("proj", (g_struct.call_function(torch.transpose, (f3, 1, 2)),)), 1, 2),
            ),
            (2, 16, 4),
        ),
    )
    g_struct.output((r_no_t, r_no_tin, r_no_flat, r_3d))
    root_struct = nn.Module()
    root_struct.proj = nn.Linear(8, 16)
    gm_struct = fx.GraphModule(root_struct, g_struct)
    assert lower_4d_linear_to_conv1x1(gm_struct) == []

    # 7. Bias dtype mismatch declines cleanly.
    gm_bdt = fx.symbolic_trace(_MixFFNBlock(8, 16, bias=True).eval())
    propagate_metadata(gm_bdt, (x,))
    gm_bdt.proj.bias = nn.Parameter(gm_bdt.proj.bias.to(torch.float16))
    assert lower_4d_linear_to_conv1x1(gm_bdt) == []
