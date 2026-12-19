# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Behavioral and edge-case tests for MKT-1704: FiLM / adaLN-Zero bias offset folding."""

from __future__ import annotations

import operator

import torch
import torch.fx as fx
import torch.nn as nn
from torch.fx.passes.shape_prop import ShapeProp

import markat
from markat.passes.folding import fold_affine_norms


def test_film_and_adaln_bias_offset_fold_split_chunk_narrow_and_no_bias() -> None:
    """Happy path: bias=True and bias=None Linear chunks fold 1.0+scale into bias."""
    class _FilmNoBias(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cond_proj = nn.Linear(4, 8, bias=False)
            self.register_buffer("chan_off", torch.linspace(0.5, 2.0, 4))

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            scale, shift = self.cond_proj(c).chunk(2, dim=-1)
            scale = scale.unsqueeze(-1) + 1.0
            shift = shift.unsqueeze(-1) + self.chan_off.view(1, 4, 1)
            return x * scale + shift

    x = torch.randn(2, 4, 5)
    c = torch.randn(2, 4)
    m = _FilmNoBias().eval()
    with torch.no_grad():
        ref = m(x, c)
    gm, rep = markat.simplify(
        m,
        example_inputs=(x, c),
        config=markat.SimplificationConfig(unified_egraph_mode=False),
    )
    with torch.no_grad():
        out = gm(x, c)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert any(r.rule_name == "linear_bias_offset_fold" for r in rep.rewrites)
    assert gm.cond_proj.bias is not None

    # Direct torch.narrow + torch.split with section list + torch.unsqueeze
    class _NarrowAndSplitSections(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 6)

        def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            p = self.proj(c)
            a, b = torch.split(p, [2, 4], dim=-1)
            n = torch.narrow(p, 1, 2, 4)
            return torch.unsqueeze(a, -1) + 1.0, b + 0.5, n + 0.25

    gm2 = fx.symbolic_trace(_NarrowAndSplitSections().eval())
    ShapeProp(gm2).propagate(c)
    with torch.no_grad():
        ref2 = gm2(c)
    events2 = fold_affine_norms(gm2)
    with torch.no_grad():
        out2 = gm2(c)
    # Only `a` ([0:2]) folds; `b` and `n` overlap on [2:6] so both decline safely.
    assert len(events2) == 1
    for o, r in zip(out2, ref2):
        assert torch.allclose(o, r, atol=1e-5, rtol=1e-5)

    # Disjoint narrow + chunk (with int split_size) both fold cleanly.
    class _DisjointNarrowAndSplitInt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 6)

        def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            p = self.proj(c)
            n = torch.narrow(p, 1, 0, 2)
            _, b = torch.split(p, 4, dim=-1)
            return n + 1.0, b + 0.5

    gm3 = fx.symbolic_trace(_DisjointNarrowAndSplitInt().eval())
    ShapeProp(gm3).propagate(c)
    with torch.no_grad():
        ref3 = gm3(c)
    # split(p, 4, -1) gives [0:4] and [4:6]; narrow is [0:2] -> overlaps [0:4] so only b ([4:6]) folds!
    events3 = fold_affine_norms(gm3)
    with torch.no_grad():
        out3 = gm3(c)
    assert len(events3) == 1
    for o, r in zip(out3, ref3):
        assert torch.allclose(o, r, atol=1e-5, rtol=1e-5)

    # Chunk via fold_affine_norms directly (covers torch.chunk path in _resolve_linear_slice).
    class _DirectChunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 6)

        def forward(self, c: torch.Tensor) -> torch.Tensor:
            a, b = torch.chunk(self.proj(c), 2, dim=-1)
            return (a + 1.0) + b

    gm4 = fx.symbolic_trace(_DirectChunk().eval())
    ShapeProp(gm4).propagate(c)
    with torch.no_grad():
        ref4 = gm4(c)
    events4 = fold_affine_norms(gm4)
    with torch.no_grad():
        out4 = gm4(c)
    assert len(events4) == 1
    assert torch.allclose(out4, ref4, atol=1e-5, rtol=1e-5)


def test_film_bias_offset_fold_safety_guards_decline_cleanly() -> None:
    """Declines on shared Linear, unshifted extra consumer, non-finite offset, and skip_rewrites."""
    class _SharedLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 8)

        def forward(self, c: torch.Tensor) -> torch.Tensor:
            a, _ = self.proj(c).chunk(2, dim=-1)
            b, _ = self.proj(c).chunk(2, dim=-1)
            return (a.unsqueeze(-1) + 1.0) + (b.unsqueeze(-1) + 1.0)

    c = torch.randn(2, 4)
    gm_shared = fx.symbolic_trace(_SharedLinear().eval())
    ShapeProp(gm_shared).propagate(c)
    assert fold_affine_norms(gm_shared) == []

    class _ExtraConsumer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 8)

        def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, _ = self.proj(c).chunk(2, dim=-1)
            u = a.unsqueeze(-1)
            return u + 1.0, u

    gm_extra = fx.symbolic_trace(_ExtraConsumer().eval())
    ShapeProp(gm_extra).propagate(c)
    assert fold_affine_norms(gm_extra) == []

    # Non-finite offset (inf) & bad split/narrow cases decline cleanly.
    g = fx.Graph()
    inp = g.placeholder("c")
    proj = g.call_module("proj", (inp,))
    proj.meta["markat_shape"] = (2, 8)
    n_ok = g.call_function(torch.narrow, (proj, 1, 0, 4))
    n_inf = g.call_function(operator.add, (float("inf"), n_ok))
    n_bool = g.call_function(operator.add, (True, g.call_function(torch.narrow, (proj, 1, 4, 4))))
    g.output((n_inf, n_bool))

    class _Holder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 8)
            self.ident = nn.Identity()
            self.register_buffer("bad_off", torch.ones(3))
            self.register_buffer("misaligned_1d", torch.ones(4))
            self.register_buffer("misaligned_3d", torch.ones(1, 1, 4))

    gm_bad = fx.GraphModule(_Holder().eval(), g)
    assert fold_affine_norms(gm_bad) == []

    # skip_rewrites suppresses the fold.
    g_skip = fx.Graph()
    c_in = g_skip.placeholder("c")
    p_skip = g_skip.call_module("proj", (c_in,))
    p_skip.meta["markat_shape"] = (2, 8)
    nr = g_skip.call_function(torch.narrow, (p_skip, 1, 0, 4))
    ad = g_skip.call_function(operator.add, (1.0, nr))
    g_skip.output(ad)
    gm_skip = fx.GraphModule(_Holder().eval(), g_skip)
    assert (
        fold_affine_norms(gm_skip, skip_rewrites={"affine_folding:linear_bias_offset_fold:0"})
        == []
    )

    # Exercise remaining defensive guards in _resolve_linear_slice & _extract_offset_vector.
    g_edge = fx.Graph()
    ce = g_edge.placeholder("c")
    pe = g_edge.call_module("proj", (ce,))
    pe.meta["markat_shape"] = (2, 8)
    e1 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(torch.narrow, (pe, 1, True, 4))))
    e2 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(torch.narrow, (pe, 1, 6, 4))))
    e3 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(torch.narrow, (pe, 0, 0, 2))))
    e4 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(torch.narrow, (ce, 1, 0, 2))))
    sp_bad_u = g_edge.call_function(torch.split, (pe, 4, 1))
    e5 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(operator.getitem, (sp_bad_u, 0))))
    _ = g_edge.call_function(len, (sp_bad_u,))
    sp_dup = g_edge.call_function(torch.split, (pe, 4, 1))
    _ = g_edge.call_function(operator.getitem, (sp_dup, 0))
    e6 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(operator.getitem, (sp_dup, 0))))
    sp_bad_dim = g_edge.call_function(torch.split, (pe, 1, 0))
    e7 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(operator.getitem, (sp_bad_dim, 0))))
    sp_oob_idx = g_edge.call_function(torch.split, (pe, [4, 4], 1))
    e8 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(operator.getitem, (sp_oob_idx, 5))))
    sp_bad_sec = g_edge.call_function(torch.split, (pe, [0, 8], 1))
    e9 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(operator.getitem, (sp_bad_sec, 0))))
    sp_bad_chunk = g_edge.call_function(torch.chunk, (pe, 0, 1))
    e10 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(operator.getitem, (sp_bad_chunk, 0))))
    e11 = g_edge.call_function(operator.add, (1.0, 2.0))
    e12 = g_edge.call_function(torch.add, (g_edge.call_function(torch.narrow, (pe, 1, 0, 4)), 1.0), {"alpha": 1})
    e13 = g_edge.call_function(operator.add, (ce, g_edge.call_function(torch.narrow, (pe, 1, 0, 4))))
    id_node = g_edge.call_module("ident", (ce,))
    id_node.meta["markat_shape"] = (2, 4)
    e14 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(torch.narrow, (id_node, 1, 0, 2))))
    pe_nometa = g_edge.call_module("proj", (ce,))
    e15 = g_edge.call_function(operator.add, (1.0, g_edge.call_function(torch.narrow, (pe_nometa, 1, 0, 4))))
    bad_off = g_edge.get_attr("bad_off")
    e16 = g_edge.call_function(operator.add, (bad_off, g_edge.call_function(torch.narrow, (pe, 1, 0, 4))))
    # Misaligned broadcast: (B, 4, 1) + (4,) or (1, 1, 4) broadcasts to (B, 4, 4), not (B, 4, 1).
    u_ch = g_edge.call_function(torch.unsqueeze, (g_edge.call_function(torch.narrow, (pe, 1, 0, 4)), -1))
    e17 = g_edge.call_function(operator.add, (u_ch, g_edge.get_attr("misaligned_1d")))
    u_ch2 = g_edge.call_function(torch.unsqueeze, (g_edge.call_function(torch.narrow, (pe, 1, 0, 4)), -1))
    e18 = g_edge.call_function(operator.add, (u_ch2, g_edge.get_attr("misaligned_3d")))
    g_edge.output((e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18))
    assert fold_affine_norms(fx.GraphModule(_Holder().eval(), g_edge)) == []

    # Narrow on batch dim 0 reads all channels -> must block folding on channel slice [4, 8).
    class _BatchNarrowOverlap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 8)

        def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            p = self.proj(c)
            ch = torch.narrow(p, 1, 4, 4) + 1.0
            b0 = torch.narrow(p, 0, 0, 1)
            return ch, b0

    gm_b0 = fx.symbolic_trace(_BatchNarrowOverlap().eval())
    ShapeProp(gm_b0).propagate(c)
    assert fold_affine_norms(gm_b0) == []
