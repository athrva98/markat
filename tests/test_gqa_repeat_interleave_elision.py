# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1711: Elide redundant GQA repeat_interleave / expand+reshape into enable_gqa=True."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.frontend.metadata import propagate_metadata
from markat.structure.specializer import (
    _unwrap_gqa_head_replication,
    elide_gqa_repeat_interleave,
)


class _GQARepeatInterleave(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        k_rep = k.repeat_interleave(4, dim=1)
        v_rep = v.repeat_interleave(4, dim=1)
        return F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)


class _GQAExpandReshape(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, h_kv, s, d = k.shape
        k_rep = k.unsqueeze(2).expand(b, h_kv, 4, s, d).reshape(b, h_kv * 4, s, d)
        v_rep = v.unsqueeze(2).expand(b, h_kv, 4, s, d).reshape(b, h_kv * 4, s, d)
        return F.scaled_dot_product_attention(q, k_rep, v_rep)


def test_elide_gqa_repeat_interleave_and_expand_happy_paths() -> None:
    torch.manual_seed(1711)
    q = torch.randn(2, 8, 6, 16)
    k = torch.randn(2, 2, 6, 16)
    v = torch.randn(2, 2, 6, 16)

    for mod_cls in (_GQARepeatInterleave, _GQAExpandReshape):
        gm = fx.symbolic_trace(mod_cls().eval())
        propagate_metadata(gm, (q, k, v))
        with torch.no_grad():
            ref = gm(q, k, v)
        events = elide_gqa_repeat_interleave(gm)
        assert [e.rule_name for e in events] == ["gqa_repeat_interleave_elision"]
        sdpa_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and n.target is F.scaled_dot_product_attention
        ]
        assert len(sdpa_nodes) == 1
        assert sdpa_nodes[0].kwargs.get("enable_gqa") is True
        with torch.no_grad():
            torch.testing.assert_close(gm(q, k, v), ref, atol=1e-6, rtol=1e-5)

        # Second pass is a no-op because enable_gqa=True is already set.
        assert elide_gqa_repeat_interleave(gm) == []

    # skip_rewrites skips cleanly.
    gm_skip = fx.symbolic_trace(_GQARepeatInterleave().eval())
    propagate_metadata(gm_skip, (q, k, v))
    assert (
        elide_gqa_repeat_interleave(
            gm_skip,
            skip_rewrites={"structural_attention:gqa_repeat_interleave_elision:0"},
        )
        == []
    )


def test_elide_gqa_safety_guards_and_declines() -> None:
    torch.manual_seed(1711)
    q = torch.randn(2, 8, 6, 16)
    k = torch.randn(2, 2, 6, 16)
    v = torch.randn(2, 2, 6, 16)

    # 1. Wrong dim (dim=2 instead of dim=1) does NOT elide.
    class _WrongDim(nn.Module):
        def forward(self, q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(
                q_, k_.repeat_interleave(4, dim=2), v_.repeat_interleave(4, dim=2)
            )

    gm_dim = fx.symbolic_trace(_WrongDim().eval())
    propagate_metadata(gm_dim, (q, torch.randn(2, 8, 1, 16), torch.randn(2, 8, 1, 16)))
    assert elide_gqa_repeat_interleave(gm_dim) == []

    # 2. Mismatched KV head counts (k=2 heads, v=4 heads) does NOT elide.
    class _MismatchedKV(nn.Module):
        def forward(self, q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(
                q_, k_.repeat_interleave(4, dim=1), v_.repeat_interleave(2, dim=1)
            )

    gm_kv = fx.symbolic_trace(_MismatchedKV().eval())
    propagate_metadata(gm_kv, (q, k, torch.randn(2, 4, 6, 16)))
    assert elide_gqa_repeat_interleave(gm_kv) == []

    # 3. Multi-user repeat_interleave does NOT elide.
    class _MultiUser(nn.Module):
        def forward(self, q_: torch.Tensor, k_: torch.Tensor, v_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            kr = k_.repeat_interleave(4, dim=1)
            vr = v_.repeat_interleave(4, dim=1)
            return F.scaled_dot_product_attention(q_, kr, vr), kr

    gm_mu = fx.symbolic_trace(_MultiUser().eval())
    propagate_metadata(gm_mu, (q, k, v))
    assert elide_gqa_repeat_interleave(gm_mu) == []

    # 4. Dtype mismatch between Q and K_src does NOT elide.
    gm_dt = fx.symbolic_trace(_GQARepeatInterleave().eval())
    propagate_metadata(gm_dt, (q, k, v))
    for n in gm_dt.graph.nodes:
        if n.name == "k":
            n.meta["markat_dtype"] = torch.float16
    assert elide_gqa_repeat_interleave(gm_dt) == []

    # 5. Direct helper boundary checks for _unwrap_gqa_head_replication & elide_gqa_repeat_interleave.
    g = fx.Graph()
    xk = g.placeholder("k")
    xk.meta["markat_shape"] = (2, 2, 6, 16)
    xk_3d = g.placeholder("k_3d")
    xk_3d.meta["markat_shape"] = (2, 2, 16)
    r_bad_kw = g.call_method("repeat_interleave", (xk, 4), {"dim": 1, "extra": 1})
    r_bad_out = g.call_method("repeat_interleave", (xk, 4), {"dim": 1, "output_size": 8})
    r_bad_bool = g.call_method("repeat_interleave", (xk, True), {"dim": 1})
    r_bad_dim = g.call_method("repeat_interleave", (xk, 4), {"dim": False})
    r_short = g.call_method("repeat_interleave", (xk,))
    r_bad_src = g.call_method("repeat_interleave", (xk_3d, 4), {"dim": 1})
    u_bad = g.call_function(torch.unsqueeze, (xk, 1))
    e_bad = g.call_method("expand", (u_bad, 2, 2, 4, 6, 16))
    sh_bad = g.call_method("reshape", (e_bad, 2, 8, 6, 16))
    sh_no_exp = g.call_method("reshape", (xk, 2, 8, 6, 16))
    e_no_unsq = g.call_method("expand", (xk, 2, 8, 6, 16))
    sh_no_unsq = g.call_method("reshape", (e_no_unsq, 2, 8, 6, 16))
    u_3d = g.call_function(torch.unsqueeze, (xk_3d, 1))
    e_3d = g.call_method("expand", (u_3d, 2, 2, 4, 16))
    e_3d.meta["markat_shape"] = (2, 2, 4, 16)
    sh_3d = g.call_method("reshape", (e_3d, 2, 8, 16))
    u_bad_rep = g.call_function(torch.unsqueeze, (xk, 2))
    e_bad_rep = g.call_method("expand", (u_bad_rep, 2, 2, 3, 6, 16))
    e_bad_rep.meta["markat_shape"] = (2, 2, 3, 6, 16)
    sh_bad_rep = g.call_method("reshape", (e_bad_rep, 2, 6, 6, 16))
    g.output((
        r_bad_kw,
        r_bad_out,
        r_bad_bool,
        r_bad_dim,
        r_short,
        r_bad_src,
        sh_bad,
        sh_no_exp,
        sh_no_unsq,
        sh_3d,
        sh_bad_rep,
    ))
    for bad in (
        xk,
        r_bad_kw,
        r_bad_out,
        r_bad_bool,
        r_bad_dim,
        r_short,
        r_bad_src,
        sh_bad,
        sh_no_exp,
        sh_no_unsq,
        sh_3d,
        sh_bad_rep,
    ):
        assert _unwrap_gqa_head_replication(bad, 2, 8, 6, 16) is None

    # elide_gqa_repeat_interleave guard branches on synthetic FX graphs
    for builder in (
        lambda gg, q, k, v: gg.call_function(torch.nn.functional.scaled_dot_product_attention, (q, k)),
        lambda gg, q, k, v: gg.call_function(torch.nn.functional.scaled_dot_product_attention, (q, k, None)),
        lambda gg, q, k, v: gg.call_function(
            torch.nn.functional.scaled_dot_product_attention,
            (q, k, v),
        ),
    ):
        gg = fx.Graph()
        gq = gg.placeholder("q")
        gk = gg.placeholder("k")
        gv = gg.placeholder("v")
        gq.meta["markat_shape"] = (2, 8, 6, 16)
        gk.meta["markat_shape"] = (2, 8, 6, 16)
        gv.meta["markat_shape"] = (2, 8, 6, 16)
        out = builder(gg, gq, gk, gv)
        gg.output(out)
        if out.args == (gq, gk, gv):
            # Test 3D q shape guard
            gq.meta["markat_shape"] = (2, 8, 16)
            gm = fx.GraphModule(torch.nn.Module(), gg)
            assert elide_gqa_repeat_interleave(gm) == []
            # Test mismatched k_shape vs q_shape guard
            gq.meta["markat_shape"] = (2, 8, 6, 16)
            gk.meta["markat_shape"] = (2, 4, 6, 16)
            assert elide_gqa_repeat_interleave(gm) == []
        else:
            gm = fx.GraphModule(torch.nn.Module(), gg)
            assert elide_gqa_repeat_interleave(gm) == []
