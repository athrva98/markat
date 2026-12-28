# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1405 (GH#329 slice 3): Head-split/merge-aware SDPA restructuring tests."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.config import AlgebraicConfig, HardwareProfile
from markat.egraph import _rs_bridge
from markat.egraph.pass_runner import run_egraph_simplification
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata


class _HeadSplitAttention(nn.Module):
    """SmolVLA-style attention: reshape -> transpose(1,2) -> SDPA -> transpose(1,2) -> reshape."""

    def __init__(
        self,
        dim: int = 32,
        heads: int = 4,
        kv_heads: int = 4,
        *,
        is_causal: bool = False,
        scale: float | None = 0.125,
        use_mask: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.is_causal = is_causal
        self.scale = scale
        self.use_mask = use_mask
        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        sdpa_kw: dict[str, object] = {
            "is_causal": self.is_causal,
            "scale": self.scale,
            "enable_gqa": (self.heads != self.kv_heads),
        }
        if self.use_mask:
            sdpa_kw["attn_mask"] = mask
        out = F.scaled_dot_product_attention(q, k, v, **sdpa_kw)
        return out.transpose(1, 2).reshape(b, s, self.heads * self.head_dim)


def _run_head_restructure(
    monkeypatch: pytest.MonkeyPatch,
    model: nn.Module,
    *inputs: torch.Tensor,
    env_value: str | None = None,
):
    if env_value is None:
        monkeypatch.delenv("MARKAT_SDPA_HEAD_RESTRUCTURE", raising=False)
    else:
        monkeypatch.setenv("MARKAT_SDPA_HEAD_RESTRUCTURE", env_value)
    gm = ingest_model(copy.deepcopy(model), example_inputs=inputs, frontend="symbolic")
    propagate_metadata(gm, example_inputs=inputs)
    with torch.no_grad():
        ref = gm(*inputs)
    events = run_egraph_simplification(
        gm,
        config=AlgebraicConfig(enabled=True),
        hardware=HardwareProfile(),
        example_inputs=inputs,
    )
    with torch.no_grad():
        out = gm(*inputs)
    return events, ref, out


def test_sdpa_head_split_mha_with_bool_mask_and_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _rs_bridge.rust_extension_available():
        return
    model = _HeadSplitAttention(dim=32, heads=4, kv_heads=4, is_causal=False, scale=0.125, use_mask=True).eval()
    x = torch.randn(2, 8, 32)
    mask = torch.ones(8, 8, dtype=torch.bool).tril()
    events, ref, out = _run_head_restructure(monkeypatch, model, x, mask)
    assert any("sdpa_head_split_transpose" in (e.description or "") for e in events)
    assert torch.allclose(ref, out, atol=1e-5, rtol=1e-5)


def test_sdpa_head_split_causal_and_gqa_fidelity(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _rs_bridge.rust_extension_available():
        return
    # Causal MHA
    causal = _HeadSplitAttention(dim=32, heads=4, kv_heads=4, is_causal=True, scale=None).eval()
    x = torch.randn(2, 8, 32)
    events_c, ref_c, out_c = _run_head_restructure(monkeypatch, causal, x)
    assert any("sdpa_head_split_transpose" in (e.description or "") for e in events_c)
    assert torch.allclose(ref_c, out_c, atol=1e-5, rtol=1e-5)

    # GQA (4 query heads, 2 kv heads)
    gqa = _HeadSplitAttention(dim=32, heads=4, kv_heads=2, is_causal=False, scale=0.125).eval()
    events_g, ref_g, out_g = _run_head_restructure(monkeypatch, gqa, x)
    assert any("sdpa_head_split_transpose" in (e.description or "") for e in events_g)
    assert torch.allclose(ref_g, out_g, atol=1e-5, rtol=1e-5)


def test_sdpa_head_rule_names_exposed(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _rs_bridge.rust_extension_available():
        return
    names = _rs_bridge.sdpa_head_rule_names()
    assert names == ["sdpa_head_split_transpose", "sdpa_head_split_permute"]

    monkeypatch.setattr(_rs_bridge, "_rs", None)
    with pytest.raises(RuntimeError, match="markat._egraph_rs is not installed"):
        _rs_bridge.sdpa_head_rule_names()


def test_sdpa_bshd_non_4d_cost_fallback() -> None:
    if not _rs_bridge.rust_extension_available():
        return
    from markat.cost_model import RooflineCostModel
    from markat.egraph.core import ClassMeta, ENode
    from markat.egraph.pass_runner import _make_enode_cost_fn

    eg = _rs_bridge.make_egraph()
    q = eg.add(ENode("leaf", (), ("q",)), ClassMeta(shape=(2, 8), dtype=torch.float32))
    k = eg.add(ENode("leaf", (), ("k",)), ClassMeta(shape=(2, 8), dtype=torch.float32))
    v = eg.add(ENode("leaf", (), ("v",)), ClassMeta(shape=(2, 8), dtype=torch.float32))
    enode = ENode("sdpa_bshd", (q, k, v), (0, 0, 0.0))
    cost_fn = _make_enode_cost_fn(RooflineCostModel(HardwareProfile()), {})
    cost = cost_fn(enode, eg)
    assert cost > 0.0


@pytest.mark.parametrize("opt_out", ["0", "false", "no", "off"])
def test_sdpa_head_restructure_opt_out(monkeypatch: pytest.MonkeyPatch, opt_out: str) -> None:
    if not _rs_bridge.rust_extension_available():
        return
    from markat.egraph.pass_runner import _sdpa_spelling

    mha = _HeadSplitAttention(dim=32, heads=4, kv_heads=4, is_causal=False, scale=0.125).eval()
    x = torch.randn(2, 8, 32)
    events, ref, out = _run_head_restructure(monkeypatch, mha, x, env_value=opt_out)
    assert not any("sdpa_head_split_transpose" in (e.description or "") for e in events)
    assert torch.allclose(ref, out, atol=1e-5, rtol=1e-5)

    gqa = _HeadSplitAttention(dim=32, heads=4, kv_heads=2, is_causal=False, scale=0.125).eval()
    gm_gqa = ingest_model(copy.deepcopy(gqa), example_inputs=(x,), frontend="symbolic")
    sdpa_node = next(
        n for n in gm_gqa.graph.nodes if n.op == "call_function" and n.target is F.scaled_dot_product_attention
    )
    assert _sdpa_spelling(sdpa_node) is None


def test_sdpa_direct_gqa_preserves_enable_gqa_default_on(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _rs_bridge.rust_extension_available():
        return
    from markat.egraph.pass_runner import _sdpa_needs_enable_gqa

    assert _sdpa_needs_enable_gqa((), ()) is False
    assert _sdpa_needs_enable_gqa((2, 8), (2, 8)) is False
    assert _sdpa_needs_enable_gqa((2, True, 4, 8), (2, 2, 4, 8)) is False
    assert _sdpa_needs_enable_gqa((2, 4, 4, 8), (2, 0, 4, 8)) is False
    assert _sdpa_needs_enable_gqa((2, 3, 4, 8), (2, 2, 4, 8)) is False
    assert _sdpa_needs_enable_gqa((2, 4, 4, 8), (2, 4, 4, 8)) is False
    assert _sdpa_needs_enable_gqa((2, 3, 4, 8), (2, 1, 4, 8)) is False
    assert _sdpa_needs_enable_gqa((2, 4, 4, 8), (2, 2, 4, 8)) is True

    class _DirectGqa(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            y = F.scaled_dot_product_attention(q, k, v, scale=0.5, enable_gqa=True)
            return y.permute(1, 0, 2, 3) * 1.0

    torch.manual_seed(0)
    q = torch.randn(2, 4, 8, 8)
    k = torch.randn(2, 2, 8, 8)
    v = torch.randn(2, 2, 8, 8)
    events, ref, out = _run_head_restructure(monkeypatch, _DirectGqa().eval(), q, k, v)
    assert events
    assert torch.equal(out, ref)
