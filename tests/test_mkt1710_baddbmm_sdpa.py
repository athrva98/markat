# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1710: decomposed baddbmm and manual scaled-dot-product attention -> SDPA."""

from __future__ import annotations

import operator

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import StructuralConfig
from markat.frontend.metadata import propagate_metadata
from markat.structure.specializer import (
    _eval_const_scalar,
    _try_rewrite_manual_and_baddbmm_sdpa,
    run_structural_specialization,
)


class _ManualSDPA3D(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        return F.softmax(scores, dim=-1) @ v


class _ManualSDPA4DWithBias(nn.Module):
    def __init__(self, nh: int = 4, t: int = 8) -> None:
        super().__init__()
        self.register_buffer("bias", torch.randn(1, nh, t, t))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5) + self.bias
        return F.softmax(scores, dim=-1) @ v


class _BaddbmmAttention3D(nn.Module):
    def __init__(self, t: int = 6, beta: float = 1.0) -> None:
        super().__init__()
        mask = torch.triu(torch.full((1, t, t), float("-inf")), diagonal=1)
        self.register_buffer("mask", mask)
        self.beta = beta

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = torch.baddbmm(
            self.mask, q, k.transpose(-2, -1), beta=self.beta, alpha=q.shape[-1] ** -0.5
        )
        return torch.bmm(F.softmax(scores, dim=-1), v)


def _trace_and_specialize(
    model: nn.Module, inputs: tuple[torch.Tensor, ...]
) -> tuple[fx.GraphModule, list]:
    gm = fx.symbolic_trace(model.eval())
    propagate_metadata(gm, inputs)
    events = run_structural_specialization(gm, StructuralConfig(enabled=True))
    return gm, events


def test_manual_sdpa_3d_lowers_with_exact_parity() -> None:
    model = _ManualSDPA3D().eval()
    inputs = (torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16))
    with torch.no_grad():
        ref = model(*inputs)
    gm, events = _trace_and_specialize(model, inputs)
    assert any(e.rule_name == "eager_attention_to_sdpa" for e in events)
    assert any(n.target is F.scaled_dot_product_attention for n in gm.graph.nodes)
    with torch.no_grad():
        got = gm(*inputs)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_manual_sdpa_4d_with_bias_and_div_scale_lowers() -> None:
    model = _ManualSDPA4DWithBias().eval()
    inputs = (torch.randn(2, 4, 8, 16), torch.randn(2, 4, 8, 16), torch.randn(2, 4, 8, 16))
    with torch.no_grad():
        ref = model(*inputs)
    gm, events = _trace_and_specialize(model, inputs)
    assert any(e.rule_name == "eager_attention_to_sdpa" for e in events)
    with torch.no_grad():
        got = gm(*inputs)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)

    # Also test division by sqrt(d) (truediv).
    class _DivScale(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            scores = (q @ k.transpose(-2, -1)) / (16.0**0.5)
            return F.softmax(scores, dim=-1) @ v

    gm_div, events_div = _trace_and_specialize(_DivScale(), inputs)
    assert any(e.rule_name == "eager_attention_to_sdpa" for e in events_div)
    with torch.no_grad():
        assert torch.allclose(gm_div(*inputs), _DivScale()(*inputs), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("beta", [1.0, 0.0])
def test_baddbmm_attention_3d_lowers_for_beta_1_and_0(beta: float) -> None:
    model = _BaddbmmAttention3D(beta=beta).eval()
    inputs = (torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16))
    with torch.no_grad():
        ref = model(*inputs)
    gm, events = _trace_and_specialize(model, inputs)
    assert any(e.rule_name == "eager_attention_to_sdpa" for e in events)
    with torch.no_grad():
        got = gm(*inputs)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_boundary_refusals_non_matching_scale_beta_dropout_and_dtype() -> None:
    inputs = (torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16))

    # Wrong scale (!= head_dim ** -0.5) refused.
    class _WrongScale(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.softmax((q @ k.transpose(-2, -1)) * 0.5, dim=-1) @ v

    _, ev = _trace_and_specialize(_WrongScale(), inputs)
    assert not any(e.rule_name == "eager_attention_to_sdpa" for e in ev)

    # Unsupported beta=0.5 in baddbmm refused.
    _, ev_beta = _trace_and_specialize(_BaddbmmAttention3D(beta=0.5), inputs)
    assert not any(e.rule_name == "eager_attention_to_sdpa" for e in ev_beta)

    # Dropout between softmax and matmul refused.
    class _WithDropout(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            attn = F.softmax((q @ k.transpose(-2, -1)) * 0.25, dim=-1)
            return F.dropout(attn, p=0.1, training=True) @ v

    _, ev_drop = _trace_and_specialize(_WithDropout(), inputs)
    assert not any(e.rule_name == "eager_attention_to_sdpa" for e in ev_drop)

    # float64 dtype refused.
    inputs_f64 = tuple(t.double() for t in inputs)
    _, ev_f64 = _trace_and_specialize(_ManualSDPA3D(), inputs_f64)
    assert not any(e.rule_name == "eager_attention_to_sdpa" for e in ev_f64)


def test_eval_const_scalar_and_empty_rewrite_guards() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    x.meta["markat_shape"] = (2, 6, 16)
    z = g.call_function(operator.truediv, args=(1.0, 0.0))
    sz = g.call_method("size", args=(x, -1))
    add_n = g.call_function(operator.add, args=(sz, 0))
    sub_n = g.call_function(operator.sub, args=(add_n, 0))
    mul_n = g.call_function(operator.mul, args=(sub_n, 1))
    pow_n = g.call_function(operator.pow, args=(mul_n, -0.5))
    mod = torch.nn.Module()
    mod.register_buffer("s", torch.tensor(0.25))
    mod.register_buffer("vec", torch.tensor([0.25, 0.5]))
    s_attr = g.get_attr("s")
    vec_attr = g.get_attr("vec")
    gm = fx.GraphModule(mod, g)
    bad_attr = gm.graph.get_attr("missing")

    assert _eval_const_scalar(gm, pow_n) == pytest.approx(0.25)
    assert _eval_const_scalar(gm, s_attr) == pytest.approx(0.25)
    assert _eval_const_scalar(gm, vec_attr) is None
    assert _eval_const_scalar(gm, bad_attr) is None
    assert _eval_const_scalar(gm, z) is None
    assert _eval_const_scalar(gm, x) is None
    assert _eval_const_scalar(gm, True) is None
    assert _eval_const_scalar(gm, float("nan")) is None
    assert _eval_const_scalar(gm, 1.0, depth=9) is None
    assert _eval_const_scalar(gm, g.call_method("size", args=(x, True))) is None
    assert _eval_const_scalar(gm, g.call_method("size", args=(x, 99))) is None
    assert _eval_const_scalar(gm, g.call_function(operator.getitem, args=(x, 0))) is None
    assert _eval_const_scalar(gm, g.call_function(operator.add, args=(x, 1))) is None
    assert _eval_const_scalar(gm, g.call_function(operator.pow, args=(0.0, -1.0))) is None
    assert _try_rewrite_manual_and_baddbmm_sdpa(gm) == []


def test_reversed_scale_and_bias_and_additional_guards() -> None:
    inputs = (torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16))
    bias = torch.randn(1, 6, 6)

    # Reversed order: bias + (scale * (q @ k_t))
    class _Reversed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("bias", bias)

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            scores = self.bias + (0.25 * (q @ k.transpose(-2, -1)))
            return F.softmax(scores, dim=-1) @ v

    gm, ev = _trace_and_specialize(_Reversed(), inputs)
    assert any(e.rule_name == "eager_attention_to_sdpa" for e in ev)
    with torch.no_grad():
        assert torch.allclose(gm(*inputs), _Reversed()(*inputs), atol=1e-6, rtol=1e-6)

    # 2D inputs (rank < 3) and >4D mask rank refused.
    inputs_2d = (torch.randn(6, 16), torch.randn(6, 16), torch.randn(6, 16))

    class _Rank2(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.softmax((q @ k.transpose(-2, -1)) * 0.25, dim=-1) @ v

    _, ev_2d = _trace_and_specialize(_Rank2(), inputs_2d)
    assert not any(e.rule_name == "eager_attention_to_sdpa" for e in ev_2d)

    class _BadMaskRank(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("m", torch.zeros(1, 1, 1, 6, 6))

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.softmax((q @ k.transpose(-2, -1)) * 0.25 + self.m, dim=-1) @ v

    _, ev_mask = _trace_and_specialize(_BadMaskRank(), inputs)
    assert not any(e.rule_name == "eager_attention_to_sdpa" for e in ev_mask)

    # Multi-user scores refused.
    class _MultiUserScores(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            s = (q @ k.transpose(-2, -1)) * 0.25
            return F.softmax(s, dim=-1) @ v + s.sum()

    _, ev_multi = _trace_and_specialize(_MultiUserScores(), inputs)
    assert not any(e.rule_name == "eager_attention_to_sdpa" for e in ev_multi)

    # Multi-user softmax, non-float mask, mixed Q/V dtypes, and scalar-in-denom truediv refused.
    class _MultiUserSoftmax(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            sm = F.softmax((q @ k.transpose(-2, -1)) * 0.25, dim=-1)
            return sm @ v + sm.sum()

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_MultiUserSoftmax(), inputs)[1]
    )

    class _MixedQV(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.softmax((q @ k.transpose(-2, -1)) * 0.25, dim=-1) @ v.half()

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_MixedQV(), inputs)[1]
    )

    class _ScalarDivScores(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.softmax(1.0 / (q @ k.transpose(-2, -1)), dim=-1) @ v

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_ScalarDivScores(), inputs)[1]
    )

    class _BaddbmmBadAlpha(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            s = torch.baddbmm(torch.zeros(1, 6, 6), q, k.transpose(-2, -1), beta=1.0, alpha=-1.0)
            return torch.bmm(F.softmax(s, dim=-1), v)

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_BaddbmmBadAlpha(), inputs)[1]
    )

    class _BaddbmmBadBeta(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            s = torch.baddbmm(torch.zeros(1, 6, 6), q, k.transpose(-2, -1), beta=True, alpha=0.25)
            return torch.bmm(F.softmax(s, dim=-1), v)

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_BaddbmmBadBeta(), inputs)[1]
    )

    # Int or bool additive mask refused.
    for bad_dtype in (torch.int64, torch.bool):
        class _BadAdditiveMask(nn.Module):
            def __init__(self, dt: torch.dtype = bad_dtype) -> None:
                super().__init__()
                self.register_buffer("m", torch.zeros(1, 6, 6, dtype=dt))

            def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                return F.softmax((q @ k.transpose(-2, -1)) * 0.25 + self.m, dim=-1) @ v

        assert not any(
            e.rule_name == "eager_attention_to_sdpa"
            for e in _trace_and_specialize(_BadAdditiveMask(), inputs)[1]
        )

    class _AddNoScale(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.softmax((q @ k.transpose(-2, -1)) + 1.0, dim=-1) @ v

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_AddNoScale(), inputs)[1]
    )

    class _QKMultiUser(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            qk = q @ k.transpose(-2, -1)
            return F.softmax(qk * 0.25, dim=-1) @ v + qk.sum()

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_QKMultiUser(), inputs)[1]
    )

    class _AddScalarBias(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.softmax((q @ k.transpose(-2, -1)) * 0.25 + 1.0, dim=-1) @ v

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_AddScalarBias(), inputs)[1]
    )

    class _ScaledMultiUserInAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("bias", bias)

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            s = (q @ k.transpose(-2, -1)) * 0.25
            return F.softmax(s + self.bias, dim=-1) @ v + s.sum()

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_ScaledMultiUserInAdd(), inputs)[1]
    )

    class _MatmulWithKwarg(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            sm = F.softmax((q @ k.transpose(-2, -1)) * 0.25, dim=-1)
            out = torch.empty_like(v)
            return torch.matmul(sm, v, out=out)

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_MatmulWithKwarg(), inputs)[1]
    )

    class _NoTransposeAndTensorMul(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            a = F.softmax((q @ k) * 0.25, dim=-1) @ v
            b = F.softmax((q @ k.transpose(-2, -1)) * q.sum(), dim=-1) @ v
            return a + b

    assert not any(
        e.rule_name == "eager_attention_to_sdpa"
        for e in _trace_and_specialize(_NoTransposeAndTensorMul(), inputs)[1]
    )

    # Mismatched V dtype (float16) vs Q dtype (float32) refused at peer_dtype check.
    g_mix = fx.Graph()
    qg = g_mix.placeholder("q")
    kg = g_mix.placeholder("k")
    vg = g_mix.placeholder("v")
    qg.meta["markat_shape"] = (2, 6, 16)
    kg.meta["markat_shape"] = (2, 6, 16)
    vg.meta["markat_shape"] = (2, 6, 16)
    qg.meta["tensor_meta"] = type("TM", (), {"dtype": torch.float32})()
    kg.meta["tensor_meta"] = type("TM", (), {"dtype": torch.float32})()
    vg.meta["tensor_meta"] = type("TM", (), {"dtype": torch.float16})()
    ktg = g_mix.call_method("transpose", args=(kg, -2, -1))
    qkg = g_mix.call_function(torch.matmul, args=(qg, ktg))
    mulg = g_mix.call_function(operator.mul, args=(qkg, 0.25))
    smg = g_mix.call_function(F.softmax, args=(mulg, -1))
    avg = g_mix.call_function(torch.matmul, args=(smg, vg))
    # Also test non-Node operand in matmul and softmax.
    g_mix.call_function(torch.matmul, args=(smg, 1.0))
    sm_bad = g_mix.call_function(F.softmax, args=(1.0, -1))
    g_mix.call_function(torch.matmul, args=(sm_bad, vg))
    g_mix.output(avg)
    gm_mix = fx.GraphModule(nn.Module(), g_mix)
    assert _try_rewrite_manual_and_baddbmm_sdpa(gm_mix) == []
