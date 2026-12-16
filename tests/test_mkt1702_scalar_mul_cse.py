# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1702: trailing scalar float/int mul absorption and get_attr CSE."""

from __future__ import annotations

import operator

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from markat.passes.folding import _scalar_operand, fold_affine_norms
from markat.passes.fusion import eliminate_identities_and_cse


class _LinearScalarMul(nn.Module):
    def __init__(self, scale: float | int, *, bias: bool = True) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 3, bias=bias)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * self.lin(x)


class _ConvScalarMul(nn.Module):
    def __init__(self, scale: float, *, bias: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1, bias=bias)
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) * self.scale


class _SharedLinearScalarMul(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.lin(x) + self.lin(x)


class _RepeatedGetAttr(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("c", torch.tensor([1.5, -2.0, 0.25, 4.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.c + self.c


@pytest.mark.parametrize("scale", [0.5, 2, -1.25])
def test_linear_scalar_mul_folded_with_exact_parity(scale: float | int) -> None:
    model = _LinearScalarMul(scale, bias=True).eval()
    gm = fx.symbolic_trace(model)
    x = torch.randn(2, 4)
    with torch.no_grad():
        ref = model(x)

    events = fold_affine_norms(gm)
    assert any(e.rule_name == "per_channel_scale_fold" for e in events)
    assert not any(
        n.op == "call_function" and n.target in (operator.mul, torch.mul)
        for n in gm.graph.nodes
    )
    with torch.no_grad():
        got = gm(x)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_conv2d_scalar_mul_folded_without_bias() -> None:
    model = _ConvScalarMul(0.125, bias=False).eval()
    gm = fx.symbolic_trace(model)
    x = torch.randn(1, 3, 6, 6)
    with torch.no_grad():
        ref = model(x)

    events = fold_affine_norms(gm)
    assert any(e.rule_name == "per_channel_scale_fold" for e in events)
    with torch.no_grad():
        got = gm(x)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_shared_module_scalar_mul_is_refused() -> None:
    model = _SharedLinearScalarMul().eval()
    gm = fx.symbolic_trace(model)
    events = fold_affine_norms(gm)
    assert not any(e.rule_name == "per_channel_scale_fold" for e in events)


@pytest.mark.parametrize("bad_scale", [float("nan"), float("inf"), float("-inf"), True])
def test_non_finite_and_bool_scalar_mul_are_refused(bad_scale: object) -> None:
    model = _LinearScalarMul(0.5, bias=True).eval()
    gm = fx.symbolic_trace(model)
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in (operator.mul, torch.mul):
            node.args = (bad_scale, node.args[1])
    events = fold_affine_norms(gm)
    assert not any(e.rule_name == "per_channel_scale_fold" for e in events)


def test_negative_zero_scalar_mul_preserves_sign_bit() -> None:
    model = _LinearScalarMul(-0.0, bias=True).eval()
    with torch.no_grad():
        model.lin.weight.fill_(1.0)
        model.lin.bias.fill_(1.0)
    gm = fx.symbolic_trace(model)
    events = fold_affine_norms(gm)
    assert any(e.rule_name == "per_channel_scale_fold" for e in events)
    assert torch.all(torch.signbit(gm.lin.weight))
    assert torch.all(torch.signbit(gm.lin.bias))


def test_get_attr_cse_deduplicates_pure_loads_and_skips_mutated() -> None:
    model = _RepeatedGetAttr().eval()
    gm = fx.symbolic_trace(model)
    x = torch.randn(2, 4)
    with torch.no_grad():
        ref = model(x)

    get_attrs_before = [n for n in gm.graph.nodes if n.op == "get_attr"]
    assert len(get_attrs_before) == 2

    events = eliminate_identities_and_cse(gm)
    assert any(e.rule_name == "identity_and_cse" for e in events)
    get_attrs_after = [n for n in gm.graph.nodes if n.op == "get_attr"]
    assert len(get_attrs_after) == 1
    with torch.no_grad():
        got = gm(x)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)

    # In-place mutating user on get_attr must not be deduplicated.
    gm_mut = fx.symbolic_trace(model)
    for node in gm_mut.graph.nodes:
        if node.op == "get_attr":
            with gm_mut.graph.inserting_after(node):
                gm_mut.graph.call_method("zero_", args=(node,))
            break
    gm_mut.recompile()
    events_mut = eliminate_identities_and_cse(gm_mut)
    assert len([n for n in gm_mut.graph.nodes if n.op == "get_attr"]) == 2
    assert not events_mut


def test_scalar_operand_and_non_float_weight_boundary_guards() -> None:
    g = fx.Graph()
    x = g.placeholder("x")
    y = g.placeholder("y")
    bad_arity = g.call_function(operator.mul, args=(x,))
    unrelated = g.call_function(operator.mul, args=(y, 2.0))
    assert _scalar_operand(bad_arity, x) is None
    assert _scalar_operand(unrelated, x) is None

    # Non-floating-point Linear weight must be refused by scalar mul folding.
    model = _LinearScalarMul(2, bias=False).eval()
    model.lin.weight = nn.Parameter(
        torch.ones(3, 4, dtype=torch.int8), requires_grad=False
    )
    gm = fx.symbolic_trace(model)
    assert fold_affine_norms(gm) == []
