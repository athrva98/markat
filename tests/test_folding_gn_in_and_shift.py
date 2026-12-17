# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1707: GroupNorm/InstanceNorm affine and Linear residual shift absorption."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn

from markat.passes.folding import fold_affine_norms


class _GroupNorm1x1Conv(nn.Module):
    def __init__(self, c: int = 8, *, conv_bias: bool = True) -> None:
        super().__init__()
        self.gn = nn.GroupNorm(1, c)
        self.conv = nn.Conv2d(c, c * 2, 1, bias=conv_bias)
        nn.init.normal_(self.gn.weight)
        nn.init.normal_(self.gn.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.gn(x))


class _InstanceNorm1x1Conv(nn.Module):
    def __init__(self, c: int = 8, *, track_running_stats: bool = True) -> None:
        super().__init__()
        self.inorm = nn.InstanceNorm2d(c, affine=True, track_running_stats=track_running_stats)
        self.conv = nn.Conv2d(c, c, 1, bias=False)
        nn.init.normal_(self.inorm.weight)
        nn.init.normal_(self.inorm.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.inorm(x))


class _ResidualShiftLinear(nn.Module):
    def __init__(self, c: int = 8, *, nested: bool = False, lin_bias: bool = True) -> None:
        super().__init__()
        self.beta = nn.Parameter(torch.randn(1, 1, c))
        self.lin = nn.Linear(c, c * 2, bias=lin_bias)
        self.nested = nested

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = x + self.beta
        if self.nested:
            h = h + y
        return self.lin(h)


def test_groupnorm_and_instancenorm_absorption_happy_and_skip() -> None:
    torch.manual_seed(1707)
    x = torch.randn(2, 8, 4, 4)

    for conv_bias in (True, False):
        gm = fx.symbolic_trace(_GroupNorm1x1Conv(8, conv_bias=conv_bias).eval())
        with torch.no_grad():
            ref = gm(x)
        events = fold_affine_norms(gm)
        assert [e.rule_name for e in events] == ["groupnorm_affine_absorption"]
        assert gm.gn.affine is False
        assert gm.conv.bias is not None
        with torch.no_grad():
            torch.testing.assert_close(gm(x), ref, atol=1e-5, rtol=1e-5)

        # Second pass is a no-op (affine=False).
        assert fold_affine_norms(gm) == []

    # skip_rewrites skips cleanly.
    gm_skip = fx.symbolic_trace(_GroupNorm1x1Conv(8).eval())
    assert fold_affine_norms(gm_skip, skip_rewrites={"affine_folding:groupnorm_affine_absorption:0"}) == []
    assert gm_skip.gn.affine is True

    # InstanceNorm2d with and without track_running_stats.
    for track in (True, False):
        gm_in = fx.symbolic_trace(_InstanceNorm1x1Conv(8, track_running_stats=track).eval())
        if track:
            with torch.no_grad():
                gm_in.inorm.running_mean.copy_(torch.randn(8))
                gm_in.inorm.running_var.copy_(torch.rand(8) + 0.5)
        with torch.no_grad():
            ref_in = gm_in(x)
        events_in = fold_affine_norms(gm_in)
        assert [e.rule_name for e in events_in] == ["instancenorm_affine_absorption"]
        assert gm_in.inorm.affine is False
        with torch.no_grad():
            torch.testing.assert_close(gm_in(x), ref_in, atol=1e-5, rtol=1e-5)
        assert fold_affine_norms(gm_in) == []


def test_linear_residual_shift_absorption_happy_and_skip() -> None:
    torch.manual_seed(1707)
    x = torch.randn(2, 4, 8)
    y = torch.randn(2, 4, 8)

    for nested in (False, True):
        for lin_bias in (True, False):
            gm = fx.symbolic_trace(_ResidualShiftLinear(8, nested=nested, lin_bias=lin_bias).eval())
            with torch.no_grad():
                ref = gm(x, y)
            events = fold_affine_norms(gm)
            assert [e.rule_name for e in events] == ["linear_residual_shift_absorption"]
            assert gm.lin.bias is not None
            with torch.no_grad():
                torch.testing.assert_close(gm(x, y), ref, atol=1e-5, rtol=1e-5)

    # skip_rewrites skips cleanly.
    gm_skip = fx.symbolic_trace(_ResidualShiftLinear(8, nested=True).eval())
    assert (
        fold_affine_norms(
            gm_skip, skip_rewrites={"affine_folding:linear_residual_shift_absorption:0"}
        )
        == []
    )


def test_gn_in_and_shift_safety_guards() -> None:
    torch.manual_seed(1707)
    x = torch.randn(2, 8, 4, 4)

    # 1. GroupNorm feeding 3x3 Conv2d or AvgPool2d does NOT absorb.
    class _Non1x1Consumer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gn = nn.GroupNorm(1, 8)
            self.conv3 = nn.Conv2d(8, 8, 3, padding=1)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.conv3(self.gn(inp))

    gm_3x3 = fx.symbolic_trace(_Non1x1Consumer().eval())
    assert fold_affine_norms(gm_3x3) == []
    assert gm_3x3.gn.affine is True

    # 2. Hooked GroupNorm / hooked Linear / meta module / non-finite / dtype mismatch do NOT absorb.
    gm_hook = fx.symbolic_trace(_GroupNorm1x1Conv(8).eval())
    gm_hook.gn.register_forward_hook(lambda m, i, o: o)
    assert fold_affine_norms(gm_hook) == []

    gm_nan = fx.symbolic_trace(_GroupNorm1x1Conv(8).eval())
    with torch.no_grad():
        gm_nan.gn.weight[0] = float("nan")
    assert fold_affine_norms(gm_nan) == []

    gm_dt = fx.symbolic_trace(_GroupNorm1x1Conv(8).eval())
    gm_dt.conv = gm_dt.conv.to(torch.float16)
    assert fold_affine_norms(gm_dt) == []

    # 3. Residual shift with non-per-channel spatial broadcast or hooked Linear or non-finite does NOT absorb.
    class _SpatialShift(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.beta = nn.Parameter(torch.randn(1, 4, 8))
            self.lin = nn.Linear(8, 8)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.lin(inp + self.beta)

    gm_spatial = fx.symbolic_trace(_SpatialShift().eval())
    assert fold_affine_norms(gm_spatial) == []

    gm_lin_hook = fx.symbolic_trace(_ResidualShiftLinear(8).eval())
    gm_lin_hook.lin.register_forward_hook(lambda m, i, o: o)
    assert fold_affine_norms(gm_lin_hook) == []

    gm_lin_nan = fx.symbolic_trace(_ResidualShiftLinear(8).eval())
    with torch.no_grad():
        gm_lin_nan.lin.weight[0, 0] = float("inf")
    assert fold_affine_norms(gm_lin_nan) == []

    gm_lin_b_nan = fx.symbolic_trace(_ResidualShiftLinear(8, lin_bias=True).eval())
    with torch.no_grad():
        gm_lin_b_nan.lin.bias[0] = float("nan")
    assert fold_affine_norms(gm_lin_b_nan) == []

    gm_meta = fx.symbolic_trace(_GroupNorm1x1Conv(8).eval())
    gm_meta.gn = gm_meta.gn.to("meta")
    assert fold_affine_norms(gm_meta) == []

    gm_lin_meta = fx.symbolic_trace(_ResidualShiftLinear(8).eval())
    gm_lin_meta.lin = gm_lin_meta.lin.to("meta")
    assert fold_affine_norms(gm_lin_meta) == []

    # 4. protected_module_patterns skips GroupNorm/Conv2d and Linear absorption.
    gm_prot_gn = fx.symbolic_trace(_GroupNorm1x1Conv(8).eval())
    assert fold_affine_norms(gm_prot_gn, protected_module_patterns=("gn",)) == []
    assert gm_prot_gn.gn.affine is True

    gm_prot_lin = fx.symbolic_trace(_ResidualShiftLinear(8).eval())
    assert fold_affine_norms(gm_prot_lin, protected_module_patterns=("lin",)) == []
