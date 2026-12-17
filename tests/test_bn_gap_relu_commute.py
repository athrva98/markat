"""Unit and behavioral tests for MKT-1708: BatchNorm2d GAP commute and ReLU scale migration."""

from __future__ import annotations

import copy

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.passes.folding import fold_affine_norms


def _trace_with_shapes(mod: nn.Module, x: torch.Tensor) -> fx.GraphModule:
    gm = fx.symbolic_trace(mod.eval())
    fx.passes.shape_prop.ShapeProp(gm).propagate(x)
    return gm


def test_commute_bn2d_across_mean_keepdim_false() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            with torch.no_grad():
                self.bn.weight.copy_(torch.tensor([1.2, 0.5, 2.0, 0.8]))
                self.bn.bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
                self.bn.running_mean.copy_(torch.tensor([0.2, -0.1, 0.0, 0.5]))
                self.bn.running_var.copy_(torch.tensor([0.9, 1.5, 0.4, 2.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x).mean(dim=(2, 3))

    x = torch.randn(2, 4, 6, 6)
    ref = Model().eval()
    gm = _trace_with_shapes(Model(), x)
    events = fold_affine_norms(gm)
    assert [e.rule_name for e in events] == ["bn_gap_commute"]
    assert hasattr(gm, "commuted_bn1d_0")
    assert isinstance(gm.commuted_bn1d_0, nn.BatchNorm1d)
    assert torch.allclose(gm(x), ref(x), atol=1e-5, rtol=1e-5)


def test_commute_bn2d_across_torch_mean_and_name_collision() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(3, affine=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.mean(self.bn(x), dim=(-2, -1))

    x = torch.randn(2, 3, 5, 5)
    ref = Model().eval()
    gm = _trace_with_shapes(copy.deepcopy(ref), x)
    gm.add_submodule("commuted_bn1d_0", nn.Identity())
    events = fold_affine_norms(gm)
    assert [e.rule_name for e in events] == ["bn_gap_commute"]
    assert hasattr(gm, "commuted_bn1d_1")
    assert torch.allclose(gm(x), ref(x), atol=1e-5, rtol=1e-5)


def test_commute_bn2d_across_keepdim_pool_variants() -> None:
    class MeanKeepdim(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x).mean(dim=(2, 3), keepdim=True)

    class FAdaptivePool(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.adaptive_avg_pool2d(self.bn(x), (1, 1))

    class ModAdaptivePool(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            self.pool = nn.AdaptiveAvgPool2d(1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.pool(self.bn(x))

    x = torch.randn(2, 4, 4, 4)
    for cls in (MeanKeepdim, FAdaptivePool, ModAdaptivePool):
        ref = cls().eval()
        gm = _trace_with_shapes(copy.deepcopy(ref), x)
        events = fold_affine_norms(gm)
        assert [e.rule_name for e in events] == ["bn_gap_commute"]
        assert torch.allclose(gm(x), ref(x), atol=1e-5, rtol=1e-5)


def test_commute_bn2d_across_gap_guards_decline() -> None:
    class NonGapMean(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x).mean(dim=1)

    class NonGapTorchMean(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.mean(self.bn(x), dim=1)

    class NonGapFPool(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.adaptive_avg_pool2d(self.bn(x), (2, 2))

    class NonGapModPool(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            self.pool = nn.AdaptiveAvgPool2d(2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.pool(self.bn(x))

    class MultiUser(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.bn(x)
            return y.mean(dim=(2, 3)) + y.sum(dim=(2, 3))

    class NoRunningStats(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4, track_running_stats=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x).mean(dim=(2, 3))

    x = torch.randn(2, 4, 4, 4)
    for cls in (NonGapMean, NonGapTorchMean, NonGapFPool, NonGapModPool, MultiUser, NoRunningStats):
        gm = _trace_with_shapes(cls(), x)
        assert fold_affine_norms(gm) == []

    # Protected pattern, training=True, missing shape, and skip_rewrites guards
    class ValidGap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x).mean(dim=(2, 3))

    gm_train = fx.symbolic_trace(ValidGap().train())
    fx.passes.shape_prop.ShapeProp(gm_train).propagate(x)
    assert fold_affine_norms(gm_train) == []

    gm_noshape = fx.symbolic_trace(ValidGap().eval())
    assert fold_affine_norms(gm_noshape) == []

    gm_prot = _trace_with_shapes(ValidGap(), x)
    assert fold_affine_norms(gm_prot, protected_module_patterns=("bn",)) == []

    gm_skip = _trace_with_shapes(ValidGap(), x)
    assert fold_affine_norms(gm_skip, skip_rewrites={"affine_folding:bn_gap_commute:0"}) == []


def test_migrate_bn_scale_across_relu_with_shift_and_zero_shift() -> None:
    class WithShift(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            with torch.no_grad():
                self.bn.weight.copy_(torch.tensor([1.5, 0.8, 2.2, 0.4]))
                self.bn.bias.copy_(torch.tensor([0.2, -0.3, 0.1, 0.5]))
                self.bn.running_mean.copy_(torch.tensor([0.1, 0.4, -0.2, 0.3]))
                self.bn.running_var.copy_(torch.tensor([0.5, 1.2, 0.8, 1.6]))
            self.relu = nn.ReLU()
            self.conv = nn.Conv2d(4, 6, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(self.relu(self.bn(x)))

    x = torch.randn(2, 4, 6, 6)
    ref = WithShift().eval()
    gm = _trace_with_shapes(copy.deepcopy(ref), x)
    gm.register_buffer("bn_relu_shift_0", torch.zeros(1, 4, 1, 1))
    events = fold_affine_norms(gm)
    assert [e.rule_name for e in events] == ["bn_relu_scale_migrate"]
    assert hasattr(gm, "bn_relu_shift_1")
    assert torch.allclose(gm(x), ref(x), atol=1e-5, rtol=1e-5)

    class ZeroShift(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4, affine=False)
            self.conv = nn.Conv2d(4, 4, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(F.relu(self.bn(x)))

    ref_zero = ZeroShift().eval()
    gm_zero = _trace_with_shapes(copy.deepcopy(ref_zero), x)
    events_zero = fold_affine_norms(gm_zero)
    assert [e.rule_name for e in events_zero] == ["bn_relu_scale_migrate"]
    assert not hasattr(gm_zero, "bn_relu_shift_0")
    assert torch.allclose(gm_zero(x), ref_zero(x), atol=1e-5, rtol=1e-5)


def test_migrate_bn_scale_across_relu_guards_decline() -> None:
    class NegativeScale(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            with torch.no_grad():
                self.bn.weight.copy_(torch.tensor([1.0, -0.5, 1.0, 1.0]))
            self.relu = nn.ReLU()
            self.conv = nn.Conv2d(4, 4, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(self.relu(self.bn(x)))

    class GroupedConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            self.relu = nn.ReLU()
            self.conv = nn.Conv2d(4, 4, 3, padding=1, groups=4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(self.relu(self.bn(x)))

    class NonRelu(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            self.act = nn.GELU()
            self.conv = nn.Conv2d(4, 4, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(self.act(self.bn(x)))

    class MultiUserRelu(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            self.relu = nn.ReLU()
            self.conv = nn.Conv2d(4, 4, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            r = self.relu(self.bn(x))
            return self.conv(r) + r.mean(dim=(2, 3), keepdim=True)

    class ValidMigrate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(4)
            self.relu = nn.ReLU()
            self.conv = nn.Conv2d(4, 4, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(self.relu(self.bn(x)))

    x = torch.randn(2, 4, 4, 4)
    for cls in (NegativeScale, GroupedConv, NonRelu, MultiUserRelu):
        gm = _trace_with_shapes(cls(), x)
        assert not any(e.rule_name == "bn_relu_scale_migrate" for e in fold_affine_norms(gm))

    gm_prot_bn = _trace_with_shapes(ValidMigrate(), x)
    assert fold_affine_norms(gm_prot_bn, protected_module_patterns=("bn",)) == []

    gm_prot_conv = _trace_with_shapes(ValidMigrate(), x)
    assert fold_affine_norms(gm_prot_conv, protected_module_patterns=("conv",)) == []

    gm_skip = _trace_with_shapes(ValidMigrate(), x)
    assert (
        fold_affine_norms(gm_skip, skip_rewrites={"affine_folding:bn_relu_scale_migrate:0"})
        == []
    )
