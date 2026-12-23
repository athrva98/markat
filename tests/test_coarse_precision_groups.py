from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn

from markat.backends.profiles import TargetBackendProfile
from markat.egraph.choice_partitioner import partition_choice_sites


class _InvertedResidualLike(nn.Module):
    def __init__(self, ch: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.act1 = nn.ReLU6()
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.act2 = nn.Hardswish()
        self.conv3 = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.act2(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return x + out


def test_relu6_hardswish_and_residual_add_do_not_create_singleton_sites() -> None:
    model = _InvertedResidualLike().eval()
    gm = fx.symbolic_trace(model)
    sites = partition_choice_sites(gm, target_profile=TargetBackendProfile.tensorrt_orin())
    # No standalone 1-node ReLU6 / Hardswish / Add cast-wall sites should remain.
    singletons = [s for s in sites if len(s.nodes) == 1]
    assert singletons == []
    assert len(sites) <= 3
