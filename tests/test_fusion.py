"""Tests for horizontal Linear fusion and identity/CSE cleanup."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn

from markat.frontend.metadata import propagate_metadata
from markat.passes.fusion import eliminate_identities_and_cse, fuse_horizontal_linears


def test_horizontal_linear_fusion_mixed_bias_and_collision() -> None:
    torch.manual_seed(120)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(16, 8)
            self.b = nn.Linear(16, 8, bias=False)
            self.c = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a(x) + self.b(x) + self.c(x)

    model = M().eval()
    gm = fx.symbolic_trace(model)
    gm.add_submodule("fused_horizontal_linear_0", nn.Identity())
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)
    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    assert hasattr(gm, "fused_horizontal_linear_1")
    fused = gm.fused_horizontal_linear_1
    assert fused.out_features == 24 and fused.bias is not None
    assert not hasattr(gm, "a") and not hasattr(gm, "b") and not hasattr(gm, "c")
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6)


def test_horizontal_linear_fusion_skips_incompatible_features() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(16, 8)
            self.b = nn.Linear(32, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a(x) + self.b(x)

    gm = fx.symbolic_trace(M().eval())
    assert fuse_horizontal_linears(gm) == []
    assert hasattr(gm, "a") and hasattr(gm, "b")


def test_identity_removal_and_slice_elision() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop = nn.Dropout(0.5)
            self.ident = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = x[:]
            b = a[:, :]
            c = self.drop(b)
            d = self.ident(c)
            return d.to(torch.float32).to(torch.float32)

    gm = fx.symbolic_trace(M().eval())
    propagate_metadata(gm, (torch.randn(4, 8),))
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(x)

    events = eliminate_identities_and_cse(gm)
    assert events and events[0].rule_name == "identity_and_cse"
    remaining = [node for node in gm.graph.nodes if node.op == "call_module"]
    assert not any(isinstance(gm.get_submodule(str(n.target)), (nn.Dropout, nn.Identity)) for n in remaining)
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6)


def test_cse_merges_duplicate_pure_calls_and_can_be_disabled() -> None:
    class M(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x) + torch.relu(x) + torch.relu(x)

    gm = fx.symbolic_trace(M().eval())
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(x)

    events = eliminate_identities_and_cse(gm)
    assert any(event.rule_name == "identity_and_cse" for event in events)
    relu_nodes = [
        node for node in gm.graph.nodes if node.op == "call_function" and node.target is torch.relu
    ]
    assert len(relu_nodes) == 1
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6)

    gm2 = fx.symbolic_trace(M().eval())
    assert eliminate_identities_and_cse(gm2, enable_cse=False) == []
    relu_nodes2 = [
        node for node in gm2.graph.nodes if node.op == "call_function" and node.target is torch.relu
    ]
    assert len(relu_nodes2) == 3
