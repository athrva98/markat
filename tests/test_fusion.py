"""Tests for horizontal Linear fusion and identity/CSE cleanup."""

from __future__ import annotations

import math
import operator

import torch
import torch.fx as fx
import torch.nn as nn

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.config import QuantizationConfig, SimplificationConfig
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


def test_horizontal_fusion_preserves_precision_locked_heads() -> None:
    """MKT-230: sibling protected heads sharing one input keep the precision lock.

    The planner's lock is name-based: a module whose path matches
    ``protected_module_patterns`` may only leave FP32/FP16/BF16. When the
    horizontal fusion merged ``action_head`` + ``pose_head`` into
    ``fused_horizontal_linear_N``, the generated name matched no pattern and
    the planner legally assigned INT8 to weights the user had locked — a
    silent precision-lock bypass on safety-critical heads. Whatever fuses (or
    refuses to fuse), no layer holding locked weights may be planned outside
    the allowed scheme set.
    """
    torch.manual_seed(230)

    class TwinHeads(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Linear(16, 16)
            self.action_head = nn.Linear(16, 8)
            self.pose_head = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.trunk(x))
            return torch.cat([self.action_head(h), self.pose_head(h)], dim=-1)

    model = TwinHeads().eval()
    inputs = (torch.randn(4, 16),)

    # TensorRT Orin plans FP32/FP16/INT8_STATIC_QDQ; the default protection
    # patterns name both heads, so their only legal schemes are FP32/FP16.
    config = SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_orin(),
        quantization=QuantizationConfig(min_sqnr_db=24.0, min_weight_elements=0),
    )
    gm, report = markat.simplify(model, example_inputs=inputs, config=config)

    qmap = report.quantization_map
    assert qmap, "quantization planning must run for this fixture"
    allowed = {"fp32", "fp16", "bf16"}
    assignment = {name: decision.scheme.value for name, decision in sorted(qmap.items())}

    # The heads must survive under names the planner still protects, holding
    # only allowed schemes.
    protected = {
        name: decision
        for name, decision in qmap.items()
        if any(p in name for p in config.quantization.protected_module_patterns)
    }
    assert "action_head" in protected and "pose_head" in protected, (
        f"precision-locked heads vanished from the plan (assignment: {assignment})"
    )
    for name, decision in protected.items():
        assert decision.scheme.value in allowed, (
            f"protected layer {name!r} was planned {decision.scheme.value} "
            f"(assignment: {assignment})"
        )

    # No generated fused module may carry a low-precision plan for locked
    # weights either: a fused name matches no pattern, so if it absorbed a
    # protected head the lock would be gone without a trace.
    for name, decision in qmap.items():
        if "fused_horizontal_linear" in name:
            assert decision.scheme.value in allowed, (
                f"fused layer {name!r} was planned {decision.scheme.value}; "
                "the merged weights included precision-locked head weights "
                f"(assignment: {assignment})"
            )


def test_horizontal_fusion_never_merges_protected_siblings() -> None:
    """MKT-230: a protection-locked sibling is never merged into a fused name."""
    torch.manual_seed(121)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_head = nn.Linear(16, 8)
            self.pose_head = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.action_head(x) + self.pose_head(x)

    model = M().eval()
    gm = fx.symbolic_trace(model)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    assert fuse_horizontal_linears(gm, protected_module_patterns=("action_head", "pose_head")) == []
    # Both heads survive under their own (protected) names with exact numerics.
    assert hasattr(gm, "action_head") and hasattr(gm, "pose_head")
    assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules())
    with torch.no_grad():
        assert torch.equal(ref, gm(x))


def test_horizontal_fusion_fuses_unprotected_siblings_of_a_protected_one() -> None:
    """MKT-230: in a mixed group only the unprotected siblings fuse."""
    torch.manual_seed(122)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_head = nn.Linear(16, 8)
            self.q_proj = nn.Linear(16, 8)
            self.k_proj = nn.Linear(16, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.action_head(x) + self.q_proj(x) + self.k_proj(x)

    model = M().eval()
    gm = fx.symbolic_trace(model)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("action_head",))
    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    # The locked head kept its name; the unprotected pair fused.
    assert hasattr(gm, "action_head")
    assert not hasattr(gm, "q_proj") and not hasattr(gm, "k_proj")
    fused = gm.fused_horizontal_linear_0
    assert fused.out_features == 16 and fused.weight.shape == (16, 16)
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6)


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


def test_cse_does_not_merge_signed_zero_operands() -> None:
    # MKT-1306: -0.0 == 0.0 and hash(-0.0) == hash(0.0), so a naive CSE key
    # merges ``x + -0.0`` into ``x + 0.0`` and flips the sign of a -0.0 input.
    class M(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x + 0.0) + (x + -0.0) + (x + 0.0)

    gm = fx.symbolic_trace(M().eval())
    x = torch.tensor([-0.0, 0.0, 1.0, -1.0])
    with torch.no_grad():
        ref = M()(x)

    eliminate_identities_and_cse(gm)

    literal_adds = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function"
        and node.target is operator.add
        and len(node.args) == 2
        and isinstance(node.args[1], float)
    ]
    # The duplicated +0.0 add CSE-merges; the -0.0 add must survive intact.
    assert len(literal_adds) == 2
    assert sorted(math.copysign(1.0, node.args[1]) for node in literal_adds) == [-1.0, 1.0]
    with torch.no_grad():
        actual = gm(x)
    assert torch.equal(actual, ref)
    assert torch.signbit(actual).tolist() == torch.signbit(ref).tolist()
