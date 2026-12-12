"""Tests for horizontal Linear fusion and identity/CSE cleanup."""

from __future__ import annotations

import math
import operator
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.config import QuantizationConfig, SimplificationConfig
from markat.frontend.ingest import ingest_model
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


def _functional_swiglu(*, with_bias: bool = True) -> nn.Module:
    """SwiGLU block whose gate/up projections are ``F.linear`` siblings."""

    class FunctionalSwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 0.25 scale keeps activations O(1), like nn.Linear's default
            # init, so the pinned 1e-6 fused-GEMM tolerance is a round-off
            # bound rather than an artifact of unscaled randn magnitudes.
            self.gate_w = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.up_w = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.down_w = nn.Parameter(torch.randn(16, 8) * 0.25)
            if with_bias:
                self.gate_b = nn.Parameter(torch.randn(8) * 0.25)
                self.up_b = nn.Parameter(torch.randn(8) * 0.25)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if with_bias:
                gate = F.linear(x, self.gate_w, self.gate_b)
                up = F.linear(x, self.up_w, self.up_b)
            else:
                gate = F.linear(x, self.gate_w)
                up = F.linear(x, self.up_w)
            return F.linear(F.silu(gate) * up, self.down_w)

    return FunctionalSwiGLU().eval()


def _linear_call_nodes(gm: fx.GraphModule) -> list[fx.Node]:
    return [
        node
        for node in gm.graph.nodes
        if node.op == "call_function"
        and node.target in (F.linear, torch.ops.aten.linear.default)
    ]


def test_functional_linear_siblings_fuse_swiglu() -> None:
    # MKT-1319: export/auto frontends decompose a block into F.linear
    # (torch._C._nn.linear) call_function nodes, so the call_module-only
    # grouping never saw the gate/up siblings.
    torch.manual_seed(1319)
    model = _functional_swiglu()
    gate_w = model.gate_w.detach().clone()
    up_w = model.up_w.detach().clone()
    gate_b = model.gate_b.detach().clone()
    up_b = model.up_b.detach().clone()
    gm = fx.symbolic_trace(model)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    fused_calls = [
        node
        for node in gm.graph.nodes
        if node.op == "call_module" and str(node.target) == "fused_horizontal_linear_0"
    ]
    assert len(fused_calls) == 1
    # Only the down projection (different input) stays functional.
    assert len(_linear_call_nodes(gm)) == 1
    fused = gm.fused_horizontal_linear_0
    assert fused.weight.shape == (16, 16)
    assert torch.equal(fused.weight.detach(), torch.cat([gate_w, up_w], dim=0))
    assert torch.equal(fused.bias.detach(), torch.cat([gate_b, up_b], dim=0))
    assert "fused_horizontal_linear_0.weight" in gm.state_dict()
    assert "fused_horizontal_linear_0.bias" in gm.state_dict()
    with torch.no_grad():
        actual = gm(x)
    # Fused GEMM rows are independent dot products; measured max abs diff
    # on this fixture is at float round-off scale, pinned at 1e-6.
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_functional_linear_siblings_without_bias_fuse() -> None:
    torch.manual_seed(1320)
    model = _functional_swiglu(with_bias=False)
    gm = fx.symbolic_trace(model)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    fused = gm.fused_horizontal_linear_0
    assert fused.bias is None
    assert "fused_horizontal_linear_0.bias" not in gm.state_dict()
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6, rtol=1e-5)


def test_exported_aten_linear_siblings_fuse() -> None:
    # torch.export form: aten.linear.default with get_attr weights.
    torch.manual_seed(1321)
    model = _functional_swiglu()
    x = torch.randn(4, 16)
    gm = ingest_model(model, example_inputs=(x,), frontend="export")
    aten_linears = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target is torch.ops.aten.linear.default
    ]
    assert len(aten_linears) == 3
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    fused_calls = [
        node
        for node in gm.graph.nodes
        if node.op == "call_module" and str(node.target) == "fused_horizontal_linear_0"
    ]
    assert len(fused_calls) == 1
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_functional_fused_graph_still_exports() -> None:
    torch.manual_seed(1322)
    gm = fx.symbolic_trace(_functional_swiglu())
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)
    assert [e.rule_name for e in fuse_horizontal_linears(gm)] == ["sibling_linear_fusion"]

    exported = torch.export.export(gm, (x,), strict=False)
    with torch.no_grad():
        actual = exported.module()(x)
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_functional_simplify_pipeline_fuses_one_gemm() -> None:
    torch.manual_seed(1323)
    model = _functional_swiglu()
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = model(x)
    config = SimplificationConfig(
        frontend="export",
        quantization=QuantizationConfig(enabled=False),
    )
    gm, _report = markat.simplify(model, example_inputs=(x,), config=config)
    fused_calls = [
        node
        for node in gm.graph.nodes
        if node.op == "call_module" and "fused_horizontal_linear" in str(node.target)
    ]
    assert len(fused_calls) == 1
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_functional_linear_direct_tensor_weights_fuse() -> None:
    # Hand-built graph form: weight/bias carried as tensor args, not get_attr.
    torch.manual_seed(1324)
    gate_w = torch.randn(8, 16)
    up_w = torch.randn(8, 16)
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    gate = graph.call_function(F.linear, (x_node, gate_w))
    up = graph.call_function(F.linear, (x_node, up_w))
    graph.output(graph.call_function(torch.cat, ((gate, up),), {"dim": -1}))
    gm = fx.GraphModule(nn.Module(), graph)
    x = torch.randn(4, 16)
    with torch.no_grad():
        # FX codegen cannot execute direct tensor args (it prints empty
        # torch.Tensor(...) literals), so the reference is eager and the
        # graph is executed only after fusion has eliminated those nodes.
        ref = torch.cat([F.linear(x, gate_w), F.linear(x, up_w)], dim=-1)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    assert torch.equal(
        gm.fused_horizontal_linear_0.weight.detach(), torch.cat([gate_w, up_w], dim=0)
    )
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6, rtol=1e-5)


def test_functional_linear_mismatched_in_features_declines() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_w = nn.Parameter(torch.randn(8, 16))
            self.up_w = nn.Parameter(torch.randn(8, 32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.gate_w) + F.linear(x, self.up_w)

    gm = fx.symbolic_trace(M().eval())
    nodes_before = [(n.op, str(n.target)) for n in gm.graph.nodes]

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "in_features mismatch" in events[0].description
    assert [(n.op, str(n.target)) for n in gm.graph.nodes] == nodes_before
    assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules())


def test_functional_linear_bias_presence_mismatch_declines() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_w = nn.Parameter(torch.randn(8, 16))
            self.up_w = nn.Parameter(torch.randn(8, 16))
            self.gate_b = nn.Parameter(torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.gate_w, self.gate_b) + F.linear(x, self.up_w)

    gm = fx.symbolic_trace(M().eval())
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "bias presence mismatch" in events[0].description
    assert len(_linear_call_nodes(gm)) == 2
    with torch.no_grad():
        assert torch.equal(ref, gm(x))


def test_functional_linears_with_different_inputs_do_not_fuse() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_w = nn.Parameter(torch.randn(8, 16))
            self.up_w = nn.Parameter(torch.randn(8, 16))

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.gate_w) + F.linear(y, self.up_w)

    gm = fx.symbolic_trace(M().eval())
    x, y = torch.randn(4, 16), torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x, y)

    # Different inputs are not siblings: no group forms, nothing changes.
    assert fuse_horizontal_linears(gm) == []
    with torch.no_grad():
        assert torch.equal(ref, gm(x, y))


def test_functional_linear_unsupported_weight_form_declines() -> None:
    # Weight-as-placeholder (e.g. a param lifted to a graph input) is an
    # unsupported form: decline with a recorded reason, never guess.
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    w1_node = graph.placeholder("w1")
    w2_node = graph.placeholder("w2")
    gate = graph.call_function(F.linear, (x_node, w1_node))
    up = graph.call_function(F.linear, (x_node, w2_node))
    graph.output(graph.call_function(operator.add, (gate, up)))
    gm = fx.GraphModule(nn.Module(), graph)
    x = torch.randn(4, 16)
    w1, w2 = torch.randn(8, 16), torch.randn(8, 16)
    with torch.no_grad():
        ref = gm(x, w1, w2)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "unsupported weight" in events[0].description
    assert len(_linear_call_nodes(gm)) == 2
    with torch.no_grad():
        assert torch.equal(ref, gm(x, w1, w2))


def test_functional_linear_shared_weight_declines() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.w) + F.linear(x, self.w)

    gm = fx.symbolic_trace(M().eval())
    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "distinct" in events[0].description
    assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules())


def test_functional_linear_skip_rewrites_disables_fusion() -> None:
    gm = fx.symbolic_trace(_functional_swiglu())
    events = fuse_horizontal_linears(
        gm, skip_rewrites={"horizontal_fusion:sibling_linear_fusion:0"}
    )
    assert events == []
    assert len(_linear_call_nodes(gm)) == 3


def test_functional_linear_protected_siblings_decline() -> None:
    # MKT-230 applied to the functional form: weights reached through a
    # protected module path must not move into a generated fused name.
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_head = nn.Linear(16, 8)
            self.pose_head = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate = F.linear(x, self.action_head.weight, self.action_head.bias)
            up = F.linear(x, self.pose_head.weight, self.pose_head.bias)
            return gate + up

    gm = fx.symbolic_trace(M().eval())
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(
        gm, protected_module_patterns=("action_head", "pose_head")
    )

    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "protected" in events[0].description
    assert hasattr(gm, "action_head") and hasattr(gm, "pose_head")
    with torch.no_grad():
        assert torch.equal(ref, gm(x))


def test_functional_linear_mixed_protected_sibling_fuses_the_rest() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_head = nn.Linear(16, 8)
            self.gate_w = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.up_w = nn.Parameter(torch.randn(8, 16) * 0.25)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            locked = F.linear(x, self.action_head.weight, self.action_head.bias)
            return locked + F.linear(x, self.gate_w) + F.linear(x, self.up_w)

    torch.manual_seed(1325)
    gm = fx.symbolic_trace(M().eval())
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("action_head",))

    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    assert hasattr(gm, "action_head")
    assert hasattr(gm, "fused_horizontal_linear_0")
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6, rtol=1e-5)


def test_functional_linear_dtype_mismatch_declines() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_w = nn.Parameter(torch.randn(8, 16))
            self.up_w = nn.Parameter(torch.randn(8, 16).double())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.gate_w) + F.linear(x, self.up_w)

    gm = fx.symbolic_trace(M().eval())
    events = fuse_horizontal_linears(gm)
    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "weight dtype mismatch" in events[0].description
    assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules())


def test_functional_linear_bias_dtype_mismatch_declines() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_w = nn.Parameter(torch.randn(8, 16))
            self.up_w = nn.Parameter(torch.randn(8, 16))
            self.gate_b = nn.Parameter(torch.randn(8).double())
            self.up_b = nn.Parameter(torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.gate_w, self.gate_b) + F.linear(x, self.up_w, self.up_b)

    gm = fx.symbolic_trace(M().eval())
    events = fuse_horizontal_linears(gm)
    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "bias dtype/device mismatch" in events[0].description
    assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules())


def test_functional_linear_kwargs_bias_fuses() -> None:
    # Bias passed as a keyword (not the third positional arg) is the same
    # linear; it must fuse rather than decline.
    torch.manual_seed(1326)
    root = nn.Module()
    root.register_parameter("gate_w", nn.Parameter(torch.randn(8, 16) * 0.25))
    root.register_parameter("up_w", nn.Parameter(torch.randn(8, 16) * 0.25))
    root.register_parameter("gate_b", nn.Parameter(torch.randn(8) * 0.25))
    root.register_parameter("up_b", nn.Parameter(torch.randn(8) * 0.25))
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    gate = graph.call_function(
        F.linear,
        (x_node, graph.get_attr("gate_w")),
        {"bias": graph.get_attr("gate_b")},
    )
    up = graph.call_function(
        F.linear,
        (x_node, graph.get_attr("up_w")),
        {"bias": graph.get_attr("up_b")},
    )
    graph.output(graph.call_function(operator.mul, (gate, up)))
    gm = fx.GraphModule(root, graph)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("nonexistent_pattern",))

    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-6, rtol=1e-5)


def _manual_functional_gm(
    root: nn.Module,
    make_args: Any,
) -> fx.GraphModule:
    """Two F.linear siblings on one input, args built per sibling by ``make_args``."""
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    nodes = []
    for tag in ("a", "b"):
        args, kwargs = make_args(graph, x_node, tag)
        nodes.append(graph.call_function(F.linear, args, kwargs))
    graph.output(graph.call_function(torch.cat, (tuple(nodes),), {"dim": -1}))
    return fx.GraphModule(root, graph)


def test_functional_linear_decline_reasons() -> None:
    # Each case exercises one unsupported/mismatched form; the fusion must
    # decline with that reason recorded and leave the graph unchanged.
    def root_with(**attrs: Any) -> nn.Module:
        root = nn.Module()
        for name, value in attrs.items():
            root.register_buffer(name, value)
        return root

    cases: list[tuple[str, nn.Module, Any, str]] = [
        (
            "extra kwargs",
            root_with(w_a=torch.randn(8, 16), w_b=torch.randn(8, 16)),
            lambda g, x, t: ((x, g.get_attr("w_" + t)), {"bias": None, "extra": 1}),
            "unsupported kwargs",
        ),
        (
            "missing weight arg",
            root_with(),
            lambda g, x, t: ((x,), {}),
            "unsupported argument count",
        ),
        (
            "1d weight",
            root_with(w_a=torch.randn(16), w_b=torch.randn(16)),
            lambda g, x, t: ((x, g.get_attr("w_" + t)), {}),
            "not 2D",
        ),
        (
            "meta weight",
            root_with(
                w_a=torch.empty(8, 16, device="meta"),
                w_b=torch.empty(8, 16, device="meta"),
            ),
            lambda g, x, t: ((x, g.get_attr("w_" + t)), {}),
            "meta tensor",
        ),
        (
            "sparse weight",
            root_with(w_a=torch.randn(8, 16).to_sparse(), w_b=torch.randn(8, 16).to_sparse()),
            lambda g, x, t: ((x, g.get_attr("w_" + t)), {}),
            "sparse",
        ),
        (
            "degenerate weight",
            root_with(w_a=torch.empty(0, 16), w_b=torch.empty(0, 16)),
            lambda g, x, t: ((x, g.get_attr("w_" + t)), {}),
            "degenerate",
        ),
        (
            "bias shape",
            root_with(
                w_a=torch.randn(8, 16),
                w_b=torch.randn(8, 16),
                b_a=torch.randn(7),
                b_b=torch.randn(7),
            ),
            lambda g, x, t: ((x, g.get_attr("w_" + t), g.get_attr("b_" + t)), {}),
            "bias shape mismatch",
        ),
        (
            "bias placeholder form",
            root_with(w_a=torch.randn(8, 16), w_b=torch.randn(8, 16)),
            lambda g, x, t: ((x, g.get_attr("w_" + t), g.placeholder("bias_" + t)), {}),
            "unsupported bias form",
        ),
        (
            "meta bias",
            root_with(
                w_a=torch.randn(8, 16),
                w_b=torch.randn(8, 16),
                b_a=torch.empty(8, device="meta"),
                b_b=torch.empty(8, device="meta"),
            ),
            lambda g, x, t: ((x, g.get_attr("w_" + t), g.get_attr("b_" + t)), {}),
            "bias tensor is a meta tensor",
        ),
        (
            "sparse bias",
            root_with(
                w_a=torch.randn(8, 16),
                w_b=torch.randn(8, 16),
                b_a=torch.randn(8).to_sparse(),
                b_b=torch.randn(8).to_sparse(),
            ),
            lambda g, x, t: ((x, g.get_attr("w_" + t), g.get_attr("b_" + t)), {}),
            "bias tensor is sparse",
        ),
        (
            "weight wrong arg type",
            root_with(),
            lambda g, x, t: ((x, 3), {}),
            "unsupported weight form",
        ),
        (
            "bias wrong arg type",
            root_with(w_a=torch.randn(8, 16), w_b=torch.randn(8, 16)),
            lambda g, x, t: ((x, g.get_attr("w_" + t), 3), {}),
            "unsupported bias form",
        ),
        (
            "weight resolves to a module",
            root_with(),
            lambda g, x, t: ((x, g.get_attr("gate")), {}),
            "unsupported weight form",
        ),
    ]
    # The module-valued weight case needs a submodule on the root.
    cases[-1] = (
        cases[-1][0],
        _root_with_gate_module(),
        cases[-1][2],
        cases[-1][3],
    )
    for label, root, make_args, reason in cases:
        gm = _manual_functional_gm(root, make_args)
        events = fuse_horizontal_linears(gm)
        assert [e.rule_name for e in events] == ["sibling_linear_fusion_declined"], label
        assert reason in events[0].description, (label, events[0].description)
        assert len(_linear_call_nodes(gm)) == 2, label
        assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules()), label


def _root_with_gate_module() -> nn.Module:
    root = nn.Module()
    root.add_module("gate", nn.Linear(16, 8))
    return root


def test_functional_linear_aliased_weight_declines() -> None:
    # Two get_attr paths naming the same tensor object are still one shared
    # weight, not distinct sibling weights.
    root = nn.Module()
    shared = torch.randn(8, 16)
    root.register_buffer("w_a", shared)
    root.register_buffer("w_b", shared)
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    gate = graph.call_function(F.linear, (x_node, graph.get_attr("w_a")))
    up = graph.call_function(F.linear, (x_node, graph.get_attr("w_b")))
    graph.output(graph.call_function(operator.add, (gate, up)))
    gm = fx.GraphModule(root, graph)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "distinct" in events[0].description


def test_functional_linear_unresolvable_weight_declines() -> None:
    # A get_attr whose target was deleted after construction cannot resolve;
    # decline with the reason recorded instead of raising out of the pass.
    root = nn.Module()
    missing = nn.Module()
    missing.register_buffer("weight", torch.randn(8, 16))
    root.add_module("missing", missing)
    root.register_buffer("up_w", torch.randn(8, 16))
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    gate = graph.call_function(F.linear, (x_node, graph.get_attr("missing.weight")))
    up = graph.call_function(F.linear, (x_node, graph.get_attr("up_w")))
    graph.output(graph.call_function(operator.add, (gate, up)))
    gm = fx.GraphModule(root, graph)
    del gm.missing._buffers["weight"]

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "unresolvable weight get_attr" in events[0].description


def test_functional_linear_orig_module_name_protection_declines() -> None:
    # A node whose meta carries the original (protected) module name must
    # not fuse even when its weight is a direct tensor with no get_attr path.
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    gate = graph.call_function(F.linear, (x_node, torch.randn(8, 16)))
    up = graph.call_function(F.linear, (x_node, torch.randn(8, 16)))
    gate.meta["orig_module_name"] = "action_head"
    up.meta["orig_module_name"] = "action_head"
    graph.output(graph.call_function(operator.add, (gate, up)))
    gm = fx.GraphModule(nn.Module(), graph)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("action_head",))

    assert [event.rule_name for event in events] == ["sibling_linear_fusion_declined"]
    assert "protected" in events[0].description
