"""Tests for horizontal Linear fusion and identity/CSE cleanup."""

from __future__ import annotations

import copy
import math
import operator
from collections import OrderedDict
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.config import (
    AlgebraicConfig,
    QuantizationConfig,
    SimplificationConfig,
    StructuralConfig,
)
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata
from markat.passes.fusion import (
    _validate_sibling_group,
    eliminate_identities_and_cse,
    fuse_horizontal_linears,
)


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
    assert fused.out_features == 16 and fused.bias is not None
    assert not hasattr(gm, "a") and hasattr(gm, "b") and not hasattr(gm, "c")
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
        unified_egraph_mode=False,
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
        unified_egraph_mode=False,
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


def test_export_decomposed_addmm_simplify_fuses_swiglu() -> None:
    # MKT-1330: a fully decomposed export graph spells each Linear as
    # aten.addmm.default(bias, x, aten.permute.default(weight, [1, 0])).
    # Resynthesis materializes those as nn.Linear modules and the existing
    # sibling fusion then merges gate/up into one GEMM.
    torch.manual_seed(1330)

    class SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(8, 16)
            self.up = nn.Linear(8, 16)
            self.down = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(F.silu(self.gate(x)) * self.up(x))

    model = SwiGLU().eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = model(x)
    decomposed = torch.export.export(model, (x,)).run_decompositions().module()
    assert any(
        node.op == "call_function" and node.target == torch.ops.aten.addmm.default
        for node in decomposed.graph.nodes
    )

    config = SimplificationConfig(
        unified_egraph_mode=False, quantization=QuantizationConfig(enabled=False)
    )
    gm, report = markat.simplify(decomposed, example_inputs=(x,), config=config)

    fusions = [e for e in report.rewrites if e.rule_name == "sibling_linear_fusion"]
    assert len(fusions) == 1
    assert hasattr(gm, "fused_horizontal_linear_0")
    fused = gm.fused_horizontal_linear_0
    assert fused.in_features == 8 and fused.out_features == 32
    assert "fused_horizontal_linear_0.weight" in gm.state_dict()
    assert "fused_horizontal_linear_0.bias" in gm.state_dict()
    with torch.no_grad():
        actual = gm(x)
    actual_tensor = actual[0] if isinstance(actual, tuple) else actual
    assert float((actual_tensor - ref).abs().max()) <= 1e-6
    twin = copy.deepcopy(gm)
    twin.load_state_dict(gm.state_dict())
    with torch.no_grad():
        twin_out = twin(x)
    twin_tensor = twin_out[0] if isinstance(twin_out, tuple) else twin_out
    assert float((twin_tensor - ref).abs().max()) <= 1e-6


def test_simplify_records_addmm_resynthesis_decline() -> None:
    # An addmm with alpha != 1 is not a Linear: simplify leaves it in place
    # and records the decline reason in the report.
    torch.manual_seed(1340)
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    w_node = graph.call_function(
        torch.ops.aten.permute.default, (graph.get_attr("wg"), (1, 0))
    )
    out_node = graph.create_node(
        "call_function",
        torch.ops.aten.addmm.default,
        (graph.get_attr("bg"), x_node, w_node),
        {"beta": 1, "alpha": 2},
    )
    graph.output(out_node)
    gm_in = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm_in(sample)

    config = SimplificationConfig(
        unified_egraph_mode=False, quantization=QuantizationConfig(enabled=False)
    )
    gm, report = markat.simplify(gm_in, example_inputs=(sample,), config=config)

    declines = [e for e in report.rewrites if e.rule_name == "linear_resynthesis_declined"]
    assert len(declines) == 1
    assert "unsupported alpha value 2 (expected 1)" in declines[0].description
    with torch.no_grad():
        actual = gm(sample)
    actual_tensor = actual[0] if isinstance(actual, tuple) else actual
    assert float((actual_tensor - ref).abs().max()) <= 1e-6


def test_simplify_without_algebraic_resynthesizes_addmm() -> None:
    # With the algebraic pipeline off, the structural/quantization resynthesis
    # site still materializes an addmm linear as a call_module nn.Linear.
    torch.manual_seed(1341)
    root = nn.Module()
    root.wg = nn.Parameter(torch.randn(16, 8))
    root.bg = nn.Parameter(torch.randn(16))
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    w_node = graph.call_function(
        torch.ops.aten.permute.default, (graph.get_attr("wg"), (1, 0))
    )
    out_node = graph.call_function(
        torch.ops.aten.addmm.default, (graph.get_attr("bg"), x_node, w_node)
    )
    graph.output(out_node)
    gm_in = fx.GraphModule(root, graph)
    sample = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm_in(sample)

    config = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
    )
    gm, _report = markat.simplify(gm_in, example_inputs=(sample,), config=config)

    assert any(type(mod) is nn.Linear for mod in gm.modules())
    with torch.no_grad():
        actual = gm(sample)
    actual_tensor = actual[0] if isinstance(actual, tuple) else actual
    assert float((actual_tensor - ref).abs().max()) <= 1e-6

    # The same site records declines (alpha != 1) in the report.
    graph2 = fx.Graph()
    x2 = graph2.placeholder("x")
    w2 = graph2.call_function(
        torch.ops.aten.permute.default, (graph2.get_attr("wg"), (1, 0))
    )
    out2 = graph2.create_node(
        "call_function",
        torch.ops.aten.addmm.default,
        (graph2.get_attr("bg"), x2, w2),
        {"beta": 1, "alpha": 2},
    )
    graph2.output(out2)
    root2 = nn.Module()
    root2.wg = nn.Parameter(torch.randn(16, 8))
    root2.bg = nn.Parameter(torch.randn(16))
    gm_in2 = fx.GraphModule(root2, graph2)
    with torch.no_grad():
        ref2 = gm_in2(sample)
    gm2, report2 = markat.simplify(gm_in2, example_inputs=(sample,), config=config)
    declines = [e for e in report2.rewrites if e.rule_name == "linear_resynthesis_declined"]
    assert len(declines) == 1
    assert "unsupported alpha value 2 (expected 1)" in declines[0].description
    with torch.no_grad():
        actual2 = gm2(sample)
    actual2_tensor = actual2[0] if isinstance(actual2, tuple) else actual2
    assert float((actual2_tensor - ref2).abs().max()) <= 1e-6


def test_simplify_contiguous_weight_addmm_without_algebraic() -> None:
    # MKT-1337: contiguous(t(w)) weights (real export/auto spelling) must
    # resynthesize on the structural site too, not only when the algebraic
    # pipeline's CSE happens to erase the contiguous node first. With the
    # algebraic pipeline and attention specialization off, no earlier pass
    # masks the wrapper: before the fix this recorded one decline and
    # materialized zero Linears.
    torch.manual_seed(1405)

    class ContiguousWeights(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_w = nn.Parameter(torch.randn(16, 8))
            self.gate_b = nn.Parameter(torch.randn(16))
            self.up_w = nn.Parameter(torch.randn(16, 8))
            self.up_b = nn.Parameter(torch.randn(16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate = torch.addmm(self.gate_b, x, self.gate_w.t().contiguous())
            up = torch.mm(x, self.up_w.t().contiguous()) + self.up_b
            return F.silu(gate) * up

    model = ContiguousWeights().eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = model(x)
    config = SimplificationConfig(
        frontend="export",
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(
            enabled=True,
            specialize_attention=False,
            enable_block_diagonal_linear=False,
            enable_low_rank_svd=False,
        ),
        quantization=QuantizationConfig(enabled=False),
    )
    gm, report = markat.simplify(model, example_inputs=(x,), config=config)

    declines = [e for e in report.rewrites if e.rule_name == "linear_resynthesis_declined"]
    assert declines == []
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]
    assert len(targets) == 2
    assert all(type(gm.get_submodule(t)) is nn.Linear for t in targets)
    with torch.no_grad():
        actual = gm(x)
    actual_tensor = actual[0] if isinstance(actual, tuple) else actual
    assert float((actual_tensor - ref).abs().max()) <= 1e-6


def test_simplify_records_resynthesis_skipped_when_consumers_disabled() -> None:
    # MKT-1337: with horizontal fusion, structural specialization, and
    # quantization all disabled, resynthesis is gate-kept; the report now
    # records the skip instead of silently showing zero resynthesis events
    # on a graph still full of addmm nodes.
    torch.manual_seed(1406)

    class SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(8, 16)
            self.up = nn.Linear(8, 16)
            self.down = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(F.silu(self.gate(x)) * self.up(x))

    model = SwiGLU().eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = model(x)
    decomposed = torch.export.export(model, (x,)).run_decompositions().module()
    config = SimplificationConfig(
        unified_egraph_mode=False,
        algebraic=AlgebraicConfig(enabled=True, enable_horizontal_fusion=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
    )
    gm, report = markat.simplify(decomposed, example_inputs=(x,), config=config)

    skipped = [e for e in report.rewrites if e.rule_name == "linear_resynthesis_skipped"]
    assert len(skipped) == 1
    assert "Skipped linear resynthesis" in skipped[0].description
    assert any(
        node.op == "call_function" and node.target == torch.ops.aten.addmm.default
        for node in gm.graph.nodes
    )
    with torch.no_grad():
        actual = gm(x)
    actual_tensor = actual[0] if isinstance(actual, tuple) else actual
    assert float((actual_tensor - ref).abs().max()) <= 1e-6


def test_simplify_records_resynthesis_skipped_when_algebraic_disabled() -> None:
    # Fix round 1: pin the second skipped-diagnostic site directly --
    # algebraic pipeline off with structural and quantization also off
    # must record the same attributable skip, graph unchanged.
    torch.manual_seed(1409)

    class SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(8, 16)
            self.up = nn.Linear(8, 16)
            self.down = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(F.silu(self.gate(x)) * self.up(x))

    model = SwiGLU().eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = model(x)
    decomposed = torch.export.export(model, (x,)).run_decompositions().module()
    config = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
    )
    gm, report = markat.simplify(decomposed, example_inputs=(x,), config=config)

    skipped = [e for e in report.rewrites if e.rule_name == "linear_resynthesis_skipped"]
    assert len(skipped) == 1
    assert "Skipped linear resynthesis" in skipped[0].description
    assert any(
        node.op == "call_function" and node.target == torch.ops.aten.addmm.default
        for node in gm.graph.nodes
    )
    with torch.no_grad():
        actual = gm(x)
    actual_tensor = actual[0] if isinstance(actual, tuple) else actual
    assert float((actual_tensor - ref).abs().max()) <= 1e-6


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


def test_functional_linear_bias_presence_mismatch_fuses_zero_filled() -> None:
    # MKT-1323: bias presence is unified with the historical call_module
    # path instead of declining. A sibling without a bias zero-fills in the
    # fused module (F.linear(x, w, None) == F.linear(x, w, 0) exactly), so a
    # mixed-bias functional group fuses with a zero block for the missing
    # bias. This replaces the slice-1 decline expectation for this case.
    torch.manual_seed(1323)
    gate_b = torch.randn(8) * 0.25
    zeros = torch.zeros(8)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_w = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.up_w = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.gate_b = nn.Parameter(gate_b.clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.gate_w, self.gate_b) + F.linear(x, self.up_w)

    gm = fx.symbolic_trace(M().eval())
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    assert len(_linear_call_nodes(gm)) == 0
    fused = gm.fused_horizontal_linear_0
    assert torch.equal(fused.bias.detach(), torch.cat([gate_b, zeros], dim=0))
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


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


def test_mixed_spelling_linear_siblings_fuse_swiglu() -> None:
    # MKT-1323: one call_module Linear and one F.linear on the same input
    # (SwiGLU gate/up in the silu-mul shape) fuse into ONE fused linear,
    # although neither spelling has 2 siblings of its own.
    torch.manual_seed(1327)

    class MixedSwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(16, 8)
            self.up_w = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.up_b = nn.Parameter(torch.randn(8) * 0.25)
            self.down_w = nn.Parameter(torch.randn(16, 8) * 0.25)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate = self.gate(x)
            up = F.linear(x, self.up_w, self.up_b)
            return F.linear(F.silu(gate) * up, self.down_w)

    model = MixedSwiGLU().eval()
    gate_w = model.gate.weight.detach().clone()
    gate_b = model.gate.bias.detach().clone()
    up_w = model.up_w.detach().clone()
    up_b = model.up_b.detach().clone()
    gm = fx.symbolic_trace(model)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)

    assert [event.rule_name for event in events] == ["sibling_linear_fusion"]
    assert events[0].rewrite_id == "horizontal_fusion:sibling_linear_fusion:0"
    fused = gm.fused_horizontal_linear_0
    assert torch.equal(fused.weight.detach(), torch.cat([gate_w, up_w], dim=0))
    assert torch.equal(fused.bias.detach(), torch.cat([gate_b, up_b], dim=0))
    assert not hasattr(gm, "gate")
    # Only the down projection (different input) stays functional.
    assert len(_linear_call_nodes(gm)) == 1
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_mixed_spelling_missing_bias_zero_fills_each_direction() -> None:
    # Zero-fill is the unified bias rule: whichever sibling lacks a bias
    # contributes zeros; with no bias anywhere the fused module has none.
    for idx, (module_bias, func_bias) in enumerate(
        [(True, False), (False, True), (False, False)]
    ):

        def make_model() -> nn.Module:
            class M(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.gate = nn.Linear(16, 8, bias=module_bias)
                    self.up_w = nn.Parameter(torch.randn(8, 16) * 0.25)
                    if func_bias:
                        self.up_b = nn.Parameter(torch.randn(8) * 0.25)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    gated = self.gate(x)
                    if func_bias:
                        up = F.linear(x, self.up_w, self.up_b)
                    else:
                        up = F.linear(x, self.up_w)
                    return gated + up

            return M().eval()

        torch.manual_seed(1400 + idx)
        model = make_model()
        gate_bias = (
            model.gate.bias.detach().clone() if module_bias else torch.zeros(8)
        )
        up_bias = (
            getattr(model, "up_b").detach().clone()
            if func_bias
            else torch.zeros(8)
        )
        gm = fx.symbolic_trace(model)
        x = torch.randn(4, 16)
        with torch.no_grad():
            ref = gm(x)

        events = fuse_horizontal_linears(gm)

        assert [e.rule_name for e in events] == ["sibling_linear_fusion"], idx
        fused = gm.fused_horizontal_linear_0
        if module_bias or func_bias:
            assert torch.equal(
                fused.bias.detach(), torch.cat([gate_bias, up_bias], dim=0)
            ), idx
        else:
            assert fused.bias is None, idx
        with torch.no_grad():
            actual = gm(x)
        assert float((actual - ref).abs().max()) <= 1e-6, idx
        assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5), idx


def test_mixed_spelling_aten_sibling_fuses_with_call_module() -> None:
    # aten.linear (export spelling) participates in cross-spelling groups:
    # one call_module Linear + one aten.linear fused into a single module.
    torch.manual_seed(1403)
    root = nn.Module()
    root.add_module("gate", nn.Linear(16, 8))
    gate_w = root.gate.weight.detach().clone()
    gate_b = root.gate.bias.detach().clone()
    up_w = torch.randn(8, 16) * 0.25
    up_b = torch.randn(8) * 0.25
    root.register_buffer("up_w", up_w)
    root.register_buffer("up_b", up_b)
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    gate = graph.call_module("gate", (x_node,))
    up = graph.call_function(
        torch.ops.aten.linear.default,
        (x_node, graph.get_attr("up_w"), graph.get_attr("up_b")),
    )
    silu_gate = graph.call_function(F.silu, (gate,))
    graph.output(graph.call_function(torch.cat, ((silu_gate, up),), {"dim": -1}))
    gm = fx.GraphModule(root, graph)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)

    assert [e.rule_name for e in events] == ["sibling_linear_fusion"]
    fused = gm.fused_horizontal_linear_0
    assert torch.equal(fused.weight.detach(), torch.cat([gate_w, up_w], dim=0))
    assert torch.equal(fused.bias.detach(), torch.cat([gate_b, up_b], dim=0))
    assert len(_linear_call_nodes(gm)) == 0
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_cross_spelling_shared_weight_declines() -> None:
    # The same tensor reached through both spellings is one shared weight,
    # not distinct siblings: the mixed group declines unchanged.
    cases: list[tuple[str, fx.GraphModule, int]] = []

    root_a = nn.Module()
    root_a.add_module("gate", nn.Linear(16, 8))
    graph_a = fx.Graph()
    x_a = graph_a.placeholder("x")
    gate_a = graph_a.call_module("gate", (x_a,))
    up_a = graph_a.call_function(F.linear, (x_a, root_a.gate.weight))
    graph_a.output(graph_a.call_function(operator.add, (gate_a, up_a)))
    cases.append(("module-weight-vs-direct", fx.GraphModule(root_a, graph_a), 2))

    root_b = nn.Module()
    root_b.add_module("gate", nn.Linear(16, 8))
    shared = torch.randn(8, 16)
    root_b.register_buffer("up_w", shared)
    graph_b = fx.Graph()
    x_b = graph_b.placeholder("x")
    gate_b = graph_b.call_module("gate", (x_b,))
    up_b = graph_b.call_function(F.linear, (x_b, graph_b.get_attr("up_w")))
    down_b = graph_b.call_function(F.linear, (x_b, shared))
    graph_b.output(graph_b.call_function(torch.cat, ((gate_b, up_b, down_b),), {"dim": -1}))
    cases.append(("get_attr-vs-direct", fx.GraphModule(root_b, graph_b), 3))

    for label, gm, sibling_count in cases:
        events = fuse_horizontal_linears(gm)
        assert [e.rule_name for e in events] == ["sibling_linear_fusion_declined"], label
        assert "distinct" in events[0].description, label
        assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules()), label
        linear_count = len(_linear_call_nodes(gm)) + sum(
            1 for n in gm.graph.nodes if n.op == "call_module" and str(n.target) == "gate"
        )
        assert linear_count == sibling_count, label


def test_horizontal_fusion_key_order_module_then_functional_then_mixed() -> None:
    # Historical keys are preserved: call_module-only groups allocate first
    # and functional-only groups second (as in slice 1), even though the
    # functional group appears first in the graph; mixed groups follow.
    torch.manual_seed(2000)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(16, 8)
            self.b = nn.Linear(16, 8)
            self.gw = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.uw = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.gate = nn.Linear(16, 8)
            self.uw2 = nn.Parameter(torch.randn(8, 16) * 0.25)

        def forward(
            self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            f = F.linear(y, self.gw) + F.linear(y, self.uw)
            m = self.a(x) + self.b(x)
            mx = self.gate(z) + F.linear(z, self.uw2)
            return f + m + mx

    gm = fx.symbolic_trace(M().eval())
    x, y, z = (torch.randn(4, 16) for _ in range(3))
    with torch.no_grad():
        ref = gm(x, y, z)

    events = fuse_horizontal_linears(gm)

    assert [e.rule_name for e in events] == ["sibling_linear_fusion"] * 3
    assert [e.rewrite_id for e in events] == [
        "horizontal_fusion:sibling_linear_fusion:0",
        "horizontal_fusion:sibling_linear_fusion:1",
        "horizontal_fusion:sibling_linear_fusion:2",
    ]
    assert "['a', 'b']" in events[0].description
    assert "fused_horizontal_linear_0" in events[0].description
    assert "fused_horizontal_linear_1" in events[1].description
    assert "fused_horizontal_linear_2" in events[2].description
    with torch.no_grad():
        actual = gm(x, y, z)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_mixed_decline_consumes_no_rewrite_key() -> None:
    # A declined mixed group (cross-spelling in_features mismatch) allocates
    # no key: the next valid mixed group still gets the following index.
    # The declined branch cannot execute (its siblings disagree on input
    # width), so this pins events/keys/graph shape, as the slice-1
    # mismatch tests do.
    torch.manual_seed(2001)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gw = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.uw = nn.Parameter(torch.randn(8, 16) * 0.25)
            self.gate2 = nn.Linear(16, 8)
            self.bad_w = nn.Parameter(torch.randn(8, 32))
            self.gate3 = nn.Linear(16, 8)
            self.uw2 = nn.Parameter(torch.randn(8, 16) * 0.25)

        def forward(
            self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            f = F.linear(x, self.gw) * F.linear(x, self.uw)
            d = self.gate2(y) + F.linear(y, self.bad_w)
            v = self.gate3(z) + F.linear(z, self.uw2)
            return f + v + d

    gm = fx.symbolic_trace(M().eval())

    events = fuse_horizontal_linears(gm)

    assert [e.rule_name for e in events] == [
        "sibling_linear_fusion",
        "sibling_linear_fusion_declined",
        "sibling_linear_fusion",
    ]
    assert events[0].rewrite_id == "horizontal_fusion:sibling_linear_fusion:0"
    assert "in_features mismatch: [16, 32]" in events[1].description
    assert events[2].rewrite_id == "horizontal_fusion:sibling_linear_fusion:1"
    assert "fused_horizontal_linear_1" in events[2].description
    # The declined siblings survive untouched; only the bad functional remains.
    assert hasattr(gm, "gate2")
    assert len(_linear_call_nodes(gm)) == 1


def test_mixed_chained_group_uses_fused_input_chunk() -> None:
    # A mixed group whose shared input is itself a fused sibling must read
    # the split chunk, not resurrect the dead original module node.
    torch.manual_seed(2002)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(16, 16)
            self.b = nn.Linear(16, 16)
            self.c = nn.Linear(16, 8)
            self.up_w = nn.Parameter(torch.randn(8, 16) * 0.25)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h1 = self.a(x)
            h2 = self.b(x)
            gate = self.c(h1)
            up = F.linear(h1, self.up_w)
            return F.silu(gate) * up + h2[:, :8]

    gm = fx.symbolic_trace(M().eval())
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm)

    assert [e.rule_name for e in events] == ["sibling_linear_fusion"] * 2
    assert [e.rewrite_id for e in events] == [
        "horizontal_fusion:sibling_linear_fusion:0",
        "horizontal_fusion:sibling_linear_fusion:1",
    ]
    assert not hasattr(gm, "a") and not hasattr(gm, "b") and not hasattr(gm, "c")
    call_targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]
    assert call_targets == ["fused_horizontal_linear_0", "fused_horizontal_linear_1"]
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_mixed_spelling_dtype_mismatch_declines() -> None:
    torch.manual_seed(2007)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(16, 8)
            self.up_w = nn.Parameter(torch.randn(8, 16).double())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.gate(x) + F.linear(x, self.up_w)

    gm = fx.symbolic_trace(M().eval())
    events = fuse_horizontal_linears(gm)

    assert [e.rule_name for e in events] == ["sibling_linear_fusion_declined"]
    assert "weight dtype mismatch" in events[0].description
    assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules())
    assert hasattr(gm, "gate")
    assert len(_linear_call_nodes(gm)) == 1


def test_mixed_spelling_skip_rewrites_disables_fusion() -> None:
    torch.manual_seed(2005)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(16, 8)
            self.up_w = nn.Parameter(torch.randn(8, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.gate(x) + F.linear(x, self.up_w)

    gm = fx.symbolic_trace(M().eval())
    events = fuse_horizontal_linears(
        gm, skip_rewrites={"horizontal_fusion:sibling_linear_fusion:0"}
    )
    assert events == []
    assert hasattr(gm, "gate")
    assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules())
    assert len(_linear_call_nodes(gm)) == 1


def test_mixed_protected_module_sibling_excluded_rest_fuse() -> None:
    # Protection is applied across spellings before grouping semantics: the
    # locked call_module head stays, the remaining call_module + F.linear
    # pair fuses as one mixed group.
    torch.manual_seed(2004)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.action_head = nn.Linear(16, 8)
            self.gate = nn.Linear(16, 8)
            self.up_w = nn.Parameter(torch.randn(8, 16) * 0.25)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.action_head(x) + self.gate(x) + F.linear(x, self.up_w)

    model = M().eval()
    gate_w = model.gate.weight.detach().clone()
    up_w = model.up_w.detach().clone()
    gm = fx.symbolic_trace(model)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("action_head",))

    assert [e.rule_name for e in events] == ["sibling_linear_fusion"]
    assert hasattr(gm, "action_head")
    assert torch.equal(
        gm.fused_horizontal_linear_0.weight.detach(), torch.cat([gate_w, up_w], dim=0)
    )
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def _direct_stack_gm(stack: Any, weights: list[torch.Tensor]) -> fx.GraphModule:
    """Three direct-tensor F.linear siblings; the first carries ``stack`` meta."""
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    protected = graph.call_function(F.linear, (x_node, weights[0]))
    protected.meta["nn_module_stack"] = stack
    others = [graph.call_function(F.linear, (x_node, w)) for w in weights[1:]]
    graph.output(
        graph.call_function(torch.cat, ((protected, *others),), {"dim": -1})
    )
    return fx.GraphModule(nn.Module(), graph)


def test_stack_only_protected_sibling_excluded_direct_tensors() -> None:
    # The protected sibling's only lock evidence is its nn_module_stack meta
    # (export spelling) -- its weight is a bare tensor with no get_attr path.
    # It is excluded while the remaining siblings fuse.
    torch.manual_seed(1410)
    weights = [torch.randn(8, 16) * 0.25 for _ in range(3)]
    stack = {
        "L__self__": ("", "__main__.M"),
        "L__self__action_head": ("action_head", "__main__.Head"),
    }
    gm = _direct_stack_gm(stack, weights)
    x = torch.randn(4, 16)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("action_head",))

    assert [e.rule_name for e in events] == ["sibling_linear_fusion"]
    assert "linear_1" in events[0].description and "linear_2" in events[0].description
    fused = gm.fused_horizontal_linear_0
    assert torch.equal(
        fused.weight.detach(), torch.cat([weights[1], weights[2]], dim=0)
    )
    # The protected sibling node itself remains in the graph, unfused.
    assert len(_linear_call_nodes(gm)) == 1
    with torch.no_grad():
        chunk = fused(x)
        expected = torch.cat(
            [F.linear(x, weights[1]), F.linear(x, weights[2])], dim=-1
        )
    assert float((chunk - expected).abs().max()) <= 1e-6


def test_stack_meta_forms_exclude_protected_sibling() -> None:
    # Every nn_module_stack spelling seen on real or hand-built graphs
    # (export dict, symbolic-trace OrderedDict, dict-with-string-value,
    # list/tuple stacks, plain string) contributes candidate names.
    forms: list[tuple[str, Any]] = [
        (
            "export dict",
            {
                "L__self__": ("", "__main__.M"),
                "L__self__action_head": ("action_head", "__main__.Head"),
            },
        ),
        (
            "trace OrderedDict",
            OrderedDict([("action_head", ("action_head", nn.Module))]),
        ),
        ("dict string value", {"action_head": "action_head"}),
        ("list of tuples", [("action_head", nn.Module)]),
        ("list of strings", ["action_head"]),
        ("tuple stack", (("action_head", nn.Module),)),
        ("plain string", "action_head"),
    ]
    for idx, (label, stack) in enumerate(forms):
        torch.manual_seed(1500 + idx)
        weights = [torch.randn(8, 16) * 0.25 for _ in range(3)]
        gm = _direct_stack_gm(stack, weights)

        events = fuse_horizontal_linears(gm, protected_module_patterns=("action_head",))

        assert [e.rule_name for e in events] == ["sibling_linear_fusion"], label
        assert torch.equal(
            gm.fused_horizontal_linear_0.weight.detach(),
            torch.cat([weights[1], weights[2]], dim=0),
        ), label
        assert len(_linear_call_nodes(gm)) == 1, label


def test_unprotected_stack_meta_sibling_still_fuses() -> None:
    # Stack meta on an unprotected module is not a lock: the sibling fuses.
    # The class element of the stack value is not a candidate, so even a
    # bare "head" pattern (matching the class name ``Head``) does not lock a
    # module whose path is gate_proj.
    for patterns in [("action_head",), ("head",)]:
        torch.manual_seed(1510)
        weights = [torch.randn(8, 16) * 0.25 for _ in range(3)]
        stack = {"L__self__gate_proj": ("gate_proj", "__main__.Head")}
        gm = _direct_stack_gm(stack, weights)

        events = fuse_horizontal_linears(gm, protected_module_patterns=patterns)

        assert [e.rule_name for e in events] == ["sibling_linear_fusion"], patterns
        assert torch.equal(
            gm.fused_horizontal_linear_0.weight.detach(),
            torch.cat(weights, dim=0),
        ), patterns


def test_stack_only_protected_decline_when_fewer_than_two_remain() -> None:
    torch.manual_seed(1511)
    weights = [torch.randn(8, 16) * 0.25, torch.randn(8, 16) * 0.25]
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    protected = graph.call_function(F.linear, (x_node, weights[0]))
    protected.meta["nn_module_stack"] = {
        "L__self__action_head": ("action_head", "__main__.Head")
    }
    other = graph.call_function(F.linear, (x_node, weights[1]))
    graph.output(graph.call_function(operator.add, (protected, other)))
    gm = fx.GraphModule(nn.Module(), graph)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("action_head",))

    assert [e.rule_name for e in events] == ["sibling_linear_fusion_declined"]
    assert "protected" in events[0].description
    assert not any("fused_horizontal_linear" in name for name, _ in gm.named_modules())
    assert len(_linear_call_nodes(gm)) == 2


def test_stack_only_protected_call_module_sibling_excluded() -> None:
    # Stack protection applies to the call_module spelling too: a module
    # whose target name is unprotected but whose stack meta names the locked
    # module is excluded, and the remaining mixed pair fuses.
    torch.manual_seed(1512)
    root = nn.Module()
    root.add_module("gate", nn.Linear(16, 8))
    root.add_module("up", nn.Linear(16, 8))
    up_w = root.up.weight.detach().clone()
    w3 = torch.randn(8, 16) * 0.25
    root.register_buffer("w3", w3)
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    gate = graph.call_module("gate", (x_node,))
    gate.meta["nn_module_stack"] = {
        "L__self__action_head": ("action_head", "__main__.Head")
    }
    up = graph.call_module("up", (x_node,))
    func = graph.call_function(F.linear, (x_node, graph.get_attr("w3")))
    graph.output(graph.call_function(torch.cat, ((gate, up, func),), {"dim": -1}))
    gm = fx.GraphModule(root, graph)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("action_head",))

    assert [e.rule_name for e in events] == ["sibling_linear_fusion"]
    assert hasattr(gm, "gate")
    assert torch.equal(
        gm.fused_horizontal_linear_0.weight.detach(), torch.cat([up_w, w3], dim=0)
    )
    with torch.no_grad():
        actual = gm(x)
    assert float((actual - ref).abs().max()) <= 1e-6
    assert torch.allclose(ref, actual, atol=1e-6, rtol=1e-5)


def test_mixed_module_descriptor_bad_weight_or_bias_declines() -> None:
    # A call_module sibling whose module tensors are unusable (cleared
    # weight, meta weight, non-tensor bias) declines the mixed group with
    # the reason recorded instead of raising out of the pass.

    def make_gm(mutate: Any) -> fx.GraphModule:
        root = nn.Module()
        gate = nn.Linear(16, 8)
        mutate(gate)
        root.add_module("gate", gate)
        graph = fx.Graph()
        x_node = graph.placeholder("x")
        g = graph.call_module("gate", (x_node,))
        u = graph.call_function(F.linear, (x_node, torch.randn(8, 16)))
        graph.output(graph.call_function(operator.add, (g, u)))
        return fx.GraphModule(root, graph)

    cases: list[tuple[str, Any, str]] = [
        (
            "weight cleared",
            lambda gate: vars(gate)["_parameters"].__setitem__("weight", None),
            "module weight is not a tensor",
        ),
        (
            "meta weight",
            lambda gate: setattr(
                gate, "weight", nn.Parameter(torch.empty(8, 16, device="meta"))
            ),
            "meta tensor",
        ),
        (
            "bias not a tensor",
            lambda gate: gate.__dict__.__setitem__("bias", 3),
            "module bias is not a tensor",
        ),
    ]
    for label, mutate, reason in cases:
        gm = make_gm(mutate)
        events = fuse_horizontal_linears(gm)
        assert [e.rule_name for e in events] == ["sibling_linear_fusion_declined"], label
        assert reason in events[0].description, (label, events[0].description)
        assert not any(
            "fused_horizontal_linear" in name for name, _ in gm.named_modules()
        ), label


def test_validate_sibling_group_device_mismatch_declines() -> None:
    # The device axis of cross-sibling validation. The parse layer rejects
    # meta weights before fusion, so the validator's own device contract is
    # exercised with parsed descriptors directly: a group whose weights
    # live on different devices must decline (a fused GEMM cannot read
    # both), while a same-device pair validates clean.
    cpu_weight = torch.randn(8, 16)
    meta_weight = torch.empty(8, 16, device="meta")
    parsed_mixed = [
        {"weight": cpu_weight, "weight_key": ("tensor", id(cpu_weight)), "bias": None},
        {"weight": meta_weight, "weight_key": ("tensor", id(meta_weight)), "bias": None},
    ]
    assert _validate_sibling_group(parsed_mixed) == (
        "weight device mismatch: ['cpu', 'meta']"
    )

    other_cpu = torch.randn(8, 16)
    parsed_same = [
        {"weight": cpu_weight, "weight_key": ("tensor", id(cpu_weight)), "bias": None},
        {"weight": other_cpu, "weight_key": ("tensor", id(other_cpu)), "bias": None},
    ]
    assert _validate_sibling_group(parsed_same) is None


def test_mixed_module_bias_problem_declines() -> None:
    # A call_module sibling whose bias tensor is unusable (here: wrong
    # length for its weight) declines the mixed group through the module
    # descriptor's bias-problem branch, with the reason recorded and the
    # graph left structurally unchanged.
    torch.manual_seed(1327)
    root = nn.Module()
    gate = nn.Linear(16, 8)
    gate.bias = nn.Parameter(torch.randn(7))
    root.add_module("gate", gate)
    graph = fx.Graph()
    x_node = graph.placeholder("x")
    gate_node = graph.call_module("gate", (x_node,))
    up_node = graph.call_function(F.linear, (x_node, torch.randn(8, 16)))
    graph.output(graph.call_function(operator.add, (gate_node, up_node)))
    gm = fx.GraphModule(root, graph)

    events = fuse_horizontal_linears(gm)

    assert [e.rule_name for e in events] == ["sibling_linear_fusion_declined"]
    assert "bias shape mismatch: bias shape (7,) vs weight out_features 8" in (
        events[0].description
    )
    assert not any(
        "fused_horizontal_linear" in name for name, _ in gm.named_modules()
    )
    assert hasattr(gm, "gate")
    targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]
    assert targets == ["gate"]


def test_mixed_protected_sibling_declines_when_fewer_than_two_remain() -> None:
    # Mixed group (one protected call_module sibling + one functional
    # sibling): protection leaves a single fuseable sibling, so the group
    # is categorized mixed and declines with the protected reason recorded
    # instead of fusing a lone sibling or silently skipping.
    torch.manual_seed(1327)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(16, 8)
            self.up_w = nn.Parameter(torch.randn(8, 16) * 0.25)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.gate(x) + F.linear(x, self.up_w)

    model = M().eval()
    gm = fx.symbolic_trace(model)
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = gm(x)

    events = fuse_horizontal_linears(gm, protected_module_patterns=("gate",))

    assert [e.rule_name for e in events] == ["sibling_linear_fusion_declined"]
    assert "2 linear sibling(s)" in events[0].description
    assert "protected sibling(s) excluded by protected_module_patterns" in (
        events[0].description
    )
    assert not any(
        "fused_horizontal_linear" in name for name, _ in gm.named_modules()
    )
    assert hasattr(gm, "gate")
    with torch.no_grad():
        assert torch.equal(ref, gm(x))


def test_fuse_horizontal_linears_deduplicates_repeated_module_calls() -> None:
    torch.manual_seed(1328)

    class _RepeatedSibling(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(8, 8)
            self.g = nn.Linear(8, 8)
            self.b = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a(x) * torch.sigmoid(self.g(x)) + self.b(x) * torch.sigmoid(self.g(x))

    gm = fx.symbolic_trace(_RepeatedSibling().eval())
    x = torch.randn(2, 8)
    with torch.no_grad():
        ref = gm(x)
    events = fuse_horizontal_linears(gm)
    assert [e.rule_name for e in events] == ["sibling_linear_fusion"]
    fused = dict(gm.named_modules())["fused_horizontal_linear_0"]
    assert fused.out_features == 24
    with torch.no_grad():
        torch.testing.assert_close(gm(x), ref)

    # When only one unique Linear is called twice on the same input, deduplicate without fusing.
    class _SingleRepeated(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.g = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.g(x) + torch.relu(self.g(x))

    gm_single = fx.symbolic_trace(_SingleRepeated().eval())
    with torch.no_grad():
        ref_single = gm_single(x)
    assert fuse_horizontal_linears(gm_single) == []
    assert sum(1 for n in gm_single.graph.nodes if n.op == "call_module") == 1
    with torch.no_grad():
        torch.testing.assert_close(gm_single(x), ref_single)


def test_vectorize_sinusoidal_pe_and_guards() -> None:
    """MKT-1715 (#551): vectorize sinusoidal PE into batched phase-shifted sin."""
    from types import SimpleNamespace
    from markat.passes.fusion import vectorize_sinusoidal_pe

    torch.manual_seed(1715)

    class _IPE(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                (torch.sin(x), torch.cos(x), torch.sin(2.0 * x), torch.cos(2.0 * x)),
                dim=-1,
            )

    gm = fx.symbolic_trace(_IPE())
    x = torch.randn(4, 3)
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (4, 3)
            n.meta["markat_dtype"] = torch.float32
    ref = gm(x)
    events = vectorize_sinusoidal_pe(gm)
    assert [e.rule_name for e in events] == ["vectorize_sinusoidal_pe"]
    assert sum(1 for n in gm.graph.nodes if n.target is torch.sin) == 1
    assert not any(n.target in (torch.cos, torch.cat) for n in gm.graph.nodes)
    out = gm(x)
    assert torch.max(torch.abs(out - ref)).item() <= 1e-6
    sqnr = 10.0 * torch.log10(ref.pow(2).sum() / (ref - out).pow(2).sum().clamp_min(1e-20))
    assert sqnr.item() > 110.0

    # Method spelling + explicit positive last dim + tensor_meta + buffer collision.
    class _MethodPE(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat((x.sin(), (x * 2.0).cos(), (3.0 * x).sin()), dim=1)

    gm_m = fx.symbolic_trace(_MethodPE())
    gm_m.register_buffer("_pe_freqs_0", torch.zeros(1))
    gm_m.register_buffer("_pe_phases_0", torch.zeros(1))
    for n in gm_m.graph.nodes:
        if n.op == "placeholder":
            n.meta["tensor_meta"] = SimpleNamespace(shape=(4, 3), dtype=torch.float32)
    ref_m = gm_m(x)
    assert [e.rule_name for e in vectorize_sinusoidal_pe(gm_m)] == ["vectorize_sinusoidal_pe"]
    assert hasattr(gm_m, "_pe_freqs_1") and hasattr(gm_m, "_pe_phases_2")
    assert torch.max(torch.abs(gm_m(x) - ref_m)).item() <= 1e-6

    # skip_rewrites & decline guards.
    gm_skip = fx.symbolic_trace(_IPE())
    for n in gm_skip.graph.nodes:
        if n.op == "placeholder":
            n.meta["val"] = torch.zeros(4, 3)
    assert (
        vectorize_sinusoidal_pe(
            gm_skip, skip_rewrites={"horizontal_fusion:vectorize_sinusoidal_pe:0"}
        )
        == []
    )

    # Non-last dim, missing metadata, int dtype, non-finite scale, mismatched base, multi-user.
    class _NonLastDim(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat((torch.sin(x), torch.cos(x)), dim=0)

    gm_d0 = fx.symbolic_trace(_NonLastDim())
    assert vectorize_sinusoidal_pe(gm_d0) == []
    for n in gm_d0.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (4, 3)
            n.meta["markat_dtype"] = torch.float32
    assert vectorize_sinusoidal_pe(gm_d0) == []

    gm_int = fx.symbolic_trace(_IPE())
    for n in gm_int.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (4, 3)
            n.meta["markat_dtype"] = torch.int64
    assert vectorize_sinusoidal_pe(gm_int) == []

    class _InfScale(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat((torch.sin(x), torch.cos(float("inf") * x)), dim=-1)

    gm_inf = fx.symbolic_trace(_InfScale())
    for n in gm_inf.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (4, 3)
            n.meta["markat_dtype"] = torch.float32
    assert vectorize_sinusoidal_pe(gm_inf) == []

    class _TwoInputs(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.cat((torch.sin(x), torch.cos(y)), dim=-1)

    gm_two = fx.symbolic_trace(_TwoInputs())
    for n in gm_two.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (4, 3)
            n.meta["markat_dtype"] = torch.float32
    assert vectorize_sinusoidal_pe(gm_two) == []

    class _MultiUser(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = torch.sin(x)
            return torch.cat((s, torch.cos(x)), dim=-1) + s.sum()

    gm_mu = fx.symbolic_trace(_MultiUser())
    for n in gm_mu.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (4, 3)
            n.meta["markat_dtype"] = torch.float32
    assert vectorize_sinusoidal_pe(gm_mu) == []

    # 1-term cat, non-trig cat, and positional dim arg.
    class _OtherCat(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.cat((torch.sin(x),), dim=-1)
            b = torch.cat((torch.sin(x), torch.relu(x)), dim=-1)
            c = torch.cat((torch.sin(x), torch.cos(x)), 0)
            return a.sum() + b.sum() + c.sum()

    gm_oc = fx.symbolic_trace(_OtherCat())
    for n in gm_oc.graph.nodes:
        if n.op == "placeholder":
            n.meta["markat_shape"] = (4, 3)
            n.meta["markat_dtype"] = torch.float32
    assert vectorize_sinusoidal_pe(gm_oc) == []


def test_horizontal_linear_fusion_mixed_bias_avoids_parameter_bloat() -> None:
    """MKT-1713 (#549): mixed-bias sibling groups partition same-bias 2+ subgroups."""
    torch.manual_seed(1713)

    # 1. 3 bias-free + 1 biased (RWKV6-like): fuses 3 bias-free siblings without bias bloat.
    class _ThreeNoBiasOneBias(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.r = nn.Linear(16, 16, bias=False)
            self.k = nn.Linear(16, 16, bias=False)
            self.v = nn.Linear(16, 16, bias=False)
            self.w = nn.Linear(16, 16, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.r(x) + self.k(x) + self.v(x) + self.w(x)

    gm1 = fx.symbolic_trace(_ThreeNoBiasOneBias().eval())
    x = torch.randn(2, 16)
    params_before_1 = sum(p.numel() for p in gm1.parameters())
    with torch.no_grad():
        ref1 = gm1(x)
    events1 = fuse_horizontal_linears(gm1)
    assert [e.rule_name for e in events1] == ["sibling_linear_fusion"]
    assert sum(p.numel() for p in gm1.parameters()) == params_before_1
    assert gm1.fused_horizontal_linear_0.bias is None
    assert gm1.fused_horizontal_linear_0.out_features == 48
    assert hasattr(gm1, "w")
    with torch.no_grad():
        torch.testing.assert_close(gm1(x), ref1)

    # 2. Functional F.linear with 2 biased + 2 bias-free -> 2 clean subgroups, 0 param bloat.
    class _FuncTwoAndTwo(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.randn(8, 16))
            self.b0 = nn.Parameter(torch.randn(8))
            self.w1 = nn.Parameter(torch.randn(8, 16))
            self.b1 = nn.Parameter(torch.randn(8))
            self.w2 = nn.Parameter(torch.randn(8, 16))
            self.w3 = nn.Parameter(torch.randn(8, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (
                F.linear(x, self.w0, self.b0)
                + F.linear(x, self.w1, self.b1)
                + F.linear(x, self.w2, None)
                + F.linear(x, self.w3, None)
            )

    gm2 = fx.symbolic_trace(_FuncTwoAndTwo().eval())
    params_before_2 = sum(p.numel() for p in gm2.parameters())
    with torch.no_grad():
        ref2 = gm2(x)
    events2 = fuse_horizontal_linears(gm2)
    assert [e.rule_name for e in events2] == ["sibling_linear_fusion", "sibling_linear_fusion"]
    assert sum(p.numel() for p in gm2.parameters()) == params_before_2
    assert gm2.fused_horizontal_linear_0.bias is not None
    assert gm2.fused_horizontal_linear_1.bias is None
    with torch.no_grad():
        torch.testing.assert_close(gm2(x), ref2)

    # 3. Mixed spelling (call_module + F.linear) with 2 biased + 1 bias-free.
    class _MixedTwoBiasedOneUnbiased(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m0 = nn.Linear(16, 8, bias=True)
            self.w1 = nn.Parameter(torch.randn(8, 16))
            self.b1 = nn.Parameter(torch.randn(8))
            self.m2 = nn.Linear(16, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.m0(x) + F.linear(x, self.w1, self.b1) + self.m2(x)

    gm3 = fx.symbolic_trace(_MixedTwoBiasedOneUnbiased().eval())
    params_before_3 = sum(p.numel() for p in gm3.parameters())
    with torch.no_grad():
        ref3 = gm3(x)
    events3 = fuse_horizontal_linears(gm3)
    assert [e.rule_name for e in events3] == ["sibling_linear_fusion"]
    assert sum(p.numel() for p in gm3.parameters()) == params_before_3
    assert gm3.fused_horizontal_linear_0.out_features == 16
    assert hasattr(gm3, "m2")
    with torch.no_grad():
        torch.testing.assert_close(gm3(x), ref3)
