"""Tests for constant folding and Conv/Linear + BatchNorm / LayerNorm affine folding."""

from __future__ import annotations

import operator

import torch
import torch.fx as fx
import torch.nn as nn

from markat.passes.folding import fold_affine_norms, fold_constants


def test_fold_constants_covers_function_method_module_and_scalar() -> None:
    torch.manual_seed(110)
    root = nn.Module()
    root.register_buffer("a", torch.randn(8, 8))
    root.register_buffer("b", torch.randn(8, 8))
    root.add_module("proj", nn.Linear(8, 8))

    graph = fx.Graph()
    x = graph.placeholder("x")
    a = graph.get_attr("a")
    b = graph.get_attr("b")
    add = graph.call_function(operator.add, (a, b))
    transposed = graph.call_method("t", (add,))
    proj = graph.call_module("proj", (transposed,))
    count = graph.call_method("numel", (proj,))
    rand = graph.call_function(torch.randn, (4,))
    rand_sum = graph.call_method("sum", (rand,))
    add1 = graph.call_function(operator.add, (x, proj))
    add2 = graph.call_function(operator.add, (add1, count))
    output = graph.call_function(operator.add, (add2, rand_sum))
    graph.output(output)
    gm = fx.GraphModule(root, graph)
    gm.register_buffer("_folded_const_0", torch.zeros(1))

    events = fold_constants(gm)
    assert [event.rule_name for event in events] == ["compile_time_const_eval"]
    buffer_names = [name for name, _ in gm.named_buffers()]
    assert any(name.startswith("_folded_const_1") for name in buffer_names)
    # The impure random node survives.
    assert any(
        node.op == "call_function" and node.target is torch.randn for node in gm.graph.nodes
    )
    with torch.no_grad():
        out = gm(torch.randn(8, 8))
    assert out.shape == (8, 8)


def test_fold_constants_ignores_unresolvable_and_placeholder_nodes() -> None:
    root = nn.Module()
    root.register_buffer("a", torch.randn(4, 4))
    graph = fx.Graph()
    x = graph.placeholder("x")
    dead = graph.call_function(operator.add, (graph.get_attr("a"), graph.get_attr("a")))
    live = graph.call_function(operator.add, (x, x))
    graph.output((dead, live))
    gm = fx.GraphModule(root, graph)
    delattr(gm, "a")  # force attribute resolution failure inside the folder

    assert fold_constants(gm) == []


def test_fold_conv_bn_variants() -> None:
    for conv, shape in (
        (nn.Conv1d(4, 8, 3, padding=1), (2, 4, 16)),
        (nn.Conv3d(4, 8, 3, padding=1), (2, 4, 4, 4, 4)),
    ):
        model = nn.Sequential(conv, nn.BatchNorm1d(8) if isinstance(conv, nn.Conv1d) else nn.BatchNorm3d(8)).eval()
        gm = fx.symbolic_trace(model)
        x = torch.randn(*shape)
        with torch.no_grad():
            ref = gm(x)
        events = fold_affine_norms(gm)
        assert any(event.rule_name == "conv_bn_fusion" for event in events)
        assert not any(isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm3d)) for mod in gm.modules())
        with torch.no_grad():
            assert torch.allclose(ref, gm(x), atol=1e-5)


def test_fold_linear_bn() -> None:
    torch.manual_seed(111)

    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8)
            self.bn = nn.BatchNorm1d(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.fc(x))

    model = M().eval()
    gm = fx.symbolic_trace(model)
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = gm(x)
    events = fold_affine_norms(gm)
    assert any(event.rule_name == "linear_bn_fusion" for event in events)
    assert not any(isinstance(mod, nn.BatchNorm1d) for mod in gm.modules())
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-5)


def test_layernorm_absorption_without_linear_bias() -> None:
    changes_bias = False
    for bias in (True, False):
        torch.manual_seed(112)

        class M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ln = nn.LayerNorm(16)
                self.fc = nn.Linear(16, 8, bias=bias)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(self.ln(x))

        model = M().eval()
        gm = fx.symbolic_trace(model)
        x = torch.randn(4, 16)
        with torch.no_grad():
            ref = gm(x)
        events = fold_affine_norms(gm)
        assert any(event.rule_name == "layernorm_affine_absorption" for event in events)
        assert gm.ln.elementwise_affine is False
        assert gm.fc.bias is not None
        with torch.no_grad():
            assert torch.allclose(ref, gm(x), atol=1e-5)
        changes_bias = not bias
    assert changes_bias


def test_fold_affine_norms_skips_ineligible_layernorms_and_bns() -> None:
    class MultipleConsumers(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(8)
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln(x)
            return self.fc(h) + h

    class MultiDimNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm((2, 8))
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    class NonAffine(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(8, elementwise_affine=False)
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    class ReLUPlusBN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.bn = nn.BatchNorm2d(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(torch.relu(self.conv(x)))

    class SharedConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.bn = nn.BatchNorm2d(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.conv(x)
            return self.bn(y) + y

    cases = [
        (MultipleConsumers(), (4, 8)),
        (MultiDimNorm(), (4, 2, 8)),
        (NonAffine(), (4, 8)),
        (ReLUPlusBN(), (2, 4, 8, 8)),
        (SharedConv(), (2, 4, 8, 8)),
    ]
    for model, shape in cases:
        gm = fx.symbolic_trace(model.eval())
        events = fold_affine_norms(gm)
        assert not any(
            event.rule_name in ("layernorm_affine_absorption", "conv_bn_fusion", "linear_bn_fusion")
            for event in events
        )
