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


def test_fold_constants_ignores_non_executable_node_kinds() -> None:
    """FX emits only call/placeholder/get_attr/output nodes; anything else is skipped.

    The dispatch is defensive: a foreign graph shape must fall through without
    evaluating anything or raising.
    """

    class _ForeignNode:
        op = "foreign"
        target = object()
        args: tuple[object, ...] = ()
        kwargs: dict[str, object] = {}
        all_input_nodes: list[object] = []

    class _ForeignGraph:
        nodes = [_ForeignNode()]

    class _ForeignModule:
        graph = _ForeignGraph()

        def named_modules(self):
            return iter([("", self)])

    assert fold_constants(_ForeignModule()) == []  # type: ignore[arg-type]


def test_fold_constants_skips_nodes_that_raise_during_evaluation() -> None:
    """A pure node whose evaluation is invalid is left in place, not fatal."""
    root = nn.Module()
    root.register_buffer("a", torch.randn(4, 4))
    graph = fx.Graph()
    a = graph.get_attr("a")
    # 16 elements cannot be reshaped to 3x3.
    bad = graph.call_function(torch.reshape, (a, (3, 3)))
    graph.output(bad)
    gm = fx.GraphModule(root, graph)

    assert fold_constants(gm) == []
    assert any(
        node.op == "call_function" and node.target is torch.reshape
        for node in gm.graph.nodes
    )


def test_fold_transposed_conv_bn_refuses_mixed_device_affine() -> None:
    """A meta-device affine cannot be folded into a materialised CPU weight."""
    torch.manual_seed(115)
    conv = nn.ConvTranspose2d(4, 8, 3, padding=1)
    bn = nn.BatchNorm2d(8)
    bn.weight = nn.Parameter(torch.empty(8, device="meta"))
    bn.bias = nn.Parameter(torch.empty(8, device="meta"))
    model = nn.Sequential(conv, bn).eval()
    gm = fx.symbolic_trace(model)

    # The BatchNorm still owns CPU running statistics, so it is not entirely a
    # meta module; only its affine parameters disagree with the conv weight.
    assert any(t.is_meta for t in bn.parameters())
    assert any(t.device.type == "cpu" for t in bn.buffers())
    assert fold_affine_norms(gm) == []
    assert isinstance(gm.get_submodule("0"), nn.ConvTranspose2d)
    assert isinstance(gm.get_submodule("1"), nn.BatchNorm2d)


def test_fold_norms_skips_batchnorm_calls_without_a_node_input() -> None:
    """A BatchNorm invocation with no tensor node operand is not foldable."""
    root = nn.Module()
    root.add_module("bn", nn.BatchNorm2d(4).eval())
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.call_module("bn", ())
    graph.output(x)
    gm = fx.GraphModule(root, graph)

    assert fold_affine_norms(gm) == []
    assert isinstance(gm.get_submodule("bn"), nn.BatchNorm2d)


def test_fold_affine_norms_handles_exported_aten_linear_conv_bn_and_layernorm() -> None:
    """Exported ATen linear/conv+batch_norm and layer_norm+linear fold cleanly."""
    from markat.frontend.ingest import ingest_model
    from markat.frontend.metadata import propagate_metadata

    class _ExportedNorms(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 16, bias=False)
            self.bn1 = nn.BatchNorm1d(16)
            self.ln = nn.LayerNorm(16, eps=1e-6)
            self.head_a = nn.Linear(16, 4)
            self.head_b = nn.Linear(16, 6, bias=False)
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(8)

        def forward(self, x: torch.Tensor, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.ln(self.bn1(self.lin(x)))
            return self.head_a(h), self.head_b(h), self.bn2(self.conv(img))

    torch.manual_seed(199)
    model = _ExportedNorms().eval()
    # Non-trivial BN stats so folding math is meaningfully exercised.
    with torch.no_grad():
        model.bn1.running_mean.normal_()
        model.bn1.running_var.uniform_(0.5, 2.0)
        model.bn1.weight.uniform_(0.5, 1.5)
        model.bn1.bias.normal_()
        model.bn2.running_mean.normal_()
        model.bn2.running_var.uniform_(0.5, 2.0)
        model.ln.weight.uniform_(0.5, 1.5)
        model.ln.bias.normal_()

    orig_lin_w = model.lin.weight.detach().clone()
    orig_conv_w = model.conv.weight.detach().clone()

    x = torch.randn(4, 8)
    img = torch.randn(2, 3, 6, 6)
    gm = ingest_model(model, (x, img), frontend="export")
    propagate_metadata(gm, (x, img))

    events = fold_affine_norms(gm)
    rules = {e.rule_name for e in events}
    assert {"linear_bn_fusion", "conv_bn_fusion", "layernorm_affine_absorption"} <= rules

    # Both BatchNorm calls are eliminated and the LayerNorm lost its affine weights.
    bn_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.aten.batch_norm.default
    ]
    assert bn_nodes == []
    ln_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.aten.layer_norm.default
    ]
    assert len(ln_nodes) == 1
    assert ln_nodes[0].args[2] is None and ln_nodes[0].args[3] is None

    # Original caller-owned storage was NOT mutated.
    assert torch.equal(model.lin.weight, orig_lin_w)
    assert torch.equal(model.conv.weight, orig_conv_w)

    with torch.no_grad():
        exp_a, exp_b, exp_c = model(x, img)
        got_a, got_b, got_c = gm(x, img)
        assert torch.allclose(exp_a, got_a, atol=1e-5)
        assert torch.allclose(exp_b, got_b, atol=1e-5)
        assert torch.allclose(exp_c, got_c, atol=1e-5)


def test_fold_functional_norms_handles_f_batch_norm_and_guards_training_or_3d() -> None:
    """F.batch_norm folds when eval+2D, and refuses training=True or 3D linear inputs."""
    import torch.nn.functional as F

    from markat.frontend.metadata import propagate_metadata

    class _FuncLinearBN(nn.Module):
        def __init__(self, training_bn: bool) -> None:
            super().__init__()
            self.training_bn = training_bn
            self.register_buffer("w", torch.randn(8, 4))
            self.register_buffer("rm", torch.randn(8))
            self.register_buffer("rv", torch.rand(8) + 0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = F.linear(x, self.w)
            return F.batch_norm(y, self.rm, self.rv, training=self.training_bn, eps=1e-5)

    torch.manual_seed(200)
    x2d = torch.randn(3, 4)
    eval_mod = _FuncLinearBN(training_bn=False).eval()
    gm_eval = fx.symbolic_trace(eval_mod)
    propagate_metadata(gm_eval, (x2d,))
    events = fold_affine_norms(gm_eval)
    assert [e.rule_name for e in events] == ["linear_bn_fusion"]
    with torch.no_grad():
        assert torch.allclose(eval_mod(x2d), gm_eval(x2d), atol=1e-5)

    # training=True must NOT be folded.
    gm_train = fx.symbolic_trace(_FuncLinearBN(training_bn=True).eval())
    propagate_metadata(gm_train, (x2d,))
    assert fold_affine_norms(gm_train) == []

    # 3D output from Linear + BatchNorm1d must NOT be folded.
    gm_3d = fx.symbolic_trace(_FuncLinearBN(training_bn=False).eval())
    propagate_metadata(gm_3d, (torch.randn(2, 8, 4),))
    assert fold_affine_norms(gm_3d) == []

