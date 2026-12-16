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


def test_fold_functional_conv1d_conv2d_conv3d_batch_norm_variants() -> None:
    """F.conv1d/2d/3d + eval-mode F.batch_norm folds for every conv dimensionality.

    Exercises kwarg-bias conv spellings, bias-free convs, affine-free BatchNorm
    (scale-only), and per-conv eps variants.
    """
    import torch.nn.functional as F

    from markat.frontend.metadata import propagate_metadata

    class _FuncConvBanks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("c1w", torch.randn(6, 4, 3))
            self.register_buffer("c1b", torch.randn(6))
            self.register_buffer("rm1", torch.randn(6))
            self.register_buffer("rv1", torch.rand(6) + 0.5)
            self.register_buffer("c2w", torch.randn(8, 3, 3, 3))
            self.register_buffer("g2", torch.rand(8) + 0.5)
            self.register_buffer("rm2", torch.randn(8))
            self.register_buffer("rv2", torch.rand(8) + 0.5)
            self.register_buffer("c3w", torch.randn(5, 7, 3, 3, 3))
            self.register_buffer("c3b", torch.randn(5))
            self.register_buffer("rm3", torch.randn(5))
            self.register_buffer("rv3", torch.rand(5) + 0.5)

        def forward(self, a: torch.Tensor, img: torch.Tensor, vol: torch.Tensor):
            # Kwarg bias + kwarg eps variant.
            y1 = F.conv1d(a, self.c1w, bias=self.c1b, padding=1)
            y1 = F.batch_norm(y1, self.rm1, self.rv1, training=False, eps=1e-3)
            # Positional None bias + scale-only (no-shift) BatchNorm variant.
            y2 = F.conv2d(img, self.c2w, None, padding=1)
            y2 = F.batch_norm(
                y2, self.rm2, self.rv2, weight=self.g2, bias=None, training=False, eps=1e-5
            )
            y3 = F.conv3d(vol, self.c3w, bias=self.c3b, padding=1)
            y3 = F.batch_norm(y3, self.rm3, self.rv3, training=False, eps=1e-4)
            return y1, y2, y3

    torch.manual_seed(201)
    model = _FuncConvBanks()
    a = torch.randn(2, 4, 9)
    img = torch.randn(2, 3, 7, 7)
    vol = torch.randn(2, 7, 5, 5, 5)
    orig_c1w = model.c1w.detach().clone()
    orig_c3w = model.c3w.detach().clone()

    gm = fx.symbolic_trace(model)
    propagate_metadata(gm, (a, img, vol))
    events = fold_affine_norms(gm)
    assert [e.rule_name for e in events] == [
        "conv_bn_fusion",
        "conv_bn_fusion",
        "conv_bn_fusion",
    ]

    bn_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is F.batch_norm
    ]
    assert bn_nodes == []

    # Caller-owned storage was not mutated.
    assert torch.equal(model.c1w, orig_c1w)
    assert torch.equal(model.c3w, orig_c3w)

    with torch.no_grad():
        exp = model(a, img, vol)
        got = gm(a, img, vol)
    for e, g in zip(exp, got):
        assert torch.allclose(e, g, atol=1e-4)


def test_fold_functional_linear_batch_norm_with_kwarg_bias() -> None:
    """F.linear with kwarg bias + eval F.batch_norm folds into fresh fused buffers."""
    import torch.nn.functional as F

    from markat.frontend.metadata import propagate_metadata

    class _FuncLinearBNKwarg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w", torch.randn(8, 4))
            self.register_buffer("b", torch.randn(8))
            self.register_buffer("rm", torch.randn(8))
            self.register_buffer("rv", torch.rand(8) + 0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = F.linear(x, self.w, bias=self.b)
            return F.batch_norm(y, self.rm, self.rv, training=False, eps=1e-4)

    torch.manual_seed(202)
    x = torch.randn(3, 4)
    model = _FuncLinearBNKwarg()
    orig_w = model.w.detach().clone()

    gm = fx.symbolic_trace(model)
    propagate_metadata(gm, (x,))
    events = fold_affine_norms(gm)
    assert [e.rule_name for e in events] == ["linear_bn_fusion"]

    bn_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is F.batch_norm
    ]
    assert bn_nodes == []
    assert torch.equal(model.w, orig_w)

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)


def test_fold_functional_layernorm_linear_absorbs_kwarg_affine() -> None:
    """F.layer_norm kwargs affine is absorbed into kwarg-bias and bias-free Linears."""
    import torch.nn.functional as F

    class _FuncLNKwargs(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("ln_w", torch.randn(16))
            self.register_buffer("ln_b", torch.randn(16))
            self.register_buffer("h1w", torch.randn(4, 16))
            self.register_buffer("h1b", torch.randn(4))
            self.register_buffer("h2w", torch.randn(6, 16))

        def forward(self, x: torch.Tensor):
            n = F.layer_norm(x, (16,), weight=self.ln_w, bias=self.ln_b)
            return F.linear(n, self.h1w, bias=self.h1b), F.linear(n, self.h2w)

    torch.manual_seed(203)
    x = torch.randn(2, 16)
    model = _FuncLNKwargs()

    gm = fx.symbolic_trace(model)
    events = fold_affine_norms(gm)
    assert [e.rule_name for e in events] == ["layernorm_affine_absorption"]

    ln_node = next(n for n in gm.graph.nodes if n.target is F.layer_norm)
    # Affine args were neutralised and the kwargs spelling was cleaned up.
    assert ln_node.args[2] is None and ln_node.args[3] is None
    assert "weight" not in ln_node.kwargs and "bias" not in ln_node.kwargs

    with torch.no_grad():
        exp = model(x)
        got = gm(x)
    for e, g in zip(exp, got):
        assert torch.allclose(e, g, atol=1e-5)


def test_fold_functional_norms_guards_malformed_batch_norm_nodes() -> None:
    """Malformed BatchNorm call shapes are refused without raising or folding."""
    import torch.nn.functional as F

    aten_bn = torch.ops.aten.batch_norm.default

    g = fx.Graph()
    x = g.placeholder("x")
    rm = g.get_attr("rm")
    rv = g.get_attr("rv")

    # ATen batch_norm with too few positional args (no eps): refused.
    g.call_function(aten_bn, args=(x, None, None, rm, rv, False))
    # F.batch_norm with too few positional args: refused.
    g.call_function(F.batch_norm, args=(x, rm))
    # Non-numeric eps: refused.
    g.call_function(aten_bn, args=(x, None, None, rm, rv, False, None, None))
    # Running stats resolved from a placeholder (non-static): refused.
    g.call_function(aten_bn, args=(x, None, None, x, rv, False, None, 1e-5))
    # BN weight resolved from a placeholder (non-static): refused.
    g.call_function(aten_bn, args=(x, x, None, rm, rv, False, None, 1e-5))
    # Producer is not a functional conv/linear: refused.
    y = g.call_function(torch.relu, args=(x,))
    g.call_function(aten_bn, args=(y, None, None, rm, rv, False, None, 1e-5))
    # Linear producer whose weight is a placeholder (non-static): refused.
    y2 = g.call_function(F.linear, args=(x, x))
    g.call_function(aten_bn, args=(y2, None, None, rm, rv, False, None, 1e-5))
    g.output(x)

    root = nn.Module()
    root.register_buffer("rm", torch.randn(8))
    root.register_buffer("rv", torch.rand(8) + 0.5)
    gm = fx.GraphModule(root, g)

    assert fold_affine_norms(gm) == []
    # Nothing was folded away: all six ATen calls and the F.batch_norm call remain.
    bn_nodes = [n for n in gm.graph.nodes if n.target is aten_bn]
    assert len(bn_nodes) == 6
    f_bn_nodes = [n for n in gm.graph.nodes if n.target is F.batch_norm]
    assert len(f_bn_nodes) == 1


def test_fold_functional_norms_skip_rewrites_disables_functional_folds() -> None:
    """Bisect skip_rewrites keys disable each functional fold rule individually."""
    import torch.nn.functional as F

    class _FuncAllRules(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("conv_w", torch.randn(8, 3, 3, 3))
            self.register_buffer("conv_b", torch.randn(8))
            self.register_buffer("bn_rm", torch.randn(8))
            self.register_buffer("bn_rv", torch.rand(8) + 0.5)
            self.register_buffer("lin_w", torch.randn(16, 8))
            self.register_buffer("bn2_rm", torch.randn(16))
            self.register_buffer("bn2_rv", torch.rand(16) + 0.5)
            self.register_buffer("ln_w", torch.randn(16))
            self.register_buffer("ln_b", torch.randn(16))
            self.register_buffer("head_w", torch.randn(4, 16))
            self.register_buffer("head_b", torch.randn(4))

        def forward(self, img: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            c = F.conv2d(img, self.conv_w, bias=self.conv_b, padding=1)
            c = F.batch_norm(c, self.bn_rm, self.bn_rv, training=False, eps=1e-5)
            h = F.linear(x, self.lin_w)
            h = F.batch_norm(h, self.bn2_rm, self.bn2_rv, training=False, eps=1e-5)
            n = F.layer_norm(h, (16,), weight=self.ln_w, bias=self.ln_b)
            return F.linear(n, self.head_w, bias=self.head_b)

    torch.manual_seed(204)
    img = torch.randn(2, 3, 6, 6)
    x = torch.randn(2, 8)

    # Probe run collects the rewrite keys the pass allocates for this graph.
    gm_probe = fx.symbolic_trace(_FuncAllRules())
    probe_events = fold_affine_norms(gm_probe)
    skip = {e.rewrite_id for e in probe_events}
    assert {e.rule_name for e in probe_events} == {
        "conv_bn_fusion",
        "linear_bn_fusion",
        "layernorm_affine_absorption",
    }

    # A fresh, identical trace with those keys disabled folds nothing.
    gm = fx.symbolic_trace(_FuncAllRules())
    assert fold_affine_norms(gm, skip_rewrites=skip) == []
    bn_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is F.batch_norm
    ]
    assert len(bn_nodes) == 2


def test_fold_functional_layernorm_guards_reject_ineligible_nodes() -> None:
    """Functional LayerNorm absorption refuses malformed norms and non-Linear users."""
    import torch.nn.functional as F

    class _LNGuards(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w4", torch.randn(4))
            self.register_buffer("b4", torch.randn(4))
            self.register_buffer("w8", torch.randn(8))
            self.register_buffer("b8", torch.randn(8))

        def forward(self, x: torch.Tensor, ln_w: torch.Tensor, lin_w: torch.Tensor):
            # Multi-dim normalized_shape: refused.
            a = F.layer_norm(x, (4, 4), self.w4, self.b4)
            # Non-integer normalized dim: refused.
            b = F.layer_norm(x, ("8",), self.w4, self.b4)
            # Norm weight from a placeholder (non-static): refused.
            c = F.layer_norm(x, (8,), ln_w)
            # Gamma/beta shape mismatch with normalized_shape: refused.
            d = F.layer_norm(x, (8,), self.w4, self.b4)
            # No affine operands at all: nothing to absorb.
            e = F.layer_norm(x, (8,))
            # Consumer is not a functional Linear: refused.
            f = torch.relu(F.layer_norm(x, (8,), self.w8, self.b8))
            # Consumer Linear weight from a placeholder (non-static): refused.
            g = F.linear(F.layer_norm(x, (8,), self.w8, self.b8), lin_w)
            return a, b, c, d, e, f, g

    gm = fx.symbolic_trace(_LNGuards())
    assert fold_affine_norms(gm) == []
    ln_nodes = [n for n in gm.graph.nodes if n.target is F.layer_norm]
    assert len(ln_nodes) == 7
    # Refusal never stripped affine operands: exactly one node (the affine-free
    # F.layer_norm(x, (8,)) guard) has no weight/bias anywhere.
    def _has_affine(n: fx.Node) -> bool:
        arg_w = n.args[2] if len(n.args) >= 3 else None
        arg_b = n.args[3] if len(n.args) >= 4 else None
        kw_w = n.kwargs.get("weight")
        kw_b = n.kwargs.get("bias")
        return any(t is not None for t in (arg_w, arg_b, kw_w, kw_b))

    without_affine = [n for n in ln_nodes if not _has_affine(n)]
    assert len(without_affine) == 1
    assert without_affine[0].args[1] == (8,)


def test_fold_functional_norms_preserves_parameter_bytes_and_orig_module_name() -> None:
    """Fused functional weights must stay ``nn.Parameter``s so parameter bytes remain accurate."""
    from markat.cost_model import RooflineCostModel
    from markat.frontend.ingest import ingest_model

    class _ExportableHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1, bias=False)
            self.bn_conv = nn.BatchNorm2d(8)
            self.action_head = nn.Linear(8, 16, bias=False)
            self.bn_lin = nn.BatchNorm1d(16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.bn_conv(self.conv(x)).mean(dim=(2, 3))
            return self.bn_lin(self.action_head(y))

    torch.manual_seed(42)
    model = _ExportableHead().eval()
    x = torch.randn(2, 4, 6, 6)
    gm = ingest_model(model, example_inputs=(x,), frontend="export")

    cost_model = RooflineCostModel()
    before_bytes = cost_model.module_parameter_bytes(gm)
    # Conv2d(4->8, 3x3) = 288 weights; Linear(8->16) = 128 weights; plus BN params.
    assert before_bytes > (288 + 128) * 4

    with torch.no_grad():
        ref = model(x)
        events = fold_affine_norms(gm)
        assert {e.rule_name for e in events} == {"conv_bn_fusion", "linear_bn_fusion"}
        assert torch.allclose(gm(x), ref, atol=1e-5)

    after_bytes = cost_model.module_parameter_bytes(gm)
    # Expected fused params: conv weight (288) + conv bias (8) + linear weight (128) + linear bias (16) = 440 floats.
    assert after_bytes == (288 + 8 + 128 + 16) * 4

    linear_nodes = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.ops.aten.linear.default
    ]
    assert len(linear_nodes) == 1
    assert linear_nodes[0].meta.get("orig_module_name") == "action_head"


def test_collapse_parallel_conv2d_repvgg_and_identity() -> None:
    torch.manual_seed(201)

    class _RepVGG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv3 = nn.Conv2d(8, 8, 3, padding=1, bias=False)
            self.bn3 = nn.BatchNorm2d(8)
            self.conv1 = nn.Conv2d(8, 8, 1, padding=0, bias=False)
            self.bn1 = nn.BatchNorm2d(8)
            self.bn_id = nn.BatchNorm2d(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.bn3(self.conv3(x)) + self.bn1(self.conv1(x)) + self.bn_id(x))

    model = _RepVGG().eval()
    gm = fx.symbolic_trace(model)
    x = torch.randn(2, 8, 8, 8)
    with torch.no_grad():
        ref = gm(x)
    events = fold_affine_norms(gm)
    collapse_events = [e for e in events if e.rule_name == "parallel_conv2d_collapse"]
    assert len(collapse_events) == 2
    convs = [m for m in gm.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 1
    assert not any(isinstance(m, nn.BatchNorm2d) for m in gm.modules())
    with torch.no_grad():
        assert torch.allclose(gm(x), ref, atol=1e-5)

    # Raw identity skip branch (without BatchNorm2d) also collapses cleanly.
    class _ConvPlusId(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv3 = nn.Conv2d(8, 8, 3, padding=1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv3(x) + x

    m_id = _ConvPlusId().eval()
    gm_id = fx.symbolic_trace(m_id)
    with torch.no_grad():
        ref_id = gm_id(x)
    events_id = fold_affine_norms(gm_id)
    assert [e.rule_name for e in events_id] == ["parallel_conv2d_collapse"]
    assert not any(n.target is operator.add for n in gm_id.graph.nodes)
    with torch.no_grad():
        assert torch.allclose(gm_id(x), ref_id, atol=1e-5)


def test_collapse_parallel_conv2d_rejects_mismatched_branches() -> None:
    torch.manual_seed(202)

    class _MismatchStride(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_s2 = nn.Conv2d(8, 8, 3, stride=2, padding=1)
            self.conv_s1 = nn.Conv2d(8, 8, 1, stride=1, padding=0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv_s2(x[:, :, ::2, ::2]) + self.conv_s1(x[:, :, ::2, ::2])

    gm = fx.symbolic_trace(_MismatchStride().eval())
    assert fold_affine_norms(gm) == []

    # Reject string padding ("same"), misaligned dilated padding, and non-eval/no-stats BN.
    class _GuardCases(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c_same = nn.Conv2d(8, 8, 3, padding="same")
            self.c_valid = nn.Conv2d(8, 8, 3, padding=1)
            self.c_d5 = nn.Conv2d(8, 8, 5, padding=4, dilation=2)
            self.c_d3_bad = nn.Conv2d(8, 8, 3, padding=3, dilation=2)
            self.c_p = nn.Conv2d(8, 8, 3, padding=1)
            self.bn_nostats = nn.BatchNorm2d(8, track_running_stats=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.c_same(x) + self.c_valid(x)
            b = self.c_d5(x) + self.c_d3_bad(x)
            c = self.c_p(x) + self.bn_nostats(x)
            return a + b + c

    gm_guards = fx.symbolic_trace(_GuardCases().eval())
    assert fold_affine_norms(gm_guards) == []

    # Valid dilated collapse: 5x5 d=2 pad=4 + 3x3 d=2 pad=2 -> exact parity.
    class _DilatedValid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c5 = nn.Conv2d(4, 4, 5, padding=4, dilation=2)
            self.c3 = nn.Conv2d(4, 4, 3, padding=2, dilation=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c5(x) + self.c3(x)

    x_dil = torch.randn(1, 4, 8, 8)
    gm_dil = fx.symbolic_trace(_DilatedValid().eval())
    with torch.no_grad():
        ref_dil = gm_dil(x_dil)
    events_dil = fold_affine_norms(gm_dil)
    assert [e.rule_name for e in events_dil] == ["parallel_conv2d_collapse"]
    with torch.no_grad():
        assert torch.allclose(gm_dil(x_dil), ref_dil, atol=1e-5)


def test_fold_per_channel_scale_layerscale() -> None:
    torch.manual_seed(203)

    class _LayerScaleBlock(nn.Module):
        def __init__(self, bias: bool) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 12, bias=bias)
            self.ls = nn.Parameter(torch.randn(12))
            self.conv = nn.Conv2d(4, 6, 3, padding=1, bias=bias)
            self.conv_ls = nn.Parameter(torch.randn(6, 1, 1))

        def forward(self, x: torch.Tensor, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.fc(x) * self.ls, self.conv(img) * self.conv_ls

    for bias in (True, False):
        model = _LayerScaleBlock(bias=bias).eval()
        gm = fx.symbolic_trace(model)
        x = torch.randn(2, 8)
        img = torch.randn(2, 4, 6, 6)
        with torch.no_grad():
            ref = gm(x, img)
        events = fold_affine_norms(gm)
        assert [e.rule_name for e in events] == ["per_channel_scale_fold", "per_channel_scale_fold"]
        assert not any(n.target is operator.mul for n in gm.graph.nodes)
        with torch.no_grad():
            out_x, out_img = gm(x, img)
            assert torch.allclose(out_x, ref[0], atol=1e-5)
            assert torch.allclose(out_img, ref[1], atol=1e-5)


def test_folding_wave1_guard_and_bias_edge_cases() -> None:
    torch.manual_seed(204)

    # 1. skip_rewrites disables both parallel_conv2d_collapse and per_channel_scale_fold.
    class _SkipCase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.c2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.fc = nn.Linear(4, 4, bias=False)
            self.ls = nn.Parameter(torch.ones(4))

        def forward(self, x: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.c1(x) + self.c2(x), self.fc(v) * self.ls

    gm_skip = fx.symbolic_trace(_SkipCase().eval())
    assert (
        fold_affine_norms(
            gm_skip,
            skip_rewrites={
                "affine_folding:parallel_conv2d_collapse:0",
                "affine_folding:per_channel_scale_fold:0",
            },
        )
        == []
    )

    # 2. Same-size bias-free Conv2d + Conv2d collapse (b_p=None, b_s=None) and
    #    bias-free Conv2d + biased Conv2d collapse (b_p=None, b_s!=None).
    class _BiasCombos(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a1 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.a2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.b1 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.b2 = nn.Conv2d(4, 4, 1, padding=0, bias=True)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.a1(x) + self.a2(x), self.b1(x) + self.b2(x)

    x_img = torch.randn(1, 4, 6, 6)
    gm_bias = fx.symbolic_trace(_BiasCombos().eval())
    with torch.no_grad():
        ref_b = gm_bias(x_img)
    events_b = fold_affine_norms(gm_bias)
    assert [e.rule_name for e in events_b] == [
        "parallel_conv2d_collapse",
        "parallel_conv2d_collapse",
    ]
    with torch.no_grad():
        out_b = gm_bias(x_img)
        assert torch.allclose(out_b[0], ref_b[0], atol=1e-5)
        assert torch.allclose(out_b[1], ref_b[1], atol=1e-5)

    # 3. Shared Linear module, mismatched scale shape, and mismatched scale dtype are refused.
    class _ScaleGuards(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared = nn.Linear(4, 4)
            self.fc_bad_shape = nn.Linear(4, 4)
            self.fc_bad_dtype = nn.Linear(4, 4)
            self.register_buffer("ls_ok", torch.ones(4))
            self.register_buffer("ls_bad_shape", torch.ones(2, 2))
            self.register_buffer("ls_bad_dtype", torch.ones(4, dtype=torch.float64))

        def forward(self, v: torch.Tensor) -> torch.Tensor:
            return (
                self.shared(v) * self.ls_ok
                + self.shared(v)
                + self.fc_bad_shape(v) * self.ls_bad_shape
                + (self.fc_bad_dtype(v) * self.ls_bad_dtype).float()
            )

    gm_sg = fx.symbolic_trace(_ScaleGuards().eval())
    assert fold_affine_norms(gm_sg) == []



