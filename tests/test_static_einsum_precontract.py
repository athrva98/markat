"""MKT-1709 (#545): compile-time pre-contraction of static multi-tensor einsum chains."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import QuantizationConfig, SimplificationConfig
from markat.ir.op_index import OpTypeIndex
from markat.passes.folding import fold_constants, fold_constants_has_candidates
from markat.simplifier import MarkatSimplifier


def _stamp_shapes(gm: fx.GraphModule, shapes: dict[str, tuple[int, ...]]) -> None:
    for node in gm.graph.nodes:
        if node.op == "placeholder" and str(node.target) in shapes:
            node.meta["markat_shape"] = shapes[str(node.target)]


class _MultiOperandEinsum(nn.Module):
    def __init__(self, as_list: bool = False) -> None:
        super().__init__()
        self.as_list = as_list
        self.register_buffer("a", torch.randn(64, 32))
        self.register_buffer("b", torch.randn(32, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.as_list:
            return torch.einsum("bi,ij,jk->bk", [x, self.a, self.b])
        return torch.einsum("bi,ij,jk->bk", x, self.a, self.b)


class _ChainedEinsum(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("a", torch.randn(64, 32))
        self.register_buffer("b", torch.randn(32, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.einsum("bi,ij->bj", x, self.a)
        return torch.einsum("bj,jk->bk", h, self.b)


class _OuterProductEinsum(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("c1", torch.randn(8, 4))
        self.register_buffer("c2", torch.randn(8, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bcxy,xm,yn->bcmn", x, self.c1, self.c2)


def test_precontract_multi_operand_and_list_einsum() -> None:
    torch.manual_seed(1709)
    x = torch.randn(2, 64)
    for as_list in (False, True):
        gm = fx.symbolic_trace(_MultiOperandEinsum(as_list=as_list))
        _stamp_shapes(gm, {"x": (2, 64)})
        assert fold_constants_has_candidates(OpTypeIndex.from_graph(gm))
        ref = gm(x)
        events = fold_constants(gm)
        assert any(e.rule_name == "precontract_static_einsum" for e in events)
        einsum_nodes = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.einsum]
        assert len(einsum_nodes) == 1
        assert len(einsum_nodes[0].args) == 3  # eq, x, _einsum_pre_0
        assert torch.allclose(gm(x), ref, atol=1e-5, rtol=1e-5)


def test_precontract_chained_einsum_and_multiuser_decline() -> None:
    torch.manual_seed(1709)
    x = torch.randn(2, 64)
    gm = fx.symbolic_trace(_ChainedEinsum())
    _stamp_shapes(gm, {"x": (2, 64)})
    assert fold_constants_has_candidates(OpTypeIndex.from_graph(gm))
    ref = gm(x)
    events = fold_constants(gm)
    assert any(e.rule_name == "precontract_static_einsum" for e in events)
    einsum_nodes = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is torch.einsum]
    assert len(einsum_nodes) == 1
    assert torch.allclose(gm(x), ref, atol=1e-5, rtol=1e-5)

    # Multi-user inner einsum is NOT inlined.
    class _SharedInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("a", torch.randn(64, 32))
            self.register_buffer("b", torch.randn(32, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.einsum("bi,ij->bj", x, self.a)
            return torch.einsum("bj,jk->bk", h, self.b) + h[:, :4]

    gm_shared = fx.symbolic_trace(_SharedInner())
    _stamp_shapes(gm_shared, {"x": (2, 64)})
    events_shared = fold_constants(gm_shared)
    assert not any(e.rule_name == "precontract_static_einsum" for e in events_shared)


def test_precontract_guards_decline_unsafe_or_unprofitable_cases() -> None:
    # 1. Outer-product pre-contraction increases FLOPs -> declined.
    gm_outer = fx.symbolic_trace(_OuterProductEinsum())
    _stamp_shapes(gm_outer, {"x": (1, 8, 8, 8)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_outer))

    # 2. Missing dynamic shape -> declined.
    gm_noshape = fx.symbolic_trace(_MultiOperandEinsum())
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_noshape))

    # 3. Dtype mismatch -> declined.
    gm_dt = fx.symbolic_trace(_MultiOperandEinsum())
    gm_dt.b = gm_dt.b.to(torch.float16)
    _stamp_shapes(gm_dt, {"x": (2, 64)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_dt))

    # 4. Non-finite static tensor -> declined.
    gm_nan = fx.symbolic_trace(_MultiOperandEinsum())
    gm_nan.a[0, 0] = float("nan")
    _stamp_shapes(gm_nan, {"x": (2, 64)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_nan))

    # 5. Non-explicit / ellipsis / bad-rank equation -> declined.
    class _EllipsisEinsum(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("a", torch.randn(64, 32))
            self.register_buffer("b", torch.randn(32, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("...i,ij,jk->...k", x, self.a, self.b)

    gm_ell = fx.symbolic_trace(_EllipsisEinsum())
    _stamp_shapes(gm_ell, {"x": (2, 64)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_ell))

    # 6. skip_rewrites & protected_module_patterns -> declined.
    gm_skip = fx.symbolic_trace(_MultiOperandEinsum())
    _stamp_shapes(gm_skip, {"x": (2, 64)})
    assert fold_constants(gm_skip, skip_rewrites={"constant_folding:precontract_static_einsum:0"}) == []
    assert not any(
        e.rule_name == "precontract_static_einsum"
        for e in fold_constants(gm_skip, protected_module_patterns=("a",))
    )

    # 7. nn_module_stack protection, tensor_meta shape, dim mismatch, and >6 operands.
    gm_stack = fx.symbolic_trace(_MultiOperandEinsum())
    for n in gm_stack.graph.nodes:
        if n.op == "placeholder":
            n.meta["tensor_meta"] = SimpleNamespace(shape=(2, 64))
        elif n.op == "call_function" and n.target is torch.einsum:
            n.meta["nn_module_stack"] = {"mod": ("encoder.protected_block", nn.Module)}
    assert not any(
        e.rule_name == "precontract_static_einsum"
        for e in fold_constants(gm_stack, protected_module_patterns=("*protected_block*",))
    )

    # Dimension mismatch between dynamic x and static a.
    gm_mm = fx.symbolic_trace(_MultiOperandEinsum())
    _stamp_shapes(gm_mm, {"x": (2, 16)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_mm))

    # Element blowup (> _MAX_PRECONTRACT_ELEMS).
    class _HugePrecontract(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("a", torch.zeros(1, 5000))
            self.register_buffer("b", torch.zeros(1, 5000))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("xi,ia,ic->xac", x, self.a, self.b)

    gm_huge = fx.symbolic_trace(_HugePrecontract())
    _stamp_shapes(gm_huge, {"x": (1, 1)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_huge))

    # Overflow to inf during pre-contraction -> declined.
    class _OverflowPrecontract(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("a", torch.full((64, 32), 1e20))
            self.register_buffer("b", torch.full((32, 4), 1e20))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("bi,ij,jk->bk", x, self.a, self.b)

    gm_ovf = fx.symbolic_trace(_OverflowPrecontract())
    _stamp_shapes(gm_ovf, {"x": (2, 64)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_ovf))

    # Negative/invalid markat_shape, pre-existing _einsum_pre_0 buffer, and bad einsum equations.
    gm_neg = fx.symbolic_trace(_MultiOperandEinsum())
    _stamp_shapes(gm_neg, {"x": (-1, 64)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_neg))

    gm_pre = fx.symbolic_trace(_MultiOperandEinsum())
    gm_pre.register_buffer("_einsum_pre_0", torch.zeros(1))
    _stamp_shapes(gm_pre, {"x": (2, 64)})
    ev_pre = fold_constants(gm_pre)
    assert any(e.rule_name == "precontract_static_einsum" for e in ev_pre)
    assert hasattr(gm_pre, "_einsum_pre_1")

    class _BadEqEinsum(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("a", torch.randn(4, 4))
            self.register_buffer("b", torch.randn(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("bi,ij,jk->bk", x, self.a, self.b)

    for bad_eq in ("bi,ij->bk", "1i,ij,jk->1k", "bi,ij,jk->b1", "b,ij,jk->bk", "bi,ij,jk->bz"):
        gm_bad = fx.symbolic_trace(_BadEqEinsum())
        for n in gm_bad.graph.nodes:
            if n.op == "call_function" and n.target is torch.einsum:
                n.args = (bad_eq, *n.args[1:])
        _stamp_shapes(gm_bad, {"x": (2, 4)})
        assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_bad))

    # List-operand einsum (args[1] is a list of nodes) + 1-arg einsum decline.
    gm_list = fx.symbolic_trace(_BadEqEinsum())
    for n in gm_list.graph.nodes:
        if n.op == "call_function" and n.target is torch.einsum:
            n.args = (n.args[0], list(n.args[1:]))
    _stamp_shapes(gm_list, {"x": (2, 4)})
    assert any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_list))

    # Chained einsum edge cases: protected inner, missing inner/outer shapes, dim mismatch, compose mismatch.
    gm_c_prot = fx.symbolic_trace(_ChainedEinsum())
    _stamp_shapes(gm_c_prot, {"x": (2, 64)})
    for n in gm_c_prot.graph.nodes:
        if n.op == "call_function" and n.target is torch.einsum and len(n.users) == 1:
            n.meta["nn_module_stack"] = {"mod": ("inner.protected", nn.Module)}
            break
    assert not any(
        e.rule_name == "precontract_static_einsum"
        for e in fold_constants(gm_c_prot, protected_module_patterns=("*protected*",))
    )

    gm_c_noshape = fx.symbolic_trace(_ChainedEinsum())
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_c_noshape))

    gm_c_mm = fx.symbolic_trace(_ChainedEinsum())
    _stamp_shapes(gm_c_mm, {"x": (2, 16)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_c_mm))

    class _ChainedTwoDyn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("a", torch.randn(4, 4))
            self.register_buffer("b", torch.randn(4, 4))

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            h = torch.einsum("bi,ij->bj", x, self.a)
            return torch.einsum("bj,jk,kl->bl", h, self.b, y)

    gm_c2_noshape = fx.symbolic_trace(_ChainedTwoDyn())
    _stamp_shapes(gm_c2_noshape, {"x": (2, 4)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_c2_noshape))

    gm_c2_mm = fx.symbolic_trace(_ChainedTwoDyn())
    _stamp_shapes(gm_c2_mm, {"x": (2, 4), "y": (8, 4)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_c2_mm))

    class _ComposeMismatch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("a", torch.randn(4, 4))
            self.register_buffer("b", torch.randn(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.einsum("bi,ij->bb", x, self.a)
            return torch.einsum("bc,cd->bd", h, self.b)

    gm_cm = fx.symbolic_trace(_ComposeMismatch())
    _stamp_shapes(gm_cm, {"x": (4, 4)})
    assert not any(e.rule_name == "precontract_static_einsum" for e in fold_constants(gm_cm))

    # 7-operand einsum (>6 operands exercises greedy fallback).
    class _SevenOperandWithConst(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for idx in range(6):
                self.register_buffer(f"w{idx}", torch.ones(4, 4) * 0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.einsum("bi,ij,jk,kl,lm,mn,no->bo", x, self.w0, self.w1, self.w2, self.w3, self.w4, self.w5)

    gm_7 = fx.symbolic_trace(_SevenOperandWithConst())
    _stamp_shapes(gm_7, {"x": (2, 4)})
    x7 = torch.randn(2, 4)
    ref7 = gm_7(x7)
    ev7 = fold_constants(gm_7)
    assert any(e.rule_name == "precontract_static_einsum" for e in ev7)
    assert torch.allclose(gm_7(x7), ref7, atol=1e-5, rtol=1e-5)


def test_simplifier_end_to_end_precontracts_static_einsum() -> None:
    torch.manual_seed(1709)
    model = _ChainedEinsum().eval()
    x = torch.randn(2, 64)
    cfg = SimplificationConfig(
        unified_egraph_mode=False, quantization=QuantizationConfig(enabled=False)
    )
    simplifier = MarkatSimplifier(cfg)
    gm, report = simplifier.simplify(model, (x,))
    assert any(e.rule_name == "precontract_static_einsum" for e in report.rewrites)
    assert torch.allclose(gm(x), model(x), atol=1e-5, rtol=1e-5)
