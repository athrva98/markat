# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Tests for the canonical operator registry (MKT-101).

Covers registry lookups (known function/method forms, unknown-op fallback,
non-node inputs), descriptor invariants and immutability, the FLOP/memory
metadata callables, the liftable/cost-only split (cost-only descriptors must
resolve in the registry yet stay opaque to ``_is_algebraic_node``), and
boolean parity of ``_is_algebraic_node`` against a verbatim copy of the
pre-registry implementation.
"""

from __future__ import annotations

import copy
import dataclasses
import operator
from typing import Any, get_type_hints

import pytest
import sympy
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.cost_model import RooflineCostModel
from markat.egraph.pass_runner import _is_algebraic_node
from markat.frontend.ingest import ingest_model
from markat.ir import OP_REGISTRY, OpDescriptor, lookup_op
from markat.ir import ops_registry as ops_registry_module
from markat.ir.ops_registry import (
    LIFT_BLOCKER_REASONS,
    _FUNCTION_TARGETS,
    _METHOD_NAMES,
    _addmm_flops,
    _assert_unique_call_targets,
    _aten_default_overload,
    _aten_overload,
    _resolved_targets,
    _copy_mem_bytes,
    _elementwise_flops,
    _elementwise_mem_bytes,
    _matmul_flops,
    _matmul_mem_bytes,
    _matmul_out_numel,
    _numel,
    _safe_dim,
    _zero_flops,
)


@torch.fx.wrap
def matmul(a: Any, b: Any) -> Any:
    """Free helper kept as a ``call_function`` target by ``torch.fx.wrap``.

    Its ``__name__`` deliberately collides with a registered method name: the
    gate must match call_function targets by identity, never by name.
    """
    return a @ b


@torch.fx.wrap
def view(x: Any, shape: Any) -> Any:
    """Same as :func:`matmul`, colliding with the ``view`` method name."""
    return x.reshape(shape)


#: The ATen SDPA default overload as a ``call_function`` target. Every
#: supported torch build (torch>=2.2) provides it; the registry resolves it
#: defensively so builds without it register the F.* form alone.
_ATEN_SDPA = torch.ops.aten.scaled_dot_product_attention.default

#: The ATen addmm default overload (MKT-1348), resolved defensively like the
#: registry does; ``None`` on a build without it.
_ATEN_ADDMM_DEFAULT = _aten_overload("addmm", "default")

#: The ATen clone/expand default overloads (MKT-1349), likewise defensive.
_ATEN_CLONE_DEFAULT = _aten_overload("clone", "default")
_ATEN_EXPAND_DEFAULT = _aten_overload("expand", "default")

#: The ATen select.int overload (MKT-1353), likewise defensive.
_ATEN_SELECT_INT = _aten_overload("select", "int")


class _RegistryOps(nn.Module):
    """Traces one node for every registered call form plus unknown/kwargs/module ops."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(8, 16)
        self.act = nn.ReLU()
        self.register_buffer("w", torch.randn(16, 8))
        self.register_buffer("b", torch.randn(16))
        self.register_buffer("wt", torch.randn(8, 16))

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, ...], ...]:
        x3 = x.reshape(2, 2, 8)
        proj = F.linear(x, self.wt)
        return (
            # Registered call_function forms (operator.*, torch.*, F.linear).
            x + y,
            x - y,
            x * y,
            x / y,
            -x,
            x @ z,
            torch.add(x, y),
            torch.sub(x, y),
            torch.mul(x, y),
            torch.div(x, y),
            torch.neg(x),
            torch.matmul(x, z),
            torch.mm(x, z),
            torch.bmm(x3, x3.transpose(1, 2)),
            torch.transpose(x, 0, 1),
            torch.t(x),
            torch.permute(x, (1, 0)),
            torch.reshape(x, (2, 16)),
            F.linear(x, self.w),
            F.linear(x, self.w, self.b),
            # Registered call_method forms.
            x.matmul(z),
            x.mm(z),
            x3.bmm(x3.transpose(1, 2)),
            x.transpose(0, 1),
            x.t(),
            x.permute(1, 0),
            x.reshape(2, 16),
            x.view(2, 16),
            x.contiguous(),
            # Registered forms: addmm lifts since MKT-1348 (beta/alpha are
            # the omitted numeric-1 defaults in both spellings); the SDPA
            # and functional LayerNorm forms lift since MKT-1379 (numeric-0
            # dropout / omitted defaults in both spellings).
            torch.addmm(self.b, x, self.wt),
            proj.addmm(x, self.wt),
            F.scaled_dot_product_attention(q, k, v),
            _ATEN_SDPA(q, k, v),
            F.layer_norm(x, (8,)),
            (x @ self.wt)[0],
            torch.split(x3, 2),
            x3.split(2, 1),
            torch.chunk(x3, 2),
            x3.chunk(2),
            torch.clone(x),
            x.clone(),
            x.expand(4, 8),
            # MKT-1353: both select spellings lift (literal dim/index).
            torch.select(x, 0, 0),
            x.select(1, 0),
            # Registered targets carrying kwargs: the registry resolves them.
            # The tracer always materializes a ``dim`` kwarg for the
            # torch.split function form; MKT-1342 accepts the add ``alpha``
            # kwarg only at numeric 1 (this one), while a keyword transpose
            # stays opaque.
            torch.add(x, y, alpha=1.0),
            x.transpose(dim0=0, dim1=1),
            # Unknown ops: unknown function/method targets, and method
            # spellings of elementwise ops that were never registered.
            # (MKT-1350 registers the ``x.sigmoid()`` method spelling below.)
            torch.relu(x),
            # MKT-1350: both sigmoid spellings lift (function and method).
            torch.sigmoid(x),
            x.sigmoid(),
            x.add(y),
            x.sub(y),
            x.mul(y),
            x.div(y),
            x.neg(),
            matmul(x, z),
            view(x, (2, 16)),
            # Module calls: only exact nn.Linear is algebraic.
            self.lin(x),
            self.act(x),
        )


class _SoftmaxHead(nn.Module):
    """call_function with kwargs, an unknown method, and an exact nn.Linear module."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.head(x)
        flat = torch.reshape(logits, (logits.size(0), -1))
        return torch.softmax(flat, dim=-1)


def _legacy_is_algebraic_node(node: fx.Node, modules: dict[str, nn.Module]) -> bool:
    """Independent copy of the lifting gate contract.

    Parity oracle: the registry-wired gate must return the identical boolean
    for every FX node. It is written as the documented contract (accepted call
    targets + the keyword whitelist), not by calling the production gate.
    """
    if node.op == "call_module":
        mod = modules.get(str(node.target))
        return type(mod) is nn.Linear
    if node.op not in ("call_function", "call_method"):
        return False
    # MKT-1379: SDPA lifts only under the validated spelling contract
    # (3-6 positional args with node q/k/v, keyword whitelist, no duplicate
    # positional+keyword spellings, numeric-0 dropout, bool causal/GQA
    # flags with GQA off, scale None or a finite numeric literal). Shape
    # and dtype provability is the lowering pass's job, as for select.
    if node.target is F.scaled_dot_product_attention or node.target is _ATEN_SDPA:
        if not 3 <= len(node.args) <= 6:
            return False
        if any(not isinstance(arg, fx.Node) for arg in node.args[:3]):
            return False
        if set(node.kwargs) - {
            "attn_mask",
            "dropout_p",
            "is_causal",
            "scale",
            "enable_gqa",
        }:
            return False
        for offset, pname in enumerate(("attn_mask", "dropout_p", "is_causal")):
            if len(node.args) > 3 + offset and pname in node.kwargs:
                return False

        def _sdpa_resolved(pname: str, position: int, default: Any) -> Any:
            if len(node.args) > position:
                return node.args[position]
            return node.kwargs.get(pname, default)

        def _is_finite_number(value: Any) -> bool:
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value == value
                and value not in (float("inf"), float("-inf"))
            )

        mask_value = _sdpa_resolved("attn_mask", 3, None)
        if mask_value is not None and not isinstance(mask_value, fx.Node):
            return False
        dropout_value = _sdpa_resolved("dropout_p", 4, 0)
        if not _is_finite_number(dropout_value) or dropout_value != 0:
            return False
        causal_value = _sdpa_resolved("is_causal", 5, False)
        if not isinstance(causal_value, bool):
            return False
        gqa_value = node.kwargs.get("enable_gqa", False)
        if not isinstance(gqa_value, bool) or gqa_value:
            return False
        scale_value = node.kwargs.get("scale", None)
        return scale_value is None or _is_finite_number(scale_value)
    # MKT-1379: functional LayerNorm lifts under the parallel contract
    # (literal positive normalized_shape, node-or-None affine operands,
    # finite non-negative eps, bool cudnn_enable, no duplicate spellings).
    if node.target is F.layer_norm or node.target is _aten_overload(
        "layer_norm", "default"
    ):
        if not 2 <= len(node.args) <= 6:
            return False
        if not isinstance(node.args[0], fx.Node):
            return False
        if set(node.kwargs) - {"weight", "bias", "eps", "cudnn_enable"}:
            return False
        for offset, pname in enumerate(("weight", "bias", "eps", "cudnn_enable")):
            if len(node.args) > 2 + offset and pname in node.kwargs:
                return False
        raw_shape = node.args[1]
        if not isinstance(raw_shape, (tuple, list)) or not raw_shape:
            return False
        if any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in raw_shape
        ):
            return False
        for position, pname in ((2, "weight"), (3, "bias")):
            aff = node.args[position] if len(node.args) > position else node.kwargs.get(pname)
            if aff is not None and not isinstance(aff, fx.Node):
                return False
        eps_value = node.args[4] if len(node.args) > 4 else node.kwargs.get("eps", 1e-5)
        if (
            isinstance(eps_value, bool)
            or not isinstance(eps_value, (int, float))
            or eps_value != eps_value
            or eps_value in (float("inf"), float("-inf"))
            or eps_value < 0
        ):
            return False
        cudnn_value = (
            node.args[5] if len(node.args) > 5 else node.kwargs.get("cudnn_enable", True)
        )
        return isinstance(cudnn_value, bool)
    # MKT-1350: ``torch.sigmoid`` (function) and the ``sigmoid`` method join
    # the accepted set alongside ``aten.sigmoid.default``; the in-place
    # ``sigmoid_`` overload is never registered.
    if (
        node.target is torch.sigmoid
        or node.target is _aten_overload("sigmoid", "default")
        or (node.op == "call_method" and node.target == "sigmoid")
    ):
        return not node.kwargs
    # MKT-1348: addmm lifts only as the plain ``input + mat1 @ mat2`` the
    # canonical expansion denotes: three or five positional arguments,
    # beta/alpha numeric 1 (positional, keyword, or omitted), no other
    # keyword, and never both spellings of a scale.
    if (
        node.target is torch.addmm
        or node.target is _ATEN_ADDMM_DEFAULT
        or (node.op == "call_method" and node.target == "addmm")
    ):
        if len(node.args) not in (3, 5):
            return False
        if set(node.kwargs) - {"beta", "alpha"}:
            return False
        if len(node.args) == 5 and {"beta", "alpha"} & set(node.kwargs):
            return False
        beta_value = node.args[3] if len(node.args) == 5 else node.kwargs.get("beta", 1)
        alpha_value = node.args[4] if len(node.args) == 5 else node.kwargs.get("alpha", 1)

        def _is_numeric_one(value: Any) -> bool:
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value == 1
            )

        return _is_numeric_one(beta_value) and _is_numeric_one(alpha_value)
    # MKT-1349: clone lifts only as preserve/contiguous memory-format
    # copies (one positional arg, no other keyword); expand lifts only
    # with concrete int sizes >= -1 and no keywords.
    if (
        node.target is torch.clone
        or node.target is _ATEN_CLONE_DEFAULT
        or (node.op == "call_method" and node.target == "clone")
    ):
        if len(node.args) != 1 or set(node.kwargs) - {"memory_format"}:
            return False
        fmt_value = node.kwargs.get("memory_format", torch.preserve_format)
        return fmt_value is torch.preserve_format or fmt_value is torch.contiguous_format
    if node.target is _ATEN_EXPAND_DEFAULT or (
        node.op == "call_method" and node.target == "expand"
    ):
        if node.kwargs or len(node.args) < 2:
            return False
        if len(node.args) == 2 and isinstance(node.args[1], (tuple, list)):
            expand_sizes: tuple[Any, ...] = tuple(node.args[1])
        else:
            expand_sizes = tuple(node.args[1:])
        return all(
            isinstance(size, int) and not isinstance(size, bool) and size >= -1
            for size in expand_sizes
        )
    # MKT-1353: select lifts only as the three-positional-argument form
    # with literal non-bool int dim/index and no keywords.
    if (
        node.target is torch.select
        or node.target is _ATEN_SELECT_INT
        or (node.op == "call_method" and node.target == "select")
    ):
        if node.kwargs or len(node.args) != 3:
            return False
        return all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in node.args[1:]
        )
    kwargs_allowed = (
        not node.kwargs
        or (
            node.kwargs.keys() == {"inplace"}
            and node.kwargs["inplace"] is False
            and node.target in (F.relu, F.silu)
        )
        or (node.target is torch.cat and node.kwargs.keys() <= {"dim"})
        or (node.target in (torch.split, torch.chunk) and node.kwargs.keys() <= {"dim"})
        or (
            node.target is F.conv2d
            and node.kwargs.keys() <= {"stride", "padding", "dilation", "groups"}
        )
        # MKT-1342: add/sub accept ``alpha`` only at numeric 1 (the plain
        # add/subtract the e-node denotes); the ATen spellings of the same
        # descriptors carry the same validated keyword.
        or (
            node.target
            in (operator.add, torch.add, operator.sub, torch.sub)
            and node.kwargs.keys() <= {"alpha"}
            and isinstance(node.kwargs.get("alpha", 1), (int, float))
            and not isinstance(node.kwargs.get("alpha", 1), bool)
            and node.kwargs.get("alpha", 1) == 1
        )
    )
    if not kwargs_allowed:
        return False
    t = node.target
    tname = getattr(t, "__name__", str(t))
    if t in (
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.neg,
        operator.matmul,
        torch.add,
        torch.sub,
        torch.mul,
        torch.div,
        torch.neg,
        torch.matmul,
        torch.mm,
        torch.bmm,
        torch.transpose,
        torch.t,
        torch.permute,
        torch.reshape,
        F.linear,
        F.relu,
        torch.relu,
        F.gelu,
        F.silu,
        torch.sigmoid,
        torch.unsqueeze,
        torch.squeeze,
        torch.unflatten,
        torch.cat,
        operator.getitem,
        torch.split,
        torch.chunk,
        torch.einsum,
        F.conv2d,
    ):
        return True
    if node.op == "call_method" and tname in (
        "matmul",
        "bmm",
        "mm",
        "transpose",
        "t",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "unsqueeze",
        "squeeze",
        "unflatten",
        "split",
        "chunk",
        "sigmoid",
    ):
        return True
    return False


def _traced(module: nn.Module) -> fx.GraphModule:
    return fx.symbolic_trace(module)


def _call_nodes(
    gm: fx.GraphModule,
) -> tuple[dict[Any, fx.Node], dict[str, fx.Node]]:
    """First ``call_function`` node per target and first ``call_method`` node per name."""
    function_nodes: dict[Any, fx.Node] = {}
    method_nodes: dict[str, fx.Node] = {}
    for node in gm.graph.nodes:
        if node.op == "call_function":
            function_nodes.setdefault(node.target, node)
        elif node.op == "call_method" and isinstance(node.target, str):
            method_nodes.setdefault(node.target, node)
    return function_nodes, method_nodes


def test_module_type_annotations_resolve() -> None:
    # Regression guard for the blocking review item: module-level annotations
    # referencing typing.Final must evaluate without NameError.
    hints = get_type_hints(ops_registry_module)
    for name in ("_OP_DESCRIPTORS", "OP_REGISTRY", "_FUNCTION_TARGETS", "_METHOD_NAMES"):
        assert name in hints
    assert get_type_hints(OpDescriptor)["name"] is str
    assert get_type_hints(lookup_op)["node"] is object


def test_liftable_descriptors_cover_the_canonical_gate_targets() -> None:
    """The lifting gate accepts the canonical spellings and their ATen aliases."""
    expected_functions = {
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.neg,
        operator.matmul,
        torch.add,
        torch.sub,
        torch.mul,
        torch.div,
        torch.neg,
        torch.matmul,
        torch.mm,
        torch.bmm,
        torch.addmm,
        torch.clone,
        torch.select,
        torch.transpose,
        torch.t,
        torch.permute,
        torch.reshape,
        F.linear,
        torch.flatten,
        F.relu,
        torch.relu,
        F.gelu,
        F.silu,
        torch.sigmoid,
        torch.unsqueeze,
        torch.squeeze,
        torch.unflatten,
        torch.cat,
        operator.getitem,
        torch.split,
        torch.chunk,
        torch.einsum,
        F.conv1d,
        F.conv2d,
        F.conv3d,
        F.conv_transpose2d,
        # MKT-1379 / MKT-1702 / MKT-1704: whole-block functional forms join the liftable set.
        F.scaled_dot_product_attention,
        F.layer_norm,
        F.batch_norm,
    }
    # ``torch.export`` graphs carry ATen overloads as their call_function
    # targets; the layout overloads resolve to the same liftable descriptors.
    for name, overload in (
        ("matmul", "default"),
        ("mm", "default"),
        ("bmm", "default"),
        ("t", "default"),
        ("linear", "default"),
        ("view", "default"),
        ("reshape", "default"),
        ("transpose", "int"),
        ("permute", "default"),
        ("contiguous", "default"),
        ("flatten", "using_ints"),
        ("relu", "default"),
        ("gelu", "default"),
        ("silu", "default"),
        # MKT-1350: aten.sigmoid joins the liftable descriptors.
        ("sigmoid", "default"),
        ("unsqueeze", "default"),
        ("squeeze", "default"),
        ("squeeze", "dim"),
        ("squeeze", "dims"),
        ("unflatten", "int"),
        ("cat", "default"),
        ("split", "Tensor"),
        ("split_with_sizes", "default"),
        ("chunk", "default"),
        # MKT-1348: aten.addmm joins the liftable descriptors.
        ("addmm", "default"),
        # MKT-1349: aten.clone/expand join the liftable descriptors.
        ("clone", "default"),
        ("expand", "default"),
        # MKT-1353: aten.select.int joins the liftable descriptors.
        ("select", "int"),
        # MKT-1379 / MKT-1702: aten SDPA / layer_norm / conv / batch_norm overloads.
        ("scaled_dot_product_attention", "default"),
        ("layer_norm", "default"),
        ("conv1d", "default"),
        ("conv2d", "default"),
        ("batch_norm", "default"),
        ("conv3d", "default"),
        ("conv_transpose2d", "input"),
        # MKT-1342: ATen elementwise spellings join the liftable descriptors.
        ("add", "Tensor"),
        ("add", "Scalar"),
        ("sub", "Tensor"),
        ("sub", "Scalar"),
        ("mul", "Tensor"),
        ("mul", "Scalar"),
        ("div", "Tensor"),
        ("div", "Scalar"),
        ("neg", "default"),
    ):
        target = _aten_overload(name, overload)
        if target is not None:
            expected_functions.add(target)
    expected_methods = {
        "matmul",
        "bmm",
        "mm",
        "addmm",
        "sigmoid",
        "clone",
        "expand",
        "select",
        "transpose",
        "t",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "flatten",
        "unsqueeze",
        "squeeze",
        "unflatten",
        "split",
        "chunk",
    }
    liftable = [descriptor for descriptor in OP_REGISTRY.values() if descriptor.liftable]
    registered_functions = {
        target for descriptor in liftable for target in descriptor.function_targets
    }
    registered_methods = {
        name for descriptor in liftable for name in descriptor.method_names
    }
    assert registered_functions == expected_functions
    assert registered_methods == expected_methods


def test_cost_only_descriptors_cover_the_cost_model_targets() -> None:
    """Cost-only descriptors describe exactly the targets the cost model classifies."""
    cost_only = [descriptor for descriptor in OP_REGISTRY.values() if not descriptor.liftable]
    assert {descriptor.name for descriptor in cost_only} == {
        # MKT-1379: SDPA and functional LayerNorm left the cost-only set;
        # call_module-only descriptors: shaped by the metadata propagator and
        # priced by the cost model's dedicated module branches, but opaque to
        # the lifting gate.
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose2d",
        "layer_norm",
        "group_norm",
        "instance_norm",
        "rms_norm",
        "batch_norm",
        "multihead_attention",
        # MKT-301 slice 2: the explicit FWHT operator is cost-only (composite
        # ATen chain, no e-graph lowering) with intrinsic D log2 D flop metadata.
        "fwht",
        # Shape-only dispatch descriptors for the symbolic propagator (item:
        # deep per-node symbolic shape propagation); the cost model keeps its
        # own accounting for these.
        "mean",
        "sum",
        # MKT-236: the selection view the e-graph splicer emits for a static
        # slice; cost-only so the report prices the emission as a view while
        # the lifting gate's accepted set stays unchanged.
        "narrow",
    }
    registered_functions = {
        target for descriptor in cost_only for target in descriptor.function_targets
    }
    registered_methods = {
        name for descriptor in cost_only for name in descriptor.method_names
    }
    expected_functions = {
        torch.mean,
        torch.sum,
        torch.narrow,
    }
    # The ATen overloads join the set when the running torch build provides
    # them: torch.export graphs carry them as call_function targets, and the
    # registry resolves them defensively.
    for name, overload in (
        ("mean", "dim"),
        ("sum", "dim_IntList"),
        ("narrow", "default"),
    ):
        target = _aten_overload(name, overload)
        if target is not None:
            expected_functions.add(target)
    assert registered_functions == expected_functions
    assert registered_methods == {"mean", "sum", "narrow"}


def test_cost_only_lift_blocker_contract_is_pinned() -> None:
    """Every cost-only descriptor declares an exact blocker code (#329)."""
    expected_blockers = {
        "narrow": "splicer_output_view",
        "conv1d": "functional_twin_liftable",
        "conv2d": "functional_twin_liftable",
        "conv3d": "functional_twin_liftable",
        "conv_transpose2d": "functional_twin_liftable",
        "layer_norm": "functional_twin_liftable",
        "batch_norm": "functional_twin_liftable",
        "rms_norm": "unified_mode_only",
        "group_norm": "missing_module_lifter",
        "instance_norm": "missing_egraph_lowering",
        "multihead_attention": "composite_module",
        "fwht": "composite_module",
        "mean": "missing_egraph_lowering",
        "sum": "missing_egraph_lowering",
    }
    cost_only = {d.name: d.lift_blocker for d in OP_REGISTRY.values() if not d.liftable}
    assert cost_only == expected_blockers
    assert set(cost_only.values()) == set(LIFT_BLOCKER_REASONS)
    for descriptor in OP_REGISTRY.values():
        if descriptor.liftable:
            assert descriptor.lift_blocker is None
        else:
            assert descriptor.lift_blocker in LIFT_BLOCKER_REASONS
    # Every functional_twin_liftable module descriptor pairs with a liftable
    # <name>_functional descriptor already in the registry.
    for name, blocker in expected_blockers.items():
        if blocker == "functional_twin_liftable":
            twin = OP_REGISTRY[f"{name}_functional"]
            assert twin.liftable is True
            assert twin.lift_blocker is None


def test_group_norm_cost_model_readiness() -> None:
    """GroupNorm is priced identically to LayerNorm in Roofline and Rust cost.rs."""
    from markat.egraph import _rs_bridge
    from markat.egraph.core import ClassMeta, ENode
    from markat.frontend.metadata import propagate_metadata

    class _NormPair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gn = nn.GroupNorm(2, 4)
            self.ln = nn.LayerNorm([4, 8, 16])

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.gn(x), self.ln(x)

    x = torch.randn(2, 4, 8, 16)
    gm = _traced(_NormPair().eval())
    propagate_metadata(gm, (x,))
    modules = dict(gm.named_modules())
    mod_nodes = {n.target: n for n in gm.graph.nodes if n.op == "call_module"}
    gn_node = mod_nodes["gn"]
    ln_node = mod_nodes["ln"]

    assert lookup_op(gn_node, modules) is OP_REGISTRY["group_norm"]
    assert OP_REGISTRY["group_norm"].liftable is False
    assert OP_REGISTRY["group_norm"].lift_blocker == "missing_module_lifter"
    assert gn_node.meta["markat_shape"] == (2, 4, 8, 16)

    cost_model = RooflineCostModel()
    gn_flops, _ = cost_model.estimate_node_cost(gn_node, modules)
    ln_flops, _ = cost_model.estimate_node_cost(ln_node, modules)
    assert gn_flops == 5.0 * (2 * 4 * 8 * 16)
    assert gn_flops == ln_flops

    eg = _rs_bridge.make_egraph()
    x_cid = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(2, 4, 8, 16), dtype=torch.float32),
    )
    w_cid = eg.add(
        ENode("leaf", (), ("w",)),
        ClassMeta(shape=(4,), dtype=torch.float32, is_const=True),
    )
    b_cid = eg.add(
        ENode("leaf", (), ("b",)),
        ClassMeta(shape=(4,), dtype=torch.float32, is_const=True),
    )
    params = {
        "bindings": {},
        "work_scale": 1e-9,
        "op_tiebreak": 1e-12,
        "const_op_cost": 0.0,
    }
    gn_price = eg._price_standard_batch([ENode("group_norm", (x_cid, w_cid, b_cid), (2,))], params)
    ln_price = eg._price_standard_batch(
        [ENode("layer_norm", (x_cid, w_cid, b_cid), ((4,), 1e-5, True))], params
    )
    assert gn_price is not None
    assert ln_price is not None
    expected_mem = (1024 + 4 + 4 + 1024) * 4
    expected_price = (5.0 * 1024 + expected_mem) * 1e-9 + 1e-12
    assert gn_price == [expected_price]
    assert gn_price == ln_price


def test_call_targets_are_unique_across_descriptors() -> None:
    # Happy path: the registry tuple itself passes the build-time check.
    assert _assert_unique_call_targets(tuple(OP_REGISTRY.values())) is None
    # A call_function target claimed twice is rejected, naming both owners.
    first = OpDescriptor(name="first", function_targets=(torch.add,), arity=(2, 2))
    second = OpDescriptor(name="second", function_targets=(torch.add,), arity=(2, 2))
    with pytest.raises(ValueError, match="claimed by both 'first' and 'second'"):
        _assert_unique_call_targets((first, second))
    # Same for a call_method name claimed twice.
    third = OpDescriptor(name="third", method_names=("view",), arity=(2, None))
    fourth = OpDescriptor(name="fourth", method_names=("view",), arity=(2, None))
    with pytest.raises(ValueError, match="claimed by both 'third' and 'fourth'"):
        _assert_unique_call_targets((third, fourth))
    # Same for a call_module module type claimed twice.
    fifth = OpDescriptor(name="fifth", module_targets=(nn.Linear,))
    sixth = OpDescriptor(name="sixth", module_targets=(nn.Linear,))
    with pytest.raises(ValueError, match="claimed by both 'fifth' and 'sixth'"):
        _assert_unique_call_targets((fifth, sixth))


def test_every_registered_target_maps_back_to_its_descriptor() -> None:
    for descriptor in OP_REGISTRY.values():
        for target in descriptor.function_targets:
            assert _FUNCTION_TARGETS[target] is descriptor
        for name in descriptor.method_names:
            assert _METHOD_NAMES[name] is descriptor


def test_lookup_op_resolves_known_function_and_method_targets() -> None:
    gm = _traced(_RegistryOps())
    function_nodes, method_nodes = _call_nodes(gm)
    # Every registered method spelling is traced by _RegistryOps except these
    # three, each deliberately absent for a stated reason. A new descriptor
    # method name must either be traced or be added here explicitly, so a
    # silently unexercised spelling cannot hide behind a blanket skip.
    unexercised_methods = {
        # _RegistryOps deliberately avoids tensor.flatten: the method spelling
        # is liftable now, and a flatten node would break the pre-registry
        # parity oracle below, whose accepted set predates that descriptor.
        "flatten",
        # Layout ops registered for MKT-202 are not traced by _RegistryOps;
        # each is covered by its own lifting test instead.
        "unsqueeze",
        "squeeze",
        "unflatten",
        # mean/sum are cost-only shape descriptors; the reduction nodes they
        # would add carry no algebraic meaning for the parity oracle.
        "mean",
        "sum",
        # narrow is the cost-only view the splicer emits for slice e-nodes;
        # its spellings are covered by the cost-model and masked-attention
        # regression tests instead of the parity-oracle trace.
        "narrow",
    }
    for descriptor in OP_REGISTRY.values():
        for target in descriptor.function_targets:
            node = function_nodes.get(target)
            if node is not None:
                assert lookup_op(node) is descriptor
        for name in descriptor.method_names:
            if name in unexercised_methods:
                assert name not in method_nodes, name
                continue
            assert name in method_nodes, name
            assert lookup_op(method_nodes[name]) is descriptor


def test_equivalent_spellings_map_to_one_descriptor() -> None:
    gm = _traced(_RegistryOps())
    function_nodes, method_nodes = _call_nodes(gm)
    assert lookup_op(function_nodes[operator.matmul]) is lookup_op(
        function_nodes[torch.matmul]
    )
    assert lookup_op(function_nodes[operator.matmul]) is lookup_op(
        method_nodes["matmul"]
    )
    assert lookup_op(function_nodes[operator.add]) is lookup_op(
        function_nodes[torch.add]
    )
    assert lookup_op(function_nodes[operator.truediv]) is lookup_op(
        function_nodes[torch.div]
    )
    assert lookup_op(function_nodes[torch.mm]) is lookup_op(method_nodes["mm"])
    assert lookup_op(function_nodes[torch.bmm]) is lookup_op(method_nodes["bmm"])
    assert lookup_op(function_nodes[torch.transpose]) is lookup_op(
        method_nodes["transpose"]
    )
    assert lookup_op(function_nodes[torch.t]) is lookup_op(method_nodes["t"])
    assert lookup_op(function_nodes[torch.permute]) is lookup_op(
        method_nodes["permute"]
    )
    assert lookup_op(function_nodes[torch.reshape]) is lookup_op(
        method_nodes["reshape"]
    )
    assert lookup_op(function_nodes[torch.addmm]) is lookup_op(
        method_nodes["addmm"]
    )
    assert lookup_op(function_nodes[torch.split]) is lookup_op(
        method_nodes["split"]
    )
    assert lookup_op(function_nodes[torch.chunk]) is lookup_op(
        method_nodes["chunk"]
    )
    assert lookup_op(function_nodes[torch.clone]) is lookup_op(
        method_nodes["clone"]
    )
    assert lookup_op(function_nodes[torch.select]) is lookup_op(
        method_nodes["select"]
    )
    # The ATen default overload resolves to the same descriptor as the F.*
    # spelling: torch.export and eager graphs cost identically.
    assert lookup_op(function_nodes[F.scaled_dot_product_attention]) is lookup_op(
        function_nodes[_ATEN_SDPA]
    )


def test_resolved_targets_filters_missing_overloads() -> None:
    # A build without an overload registers the remaining spellings instead of
    # failing at import time.
    assert _resolved_targets(torch.add) == (torch.add,)
    assert _resolved_targets(torch.add, aten=(("no_such_op", "default"),)) == (torch.add,)
    transpose_int = _aten_overload("transpose", "int")
    assert transpose_int is not None
    assert _resolved_targets(
        torch.transpose, aten=(("transpose", "int"), ("no_such_op", "default"))
    ) == (torch.transpose, transpose_int)


def test_atten_overloads_resolve_to_the_canonical_descriptors() -> None:
    """Every exported layout/selection/copy overload lands on one descriptor."""

    class _AtenLayoutOps(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            a = x.view(2, 16)
            b = x.transpose(0, 1)
            c = x.permute(1, 0)
            d = x.flatten()
            e = x.reshape(4, 8)
            f = x.transpose(0, 1).contiguous()
            g = x.clone()
            h = x.detach()
            s = x.split(2, dim=0)
            k = x.chunk(2, dim=0)
            t = x.split([2, 2], dim=0)
            ex = x.expand(4, 8)
            se = x.select(0, 1)
            return a, b, c, d, e, f, g, h, s[0], k[0], t[1], ex, se

    x = torch.randn(4, 8)
    ep = torch.export.export(_AtenLayoutOps().eval(), (x,), strict=False)
    gm = ingest_model(ep)
    function_nodes, _ = _call_nodes(gm)
    modules = dict(gm.named_modules())

    expected: list[tuple[tuple[str, str], str, bool]] = [
        (("view", "default"), "reshape", True),
        (("reshape", "default"), "reshape", True),
        (("transpose", "int"), "transpose", True),
        (("permute", "default"), "permute", True),
        (("contiguous", "default"), "contiguous", True),
        (("split", "Tensor"), "split", True),
        (("split_with_sizes", "default"), "split", True),
        (("chunk", "default"), "chunk", True),
        # MKT-1349: clone and expand are liftable (guarded for clone).
        (("clone", "default"), "clone", True),
        (("expand", "default"), "expand", True),
        # MKT-1353: select.int is liftable.
        (("select", "int"), "select", True),
    ]
    seen: set[str] = set()
    for (name, overload), descriptor_name, liftable in expected:
        target = _aten_overload(name, overload)
        if target is None:
            continue
        node = function_nodes[target]
        descriptor = lookup_op(node)
        assert descriptor is OP_REGISTRY[descriptor_name]
        assert descriptor.liftable is liftable
        assert _is_algebraic_node(node, modules) is liftable
        seen.add(descriptor_name)
    # The export graph exercises every overload group above.
    assert {"reshape", "transpose", "permute", "contiguous", "split", "chunk", "clone", "expand", "select"} <= seen
    # detach is elided by canonicalization before the gate sees it.
    detach = _aten_overload("detach", "default")
    if detach is not None:
        assert lookup_op(function_nodes[detach]) is None


def test_lookup_op_unknown_targets_return_none() -> None:
    gm = _traced(_RegistryOps())
    function_nodes, method_nodes = _call_nodes(gm)
    # Unknown functions...
    assert lookup_op(function_nodes[torch.relu]) is not None  # registered in MKT-202
    # ...and functions whose __name__ collides with registered method names:
    # identity matching must keep them unknown.
    assert lookup_op(function_nodes[matmul]) is None
    assert lookup_op(function_nodes[view]) is None
    # Unknown methods, including elementwise method spellings that were never
    # registered (x.add(y) was not algebraic before the registry either).
    # MKT-1350 registers the sigmoid method spelling.
    for name in ("add", "sub", "mul", "div", "neg"):
        assert lookup_op(method_nodes[name]) is None
    assert lookup_op(method_nodes["sigmoid"]) is not None
    assert lookup_op(method_nodes["transpose"]) is not None  # method space works
    # Every non-call node kind resolves to None (placeholder, get_attr,
    # call_module, output).
    for node in gm.graph.nodes:
        if node.op not in ("call_function", "call_method"):
            assert lookup_op(node) is None


def test_lookup_op_rejects_non_node_inputs() -> None:
    for bad_input in (
        None,
        "add",
        42,
        3.14,
        ("call_function", torch.add),
        operator.add,
        torch.add,
        OP_REGISTRY["add"],
    ):
        assert lookup_op(bad_input) is None


def test_aten_default_overload_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """The defensive ATen overload resolver never raises at import time."""
    # A real ATen op resolves to its default overload.
    assert _aten_default_overload("scaled_dot_product_attention") is _ATEN_SDPA
    # Named overloads resolve too (``aten.transpose.int`` is not the default).
    assert _aten_overload("transpose", "int") is torch.ops.aten.transpose.int
    # An operator the build does not provide resolves to None...
    assert _aten_default_overload("no_such_markat_operator") is None
    assert _aten_overload("no_such_markat_operator", "int") is None
    # ...and so does a packet without the requested overload.
    monkeypatch.setattr(torch.ops.aten, "fake_packet", object(), raising=False)
    assert _aten_default_overload("fake_packet") is None
    assert _aten_overload("fake_packet", "int") is None


def test_unhashable_function_targets_are_treated_as_unknown() -> None:
    class _UnhashableCallable:
        __hash__ = None  # type: ignore[assignment]
        __name__ = "weird"

        def __call__(self, *args: Any) -> Any:
            return args[0] if args else None

    graph = fx.Graph()
    graph.placeholder("x")
    node = fx.Node(graph, "weird", "call_function", _UnhashableCallable(), (), {})
    with pytest.raises(TypeError):
        hash(node.target)
    assert lookup_op(node) is None
    assert _is_algebraic_node(node, {}) is False
    assert _legacy_is_algebraic_node(node, {}) is False


def test_malformed_method_targets_are_treated_as_unknown() -> None:
    # call_method targets must be str per the FX contract; nodes violating it
    # are built here by shallow-copying a real call_method node and swapping
    # the target. They must fall through to unknown, not crash.
    graph = fx.Graph()
    x = graph.placeholder("x")
    real = graph.call_method("reshape", (x,))

    unhashable = copy.copy(real)
    unhashable.target = [1, 2]
    with pytest.raises(TypeError):
        hash(unhashable.target)
    assert lookup_op(unhashable) is None

    non_str_hashable = copy.copy(real)
    non_str_hashable.target = 42
    assert lookup_op(non_str_hashable) is None

    for node in (unhashable, non_str_hashable):
        assert _is_algebraic_node(node, {}) is False
        assert _legacy_is_algebraic_node(node, {}) is False


def test_keyword_bearing_nodes_are_gated_by_the_pass_not_the_registry() -> None:
    gm = _traced(_RegistryOps())
    modules = dict(gm.named_modules())
    kwarg_nodes = [
        node
        for node in gm.graph.nodes
        if node.op in ("call_function", "call_method") and node.kwargs
    ]
    kinds = {
        (node.op, getattr(node.target, "__name__", node.target))
        for node in kwarg_nodes
    }
    assert kinds == {
        ("call_function", "add"),
        ("call_method", "transpose"),
        ("call_function", "split"),
        # MKT-1379: the fx tracer materialises F.layer_norm's default
        # weight/bias/eps as keywords; the validated spelling accepts them.
        ("call_function", "layer_norm"),
    }
    for node in kwarg_nodes:
        # The registry still resolves the target...
        assert lookup_op(node) is not None
        # ...and the lifting gate accepts exactly the documented keyword
        # whitelist: cat/split/chunk route ``dim`` as a keyword, an add
        # routes ``alpha`` (accepted only at numeric 1, MKT-1342), the
        # traced LayerNorm defaults pass the MKT-1379 spelling contract,
        # and everything else (a keyword transpose) stays opaque.
        kind = (node.op, getattr(node.target, "__name__", node.target))
        expected = (
            kind == ("call_function", "split")
            or kind == ("call_function", "layer_norm")
            or (kind == ("call_function", "add") and node.kwargs.get("alpha") == 1)
        )
        assert _is_algebraic_node(node, modules) is expected
        assert _legacy_is_algebraic_node(node, modules) is expected


def test_registry_descriptor_invariants() -> None:
    assert set(OP_REGISTRY) == {
        "add",
        "sub",
        "mul",
        "div",
        "neg",
        "matmul",
        "mm",
        "bmm",
        "transpose",
        "t",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "linear",
        "addmm",
        "expand",
        "select",
        "scaled_dot_product_attention",
        "getitem",
        "split",
        "chunk",
        "narrow",
        "clone",
        "conv1d",
        "conv1d_functional",
        "conv2d",
        "conv2d_functional",
        "conv3d",
        "conv3d_functional",
        "conv_transpose2d",
        "conv_transpose2d_functional",
        "layer_norm",
        "layer_norm_functional",
        "group_norm",
        "instance_norm",
        "rms_norm",
        "batch_norm",
        "batch_norm_functional",
        "multihead_attention",
        "fwht",
        "flatten",
        "relu",
        "gelu",
        "silu",
        "sigmoid",
        "unsqueeze",
        "squeeze",
        "unflatten",
        "cat",
        "einsum",
        "mean",
        "sum",
    }
    for name, descriptor in OP_REGISTRY.items():
        assert descriptor.name == name
        assert isinstance(descriptor.name, str) and descriptor.name.strip() != ""
        assert (
            descriptor.function_targets
            or descriptor.method_names
            or descriptor.module_targets
        )
        low, high = descriptor.arity
        assert low >= 1
        assert high is None or high >= low
        assert isinstance(descriptor.commutative, bool)
        assert isinstance(descriptor.batch_equivariant, bool)
        assert isinstance(descriptor.layout_only, bool)
        assert isinstance(descriptor.liftable, bool)
        assert isinstance(descriptor.pure, bool)
        assert descriptor.pure is True  # every registered op is side-effect free


def test_registry_semantic_flags() -> None:
    commutative = {name for name, d in OP_REGISTRY.items() if d.commutative}
    assert commutative == {"add", "mul"}
    layout_only = {name for name, d in OP_REGISTRY.items() if d.layout_only}
    assert layout_only == {
        "transpose",
        "t",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "expand",
        "select",
        "flatten",
        "unsqueeze",
        "squeeze",
        "unflatten",
        "narrow",
    }
    # The liftable subset is exactly the algebraic gate's accepted set; the
    # cost-only remainder is classified by the cost model only.
    liftable = {name for name, d in OP_REGISTRY.items() if d.liftable}
    assert liftable == {
        "add",
        "sub",
        "mul",
        "div",
        "neg",
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "clone",
        "expand",
        "select",
        "transpose",
        "t",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "linear",
        "flatten",
        "relu",
        "gelu",
        "silu",
        "sigmoid",
        "unsqueeze",
        "squeeze",
        "unflatten",
        "cat",
        "einsum",
        "getitem",
        "split",
        "chunk",
        "conv1d_functional",
        "conv2d_functional",
        "conv3d_functional",
        "conv_transpose2d_functional",
        # MKT-1379 / MKT-1702 / MKT-1704: whole-block functional forms are liftable citizens.
        "scaled_dot_product_attention",
        "layer_norm_functional",
        "batch_norm_functional",
    }
    batch_equivariant = {name for name, d in OP_REGISTRY.items() if d.batch_equivariant}
    assert batch_equivariant == {
        "add",
        "sub",
        "mul",
        "div",
        "neg",
        "matmul",
        "contiguous",
        "linear",
        "relu",
        "gelu",
        "silu",
        "sigmoid",
        "clone",
        # The call_module descriptors keep their per-sample meaning under a
        # prepended batch axis (eval-mode norms use running statistics);
        # multihead_attention interprets a prepended axis as sequence.
        "conv1d",
        "conv1d_functional",
        "conv2d",
        "conv2d_functional",
        "conv3d",
        "conv3d_functional",
        "conv_transpose2d",
        "conv_transpose2d_functional",
        "fwht",  # the FWHT acts on the last axis only: per-sample meaning survives a prepended batch axis
        "layer_norm",
        "layer_norm_functional",
        "group_norm",
        "instance_norm",
        "rms_norm",
        "batch_norm",
        "batch_norm_functional",
    }
    # Exact-rank contractions and dim-indexed layout ops are not equivariant
    # under a prepended batch dimension.
    for name in ("mm", "bmm", "transpose", "t", "permute", "reshape", "view",
                 "flatten", "unsqueeze", "squeeze", "unflatten", "expand", "select", "multihead_attention"):
        assert OP_REGISTRY[name].batch_equivariant is False
    # Metadata modelling boundaries: layout ops cost no arithmetic,
    # contiguous()/clone model their dense copy, linear defers to matmul+add,
    # and selection ops (getitem/split/chunk) do no arithmetic with output
    # shapes that are not derivable from inputs alone.
    for name in (
        "transpose",
        "t",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "clone",
        "expand",
        "select",
        "getitem",
        "split",
        "chunk",
    ):
        assert OP_REGISTRY[name].flops_fn is not None
    assert OP_REGISTRY["view"].mem_bytes_fn is None
    assert OP_REGISTRY["expand"].mem_bytes_fn is None
    assert OP_REGISTRY["select"].mem_bytes_fn is None
    assert OP_REGISTRY["contiguous"].mem_bytes_fn is not None
    assert OP_REGISTRY["clone"].mem_bytes_fn is not None
    assert OP_REGISTRY["linear"].flops_fn is None
    assert OP_REGISTRY["linear"].mem_bytes_fn is None
    assert OP_REGISTRY["matmul"].flops_fn is not None
    assert OP_REGISTRY["addmm"].flops_fn is not None
    assert OP_REGISTRY["addmm"].mem_bytes_fn is None
    # The SDPA causal factor depends on call kwargs and fused kernels avoid
    # materializing the score matrix: both stay cost-model decisions.
    assert OP_REGISTRY["scaled_dot_product_attention"].flops_fn is None
    assert OP_REGISTRY["scaled_dot_product_attention"].mem_bytes_fn is None
    for name in ("getitem", "split", "chunk"):
        assert OP_REGISTRY[name].mem_bytes_fn is None


#: The exact reviewed liftable set. A new liftable descriptor must land here
#: AND satisfy the stride-transparency checks below; until then the contract
#: test fails, so a future entry cannot silently bypass the contiguous fold.
_REVIEWED_LIFTABLE_NAMES = frozenset(
    {
        "add",
        "sub",
        "mul",
        "div",
        "neg",
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "clone",
        "expand",
        "select",
        "transpose",
        "t",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "linear",
        "flatten",
        "relu",
        "gelu",
        "silu",
        "sigmoid",
        "unsqueeze",
        "squeeze",
        "unflatten",
        "cat",
        "einsum",
        "getitem",
        "split",
        "chunk",
        "conv1d_functional",
        "conv2d_functional",
        "conv3d_functional",
        "conv_transpose2d_functional",
        # MKT-1379 / MKT-1702 / MKT-1704: whole-block functional forms enter the reviewed set
        # consciously -- ATen/functional stride-transparent ops
        # (values only, never raw pointers), and neither models a dense
        # copy or carries a call_module spelling.
        "scaled_dot_product_attention",
        "layer_norm_functional",
        "batch_norm_functional",
    }
)

#: Interpreter-stable module provenance for plain liftable callables
#: (``operator.add`` reports ``_operator`` on CPython, ``operator`` elsewhere).
_TRANSPARENT_CALLABLE_MODULES = frozenset({"torch", "torch.nn", "operator", "_operator"})


def _liftable_callable_is_stride_transparent(target: Any) -> bool:
    """True when one liftable ``call_function`` target is stride-transparent.

    ATen overloads are transparent by construction; a raw-pointer plugin
    overload is rejected by its op namespace, NOT by ``__module__`` prefix --
    a plugin op reports a torch-prefixed module (``torch._ops.<ns>``), so a
    naive prefix check alone would admit it. Any other callable must come
    from ``torch``, ``torch.*``, or the standard ``operator`` layer (never
    sibling packages like ``torchvision.*`` or ``torchaudio.*``).
    """
    if isinstance(target, torch._ops.OpOverload):
        return target.namespace == "aten"
    module = getattr(target, "__module__", "") or ""
    return module in _TRANSPARENT_CALLABLE_MODULES or module.startswith("torch.")


def _liftable_transparency_violations(
    entries: Any,
) -> list[str]:
    """Enumerate ``(name, descriptor)`` pairs and report contract violations.

    The predicate ``tests/test_ops_registry.py`` pins for every
    ``liftable=True`` descriptor:

    - its name is in the reviewed liftable set (closed list);
    - its ``call_module`` spelling is exactly ``nn.Linear`` (only liftable
      module), it carries no second liftable module spelling;
    - every ``call_function`` target is an ATen-namespace overload or a
      ``torch``/``torch.*``/operator-layer callable (never a plugin overload);
    - it models no dense-copy traffic unless it is ``contiguous`` or
      ``clone`` (the guarded materializers, each behind its
      opaque-consumer gate).
    """
    violations: list[str] = []
    for name, descriptor in entries:
        if not descriptor.liftable:
            continue
        if name not in _REVIEWED_LIFTABLE_NAMES:
            violations.append(f"{name}: liftable name outside the reviewed set")
        if descriptor.module_targets and not (
            name == "linear" and descriptor.module_targets == (nn.Linear,)
        ):
            violations.append(
                f"{name}: liftable call_module spelling other than exact nn.Linear"
            )
        for target in descriptor.function_targets:
            if not _liftable_callable_is_stride_transparent(target):
                violations.append(
                    f"{name}: liftable function target {target!r} is not an "
                    "ATen/functional spelling"
                )
        if (
            descriptor.layout_only
            and descriptor.mem_bytes_fn is not None
            and name not in ("contiguous", "clone")
        ):
            violations.append(f"{name}: second materializing layout op")
        if descriptor.mem_bytes_fn is _copy_mem_bytes and name not in ("contiguous", "clone"):
            violations.append(f"{name}: liftable descriptor models a dense copy")
    return violations


def test_liftable_descriptors_are_layout_transparent() -> None:
    """MKT-214: only stride-transparent ops may carry ``liftable=True``.

    ``pass_runner._is_load_bearing_contiguous`` folds ``contiguous(x) == x``
    behind an all-liftable consumer set. That fold is value-preserving only
    because every liftable descriptor is layout-transparent: an ATen or
    functional op whose semantics never observe strides, or exact
    ``nn.Linear`` -- the only liftable ``call_module`` spelling. A composite
    module or plugin op that reads raw pointers must stay cost-only
    (``liftable=False``); registering it ``liftable`` would let the gate fold
    away a load-bearing copy.
    """
    assert _liftable_transparency_violations(OP_REGISTRY.items()) == []
    actual_liftable = {name for name, desc in OP_REGISTRY.items() if desc.liftable}
    assert actual_liftable == _REVIEWED_LIFTABLE_NAMES


def _probe_plugin_overload() -> Any:
    """Register (once) and return a non-ATen plugin ``OpOverload``."""
    if not torch._C._dispatch_has_kernel("mutprobe::read_raw_schedule"):
        @torch.library.custom_op("mutprobe::read_raw_schedule", mutates_args=())
        def _read_raw(q: torch.Tensor) -> torch.Tensor:
            # Raw-pointer consumer shape: opaque kernel, never traced here.
            return q

    return torch.ops.mutprobe.read_raw_schedule.default


def test_liftable_invariant_mutation_probe() -> None:
    """Review mutation probe: each hazard shape must be rejected (A/B/C/D/E).

    Each hazard is injected into an in-memory copy of the registry inputs and
    must be flagged by exactly the rule designed for it:

    - A: a liftable raw-pointer plugin ``call_function`` (and a ``torchvision``
      prefix-collision callable) under an already-reviewed name -- only the
      callable-provenance rule catches it;
    - B: a liftable materializing non-layout op under an already-reviewed
      name -- only the dense-copy rule catches it;
    - C: a liftable composite ``call_module`` other than exact ``nn.Linear``
      under an already-reviewed name -- only the module-target rule catches it;
    - D: a second materializing layout op under an already-reviewed name --
      caught by the materializing-layout rule;
    - E: a liftable view-like op under a new name -- only the closed
      reviewed-set rule catches it.

    The unmodified registry passes the contract test
    (``test_liftable_descriptors_are_layout_transparent``).
    """
    plugin = _probe_plugin_overload()
    assert isinstance(plugin, torch._ops.OpOverload)
    assert plugin.namespace != "aten"

    def _fake_torchvision_callable(x: torch.Tensor) -> torch.Tensor:
        return x

    _fake_torchvision_callable.__module__ = "torchvision.ops.deform_conv"

    # The provenance predicate directly: ATen overloads and torch/operator
    # layer callables are transparent; plugin overloads and sibling
    # ``torchvision.*`` packages are not.
    assert _liftable_callable_is_stride_transparent(torch.ops.aten.add.default)
    assert _liftable_callable_is_stride_transparent(torch.nn.functional.linear)
    assert _liftable_callable_is_stride_transparent(torch.add)
    assert _liftable_callable_is_stride_transparent(operator.add)
    assert not _liftable_callable_is_stride_transparent(plugin)
    assert not _liftable_callable_is_stride_transparent(_fake_torchvision_callable)

    # Case A1: plugin call_function, liftable, reviewed name ("linear").
    hazard_a = list(OP_REGISTRY.items()) + [
        ("linear", OpDescriptor(name="linear", function_targets=(plugin,)))
    ]
    violations_a = _liftable_transparency_violations(hazard_a)
    assert len(violations_a) == 1, violations_a
    assert "function target" in violations_a[0]

    # Case A2: sibling torch-prefixed package ("torchvision.*"), reviewed name.
    hazard_a2 = list(OP_REGISTRY.items()) + [
        ("linear", OpDescriptor(name="linear", function_targets=(_fake_torchvision_callable,)))
    ]
    violations_a2 = _liftable_transparency_violations(hazard_a2)
    assert len(violations_a2) == 1, violations_a2
    assert "function target" in violations_a2[0]

    # Case B: materializing non-layout op, liftable, reviewed name ("cat").
    hazard_b = list(OP_REGISTRY.items()) + [
        ("cat", OpDescriptor(name="cat", function_targets=(torch.cat,), mem_bytes_fn=_copy_mem_bytes))
    ]
    violations_b = _liftable_transparency_violations(hazard_b)
    assert len(violations_b) == 1, violations_b
    assert "dense copy" in violations_b[0]

    # Case C: composite call_module other than exact nn.Linear, reviewed name.
    hazard_c = list(OP_REGISTRY.items()) + [
        ("relu", OpDescriptor(name="relu", module_targets=(nn.ReLU,)))
    ]
    violations_c = _liftable_transparency_violations(hazard_c)
    assert len(violations_c) == 1, violations_c
    assert "call_module spelling" in violations_c[0]

    # Case D: second materializing layout op (custom mem_bytes_fn), reviewed name.
    hazard_d = list(OP_REGISTRY.items()) + [
        (
            "view",
            OpDescriptor(
                name="view",
                method_names=("view",),
                layout_only=True,
                mem_bytes_fn=lambda shapes, db: 1.0,
            ),
        )
    ]
    violations_d = _liftable_transparency_violations(hazard_d)
    assert len(violations_d) == 1, violations_d
    assert "second materializing layout op" in violations_d[0]

    # Case E: view-like op (layout-only, moves no data), new name.
    hazard_e = list(OP_REGISTRY.items()) + [
        ("rview", OpDescriptor(name="rview", method_names=("mview",), layout_only=True))
    ]
    violations_e = _liftable_transparency_violations(hazard_e)
    assert len(violations_e) == 1, violations_e
    assert "outside the reviewed set" in violations_e[0]


def test_registry_and_descriptors_are_immutable() -> None:
    descriptor = OP_REGISTRY["add"]
    with pytest.raises(TypeError):
        OP_REGISTRY["add"] = descriptor  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        descriptor.name = "renamed"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        descriptor.function_targets.append(operator.sub)  # type: ignore[attr-defined]
    assert isinstance(hash(descriptor), int)
    assert OP_REGISTRY["add"] is descriptor


def test_descriptor_validation_rejects_invalid_definitions() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        OpDescriptor(name="", function_targets=(operator.add,))
    with pytest.raises(ValueError, match="call form"):
        OpDescriptor(name="orphan")
    with pytest.raises(ValueError, match="call form"):
        OpDescriptor(name="orphan", function_targets=(), method_names=())
    with pytest.raises(ValueError, match="arity"):
        OpDescriptor(name="zero_min", method_names=("f",), arity=(0, 2))
    with pytest.raises(ValueError, match="arity"):
        OpDescriptor(name="inverted", method_names=("f",), arity=(3, 2))
    with pytest.raises(ValueError, match="liftable=True"):
        OpDescriptor(
            name="bad_liftable_blocker",
            method_names=("f",),
            liftable=True,
            lift_blocker="missing_module_lifter",
        )
    with pytest.raises(ValueError, match="liftable=False"):
        OpDescriptor(name="missing_blocker", method_names=("f",), liftable=False)
    with pytest.raises(ValueError, match="liftable=False"):
        OpDescriptor(
            name="unknown_blocker",
            method_names=("f",),
            liftable=False,
            lift_blocker="not_a_real_reason",
        )
    # Valid boundaries.
    cost_only_valid = OpDescriptor(
        name="cost_only_valid",
        method_names=("f",),
        liftable=False,
        lift_blocker="missing_egraph_lowering",
    )
    assert cost_only_valid.lift_blocker == "missing_egraph_lowering"
    variadic = OpDescriptor(name="variadic", method_names=("f",), arity=(2, None))
    assert variadic.arity == (2, None)
    exact = OpDescriptor(name="exact", function_targets=(operator.add,), arity=(2, 2))
    assert exact.arity == (2, 2)


def test_metadata_callables_match_cost_model_conventions() -> None:
    # Elementwise: one flop per output element (largest input), read every
    # input once and write the output once.
    assert _elementwise_flops([(4, 8), (4, 8)]) == 32.0
    assert _elementwise_flops([(2, 4, 8), (8,)]) == 64.0
    assert _elementwise_flops([None, (4, 8)]) == 32.0
    assert _elementwise_flops([]) == 0.0
    assert _elementwise_mem_bytes([(4, 8), (4, 8)], 4) == (32 + 32 + 32) * 4
    # Matmul: 2 * out_numel * k, identical to RooflineCostModel.matmul_flops.
    cost_model = RooflineCostModel()
    shape_cases = (
        ((4, 8), (8, 16)),
        ((4, 8), (8,)),  # matrix-vector
        ((8,), (8,)),  # dot product
        ((8,), (8, 16)),  # vector-matrix
        ((2, 4, 8), (2, 8, 16)),  # batched
        ((2, 4, 8), (1, 8, 16)),  # broadcast batch
        ((3, 2, 4, 8), (8, 16)),  # extra leading batch dims on the left
        ((4, 8), (2, 8, 16)),  # extra leading batch dims on the right
    )
    for shape_a, shape_b in shape_cases:
        assert _matmul_flops([shape_a, shape_b]) == cost_model.matmul_flops(
            shape_a, shape_b
        )
    assert _matmul_flops([None, (8, 16)]) == 0.0
    assert _matmul_flops([(4, 8), None]) == 0.0
    assert _matmul_flops([(), (8, 16)]) == 0.0
    assert _matmul_flops([(4, 8)]) == 0.0
    # The output-size helper carries its own guards for direct callers.
    assert _matmul_out_numel([None, (8, 16)]) == 0
    assert _matmul_out_numel([(4, 8)]) == 0
    assert _matmul_out_numel([(), (8, 16)]) == 0
    assert _matmul_out_numel([(4, 8), (8, 16)]) == 64
    assert _matmul_mem_bytes([(4, 8), (8, 16)], 4) == (32 + 128 + 64) * 4
    assert _matmul_mem_bytes([None, (8, 16)], 4) == 0.0
    assert _matmul_mem_bytes([(4, 8)], 4) == 0.0
    # Layout ops: no arithmetic; contiguous() models its read + write copy.
    assert _zero_flops([(4, 8)]) == 0.0
    assert _copy_mem_bytes([(4, 8)], 4) == 2 * 32 * 4
    assert _copy_mem_bytes([], 4) == 0.0
    # addmm: contract the last two operands (bias first), no contraction
    # for fewer than three shapes.
    assert _addmm_flops([(16,), (4, 8), (8, 16)]) == 2.0 * 4 * 16 * 8
    assert _addmm_flops([(16,), (4, 8), (8, 16)]) == cost_model.matmul_flops(
        (4, 8), (8, 16)
    )
    # A shapeless broadcast bias does not affect the contraction...
    assert _addmm_flops([None, (4, 8), (8, 16)]) == 2.0 * 4 * 16 * 8
    # ...but a shapeless contraction operand models no FLOPs.
    assert _addmm_flops([(16,), (4, 8), None]) == 0.0
    assert _addmm_flops([(4, 8), (8, 16)]) == 0.0
    assert _addmm_flops([]) == 0.0


def test_symbolic_dims_fall_back_to_nominal_size() -> None:
    class _SymDim:
        def __int__(self) -> int:
            raise ValueError("symbolic")

    assert _safe_dim(_SymDim()) == 64
    assert _safe_dim(None) == 64
    assert _safe_dim(0) == 1
    assert _numel(None) == 0
    assert _numel((4, _SymDim())) == 256
    assert _elementwise_flops([(4, _SymDim())]) == 256.0
    # Batch dims that cannot be coerced follow the same nominal-size rule,
    # whether the symbol sits in an M dim...
    sym = _SymDim()
    assert _matmul_flops([(2, sym, 8), (2, 8, 16)]) == 2.0 * 2 * 64 * 16 * 8
    # ...or in a broadcast batch dim.
    assert _matmul_flops([(2, sym, 4, 8), (2, 3, 8, 16)]) == 2.0 * 128 * 4 * 16 * 8


def test_is_algebraic_node_matches_pre_registry_gate_for_every_node() -> None:
    for model in (_RegistryOps(), _SoftmaxHead()):
        gm = _traced(model)
        modules = dict(gm.named_modules())
        for node in gm.graph.nodes:
            assert _is_algebraic_node(node, modules) is _legacy_is_algebraic_node(
                node, modules
            )


def test_is_algebraic_node_expected_results() -> None:
    gm = _traced(_RegistryOps())
    modules = dict(gm.named_modules())
    function_nodes, method_nodes = _call_nodes(gm)
    for target in (
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.neg,
        operator.matmul,
        torch.add,
        torch.sub,
        torch.mul,
        torch.div,
        torch.neg,
        torch.matmul,
        torch.mm,
        torch.bmm,
        torch.addmm,
        torch.clone,
        torch.select,
        torch.transpose,
        torch.t,
        torch.permute,
        torch.reshape,
        F.linear,
        torch.relu,
        torch.sigmoid,
    ):
        assert _is_algebraic_node(function_nodes[target], modules) is True
        assert _legacy_is_algebraic_node(function_nodes[target], modules) is True
    for name in (
        "matmul",
        "bmm",
        "mm",
        "addmm",
        "sigmoid",
        "clone",
        "expand",
        "select",
        "transpose",
        "t",
        "permute",
        "reshape",
        "view",
        "contiguous",
    ):
        assert _is_algebraic_node(method_nodes[name], modules) is True
    # Method spellings of elementwise ops were never algebraic and stay so
    # (the sigmoid method spelling lifts since MKT-1350, asserted above).
    for name in ("add", "sub", "mul", "div", "neg"):
        assert _is_algebraic_node(method_nodes[name], modules) is False
    # MKT-1379: the whole-block SDPA spellings and functional LayerNorm
    # resolve to liftable descriptors and pass the gate under the validated
    # spelling contract (the traced nodes carry only omitted defaults).
    for target in (
        F.scaled_dot_product_attention,
        _ATEN_SDPA,
        F.layer_norm,
    ):
        assert lookup_op(function_nodes[target]) is not None
        assert lookup_op(function_nodes[target]).liftable is True
        assert _is_algebraic_node(function_nodes[target], modules) is True
        assert _legacy_is_algebraic_node(function_nodes[target], modules) is True
    # Selection and tuple-value forms lower into the e-graph (MKT-205).
    for target in (operator.getitem, torch.split, torch.chunk):
        assert lookup_op(function_nodes[target]) is not None
        assert _is_algebraic_node(function_nodes[target], modules) is True
        assert _legacy_is_algebraic_node(function_nodes[target], modules) is True
    for name in ("split", "chunk"):
        assert lookup_op(method_nodes[name]) is not None
        assert _is_algebraic_node(method_nodes[name], modules) is True
        assert _legacy_is_algebraic_node(method_nodes[name], modules) is True
    # Unknown functions stay unknown even when their __name__ collides.
    assert _is_algebraic_node(function_nodes[matmul], modules) is False
    assert _is_algebraic_node(function_nodes[view], modules) is False
    # Module calls: exact nn.Linear only.
    module_nodes = {n.target: n for n in gm.graph.nodes if n.op == "call_module"}
    assert _is_algebraic_node(module_nodes["lin"], modules) is True
    assert _is_algebraic_node(module_nodes["act"], modules) is False
    # Non-call nodes stay opaque.
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "get_attr", "output"):
            assert _is_algebraic_node(node, modules) is False


def test_is_algebraic_node_on_mixed_module_graph() -> None:
    gm = _traced(_SoftmaxHead())
    modules = dict(gm.named_modules())
    nodes = {node.name: node for node in gm.graph.nodes}
    assert _is_algebraic_node(nodes["head"], modules) is True  # nn.Linear module
    assert _is_algebraic_node(nodes["size"], modules) is False  # unknown method
    assert _is_algebraic_node(nodes["reshape"], modules) is True  # registered form
    assert _is_algebraic_node(nodes["softmax"], modules) is False  # kwargs + unknown


def test_call_module_targets_resolve_by_type_identity() -> None:
    """call_module targets resolve through exact module-type identity."""

    class _LinearSubclass(nn.Linear):
        """A Linear subclass must miss the exact-type module matching."""

    class _Modules(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 4)
            self.conv = nn.Conv2d(3, 4, 3)
            self.ln = nn.LayerNorm(4)
            self.gn = nn.GroupNorm(2, 4)
            self.bn = nn.BatchNorm2d(4)
            self.mha = nn.MultiheadAttention(4, 2, batch_first=True)
            # Not meaningfully costed/described anywhere: stays unregistered.
            self.act = nn.ReLU()
            self.sub = _LinearSubclass(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv(x)
            h = self.bn(self.gn(h))
            attn, _ = self.mha(h, h, h, need_weights=False)
            return self.act(self.ln(self.lin(attn))) + self.sub(x)

    gm = _traced(_Modules().eval())
    modules = dict(gm.named_modules())
    by_target = {n.target: n for n in gm.graph.nodes if n.op == "call_module"}
    assert lookup_op(by_target["lin"], modules) is OP_REGISTRY["linear"]
    assert lookup_op(by_target["conv"], modules) is OP_REGISTRY["conv2d"]
    assert lookup_op(by_target["ln"], modules) is OP_REGISTRY["layer_norm"]
    assert lookup_op(by_target["gn"], modules) is OP_REGISTRY["group_norm"]
    assert lookup_op(by_target["bn"], modules) is OP_REGISTRY["batch_norm"]
    assert lookup_op(by_target["mha"], modules) is OP_REGISTRY["multihead_attention"]
    assert lookup_op(by_target["act"], modules) is None
    # A module table that does not contain the node's target stays unresolved.
    assert lookup_op(by_target["lin"], {"other": nn.Linear(8, 4)}) is None
    # Without a module table the call_module spelling stays unresolved.
    assert lookup_op(by_target["lin"]) is None
    # Type identity, not isinstance: a Linear subclass deliberately misses,
    # exactly like the lifting gate's exact-``nn.Linear`` check.
    graph = fx.Graph()
    x = graph.placeholder("x")
    sub_node = graph.call_module("sub", (x,))
    graph.output(sub_node)
    root = nn.Module()
    root.sub = _LinearSubclass(8, 4)  # type: ignore[attr-defined]
    fx.GraphModule(root, graph)
    assert lookup_op(sub_node, {"sub": _LinearSubclass(8, 4)}) is None
    assert lookup_op(sub_node, {"sub": nn.Linear(8, 4)}) is OP_REGISTRY["linear"]


def test_lookup_module_op_accepts_subclasses_and_refuses_unregistered_types() -> None:
    """The metadata/cost module resolver is subclass-aware; unknown stays ``None``."""
    from markat.ir.ops_registry import lookup_module_op

    class _LinearSubclass(nn.Linear):
        pass

    assert lookup_module_op(nn.Linear(8, 4)) is OP_REGISTRY["linear"]
    assert lookup_module_op(_LinearSubclass(8, 4)) is OP_REGISTRY["linear"]
    # The most-derived registered base wins even through a deeper hierarchy.
    assert lookup_module_op(nn.Conv2d(3, 4, 3)) is OP_REGISTRY["conv2d"]
    # A module type with no descriptor, an unresolved target, and a sibling
    # norm that was never registered all stay unknown.
    assert lookup_module_op(nn.ReLU()) is None
    assert lookup_module_op(None) is None
    assert lookup_module_op(nn.BatchNorm3d(4)) is None


def test_linear_call_module_shares_the_function_descriptor() -> None:
    """The nn.Linear call_module and F.linear call_function spellings unify."""

    class _LinearAndFn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 4)
            self.register_buffer("w", torch.randn(8, 4))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.lin(x), F.linear(x, self.w)

    gm = _traced(_LinearAndFn().eval())
    modules = dict(gm.named_modules())
    module_node = next(n for n in gm.graph.nodes if n.op == "call_module")
    function_node = next(
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is F.linear
    )
    assert lookup_op(module_node, modules) is lookup_op(function_node)
    assert lookup_op(module_node, modules) is OP_REGISTRY["linear"]


def test_linear_module_metadata_is_registry_derived(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Linear call_module node's shape metadata comes from the registry hit.

    The static symbolic path (no example inputs) exercises the propagation
    chain directly. Blank out the registry lookup: the node must fall to the
    keep-input-shape fallback (last dim = ``in_features``), proving the
    ``out_features`` metadata is produced by the registry dispatch.
    """
    import markat.frontend.metadata as metadata_module

    gm = _traced(nn.Sequential(nn.Linear(8, 16)).eval())
    metadata_module.propagate_symbolic_shapes(gm)
    lin_node = next(n for n in gm.graph.nodes if n.op == "call_module")
    assert lin_node.meta["markat_shape"][-1] == 16
    assert lin_node.meta["markat_dtype"] is torch.float32

    blank_gm = _traced(nn.Sequential(nn.Linear(8, 16)).eval())
    monkeypatch.setattr(metadata_module, "lookup_op", lambda node, modules=None: None)
    monkeypatch.setattr(metadata_module, "lookup_module_op", lambda module: None)
    metadata_module.propagate_symbolic_shapes(blank_gm)
    blank_node = next(n for n in blank_gm.graph.nodes if n.op == "call_module")
    assert blank_node.meta["markat_shape"][-1] == 8



def test_flatten_spellings_unify_on_one_liftable_descriptor() -> None:
    """torch.flatten, Tensor.flatten, and aten.flatten.using_ints unify."""

    class _FlattenOps(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            a = torch.flatten(x)
            b = x.flatten(1)
            c = x.flatten(start_dim=1, end_dim=2)
            return a, b, c

    gm = _traced(_FlattenOps().eval())
    function_nodes, method_nodes = _call_nodes(gm)
    flatten_descriptor = OP_REGISTRY["flatten"]
    assert lookup_op(function_nodes[torch.flatten]) is flatten_descriptor
    assert lookup_op(method_nodes["flatten"]) is flatten_descriptor
    assert flatten_descriptor.layout_only is True
    assert flatten_descriptor.pure is True
    assert flatten_descriptor.liftable is True

    # The exported spelling joins the same descriptor.
    aten_flatten = _aten_overload("flatten", "using_ints")
    if aten_flatten is not None:
        ep = torch.export.export(_FlattenOps().eval(), (torch.randn(2, 3, 4),), strict=False)
        exported_gm = ingest_model(ep)
        exported_nodes = [
            n
            for n in exported_gm.graph.nodes
            if n.op == "call_function" and n.target is aten_flatten
        ]
        assert exported_nodes
        assert lookup_op(exported_nodes[0]) is flatten_descriptor

    # Liftable per the same rules as view/reshape: the algebraic gate accepts
    # a kwargs-free flatten call exactly like a reshape call.
    from markat.egraph.pass_runner import _is_algebraic_node

    modules = dict(gm.named_modules())
    assert _is_algebraic_node(function_nodes[torch.flatten], modules) is True
    assert _is_algebraic_node(method_nodes["flatten"], modules) is True


def test_flatten_is_not_costed_as_unknown_op() -> None:
    """A flatten node costs like the other metadata-only layout ops."""
    from markat.frontend.metadata import propagate_metadata

    class _Flatten(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.flatten(x, 1)

    gm = _traced(_Flatten().eval())
    propagate_metadata(gm, (torch.randn(4, 8, 2),))
    node = next(
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.flatten
    )
    flops, mem = RooflineCostModel().estimate_node_cost(node, {})
    # The unknown-op fallback charges one flop per output element (64.0);
    # the layout-op class charges none.
    assert flops == 0.0
    assert mem == 0.15 * 64 * 4


def test_flatten_metadata_propagates_the_collapsed_extent() -> None:
    """flatten(2) collapses its run of dimensions, symbols included."""
    from torch.export import Dim

    from markat.frontend.metadata import _flatten_output_shape, propagate_metadata

    class _Flatten(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.flatten(2)

    # Concrete extents: (2, 3, 4, 5) flatten(2) -> (2, 3, 20).
    gm = _traced(_Flatten().eval())
    propagate_metadata(gm, (torch.randn(2, 3, 4, 5),))
    node = next(
        n for n in gm.graph.nodes if n.op == "call_method" and n.target == "flatten"
    )
    assert node.meta["markat_shape"] == (2, 3, 20)

    # A declared batch symbol survives the collapse.
    batch = sympy.Symbol("batch", integer=True, positive=True)
    dm_gm = _traced(_Flatten().eval())
    propagate_metadata(
        dm_gm,
        (torch.randn(2, 3, 4, 5),),
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=8)}},
    )
    dm_node = next(
        n
        for n in dm_gm.graph.nodes
        if n.op == "call_method" and n.target == "flatten"
    )
    assert dm_node.meta["markat_shape"] == (batch, 3, 20)

    assert _flatten_output_shape((batch, 8, 4, 2), 2, -1) == (batch, 8, 8)
    assert _flatten_output_shape((batch, 8, 4, 2), 1, 2) == (batch, 32, 2)
    assert _flatten_output_shape((4, 8), 0, -1) == (32,)
    # Malformed bounds keep the caller on the input-shape fallback.
    assert _flatten_output_shape((4, 8), 2, 3) is None
    assert _flatten_output_shape((4, 8), "1", 2) is None
    assert _flatten_output_shape((), 0, -1) is None
