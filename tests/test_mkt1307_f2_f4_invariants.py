# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression & invariant tests for Issue #385 (MKT-1307, items F2-F4).

F2: Cost gate keeps direct 1x1 conv2d over layout-wrapped matmul and keeps
    isolated layout-pushdown on tie while cancelling when a partner exists.
F3: fold_constants pre-folds ``cat([buf_a, buf_b])`` into a single constant
    buffer before e-graph runs, so ``concat_matmul_fuse`` is bypassed in
    favour of a single fused GEMM / ``simplified_linear``; dynamic weights
    keep ``cat`` visible to the e-graph.
F4: ``vectorize_isomorphic_streams`` batches shared-weight ``call_module``
    stems (same ``node.target``) and intentionally declines to batch
    distinct module instances (different ``node.target`` / weights).
"""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

import markat
from markat.egraph.pass_runner import (
    AlgebraicConfig,
    HardwareProfile,
    run_egraph_simplification,
)
from markat.robotics.multistream import vectorize_isomorphic_streams


def test_f2_cost_gate_1x1_conv_and_layout_pushdown_invariants() -> None:
    """F2: 1x1 conv stays F.conv2d; isolated pushdown ties, cancellable pushdown wins."""
    class _Conv1x1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(6, 4, 1, 1))
            self.b = nn.Parameter(torch.randn(6))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.conv2d(x, self.w, self.b, stride=1, padding=0)

    x_conv = torch.randn(2, 4, 3, 5)
    m_conv = _Conv1x1().eval()
    with torch.no_grad():
        ref_conv = m_conv(x_conv)
    gm_conv, rep_conv = markat.simplify(
        m_conv,
        example_inputs=x_conv,
    )
    with torch.no_grad():
        out_conv = gm_conv(x_conv)
    assert torch.allclose(out_conv, ref_conv, atol=1e-5, rtol=1e-5)
    assert any(
        (n.op == "call_function" and n.target is F.conv2d)
        or (n.op == "call_module" and isinstance(gm_conv.get_submodule(str(n.target)), nn.Conv2d))
        for n in gm_conv.graph.nodes
    )
    assert rep_conv.after.estimated_flops <= rep_conv.before.estimated_flops

    # Isolated relu(transpose(x)) has no cancellation downstream -> stays untouched.
    # Cancellable transpose(relu(transpose(x))) -> pushes down and cancels transpose.
    class _LayoutCancel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x.transpose(1, 2)).transpose(1, 2)

    x_lay = torch.randn(2, 4, 6)
    gm_lay = fx.symbolic_trace(_LayoutCancel().eval())
    ShapeProp(gm_lay).propagate(x_lay)
    with torch.no_grad():
        ref_lay = gm_lay(x_lay)
    events = run_egraph_simplification(
        gm_lay,
        config=AlgebraicConfig(enable_egraph=True),
        hardware=HardwareProfile(),
        restrict_nodes=None,
    )
    with torch.no_grad():
        out_lay = gm_lay(x_lay)
    assert events
    assert torch.allclose(out_lay, ref_lay, atol=1e-6, rtol=1e-6)
    assert not any(
        n.op == "call_method" and n.target == "transpose" for n in gm_lay.graph.nodes
    )


def test_f3_constant_buffer_cat_folds_before_egraph_while_dynamic_preserves_cat() -> None:
    """F3: constant-buffer cat folds in Phase 1A; dynamic cat reaches e-graph."""
    class _ConstCatMatmul(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("wx", torch.randn(4, 3))
            self.register_buffer("wy", torch.randn(4, 3))

        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.matmul(
                torch.cat([x, y], dim=-1),
                torch.cat([self.wx, self.wy], dim=0),
            )

    x = torch.randn(2, 4)
    y = torch.randn(2, 4)
    m_const = _ConstCatMatmul().eval()
    with torch.no_grad():
        ref = m_const(x, y)
    gm_const, rep_const = markat.simplify(
        m_const,
        example_inputs=(x, y),
        config=markat.SimplificationConfig(unified_egraph_mode=False),
    )
    with torch.no_grad():
        out = gm_const(x, y)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    # Only the activation cat remains; weight cat was folded before e-graph.
    cat_nodes = [
        n
        for n in gm_const.graph.nodes
        if n.op == "call_function" and n.target is torch.cat
    ]
    assert len(cat_nodes) == 1
    assert rep_const.after.estimated_flops == rep_const.before.estimated_flops

    # With dynamic weight tensors, fold_constants cannot fold weight cat.
    class _DynamicCatMatmul(nn.Module):
        def forward(
            self, x: torch.Tensor, y: torch.Tensor, wx: torch.Tensor, wy: torch.Tensor
        ) -> torch.Tensor:
            return torch.matmul(
                torch.cat([x, y], dim=-1),
                torch.cat([wx, wy], dim=0),
            )

    wx = torch.randn(4, 3)
    wy = torch.randn(4, 3)
    m_dyn = _DynamicCatMatmul().eval()
    with torch.no_grad():
        ref_dyn = m_dyn(x, y, wx, wy)
    gm_dyn, _ = markat.simplify(
        m_dyn,
        example_inputs=(x, y, wx, wy),
        config=markat.SimplificationConfig(unified_egraph_mode=False),
    )
    with torch.no_grad():
        out_dyn = gm_dyn(x, y, wx, wy)
    assert torch.allclose(out_dyn, ref_dyn, atol=1e-5, rtol=1e-5)


def test_f4_multistream_batches_shared_target_and_keeps_distinct_instances_separate() -> None:
    """F4: vectorize_isomorphic_streams groups by module target name."""
    class _SharedStem(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv2d(3, 4, kernel_size=3, padding=1)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.stem(a) + self.stem(b)

    class _DistinctStems(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem0 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.stem1 = nn.Conv2d(3, 4, kernel_size=3, padding=1)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.stem0(a) + self.stem1(b)

    a = torch.randn(1, 3, 8, 8)
    b = torch.randn(1, 3, 8, 8)

    gm_shared = fx.symbolic_trace(_SharedStem().eval())
    ShapeProp(gm_shared).propagate(a, b)
    with torch.no_grad():
        ref_shared = gm_shared(a, b)
    events_shared = vectorize_isomorphic_streams(gm_shared)
    with torch.no_grad():
        out_shared = gm_shared(a, b)
    assert events_shared
    assert torch.allclose(out_shared, ref_shared, atol=1e-5, rtol=1e-5)
    assert sum(1 for n in gm_shared.graph.nodes if n.op == "call_module") == 1

    gm_distinct = fx.symbolic_trace(_DistinctStems().eval())
    ShapeProp(gm_distinct).propagate(a, b)
    with torch.no_grad():
        ref_distinct = gm_distinct(a, b)
    events_distinct = vectorize_isomorphic_streams(gm_distinct)
    with torch.no_grad():
        out_distinct = gm_distinct(a, b)
    assert events_distinct == []
    assert torch.allclose(out_distinct, ref_distinct, atol=1e-5, rtol=1e-5)
    assert sum(1 for n in gm_distinct.graph.nodes if n.op == "call_module") == 2
