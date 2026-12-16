# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Peak live activation memory extraction constraints (MKT-332)."""

from __future__ import annotations

from typing import Any

import pytest
import sympy
import torch

from markat.backends.profiles import QDQDialect, TargetBackendProfile
from markat.config import AlgebraicConfig, HardwareProfile, SimplificationConfig
from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.extract import class_activation_bytes, extract_best, extract_best_with_stats

HAVE_RS = _rs_bridge.rust_extension_available()
if _rs_bridge.require_rust_extension() and not HAVE_RS:
    raise RuntimeError(
        "MARKAT_REQUIRE_RS is set but markat._egraph_rs is not importable."
    )


def _engine() -> Any:
    if not HAVE_RS:
        raise RuntimeError("the Rust engine was requested but is not installed")
    return _rs_bridge.EGraphEngine()


def _build_memory_tradeoff_egraph() -> tuple[Any, int]:
    """Build an e-graph where the cheaper option has higher peak live memory."""
    eg = _engine()
    # x: (1, 8) float32 -> 32 bytes
    x = eg.add(ENode("leaf", (), ("x",)), ClassMeta(shape=(1, 8), dtype=torch.float32))
    # wide_a, wide_b: (1, 128) float32 -> 512 bytes each (1024 bytes together + 32 B root = 1056 B)
    wide_a = eg.add(ENode("wide_a", (x,)), ClassMeta(shape=(1, 128), dtype=torch.float32))
    wide_b = eg.add(ENode("wide_b", (x,)), ClassMeta(shape=(1, 128), dtype=torch.float32))
    # narrow: (1, 16) float32 -> 64 bytes (peak 64 + 32 = 96 B)
    narrow = eg.add(ENode("narrow", (x,)), ClassMeta(shape=(1, 16), dtype=torch.float32))

    root_wide = eg.add(
        ENode("combine", (wide_a, wide_b)),
        ClassMeta(shape=(1, 8), dtype=torch.float32),
    )
    root_narrow = eg.add(
        ENode("refine", (narrow,)),
        ClassMeta(shape=(1, 8), dtype=torch.float32),
    )
    root = eg.merge(root_wide, root_narrow)
    eg.rebuild()
    return eg, eg.find(root)


def _tradeoff_cost(enode: ENode, _graph: Any) -> float:
    return {
        "leaf": 1.0,
        "wide_a": 2.0,
        "wide_b": 2.0,
        "combine": 1.0,  # total = 6.0, peak = 1056 B
        "narrow": 2.0,
        "refine": 10.0,  # total = 13.0, peak = 96 B
    }[enode.op]


def test_extract_best_respects_peak_memory_budget() -> None:
    eg, root = _build_memory_tradeoff_egraph()

    unconstrained = eg.extract_best(_tradeoff_cost, roots=[root])
    assert unconstrained[root][1].op == "combine"

    bounded = eg.extract_best(
        _tradeoff_cost,
        roots=[root],
        max_peak_memory_bytes=256.0,
    )
    assert bounded[root][1].op == "refine"


def test_extract_best_with_stats_reports_peak_memory_and_feasibility() -> None:
    eg, root = _build_memory_tradeoff_egraph()

    entries, sol = extract_best_with_stats(
        eg,
        _tradeoff_cost,
        roots=[root],
        max_peak_memory_bytes=256.0,
    )
    assert entries[root][1].op == "refine"
    assert sol.feasible is True
    assert sol.exact is True
    assert sol.peak_memory_bytes == 96.0
    assert sol.total == 13.0

    # Tight budget declines deterministically.
    declined, sol_declined = extract_best_with_stats(
        eg,
        _tradeoff_cost,
        roots=[root],
        max_peak_memory_bytes=16.0,
    )
    assert declined == {}
    assert sol_declined.feasible is False
    assert sol_declined.exact is False
    assert sol_declined.peak_memory_bytes == 0.0


def test_class_activation_bytes_handles_const_unknown_and_symbolic() -> None:
    eg = _engine()
    c_act = eg.add(
        ENode("leaf", (), ("x",)),
        ClassMeta(shape=(2, 4), dtype=torch.float32, is_const=False),
    )
    c_const = eg.add(
        ENode("leaf", (), ("w",)),
        ClassMeta(shape=(2, 4), dtype=torch.float32, is_const=True),
    )
    c_unk = eg.add(
        ENode("leaf", (), ("u",)),
        ClassMeta(shape=None, dtype=torch.float32, is_const=False),
    )
    c_sym = eg.add(
        ENode("leaf", (), ("s",)),
        ClassMeta(shape=(sympy.Symbol("B"), 4), dtype=torch.float16, is_const=False),
    )
    sizes = class_activation_bytes(eg, [c_act, c_const, c_unk, c_sym, 999999], bindings={"B": 3})
    assert sizes == [32.0, 0.0, 0.0, 24.0, 0.0]

    # Unbound symbolic dim uses default_sym=64 (64 * 4 * 2 = 512.0).
    sizes_unbound = class_activation_bytes(eg, [c_sym], bindings={})
    assert sizes_unbound == [512.0]


def test_extract_dag_bounded_validation_errors() -> None:
    mod = _rs_bridge._rs
    assert mod is not None
    with pytest.raises(ValueError, match="class_bytes length"):
        mod.extract_dag_bounded(2, [0], [1.0], [[]], [[]], [0], 500, 100, [1.0], 10.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        mod.extract_dag_bounded(1, [0], [1.0], [[]], [[]], [0], 500, 100, [-1.0], 10.0)
    with pytest.raises(ValueError, match="max_peak_memory_bytes"):
        mod.extract_dag_bounded(1, [0], [1.0], [[]], [[]], [0], 500, 100, [1.0], -5.0)


def test_config_propagates_target_profile_peak_memory_budget() -> None:
    profile = TargetBackendProfile.tensorrt_orin()
    assert profile.max_peak_memory_bytes is None
    bounded_profile = TargetBackendProfile(
        name="tiny_sram",
        ep_name="CPUExecutionProvider",
        qdq_dialect=QDQDialect.ORT_DYNAMIC_AND_STATIC,
        max_peak_memory_bytes=4096.0,
    )
    cfg = SimplificationConfig(target_backend=bounded_profile)
    assert cfg.algebraic.egraph_max_peak_memory_bytes == 4096.0

    explicit_cfg = SimplificationConfig(
        target_backend=bounded_profile,
        algebraic=AlgebraicConfig(egraph_max_peak_memory_bytes=2048.0),
    )
    assert explicit_cfg.algebraic.egraph_max_peak_memory_bytes == 2048.0


def test_pass_runner_declines_when_peak_memory_budget_is_exceeded() -> None:
    from markat.egraph.pass_runner import run_egraph_simplification

    class _DoubleNeg(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.neg(torch.neg(x))

    gm = torch.fx.symbolic_trace(_DoubleNeg())
    sample = torch.randn(2, 8)
    # Tight 4-byte budget cannot fit a 64-byte (2x8 float32) activation, so
    # e-graph extraction declines cleanly and leaves the graph unchanged.
    cfg = AlgebraicConfig(egraph_max_peak_memory_bytes=4.0)
    events = run_egraph_simplification(
        gm, cfg, HardwareProfile(), example_inputs=(sample,)
    )
    assert events == []
    assert torch.allclose(gm(sample), torch.neg(torch.neg(sample)))


def test_pass_runner_joint_island_declines_when_peak_memory_exceeded() -> None:
    from markat.egraph.pass_runner import run_egraph_simplification

    class _TwoSinkShare(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            y = torch.neg(torch.neg(x))
            z = torch.reshape(y, (4, 4)).transpose(0, 1)
            return y, z

    gm = torch.fx.symbolic_trace(_TwoSinkShare())
    sample = torch.randn(2, 8)
    cfg = AlgebraicConfig(egraph_max_peak_memory_bytes=4.0)
    events = run_egraph_simplification(
        gm, cfg, HardwareProfile(), example_inputs=(sample,)
    )
    assert events == []
