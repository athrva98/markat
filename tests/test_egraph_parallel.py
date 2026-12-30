# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Deterministic tests for parallel Rust e-graph bridge and per-site `.ponnx` compilation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from markat.egraph import _rs_bridge
from markat.egraph.core import ClassMeta, ENode
from markat.egraph.extract import Island, _Node, extract_pareto_k
from markat.ponnx import export_ponnx
from markat.ponnx.exporter import _resolve_site_workers


class _MultiStageNet(nn.Module):
    """Heterogeneous 4-stage MLP with distinct dimensions so group_cache stays unique."""

    def __init__(self) -> None:
        super().__init__()
        self.s0 = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 32))
        self.s1 = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32))
        self.s2 = nn.Sequential(nn.Linear(32, 40), nn.GELU(), nn.Linear(40, 32))
        self.s3 = nn.Sequential(nn.Linear(32, 56), nn.SiLU(), nn.Linear(56, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.s3(self.s2(self.s1(self.s0(x))))


def test_default_egraph_threads_and_fallback() -> None:
    with pytest.raises(RuntimeError, match="default_num_threads"):
        _rs_bridge.default_egraph_threads(backend=object())

    class _FakeRs:
        @staticmethod
        def default_num_threads() -> int:
            return 6

    assert _rs_bridge.default_egraph_threads(backend=_FakeRs) == 6
    assert _rs_bridge.default_egraph_threads() >= 1


def test_resolve_site_workers_boundaries_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MARKAT_EGRAPH_THREADS", raising=False)
    assert _resolve_site_workers(None, 0) == 1
    assert _resolve_site_workers(None, 1) == 1
    assert _resolve_site_workers(0, 5) == 1
    assert _resolve_site_workers(3, 5) == 3
    assert _resolve_site_workers(12, 4) == 4
    assert 1 <= _resolve_site_workers(None, 6) <= 6

    monkeypatch.setenv("MARKAT_EGRAPH_THREADS", "3")
    assert _resolve_site_workers(None, 8) == 3
    monkeypatch.setenv("MARKAT_EGRAPH_THREADS", "0")
    assert 1 <= _resolve_site_workers(None, 4) <= 4
    monkeypatch.setenv("MARKAT_EGRAPH_THREADS", "not-an-int")
    assert 1 <= _resolve_site_workers(None, 4) <= 4


def test_bridge_and_extract_forward_num_threads() -> None:
    calls: list[tuple[str, tuple]] = []

    class _FakeGraph:
        num_nodes = 1

        def saturate_step(self, *args):
            calls.append(("saturate_step", args))
            return None

    engine = object.__new__(_rs_bridge.EGraphEngine)
    engine._graph = _FakeGraph()
    engine.saturation_iterations = 0
    engine._identity = False
    engine._stale = False

    engine.saturate(["double_neg"], max_iterations=1, node_limit=100, num_threads=4)
    engine.saturate_step(["double_neg"], node_limit=100, num_threads=3)
    engine.saturate_stratified(["double_neg"], 1, 100, 1, 100, num_threads=2)
    assert calls[0] == ("saturate_step", (["double_neg"], 100, 4))
    assert calls[1] == ("saturate_step", (["double_neg"], 100, 3))
    assert calls[2] == ("saturate_step", (["double_neg"], 100, 2))

    recorded: list[tuple] = []

    class _FakeModule:
        @staticmethod
        def extract_pareto_k(*args):
            recorded.append(args)
            return [((0,), (1.0, 1.0, 1.0, 0.0, 0.0), True, 1)]

    island = Island(
        class_ids=(0,),
        nodes=(_Node(owner=0, enode=ENode("leaf", (), ()), cost=1.0, children=(), refs=()),),
        nodes_of=((0,),),
        roots=(0,),
        shared=False,
    )
    out = extract_pareto_k(
        island,
        [(1.0, 1.0, 1.0, 0.0, 0.0)],
        max_k=2,
        max_expansions=16,
        backend=_FakeModule,
        num_threads=4,
    )
    assert len(out) == 1
    assert recorded[0][-1] == 4


def test_real_rust_parallel_and_ponnx_byte_identical() -> None:
    if not _rs_bridge.rust_extension_available():
        return

    eg1 = _rs_bridge.make_egraph()
    eg4 = _rs_bridge.make_egraph()
    for eg in (eg1, eg4):
        meta = ClassMeta(shape=(4, 8), dtype=torch.float32)
        for idx in range(70):
            x = eg.add(ENode("leaf", (), (f"x{idx}",)), meta)
            n1 = eg.add(ENode("neg", (x,), ()), meta)
            eg.add(ENode("neg", (n1,), ()), meta)

    rules = _rs_bridge.standard_rule_names()
    t1 = eg1.saturate(rules, max_iterations=4, node_limit=10_000, num_threads=1)
    t4 = eg4.saturate(rules, max_iterations=4, node_limit=10_000, num_threads=4)
    assert t1 == t4
    assert eg1.num_nodes == eg4.num_nodes

    torch.manual_seed(0)
    model = _MultiStageNet().eval()
    x = torch.randn(2, 32)
    with torch.no_grad():
        pm1, rep1 = export_ponnx(
            model, (x,), enable_precision_choices=True, precision_choices=("fp16",), num_workers=1
        )
        pm4, rep4 = export_ponnx(
            model, (x,), enable_precision_choices=True, precision_choices=("fp16",), num_workers=4
        )
        pm_k1, _ = export_ponnx(model, (x,), max_k=1, num_workers=4)

    assert pm1.SerializeToString() == pm4.SerializeToString()
    assert rep1.choice_site_count == rep4.choice_site_count
    assert rep1.choice_group_count == rep4.choice_group_count
    assert rep1.total_candidates == rep4.total_candidates
    assert pm_k1.graph.node
    assert np.isfinite(x.numpy()).all()
