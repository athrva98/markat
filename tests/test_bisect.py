"""Provenance lineage and automatic fault bisection (ticket MKT-106)."""

from __future__ import annotations

import math
import operator
from pathlib import Path
import sys

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat import (
    AlgebraicConfig,
    BisectSelection,
    NodeLineage,
    QuantScheme,
    QuantizationConfig,
    RewriteRecord,
    RoboticsConfig,
    SimplificationConfig,
    StructuralConfig,
    bisect_regression,
)
from markat.calibration.profiler import CalibrationProfile, LayerActivationStats
from markat.diagnostics.bisect import _collect_items
from markat.diagnostics.provenance import (
    LayerQuantDecision as LineageQuantDecision,
    RewriteKeyAllocator,
    append_rewrite,
    next_rewrite_key,
    record_quantization_decisions,
    record_rewrites_from_events,
    seed_lineage,
)
from markat.quantization.smoothing import (
    apply_hadamard_lowrank_smoothing,
    apply_smoothquant_migration,
)
from markat.report import LayerQuantDecision as ReportQuantDecision
from markat.report import SimplificationReport
from markat.structure.ops import LowRankLinear
from markat.egraph.pass_runner import run_egraph_simplification
from markat.frontend.metadata import propagate_metadata
from markat.ir.canonicalize import canonicalize_graph
from markat.passes.folding import fold_affine_norms, fold_constants
from markat.passes.fusion import eliminate_identities_and_cse, fuse_horizontal_linears
from markat.passes.identities import eliminate_aten_scalar_identities
from markat.quantization.planner import run_mixed_precision_quantization
from markat.report import RewriteEvent
from markat.robotics.multistream import vectorize_isomorphic_streams
from markat.simplifier import simplify


class _NoTensorModel(nn.Module):
    def forward(self, x: torch.Tensor) -> None:
        return None


class _DeepMLP(nn.Module):
    """64 independently quantizable Linear layers."""

    def __init__(self, width: int = 32, layers: int = 64) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


class _IdentityMLP(nn.Module):
    """32 Linear layers, each followed by a literal ``+ -0.0`` identity.

    The ``-0.0`` spelling is the exact zero addend (MKT-1306); ``+ 0.0``
    would flip a -0.0 input and is now refused, producing no rewrites.
    """

    def __init__(self, width: int = 32, layers: int = 32) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x) + -0.0
        return x


def _quant_only_config() -> SimplificationConfig:
    """Deterministic 64-item pipeline: only quantized layers, no graph rewrites."""
    return SimplificationConfig(
        robotics=RoboticsConfig(enabled=False),
        algebraic=AlgebraicConfig(
            enabled=False,
            enable_egraph=False,
            enable_constant_folding=False,
            enable_affine_folding=False,
            enable_horizontal_fusion=False,
            enable_cse=False,
        ),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_DYNAMIC],
            min_sqnr_db=-100.0,
            max_relative_l2_error=1e9,
            verify_end_to_end=False,
            enable_smoothquant=False,
        ),
        verify_numerics=False,
    )


def _quant_keys(report: markat.SimplificationReport) -> list[str]:
    return [
        f"quant:{name}"
        for name, decision in report.quantization_map.items()
        if decision.scheme != QuantScheme.FP32
    ]


def _mixed_config(enable_egraph: bool = False) -> SimplificationConfig:
    return SimplificationConfig(
        robotics=RoboticsConfig(enabled=False),
        algebraic=AlgebraicConfig(
            enabled=True,
            enable_egraph=enable_egraph,
            enable_constant_folding=True,
            enable_affine_folding=True,
            enable_horizontal_fusion=True,
            enable_cse=True,
        ),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_DYNAMIC],
            min_sqnr_db=-100.0,
            max_relative_l2_error=1e9,
            verify_end_to_end=False,
            enable_smoothquant=False,
        ),
        verify_numerics=False,
    )


def test_bisect_isolates_single_fault_in_64_items() -> None:
    """THE acceptance test: one synthetic fault in exactly one of 64 items."""
    model = _DeepMLP().eval()
    gm, report = simplify(model, config=_quant_only_config())
    keys = _quant_keys(report)
    assert len(keys) == 64
    target = keys[33]

    def eval_fn(compiled: fx.GraphModule) -> float:
        applied = set(compiled.meta.get("markat_applied_items", ()))
        return 0.0 if target in applied else 40.0

    result = bisect_regression(model, eval_fn, 20.0, config=_quant_only_config())

    assert result.culprit is not None
    assert target in result.culprit
    assert result.items_total == 64
    assert result.evaluations_used <= 8
    assert len(result.history) == result.evaluations_used
    assert result.history[0][2] is True


def test_identity_rewrites_are_unique_items_and_bisectable() -> None:
    model = _IdentityMLP().eval()
    cfg = _mixed_config()
    cfg.algebraic.enable_egraph = False
    cfg.algebraic.enable_constant_folding = False
    cfg.algebraic.enable_affine_folding = False
    cfg.algebraic.enable_horizontal_fusion = False
    gm, report = simplify(model, config=cfg)

    identity_keys = [
        event.rewrite_id
        for event in report.rewrites
        if event.rule_name == "add_identity_elision"
    ]
    assert len(identity_keys) == 32
    assert len(set(identity_keys)) == 32
    assert all(key.startswith("identity_folding:add_identity_elision:") for key in identity_keys)
    assert len(_quant_keys(report)) == 32

    target = identity_keys[16]
    result = bisect_regression(
        model,
        lambda compiled: (
            0.0 if target in set(compiled.meta.get("markat_applied_items", ())) else 40.0
        ),
        20.0,
        config=cfg,
    )
    assert result.items_total == 64
    assert result.culprit is not None and target in result.culprit
    assert result.evaluations_used <= 8


def test_bisect_single_item_returns_without_confirmation() -> None:
    model = _DeepMLP(width=32, layers=1).eval()
    _, report = simplify(model, config=_quant_only_config())
    target = _quant_keys(report)[0]
    result = bisect_regression(
        model,
        lambda gm: 0.0 if target in set(gm.meta.get("markat_applied_items", ())) else 40.0,
        20.0,
        config=_quant_only_config(),
    )
    assert result.culprit is not None and target in result.culprit
    assert result.evaluations_used == 1


def test_bisect_no_violation_returns_none() -> None:
    model = _DeepMLP(width=32, layers=2).eval()
    result = bisect_regression(
        model, lambda _gm: 120.0, 20.0, config=_quant_only_config()
    )
    assert result.culprit is None
    assert result.evaluations_used == 1
    assert "does not violate" in result.message


def test_bisect_violation_with_no_disableable_items() -> None:
    model = nn.Sequential(nn.ReLU()).eval()
    result = bisect_regression(model, lambda _gm: 0.0, 20.0, config=_quant_only_config())
    assert result.culprit is None
    assert result.items_total == 0
    assert "no disableable" in result.message


def test_bisect_monotonic_subset_behavior() -> None:
    model = _DeepMLP(width=32, layers=8).eval()
    _, report = simplify(model, config=_quant_only_config())
    keys = _quant_keys(report)
    target = keys[3]
    all_keys = set(keys)
    all_layers = [name for name in report.quantization_map]

    def eval_fn(compiled: fx.GraphModule) -> float:
        applied = set(compiled.meta.get("markat_applied_items", ()))
        return 0.0 if target in applied else 40.0

    with_target, _ = simplify(
        model,
        config=_quant_only_config(),
        bisect_selection=BisectSelection(
            skip_rewrites=all_keys - {target},
            force_fp32_layers=set(all_layers) - {target.removeprefix("quant:")},
        ),
    )
    without_target, _ = simplify(
        model,
        config=_quant_only_config(),
        bisect_selection=BisectSelection(
            skip_rewrites=all_keys,
            force_fp32_layers=set(all_layers),
        ),
    )
    assert eval_fn(with_target) < 20.0
    assert eval_fn(without_target) >= 20.0


def test_bisect_budget_exhaustion_is_reported() -> None:
    model = _DeepMLP(width=32, layers=64).eval()
    _, report = simplify(model, config=_quant_only_config())
    target = _quant_keys(report)[-1]

    result = bisect_regression(
        model,
        lambda gm: 0.0 if target in set(gm.meta.get("markat_applied_items", ())) else 40.0,
        20.0,
        config=_quant_only_config(),
        max_evaluations=3,
    )
    assert result.culprit is None
    assert "budget" in result.message
    assert result.evaluations_used <= 3


def test_bisect_budget_isolates_without_confirmation() -> None:
    model = _DeepMLP(width=32, layers=8).eval()
    _, report = simplify(model, config=_quant_only_config())
    target = _quant_keys(report)[3]
    result = bisect_regression(
        model,
        lambda gm: 0.0 if target in set(gm.meta.get("markat_applied_items", ())) else 40.0,
        20.0,
        config=_quant_only_config(),
        max_evaluations=4,
    )
    assert result.culprit is not None and target in result.culprit
    assert "confirmation skipped" in result.message


def test_bisect_non_monotonic_metric_returns_clear_message() -> None:
    model = _DeepMLP(width=32, layers=8).eval()
    _, report = simplify(model, config=_quant_only_config())
    assert len(_quant_keys(report)) == 8

    def eval_fn(gm: fx.GraphModule) -> float:
        applied = set(gm.meta.get("markat_applied_items", ()))
        return 0.0 if len(applied) > 1 else 40.0

    result = bisect_regression(model, eval_fn, 20.0, config=_quant_only_config())
    assert result.culprit is None
    assert "No single transformation item" in result.message


def test_bisect_nan_is_a_violation() -> None:
    model = _DeepMLP(width=32, layers=4).eval()
    _, report = simplify(model, config=_quant_only_config())
    target = _quant_keys(report)[0]

    def eval_fn(gm: fx.GraphModule) -> float:
        applied = set(gm.meta.get("markat_applied_items", ()))
        return float("nan") if target in applied else 100.0

    result = bisect_regression(model, eval_fn, 20.0, config=_quant_only_config())
    assert result.culprit is not None and target in result.culprit


def test_lineage_records_survive_pipeline() -> None:
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x.transpose(1, 2))

    gm, report = simplify(
        Block().eval(),
        example_inputs=torch.randn(1, 16, 4),
        config=_mixed_config(enable_egraph=True),
    )
    assert _quant_keys(report)

    lineages = [
        node.meta["markat_lineage"]
        for node in gm.graph.nodes
        if isinstance(node.meta.get("markat_lineage"), NodeLineage)
    ]
    assert lineages
    records = [record for lineage in lineages for record in lineage.rewrites]
    assert any(record.phase == "algebraic_egraph" for record in records)
    assert any(isinstance(record, LineageQuantDecision) for record in records)
    assert all(lineage.source is None for lineage in lineages)

    quant = next(record for record in records if isinstance(record, LineageQuantDecision))
    assert quant.rewrite_id.startswith("quant:")
    assert quant.bytes_before > 0
    assert quant.scheme == QuantScheme.INT8_DYNAMIC


def test_seed_lineage_parses_stack_trace_and_origin() -> None:
    class Tiny(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    gm = fx.symbolic_trace(Tiny().eval())
    seed_lineage(gm)
    add_node = next(node for node in gm.graph.nodes if node.op == "call_function")
    assert isinstance(add_node.meta["markat_lineage"], NodeLineage)
    assert add_node.meta["markat_lineage"].origin_module.startswith("call_function:")
    assert add_node.meta["markat_lineage"].source is None

    add_node.meta["stack_trace"] = '  File "C:/models/block.py", line 42, in forward\n    x = x + 1'
    seed_lineage(gm)
    assert add_node.meta["markat_lineage"].source == "C:/models/block.py:42"

    add_node.meta["stack_trace"] = "custom-trace-without-file-line"
    seed_lineage(gm)
    assert add_node.meta["markat_lineage"].source == "custom-trace-without-file-line"


def test_append_rewrite_modes_and_errors() -> None:
    gm = fx.symbolic_trace(nn.Sequential(nn.ReLU()).eval())
    seed_lineage(gm)
    node = next(n for n in gm.graph.nodes if n.op == "call_module")
    record = RewriteRecord("k", "p", "r", "d")
    append_rewrite(node, record)
    append_rewrite(node, record)  # duplicate is ignored
    append_rewrite(node.name, RewriteRecord("k2", "p2", "r2", "d2"), gm=gm)
    lineages = [n.meta["markat_lineage"] for n in gm.graph.nodes if "markat_lineage" in n.meta]
    assert any(len(lineage.rewrites) == 2 for lineage in lineages)

    with pytest.raises(ValueError):
        append_rewrite(node.name, record)
    with pytest.raises(TypeError):
        append_rewrite(123, record)  # type: ignore[arg-type]

    # A missing name is a no-op, not an error.
    append_rewrite("does_not_exist", record, gm=gm)


def test_record_rewrites_propagates_erased_history() -> None:
    graph = fx.Graph()
    x = graph.placeholder("x")
    survivor = graph.call_function(torch.relu, (x,))
    graph.output(survivor)
    gm = fx.GraphModule(nn.Module(), graph)
    seed_lineage(gm)
    prior = RewriteRecord("old", "canonicalize", "transpose_to_function", "old detail")
    survivor.meta["markat_lineage"].rewrites.append(prior)

    erased = NodeLineage(
        origin_module="layers.erased",
        source="file.py:7",
        rewrites=[RewriteRecord("erased", "identity_folding", "add_identity_elision", "gone")],
    )
    event = RewriteEvent(
        phase="horizontal_fusion",
        rule_name="sibling_linear_fusion",
        description="fused",
        rewrite_id="horizontal_fusion:sibling_linear_fusion:0",
        target_nodes=(survivor.name, "missing_node"),
        carried_lineage=(erased,),
    )
    record_rewrites_from_events(gm, [event, RewriteEvent("no_target", "no_rule", "nothing")])

    lineage = survivor.meta["markat_lineage"]
    ids = [record.rewrite_id for record in lineage.rewrites]
    assert ids[0] == "erased"
    assert "horizontal_fusion:sibling_linear_fusion:0" in ids
    assert "horizontal_fusion:sibling_linear_fusion:0" in gm.meta["markat_applied_items"]


def test_record_quantization_decisions_skips_fp32() -> None:
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 8)).eval())
    seed_lineage(gm)
    node = next(n for n in gm.graph.nodes if n.op == "call_module")
    node.meta["markat_lineage"].rewrites.clear()

    class Decision:
        scheme = QuantScheme.FP32
        module_type = "Linear"
        original_bytes = 256
        quantized_bytes = 256

    record_quantization_decisions(gm, {"0": Decision()}, {"quant:0"})
    assert node.meta["markat_lineage"].rewrites == []

    class QuantDecision:
        scheme = QuantScheme.INT8_DYNAMIC
        module_type = "Linear"
        original_bytes = 256
        quantized_bytes = 128

    record_quantization_decisions(gm, {"0": QuantDecision()}, {"quant:0"})
    records = node.meta["markat_lineage"].rewrites
    assert len(records) == 1 and isinstance(records[0], LineageQuantDecision)
    assert records[0].bytes_before == 256 and records[0].bytes_after == 128
    assert records[0].scheme == QuantScheme.INT8_DYNAMIC

    class StringSchemeDecision:
        scheme = "int8_dynamic"
        module_type = "Linear"
        original_bytes = 256
        quantized_bytes = 128

    record_quantization_decisions(gm, {"0": StringSchemeDecision()}, {"quant:0"})
    assert node.meta["markat_lineage"].rewrites[-1].scheme == QuantScheme.INT8_DYNAMIC


def test_rewrite_key_allocator_and_plain_module_fallback() -> None:
    allocator = RewriteKeyAllocator()
    assert allocator.next_key("p", "r") == "p:r:0"
    assert allocator.next_key("p", "r") == "p:r:1"

    plain = nn.Linear(4, 4)
    first = next_rewrite_key(plain, "p", "r")
    second = next_rewrite_key(plain, "p", "r")
    assert first == "p:r:0" and second == "p:r:1"

    gm = fx.symbolic_trace(nn.Sequential(nn.ReLU()).eval())
    assert next_rewrite_key(gm, "p", "r") == "p:r:0"
    assert next_rewrite_key(gm, "p", "r") == "p:r:1"


def test_skip_rewrites_disables_canonicalize() -> None:
    class M(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2)

    gm = fx.symbolic_trace(M().eval())
    events = canonicalize_graph(gm, skip_rewrites={"canonicalize:transpose_to_function:0"})
    assert events == []
    assert any(n.op == "call_method" and n.target == "transpose" for n in gm.graph.nodes)


def test_skip_rewrites_disables_identity_elision() -> None:
    class M(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.0

    gm = fx.symbolic_trace(M().eval())
    propagate_metadata(gm, (torch.randn(2, 4),))
    events = eliminate_aten_scalar_identities(
        gm, skip_rewrites={"identity_folding:add_identity_elision:0"}
    )
    assert events == []
    assert any(
        n.op == "call_function" and n.target in (torch.add, operator.add)
        for n in gm.graph.nodes
    )


def test_skip_rewrites_disables_identity_and_cse_identities_only() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Identity()).eval()
    gm = fx.symbolic_trace(model)
    events = eliminate_identities_and_cse(
        gm, skip_rewrites={"cleanup:identity_and_cse:0"}
    )
    assert events == []
    assert any(
        n.op == "call_module" and str(n.target) == "1" for n in gm.graph.nodes
    )


def test_identity_and_cse_event_uses_string_key() -> None:
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(4, 4), nn.Identity()).eval())
    events = eliminate_identities_and_cse(gm)
    assert events[0].rewrite_id == "cleanup:identity_and_cse:0"

    class Duplicate(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.relu(x)
            b = torch.relu(x)
            return a + b

    gm = fx.symbolic_trace(Duplicate().eval())
    events = eliminate_identities_and_cse(gm)
    assert events[0].rewrite_id == "cleanup:identity_and_cse:0"


def test_skip_rewrites_disables_constant_folding() -> None:
    class M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = torch.tensor([1.0, 2.0])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + (self.c + 1.0)

    gm = fx.symbolic_trace(M().eval())
    events = fold_constants(gm, skip_rewrites={"constant_folding:compile_time_const_eval:0"})
    assert events == []


def test_skip_rewrites_disables_affine_folding_rules() -> None:
    conv_model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4)).eval()
    gm = fx.symbolic_trace(conv_model)
    assert fold_affine_norms(gm, skip_rewrites={"affine_folding:conv_bn_fusion:0"}) == []
    assert any(isinstance(m, nn.BatchNorm2d) for m in gm.modules())

    linear_model = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8)).eval()
    gm = fx.symbolic_trace(linear_model)
    assert fold_affine_norms(gm, skip_rewrites={"affine_folding:linear_bn_fusion:0"}) == []
    assert any(isinstance(m, nn.BatchNorm1d) for m in gm.modules())

    ln_model = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 8)).eval()
    gm = fx.symbolic_trace(ln_model)
    assert (
        fold_affine_norms(gm, skip_rewrites={"affine_folding:layernorm_affine_absorption:0"})
        == []
    )
    assert gm.get_submodule("0").elementwise_affine is True

    rms_model = nn.Sequential(nn.RMSNorm(8), nn.Linear(8, 8)).eval()
    gm = fx.symbolic_trace(rms_model)
    assert (
        fold_affine_norms(gm, skip_rewrites={"affine_folding:rmsnorm_affine_absorption:0"})
        == []
    )
    assert gm.get_submodule("0").elementwise_affine is True


def test_skip_rewrites_disables_per_channel_affine_and_horizontal_fusion() -> None:
    class Affine(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 4)
            self.register_buffer("scale", torch.full((4,), 2.0))
            self.register_buffer("shift", torch.full((4,), 0.5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x) * self.scale + self.shift

    gm = fx.symbolic_trace(Affine().eval())
    assert (
        fold_affine_norms(gm, skip_rewrites={"affine_folding:per_channel_affine_fold:0"})
        == []
    )

    class Siblings(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(8, 4)
            self.b = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a(x) + self.b(x)

    gm = fx.symbolic_trace(Siblings().eval())
    assert (
        fuse_horizontal_linears(
            gm, skip_rewrites={"horizontal_fusion:sibling_linear_fusion:0"}
        )
        == []
    )
    assert sum(1 for m in gm.modules() if type(m) is nn.Linear) == 2


def test_skip_rewrites_disables_egraph_and_multistream() -> None:
    class DenseChain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(16, 16)
            self.l2 = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x))

    cfg = _mixed_config(enable_egraph=True).algebraic
    gm = fx.symbolic_trace(DenseChain().eval())
    x = torch.randn(4, 16)
    propagate_metadata(gm, (x,))
    assert (
        run_egraph_simplification(
            gm,
            config=cfg,
            hardware=_mixed_config().hardware,
            example_inputs=(x,),
            skip_rewrites={"algebraic_egraph:egraph_saturation:0"},
        )
        == []
    )

    class FnStreams(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return F.relu(a) + F.relu(b)

    gm = fx.symbolic_trace(FnStreams().eval())
    propagate_metadata(gm, (torch.randn(2, 4), torch.randn(2, 4)))
    events = vectorize_isomorphic_streams(
        gm, skip_rewrites={"robotics_multistream:isomorphic_stream_batch_vectorization:0"}
    )
    assert events == []
    assert sum(1 for n in gm.graph.nodes if n.op == "call_function" and n.target is F.relu) == 2


def test_skip_rewrites_disables_grid_sample_vectorization() -> None:
    class TwoCameras(nn.Module):
        def forward(
            self, a: torch.Tensor, ga: torch.Tensor, b: torch.Tensor, gb: torch.Tensor
        ) -> torch.Tensor:
            return F.grid_sample(a, ga, align_corners=False) + F.grid_sample(
                b, gb, align_corners=False
            )

    gm = fx.symbolic_trace(TwoCameras().eval())
    inputs = (
        torch.randn(2, 3, 8, 8),
        torch.rand(2, 5, 6, 2) * 2 - 1,
        torch.randn(2, 3, 8, 8),
        torch.rand(2, 5, 6, 2) * 2 - 1,
    )
    propagate_metadata(gm, inputs)
    events = vectorize_isomorphic_streams(
        gm,
        skip_rewrites={"robotics_multistream:isomorphic_grid_sample_vectorization:0"},
    )
    assert events == []
    assert sum(1 for n in gm.graph.nodes if n.target is F.grid_sample) == 2


def test_multistream_near_miss_diagnostic_is_not_a_bisect_item() -> None:
    # MKT-1335: the target-less diagnostic event (empty rewrite_id) must
    # not be collected as a disableable bisect item nor recorded applied.
    class EarlyConsumer(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            early = F.relu(a)
            scaled = early * 2.0
            late_input = b * 0.5
            late = F.relu(late_input)
            return scaled + late

    gm = fx.symbolic_trace(EarlyConsumer().eval())
    propagate_metadata(gm, (torch.randn(2, 4), torch.randn(2, 4)))
    events = vectorize_isomorphic_streams(gm)
    assert [event.rule_name for event in events] == [
        "near_miss_stream_batching_not_applied"
    ]
    assert events[0].phase == "multistream_diagnostics"
    assert events[0].rewrite_id == ""
    assert events[0].target_nodes == ()
    report = SimplificationReport(rewrites=list(events))
    assert _collect_items(report) == []
    record_rewrites_from_events(gm, events)
    assert gm.meta.get("markat_applied_items", []) == []


def test_force_fp32_layers_excludes_from_quantization() -> None:
    model = nn.Sequential(nn.Linear(32, 32)).eval()
    gm = fx.symbolic_trace(model)
    propagate_metadata(gm, (torch.randn(2, 32),))
    qmap: dict[str, markat.LayerQuantDecision] = {}
    events = run_mixed_precision_quantization(
        gm,
        config=_quant_only_config().quantization,
        quantization_map=qmap,
        force_fp32_layers={"0"},
    )
    assert events == []
    assert qmap == {}


def test_default_pipeline_is_unchanged_without_selection() -> None:
    model = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 8)).eval()
    gm_a, report_a = simplify(model, config=_mixed_config())
    gm_b, report_b = simplify(model, config=_mixed_config())
    assert [(e.phase, e.rule_name) for e in report_a.rewrites] == [
        (e.phase, e.rule_name) for e in report_b.rewrites
    ]
    assert {name: d.scheme for name, d in report_a.quantization_map.items()} == {
        name: d.scheme for name, d in report_b.quantization_map.items()
    }
    assert gm_a.meta["markat_applied_items"] == gm_b.meta["markat_applied_items"]


def test_cli_bisect_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4)).eval()
    path = tmp_path / "bisect_model.pt"
    torch.save(model, path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "markat",
            "bisect",
            str(path),
            "--threshold",
            "999",
            "--example-inputs",
            "2,32",
            "--max-evaluations",
            "4",
        ],
    )
    from markat.cli import main

    main()
    out = capsys.readouterr().out
    assert "Fault Bisect" in out
    assert "Evaluations" in out


def test_cli_rejects_invalid_example_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from markat.cli import main

    monkeypatch.setattr(
        sys, "argv", ["markat", "bisect", "missing.pt", "--example-inputs", "2,bad"]
    )
    with pytest.raises(SystemExit):
        main()


def test_parse_example_inputs_errors() -> None:
    from markat.cli import _parse_example_inputs

    assert len(_parse_example_inputs(["2,3"])) == 1
    with pytest.raises(ValueError):
        _parse_example_inputs([""])
    with pytest.raises(ValueError):
        _parse_example_inputs(["0,3"])


def test_bisect_selection_dataclass_defaults() -> None:
    selection = BisectSelection()
    assert selection.skip_rewrites == set()
    assert selection.force_fp32_layers == set()


def test_safe_value_nan_maps_to_minus_infinity() -> None:
    from markat.diagnostics.bisect import _safe_value

    assert _safe_value(3.5) == 3.5
    assert math.isinf(_safe_value(float("nan")))


def test_collect_items_covers_rewrite_dedup_and_fp32_quant_entries() -> None:
    fp32 = ReportQuantDecision(
        node_name="fp32_layer",
        module_type="Linear",
        scheme=QuantScheme.FP32,
        weight_shape=(4, 4),
        original_bytes=64,
        quantized_bytes=64,
        estimated_error=0.0,
        estimated_sqnr_db=120.0,
    )
    int8 = ReportQuantDecision(
        node_name="int8_layer",
        module_type="Linear",
        scheme=QuantScheme.INT8_DYNAMIC,
        weight_shape=(4, 4),
        original_bytes=64,
        quantized_bytes=32,
        estimated_error=0.1,
        estimated_sqnr_db=40.0,
    )
    report = SimplificationReport(
        rewrites=[
            RewriteEvent("p", "r", "one", rewrite_id="p:r:0"),
            RewriteEvent("p", "r", "duplicate", rewrite_id="p:r:0"),
            RewriteEvent("p", "r", "preapplied-quant", rewrite_id="quant:int8_layer"),
        ],
        quantization_map={"fp32_layer": fp32, "int8_layer": int8},
    )
    items = _collect_items(report)
    assert [item.key for item in items] == ["p:r:0", "quant:int8_layer"]
    assert [item.kind for item in items] == ["rewrite", "rewrite"]


def test_append_rewrite_accepts_lineage_object() -> None:
    lineage = NodeLineage(origin_module="x")
    record = RewriteRecord("a", "p", "r", "d")
    append_rewrite(lineage, record)
    append_rewrite(lineage, record)
    assert lineage.rewrites == [record]


def test_record_quantization_decisions_requires_applied_key() -> None:
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 8)).eval())
    seed_lineage(gm)
    node = next(n for n in gm.graph.nodes if n.op == "call_module")
    node.meta["markat_lineage"].rewrites.clear()

    class QuantDecision:
        scheme = QuantScheme.INT8_DYNAMIC
        module_type = "Linear"
        original_bytes = 256
        quantized_bytes = 128

    record_quantization_decisions(gm, {"0": QuantDecision()}, set())
    assert node.meta["markat_lineage"].rewrites == []


def test_canonicalize_elide_skip_branch() -> None:
    class M(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.detach()

    gm = fx.symbolic_trace(M().eval())
    assert (
        canonicalize_graph(gm, skip_rewrites={"canonicalize:detach_elision:0"})
        == []
    )
    assert any(n.op == "call_method" and n.target == "detach" for n in gm.graph.nodes)


def test_constant_folding_skip_branch() -> None:
    root = nn.Module()
    root.register_buffer("c", torch.tensor([1.0, 2.0]))
    graph = fx.Graph()
    x = graph.placeholder("x")
    constant = graph.get_attr("c")
    sine = graph.call_function(torch.sin, (constant,))
    graph.output(graph.call_function(operator.add, (x, sine)))
    gm = fx.GraphModule(root, graph)

    events = fold_constants(gm, skip_rewrites={"constant_folding:compile_time_const_eval:0"})
    assert events == []
    assert any(n.op == "call_function" and n.target is torch.sin for n in gm.graph.nodes)


def test_conv_transpose_bn_skip_branch() -> None:
    model = nn.Sequential(nn.ConvTranspose2d(4, 4, 3), nn.BatchNorm2d(4)).eval()
    gm = fx.symbolic_trace(model)
    events = fold_affine_norms(
        gm, skip_rewrites={"affine_folding:conv_transpose_bn_fusion:0"}
    )
    assert events == []
    assert any(isinstance(m, nn.BatchNorm2d) for m in gm.modules())


def test_identity_replacement_with_non_node_argument() -> None:
    root = nn.Module()
    root.add_module("id", nn.Identity())
    graph = fx.Graph()
    graph.placeholder("x")
    literal = graph.call_module("id", (1.0,))
    graph.output(literal)
    gm = fx.GraphModule(root, graph)
    events = eliminate_identities_and_cse(gm)
    assert events
    assert not any(
        n.op == "call_module" and str(n.target) == "id" for n in gm.graph.nodes
    )


def test_smoothing_passes_honor_skip_keys() -> None:
    mod = LowRankLinear(
        24,
        8,
        16,
        w_down=torch.randn(8, 24),
        w_up=torch.randn(16, 8),
        bias=torch.randn(16),
    )
    assert (
        apply_hadamard_lowrank_smoothing(
            mod,
            skip_rewrites={"outlier_smoothing:hadamard_bottleneck_rotation:0"},
        )
        == []
    )

    class ViTBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(16)
            self.fc = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    gm = fx.symbolic_trace(ViTBlock().eval())
    sample = torch.randn(8, 16)
    sample[:, 0] = 40.0
    stats = LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        max_abs_activation=40.0,
        percentile_999_abs=40.0,
        min_activation=-1.0,
        max_activation=40.0,
        outlier_ratio=8.0,
    )
    profile = CalibrationProfile(layer_stats={"fc": stats})
    cfg = QuantizationConfig(enable_smoothquant=True, smoothquant_alpha=0.5)
    assert (
        apply_smoothquant_migration(
            gm,
            profile,
            cfg,
            skip_rewrites={"outlier_smoothing:smoothquant_channel_migration:0"},
        )
        == []
    )


def test_load_bisect_model_accepts_dict_wrapper_and_rejects_state_dict(
    tmp_path: Path,
) -> None:
    from markat.cli import _load_bisect_model

    model = nn.Linear(4, 4)
    wrapped = tmp_path / "wrapped.pt"
    torch.save({"model": model}, wrapped)
    assert isinstance(_load_bisect_model(str(wrapped)), nn.Linear)

    state = tmp_path / "state.pt"
    torch.save(model.state_dict(), state)
    with pytest.raises(ValueError):
        _load_bisect_model(str(state))


def test_run_bisect_rejects_missing_inputs_and_non_tensor_output(
    tmp_path: Path,
) -> None:
    from markat.cli import run_bisect

    model = nn.Linear(4, 4)
    path = tmp_path / "plain.pt"
    torch.save(model, path)
    with pytest.raises(ValueError):
        run_bisect(str(path), 10.0, ())

    path = tmp_path / "none.pt"
    torch.save(_NoTensorModel(), path)
    with pytest.raises(ValueError):
        run_bisect(str(path), 10.0, (torch.randn(2, 4),))


def test_run_bisect_candidate_none_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from markat.cli import run_bisect

    model = nn.Linear(4, 4)
    path = tmp_path / "candidate.pt"
    torch.save(model, path)

    import markat.cli as cli

    original = cli._extract_primary_tensor
    calls = {"n": 0}

    def _extract(out: object) -> torch.Tensor | None:
        calls["n"] += 1
        if calls["n"] == 1:
            return original(out)
        return None

    monkeypatch.setattr(cli, "_extract_primary_tensor", _extract)
    result = run_bisect(str(path), 10.0, (torch.randn(2, 4),))
    assert calls["n"] >= 2
    assert result is None or hasattr(result, "culprit")


def test_cli_requires_model_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from markat.cli import main

    monkeypatch.setattr(sys, "argv", ["markat", "bisect", "--example-inputs", "2,4"])
    with pytest.raises(SystemExit):
        main()


def test_cli_reports_loader_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from markat.cli import main

    state = tmp_path / "state.pt"
    torch.save(nn.Linear(4, 4).state_dict(), state)
    monkeypatch.setattr(
        sys,
        "argv",
        ["markat", "bisect", str(state), "--example-inputs", "2,4"],
    )
    with pytest.raises(SystemExit):
        main()


def _cse_identity_graph() -> fx.GraphModule:
    graph = fx.Graph()
    x = graph.placeholder("x")
    cast = graph.call_method("to", (x, torch.float32))
    r1 = graph.call_function(torch.relu, (cast,))
    r2 = graph.call_function(torch.relu, (cast,))
    out = graph.call_function(torch.add, (r1, r2))
    graph.output(out)
    gm = fx.GraphModule(nn.Module(), graph)
    x.meta["markat_dtype"] = torch.float32
    return gm


def _count(gm: fx.GraphModule, pred) -> int:
    return sum(1 for node in gm.graph.nodes if pred(node))


def test_skipped_identity_key_emits_cse_only_event_without_key() -> None:
    from markat.passes.fusion import eliminate_identities_and_cse

    gm_full = _cse_identity_graph()
    events_full = eliminate_identities_and_cse(gm_full, enable_cse=True, skip_rewrites=set())
    assert len(events_full) == 1
    key = events_full[0].rewrite_id
    assert key
    assert _count(gm_full, lambda n: n.op == "call_method" and n.target == "to") == 0
    assert _count(gm_full, lambda n: n.target is torch.relu) == 1
    record_rewrites_from_events(gm_full, events_full)
    assert key in gm_full.meta["markat_applied_items"]

    gm_skipped = _cse_identity_graph()
    events_skipped = eliminate_identities_and_cse(
        gm_skipped, enable_cse=True, skip_rewrites={key}
    )
    assert len(events_skipped) == 1
    # Same stable key is allocated before the skip check...
    # ...but the CSE-only event must not claim it.
    assert events_skipped[0].rewrite_id == ""
    assert _count(gm_skipped, lambda n: n.op == "call_method" and n.target == "to") == 1
    assert _count(gm_skipped, lambda n: n.target is torch.relu) == 1
    record_rewrites_from_events(gm_skipped, events_skipped)
    assert key not in gm_skipped.meta.get("markat_applied_items", [])


def test_cli_reports_missing_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from markat.cli import main

    monkeypatch.setattr(
        sys, "argv", ["markat", "bisect", "no_such_checkpoint.pt", "--example-inputs", "2,4"]
    )
    with pytest.raises(SystemExit):
        main()
