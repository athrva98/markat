# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Per-phase cost attribution (MKT-1341): exact deterministic counters.

No wall-clock value is ever asserted: ``wall_seconds`` is checked only for
presence when explicitly enabled and for absence by default.
"""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat import simplify
from markat.calibration.profiler import CalibrationProfile, LayerActivationStats
from markat.config import (
    QuantizationConfig,
    QuantScheme,
    SimplificationConfig,
)
from markat.egraph.core import EGraph, ENode
from markat.egraph.pass_runner import run_egraph_simplification
from markat.egraph.rules import build_standard_rules
from markat.quantization import planner as planner_module
from markat.quantization.planner import (
    PlannerCostStats,
    _evaluate_layer_candidates,
    run_mixed_precision_quantization,
)
from markat.report import PhaseCostRecord, RewriteEvent, SimplificationReport
from markat.robotics.loop_hoister import hoist_loop_invariant_conditioning


def _stats(sample: torch.Tensor) -> LayerActivationStats:
    return LayerActivationStats(
        sample_inputs=sample,
        output_energy=1.0,
        amplification_factor=1.0,
        max_abs_activation=float(sample.abs().max()),
        percentile_999_abs=float(sample.abs().flatten()[:65536].quantile(0.999)),
        min_activation=float(sample.min()),
        max_activation=float(sample.max()),
        outlier_ratio=1.0,
    )


def test_phase_record_defaults_and_report_notes() -> None:
    record = PhaseCostRecord(phase="algebraic")
    assert record.nodes_scanned == 0
    assert record.rewrite_events == 0
    assert record.rewrites_by_rule == {}
    assert record.counters == {}
    assert record.wall_seconds is None

    report = SimplificationReport()
    # Back-compat: a default report carries no attribution and summarizes
    # exactly as before the field existed.
    assert report.cost_attribution == {}
    assert report == SimplificationReport()
    assert "Per-Phase Cost Attribution" not in report.summary()
    assert report.cost_attribution_table() == ""

    report.note_phase_scan("algebraic", 40)
    report.note_phase_scan("algebraic", 35)
    report.note_phase_events(
        "algebraic",
        [
            RewriteEvent(phase="algebraic_egraph", rule_name="double_neg", description="d"),
            RewriteEvent(phase="algebraic_egraph", rule_name="double_neg", description="d"),
            RewriteEvent(phase="fusion", rule_name="sibling_linear_fusion", description="f"),
        ],
    )
    report.add_phase_counters("algebraic", {"egraph_iterations": 3})
    report.add_phase_counters("algebraic", {"egraph_iterations": 2})

    record = report.cost_attribution["algebraic"]
    assert record.nodes_scanned == 75
    assert record.counters["pass_invocations"] == 2
    assert record.counters["egraph_iterations"] == 5
    assert record.rewrite_events == 3
    assert record.rewrites_by_rule == {"double_neg": 2, "sibling_linear_fusion": 1}

    as_dict = record.to_dict()
    assert as_dict["phase"] == "algebraic"
    assert as_dict["nodes_scanned"] == 75
    assert as_dict["wall_seconds"] is None
    assert isinstance(as_dict["counters"]["egraph_iterations"], int)

    table = report.cost_attribution_table()
    assert "[algebraic]" in table and "nodes_scanned=75" in table
    assert "Per-Phase Cost Attribution" in report.summary()
    assert "nodes_scanned=75" in report.summary()


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_wall_time_is_opt_in_and_counters_stay_deterministic() -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 8)
    _, default_report = simplify(
        _TinyNet().eval(), example_inputs=(x,), calibration_data=[(x,)]
    )
    assert default_report.cost_attribution
    for record in default_report.cost_attribution.values():
        assert record.wall_seconds is None

    torch.manual_seed(7)
    _, timed_report = simplify(
        _TinyNet().eval(),
        example_inputs=(x,),
        calibration_data=[(x,)],
        config=SimplificationConfig(record_phase_wall_time=True),
    )
    # Presence only: no wall-clock magnitude is asserted anywhere.
    assert timed_report.cost_attribution["algebraic"].wall_seconds is not None
    assert timed_report.cost_attribution["frontend"].wall_seconds is not None

    def stripped(rep: SimplificationReport) -> dict[str, object]:
        return {
            phase: {
                "nodes_scanned": rec.nodes_scanned,
                "rewrite_events": rec.rewrite_events,
                "rewrites_by_rule": dict(rec.rewrites_by_rule),
                "counters": dict(rec.counters),
            }
            for phase, rec in rep.cost_attribution.items()
        }

    assert stripped(timed_report) == stripped(default_report)


def test_egraph_core_counts_saturation_iterations() -> None:
    graph = EGraph()
    leaf = graph.add(ENode("leaf", (), ("x",)))
    inner = graph.add(ENode("neg", (leaf,)))
    graph.add(ENode("neg", (inner,)))
    triggered = graph.saturate(
        build_standard_rules(), max_iterations=8, node_limit=2500
    )
    assert triggered == ["double_neg"]
    # One merging pass plus the terminating no-merge pass.
    assert graph.saturation_iterations == 2


def test_make_egraph_counts_saturation_iterations() -> None:
    from markat.egraph._rs_bridge import make_egraph

    graph = make_egraph()
    leaf = graph.add(ENode("leaf", (), ("x",)))
    inner = graph.add(ENode("neg", (leaf,)))
    graph.add(ENode("neg", (inner,)))
    assert graph.saturate(build_standard_rules(), max_iterations=8, node_limit=2500) == [
        "double_neg"
    ]
    assert graph.saturation_iterations == 2


def test_pass_runner_cost_stats_exact_per_call() -> None:
    torch.manual_seed(11)
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8)).eval()
    graph = fx.symbolic_trace(model)
    from markat.frontend.metadata import propagate_metadata

    x = torch.randn(2, 8)
    propagate_metadata(graph, (x,))
    nodes_before = len(graph.graph.nodes)
    stats: dict[str, int] = {}
    run_egraph_simplification(
        graph,
        config=SimplificationConfig().algebraic,
        hardware=SimplificationConfig().hardware,
        example_inputs=(x,),
        cost_stats=stats,
    )
    assert stats["egraph_calls"] == 1
    assert stats["egraph_nodes_scanned"] == nodes_before
    assert stats["egraph_lifted_nodes"] > 0
    assert stats["egraph_iterations"] >= 1
    assert stats["egraph_eclasses"] > 0
    assert stats["egraph_enodes"] > 0


def test_planner_cost_stats_candidate_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(143)
    lin = nn.Linear(16, 8, bias=False)
    x = torch.randn(8, 16)
    profile = CalibrationProfile(layer_stats={"fc": _stats(x)})
    config = QuantizationConfig(
        candidate_schemes=[
            QuantScheme.FP32,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.INT8_WEIGHT_ONLY,
        ],
        min_weight_elements=0,
        protected_module_patterns=[],
    )
    real_build = planner_module.build_quantized_module

    def flaky_build(mod, scheme, *args, **kwargs):
        if scheme == QuantScheme.INT8_STATIC_QDQ:
            raise RuntimeError("expected scalar type Int but found Long")
        return real_build(mod, scheme, *args, **kwargs)

    monkeypatch.setattr(planner_module, "build_quantized_module", flaky_build)
    stats = PlannerCostStats()
    _, candidates = _evaluate_layer_candidates(
        "fc", lin, config, profile, cost_stats=stats
    )
    assert stats.scheme_slots == 3
    assert stats.candidate_attempts == 3
    assert stats.candidate_evals == 2
    assert stats.candidate_failures == 1
    # One reference forward + one surviving quantized-candidate forward.
    assert stats.forward_evals == 2
    assert [c.scheme for c in candidates] == [
        QuantScheme.FP32,
        QuantScheme.INT8_WEIGHT_ONLY,
    ]
    counters = stats.to_counters()
    assert counters["planner_layers"] == 0  # per-layer eval does not set layers
    assert counters["planner_candidate_evals"] == 2


def test_planner_cost_stats_guardrail_upgrade() -> None:
    torch.manual_seed(140)
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 8)))
    x = torch.randn(8, 16)
    with torch.no_grad():
        ref = gm(x)
    profile = CalibrationProfile(layer_stats={"0": _stats(x)}, reference_outputs=[ref])
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_DYNAMIC],
        min_sqnr_db=0.0,
        max_relative_l2_error=10.0,
        verify_end_to_end=True,
        enable_smoothquant=False,
        protected_module_patterns=[],
        min_weight_elements=0,
    )
    stats = PlannerCostStats()
    run_mixed_precision_quantization(
        gm,
        config,
        profile=profile,
        verification_batches=[(x * 100.0,)],
        cost_stats=stats,
    )
    assert stats.layers == 1
    assert stats.scheme_slots == 2
    assert stats.candidate_attempts == 2
    assert stats.candidate_evals == 2
    assert stats.forward_evals == 2
    assert stats.candidate_failures == 0
    assert stats.guardrail_upgrades == 1
    assert stats.end_to_end_measures == 2
    assert type(gm.get_submodule("0")) is nn.Linear


class _CensusBlock(nn.Module):
    """Decomposed transformer-idiom block: eager attention + SwiGLU MLP + RMSNorm."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.wq = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.bq = nn.Parameter(torch.zeros(dim))
        self.wk = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.bk = nn.Parameter(torch.zeros(dim))
        self.wv = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.bv = nn.Parameter(torch.zeros(dim))
        self.wo = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.bo = nn.Parameter(torch.zeros(dim))
        self.wg = nn.Parameter(torch.randn(dim, 2 * dim) * 0.1)
        self.bg = nn.Parameter(torch.zeros(2 * dim))
        self.wu = nn.Parameter(torch.randn(dim, 2 * dim) * 0.1)
        self.bu = nn.Parameter(torch.zeros(2 * dim))
        self.wd = nn.Parameter(torch.randn(2 * dim, dim) * 0.1)
        self.bd = nn.Parameter(torch.zeros(dim))
        self.g1 = nn.Parameter(torch.ones(dim))
        self.g2 = nn.Parameter(torch.ones(dim))

    @staticmethod
    def _rms(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._rms(x, self.g1)
        q = F.linear(h, self.wq.t(), self.bq)
        k = F.linear(h, self.wk.t(), self.bk)
        v = F.linear(h, self.wv.t(), self.bv)
        scores = torch.matmul(q, k.transpose(-1, -2)) * 0.17677669529663687
        ctx = torch.matmul(torch.softmax(scores, dim=-1), v)
        x = x + F.linear(ctx, self.wo.t(), self.bo)
        h = self._rms(x, self.g2)
        gate = F.silu(F.linear(h, self.wg.t(), self.bg)) * F.linear(h, self.wu.t(), self.bu)
        return x + F.linear(gate, self.wd.t(), self.bd)


class _CensusNet(nn.Module):
    def __init__(self, blocks: int = 16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(_CensusBlock() for _ in range(blocks))
        self.wh = nn.Parameter(torch.randn(32, 32) * 0.1)
        self.bh = nn.Parameter(torch.zeros(32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return F.linear(x, self.wh.t(), self.bh)


@pytest.fixture(scope="module")
def census_report() -> SimplificationReport:
    torch.manual_seed(0)
    x = torch.randn(2, 4, 32)
    _, report = simplify(
        _CensusNet().eval(), example_inputs=(x,), calibration_data=[(x,)]
    )
    return report


def test_census_fixture_attribution_identities(census_report: SimplificationReport) -> None:
    report = census_report
    # Census scale: a decomposed graph in the 500-2000 node band.
    assert 500 <= report.before.num_nodes <= 2000

    for phase in ("frontend", "structural_attention", "algebraic", "quantization", "final_verification"):
        record = report.cost_attribution[phase]
        assert record.nodes_scanned > 0, phase
        assert record.counters["pass_invocations"] >= 1, phase
        assert record.wall_seconds is None, phase

    # Every emitted rewrite is attributed to exactly one phase bucket.
    assert (
        sum(rec.rewrite_events for rec in report.cost_attribution.values())
        == len(report.rewrites)
    )
    for record in report.cost_attribution.values():
        assert record.rewrite_events == sum(record.rewrites_by_rule.values())

    assert report.cost_attribution["frontend"].counters["baseline_forwards"] == 1
    assert report.cost_attribution["final_verification"].counters["fidelity_forwards"] == 1

    algebraic = report.cost_attribution["algebraic"].counters
    assert algebraic["egraph_calls"] >= 1
    assert algebraic["egraph_iterations"] >= 1
    assert algebraic["egraph_eclasses_total"] > 0
    assert algebraic["egraph_enodes_total"] > 0
    assert algebraic["egraph_eclasses_max"] <= algebraic["egraph_eclasses_total"]
    assert algebraic["egraph_nodes_scanned"] > 0

    quant = report.cost_attribution["quantization"].counters
    schemes_per_layer = len(
        {QuantScheme.FP32, *SimplificationConfig().quantization.candidate_schemes}
    )
    assert quant["planner_layers"] > 0
    assert quant["planner_scheme_slots"] == quant["planner_layers"] * schemes_per_layer
    # MKT-1347: every layer's INT8-static candidate is built, then pruned
    # before its forward by the output-grid distortion lower bound (the
    # measured weight-only candidate dominates it on benefit/latency/
    # distortion), so evals drop by exactly the pruned count while attempts
    # (builds) are unchanged and selections are identical.
    assert quant["planner_pruned_before_eval"] == quant["planner_layers"]
    assert quant["planner_pruned_static_grid_dominated"] == quant["planner_layers"]
    assert quant["planner_candidate_evals"] == (
        quant["planner_scheme_slots"] - quant["planner_pruned_before_eval"]
    )
    assert quant["planner_candidate_attempts"] == quant["planner_scheme_slots"]
    assert quant["planner_candidate_failures"] == 0
    # One reference forward per layer + one forward per non-FP32 candidate;
    # the reference replaces the FP32 candidate's (trivial) slot, so the
    # forward count still equals the candidate-eval count.
    assert quant["planner_forward_evals"] == quant["planner_candidate_evals"]
    assert quant["calibration_batches"] == 1

    assert "nodes_scanned=" in report.summary()


def test_census_attribution_is_deterministic(census_report: SimplificationReport) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 4, 32)
    _, again = simplify(
        _CensusNet().eval(), example_inputs=(x,), calibration_data=[(x,)]
    )
    assert {
        phase: rec.to_dict() for phase, rec in again.cost_attribution.items()
    } == {phase: rec.to_dict() for phase, rec in census_report.cost_attribution.items()}
    assert [ev.rule_name for ev in again.rewrites] == [
        ev.rule_name for ev in census_report.rewrites
    ]


# MKT-1346 (profiling slice 2a) baseline, measured pre-fusion on this exact
# _CensusNet fixture (822 nodes before simplification): structural_attention
# scanned 5465 nodes over 8 pass invocations -- per-scan graph sizes
# 822 (fold), 709 (MHA), 709 (SDPA), 709 (baddbmm), 709 (eager), 709 (RMSNorm),
# 549 (RoPE slice-writes), 549 (diagnostics); the RoPE chunk-cat recognizer
# additionally ran an uncounted finder sweep over the 549-node graph.
_CENSUS_STRUCTURAL_BASELINE_NODES_SCANNED = 5465
_CENSUS_STRUCTURAL_BASELINE_INVOCATIONS = 8


def test_census_structural_attention_scans_are_fused(
    census_report: SimplificationReport,
) -> None:
    record = census_report.cost_attribution["structural_attention"]
    # Fused (MKT-1346): fold scan (822) + shared-candidate attention scan
    # (709, MHA+SDPA+baddbmm from one snapshot) + shared-finder idiom scan
    # (709, eager/RMSNorm/RoPE recognizers + diagnostics from one sweep).
    # MKT-1354 op-index gating then skips the attention scan on this census
    # graph (zero call_module nodes, no functional SDPA, no bmm-named call)
    # while the idiom scan stays because softmax/rsqrt triggers are present:
    # 2240 - 709 = 1531 over 2 invocations, one skip recorded.
    # MKT-1358 gates the fold scan on constant-closure candidate presence:
    # this graph is fold-rich (get_attr-seeded transposes), so the fold scan
    # and its counters are unchanged -- 1531 over 2 invocations, one skip.
    assert record.counters["pass_invocations"] == 2
    assert record.nodes_scanned == 1531
    assert record.counters["scans_skipped_no_candidates"] == 1
    # Two structural index builds: the fold gate's fresh snapshot over the
    # 822-node graph (canonicalize and multistream both ran and invalidated
    # the frontend snapshot), then -- after the fold ran and invalidated
    # again -- the post-fold 709-node snapshot shared by the attention and
    # idiom gates (the idiom gate reuses it because the skipped attention
    # scan mutated nothing).
    assert record.counters["op_index_builds"] == 2
    assert record.counters["op_index_nodes_scanned"] == 1531
    # At least 40% below the pre-fusion baseline (5465 -> 1531 is -72%).
    assert record.nodes_scanned <= int(0.6 * _CENSUS_STRUCTURAL_BASELINE_NODES_SCANNED)
    assert _CENSUS_STRUCTURAL_BASELINE_INVOCATIONS == 8
    # Identity: the same structural events as the pre-fusion baseline --
    # one fold event and 32 RMSNorm rewrites, no declines, and no
    # diagnostics (rewritten chains go silent, exactly as before).
    assert record.rewrites_by_rule == {
        "compile_time_const_eval": 1,
        "decomposed_rmsnorm_to_fused_rms_norm": 32,
    }
    assert census_report.after.num_nodes == 387


def test_census_entry_scans_index_gating_counters(
    census_report: SimplificationReport,
) -> None:
    # MKT-1354 on the candidate-rich census graph: every entry scan whose
    # trigger ops exist still runs and counts exactly as before (frontend
    # canonicalize rewrites the 16 traced transpose methods; multistream
    # sees repeated silu buckets), with each index build counted honestly
    # in its own counter instead of ``nodes_scanned``.  Canonicalize ran,
    # so its rewrites invalidated the frontend snapshot and the multistream
    # gate rebuilt the index (second build) before running its scan.
    frontend = census_report.cost_attribution["frontend"]
    assert frontend.nodes_scanned == 822
    assert frontend.counters["pass_invocations"] == 1
    assert frontend.counters["op_index_builds"] == 1
    assert frontend.counters["op_index_nodes_scanned"] == 822
    assert frontend.counters.get("scans_skipped_no_candidates", 0) == 0
    assert frontend.rewrites_by_rule == {"transpose_to_function": 16}

    multistream = census_report.cost_attribution["multistream"]
    assert multistream.nodes_scanned == 822
    assert multistream.counters["pass_invocations"] == 1
    assert multistream.counters["op_index_builds"] == 1
    assert multistream.counters["op_index_nodes_scanned"] == 822
    assert multistream.counters.get("scans_skipped_no_candidates", 0) == 0
    assert multistream.rewrite_events == 0


class _TinyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
        self.head = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        return self.head(act + self.scene(scene) + t.unsqueeze(1))


def test_hoister_cost_counters() -> None:
    torch.manual_seed(102)
    policy = _TinyPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.zeros(2)
    scene = torch.randn(2, 4)
    _, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
    )
    # Scene/step clone deepcopies plus the fidelity step-model deepcopy.
    assert report.deepcopy_count >= 3
    assert report.deepcopy_elements > 0
    # 3 reference-rollout forwards + 1 scene encode + 3 denoise-step forwards.
    assert report.fidelity_rollout_forwards == 7
    assert "Hoist Deepcopies" in report.summary()
    # Nested simplify reports carry their own per-phase attribution.
    assert report.scene_encoder_report.cost_attribution
    assert report.denoise_step_report.cost_attribution
