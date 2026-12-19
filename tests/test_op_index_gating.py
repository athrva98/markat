# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Op-type index gating for entry scans (MKT-1354): deterministic counters.

No wall-clock value is asserted.  The pins are exact ``nodes_scanned`` /
``op_index_*`` / ``scans_skipped_no_candidates`` counter values plus event
identity: gated scans emit exactly the events the ungated pass emits
(none), and candidate-rich fixtures keep their full event sequences.
"""

from __future__ import annotations

import operator

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat import simplify
from markat.config import QuantizationConfig, SimplificationConfig
from markat.ir.canonicalize import canonicalize_has_candidates
from markat.ir.op_index import OpTypeIndex
from markat.ir.ops_registry import GRID_SAMPLE_TARGETS
from markat.passes.folding import fold_constants_has_candidates
from markat.robotics.multistream import multistream_has_candidates
from markat.structure.specializer import (
    attention_specialization_has_candidates,
    idiom_recognition_has_candidates,
)

_NO_QUANT = SimplificationConfig(
    unified_egraph_mode=False, quantization=QuantizationConfig(enabled=False)
)


def _manual_graph(specs: list[tuple[str, object]]) -> OpTypeIndex:
    """Index over a hand-built graph: placeholder plus one node per spec.

    ``specs`` entries are ``(fx_op, target)``; execution validity is
    irrelevant -- the index and predicates read only op/target structure.
    """
    graph = fx.Graph()
    placeholder = graph.placeholder("x")
    for op, target in specs:
        graph.create_node(op, target, args=(placeholder,), name=f"n_{len(str(target))}_{op}")
    return OpTypeIndex(graph.nodes)


def test_op_index_counts_targets_names_and_buckets() -> None:
    class Traced(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = F.silu(x)
            z = F.silu(y)
            return torch.softmax(z.transpose(-1, -2), dim=-1)

    graph = fx.symbolic_trace(Traced().eval())
    index = OpTypeIndex.from_graph(graph)
    assert index.total_nodes == len(graph.graph.nodes)
    assert index.untrusted is False
    # silu twice plus torch.softmax are call_function; transpose is a method.
    assert index.op_count("call_function") == 3
    assert index.op_count("call_method") == 1
    assert index.op_count("get_attr") == 0
    assert index.method_count("transpose") == 1
    assert index.method_count("silu") == 0
    assert index.target_count("call_function", F.silu) == 2
    assert index.target_count("call_function", torch.sigmoid) == 0
    assert index.idiom_name_count("silu") == 2
    assert index.idiom_name_count("softmax") == 1
    assert index.idiom_name_count("transpose") == 1
    assert index.has_function_name_containing("silu") is True
    assert index.has_function_name_containing("bmm") is False
    # Two silu nodes share one (op, str(target)) bucket.
    assert index.max_str_target_bucket == 2


def test_op_index_untrusted_targets_stay_conservative() -> None:
    class UnhashableTarget:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, value: object) -> object:
            return value

    class WeirdNameTarget:
        __name__ = 123  # type: ignore[assignment]

        def __call__(self, value: object) -> object:
            return value

    # fx.Graph refuses unhashable targets at insertion, so build the node
    # directly: the index consumes node objects, not graph membership.
    graph = fx.Graph()
    placeholder = graph.placeholder("x")
    bad_node = fx.Node(
        graph, "bad", "call_function", UnhashableTarget(), (placeholder,), {}
    )
    unhashable = OpTypeIndex([bad_node])
    assert unhashable.untrusted is True
    weird_name = _manual_graph([("call_function", WeirdNameTarget())])
    assert weird_name.untrusted is True

    class EmptyBaseTarget:
        __name__ = ".weird"

        def __call__(self, value: object) -> object:
            return value

    # A raw name whose base part before the first dot is empty simply
    # contributes no idiom-name bucket (and stays trusted).
    empty_base = _manual_graph([("call_function", EmptyBaseTarget())])
    assert empty_base.untrusted is False
    assert empty_base.idiom_name_count("") == 0
    assert empty_base.has_function_name_containing("weird") is True
    # An unhashable query target cannot match any bucket and must not raise.
    assert unhashable.target_count("call_function", []) == 0  # type: ignore[arg-type]
    # Every gate answers "may have candidates" on an untrusted index.
    for index in (unhashable, weird_name):
        assert canonicalize_has_candidates(index) is True
        assert multistream_has_candidates(index) is True
        assert attention_specialization_has_candidates(index) is True
        assert idiom_recognition_has_candidates(index) is True
        assert fold_constants_has_candidates(index) is True


def test_canonicalize_gate_triggers() -> None:
    # No layout method and no ATen layout function: provably zero rewrites.
    plain = _manual_graph([("call_function", torch.relu)])
    assert canonicalize_has_candidates(plain) is False
    # A traced transpose method is a canonicalize candidate.
    by_method = _manual_graph([("call_method", "transpose")])
    assert canonicalize_has_candidates(by_method) is True
    assert canonicalize_has_candidates(_manual_graph([("call_method", "clone")])) is True
    # The ATen view overload is a candidate; aten add is not.
    by_aten = _manual_graph([("call_function", torch.ops.aten.view.default)])
    assert canonicalize_has_candidates(by_aten) is True
    by_aten_add = _manual_graph([("call_function", torch.ops.aten.add.Tensor)])
    assert canonicalize_has_candidates(by_aten_add) is False


def test_multistream_gate_triggers() -> None:
    # One silu node, no slice extraction, no repeated bucket: no path can
    # form a group, hoist a slice, or diagnose a near miss.
    single = _manual_graph([("call_function", F.silu)])
    assert multistream_has_candidates(single) is False
    # A lone slice-extraction trigger keeps the scan (hoist candidates and
    # distinct-target cluster declines key on sibling slices).
    by_slice = _manual_graph(
        [("call_function", operator.getitem), ("call_function", torch.relu)]
    )
    assert multistream_has_candidates(by_slice) is True
    by_squeeze_method = _manual_graph([("call_method", "squeeze")])
    assert multistream_has_candidates(by_squeeze_method) is True
    # Repeated targets without any slice node: placeholder-fed zipper
    # stages batch without slices, so repetition alone keeps the scan.
    repeated = _manual_graph(
        [("call_function", F.silu), ("call_function", F.silu)]
    )
    assert multistream_has_candidates(repeated) is True
    # Two grid-sampler nodes under *different* spellings share no
    # (op, target) bucket, but the combined grid bucket reaches two.
    assert len(GRID_SAMPLE_TARGETS) >= 2
    two_grids = _manual_graph(
        [
            ("call_function", GRID_SAMPLE_TARGETS[0]),
            ("call_function", GRID_SAMPLE_TARGETS[1]),
        ]
    )
    assert multistream_has_candidates(two_grids) is True
    one_grid = _manual_graph([("call_function", GRID_SAMPLE_TARGETS[0])])
    assert multistream_has_candidates(one_grid) is False


def test_attention_gate_triggers() -> None:
    plain = _manual_graph([("call_function", torch.relu)])
    assert attention_specialization_has_candidates(plain) is False
    by_module = _manual_graph([("call_module", "attn")])
    assert attention_specialization_has_candidates(by_module) is True
    by_sdpa = _manual_graph(
        [("call_function", F.scaled_dot_product_attention)]
    )
    assert attention_specialization_has_candidates(by_sdpa) is True
    by_baddbmm = _manual_graph([("call_function", torch.baddbmm)])
    assert attention_specialization_has_candidates(by_baddbmm) is True
    # The finder collects only the functional SDPA spelling, so the ATen
    # overload alone is genuinely not a candidate for these specializers.
    by_aten_sdpa = _manual_graph(
        [("call_function", torch.ops.aten.scaled_dot_product_attention.default)]
    )
    assert attention_specialization_has_candidates(by_aten_sdpa) is False


def test_idiom_gate_triggers() -> None:
    plain = _manual_graph([("call_function", torch.relu)])
    assert idiom_recognition_has_candidates(plain) is False
    assert (
        idiom_recognition_has_candidates(_manual_graph([("call_function", torch.softmax)]))
        is True
    )
    assert (
        idiom_recognition_has_candidates(_manual_graph([("call_function", torch.rsqrt)]))
        is True
    )
    assert (
        idiom_recognition_has_candidates(
            _manual_graph([("call_function", torch.reciprocal)])
        )
        is True
    )
    # The div-of-sqrt RMSNorm spelling needs both ops present.
    div_only = _manual_graph([("call_function", torch.div)])
    assert idiom_recognition_has_candidates(div_only) is False
    sqrt_only = _manual_graph([("call_function", torch.sqrt)])
    assert idiom_recognition_has_candidates(sqrt_only) is False
    div_sqrt = _manual_graph(
        [("call_function", torch.div), ("call_function", torch.sqrt)]
    )
    assert idiom_recognition_has_candidates(div_sqrt) is True
    truediv_sqrt = _manual_graph(
        [("call_function", operator.truediv), ("call_function", torch.sqrt)]
    )
    assert idiom_recognition_has_candidates(truediv_sqrt) is True
    assert (
        idiom_recognition_has_candidates(_manual_graph([("call_method", "copy_")]))
        is True
    )
    assert (
        idiom_recognition_has_candidates(_manual_graph([("call_function", torch.cat)]))
        is True
    )


class _NoOpNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_noop_fixture_scans_drop_to_index_only() -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 8)
    gm, report = simplify(
        _NoOpNet().eval(),
        example_inputs=(x,),
        calibration_data=[(x,)],
        config=_NO_QUANT,
    )
    # Identity: no events, graph structure untouched.
    assert report.rewrites == []
    assert [str(node.target) for node in gm.graph.nodes if node.op == "call_module"] == [
        "net.0",
        "net.1",
        "net.2",
    ]
    num_nodes = report.before.num_nodes
    assert num_nodes == 5

    frontend = report.cost_attribution["frontend"]
    # Canonicalize skipped: zero scanned nodes, one index build counted,
    # baseline reference forward still runs (frontend itself is not gated).
    assert frontend.nodes_scanned == 0
    assert frontend.counters["scans_skipped_no_candidates"] == 1
    assert frontend.counters["op_index_builds"] == 1
    assert frontend.counters["op_index_nodes_scanned"] == num_nodes
    assert frontend.counters["baseline_forwards"] == 1
    assert frontend.counters.get("pass_invocations", 0) == 0

    multistream = report.cost_attribution["multistream"]
    # Distinct module targets, no slice/Grid triggers: skipped while reusing
    # the frontend snapshot (canonicalize never ran, so nothing mutated).
    assert multistream.nodes_scanned == 0
    assert multistream.counters["scans_skipped_no_candidates"] == 1
    assert multistream.counters.get("op_index_builds", 0) == 0
    assert multistream.counters.get("pass_invocations", 0) == 0

    structural = report.cost_attribution["structural_attention"]
    # MKT-1358: the fold scan is gated too -- every node here is
    # placeholder-fed through call_module nodes, with no get_attr seed and
    # no zero-input call, so no constant closure can exist.  The fold gate
    # reuses the frontend snapshot; attention still scans because
    # call_module nodes exist (module types are not in the index), and the
    # idiom gate rebuilds after that scan ran: one build, two skips.
    assert structural.nodes_scanned == num_nodes
    assert structural.counters["pass_invocations"] == 1
    assert structural.counters["scans_skipped_no_candidates"] == 2
    assert structural.counters["op_index_builds"] == 1
    assert structural.counters["op_index_nodes_scanned"] == num_nodes


class _TwoInputSilu(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return F.silu(a) + F.silu(b)


def test_placeholder_fed_zipper_is_not_gated() -> None:
    # Soundness pin: repeated silu stages batch with no slice/select/getitem
    # anywhere in the graph, so a slice-presence-only gate would wrongly
    # skip this.  The repeated-bucket condition keeps the scan.
    torch.manual_seed(3)
    a = torch.randn(2, 4)
    b = torch.randn(2, 4)
    gm, report = simplify(
        _TwoInputSilu().eval(),
        example_inputs=(a, b),
        calibration_data=[(a, b)],
        config=_NO_QUANT,
    )
    assert [ev.rule_name for ev in report.rewrites] == [
        "isomorphic_stream_batch_vectorization"
    ]
    multistream = report.cost_attribution["multistream"]
    assert multistream.nodes_scanned == report.before.num_nodes
    assert multistream.counters.get("scans_skipped_no_candidates", 0) == 0
    torch.testing.assert_close(gm(a, b), F.silu(a) + F.silu(b))
    # The batched graph contains a cat node created by the zipper; the
    # structural gate rebuild therefore sees the cat trigger and runs the
    # idiom sweep instead of skipping it on a stale snapshot.  The fold
    # scan is gated on that same rebuild (MKT-1358): zipper output is
    # still placeholder-derived throughout, with no get_attr seed or
    # zero-input call, so no constant closure can exist there either.
    structural = report.cost_attribution["structural_attention"]
    assert structural.counters["scans_skipped_no_candidates"] == 2  # fold + attention
    assert structural.counters["pass_invocations"] == 1  # idiom sweep only


class _DecomposedRms(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gain


def test_idiom_candidates_keep_the_sweep_and_events() -> None:
    torch.manual_seed(0)
    model = _DecomposedRms().eval()
    x = torch.randn(2, 4, 32)
    with torch.no_grad():
        expected = model(x)
    gm, report = simplify(
        model, example_inputs=(x,), calibration_data=[(x,)], config=_NO_QUANT
    )
    # Identity of events: exactly the RMSNorm rewrite the ungated sweep
    # produced, and the fused graph still computes the same function.
    assert [ev.rule_name for ev in report.rewrites] == [
        "decomposed_rmsnorm_to_fused_rms_norm"
    ]
    with torch.no_grad():
        actual = gm(x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    structural = report.cost_attribution["structural_attention"]
    # Fold gated (MKT-1358: every call here is placeholder-derived; the
    # lone get_attr gain only feeds placeholder-derived muls), attention
    # gated (no call_module/SDPA/bmm), idiom sweep kept (rsqrt).
    assert structural.counters["scans_skipped_no_candidates"] == 2
    assert structural.counters["pass_invocations"] == 1
    # Frontend canonicalize is gated on this graph (pow/mean methods are
    # not canonicalize triggers) yet the reference forward still ran.
    frontend = report.cost_attribution["frontend"]
    assert frontend.nodes_scanned == 0
    assert frontend.counters["baseline_forwards"] == 1


class _TransposeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.weight.transpose(-1, -2))


def test_canonicalize_rewrites_invalidate_the_index() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 8)
    _, report = simplify(
        _TransposeNet().eval(),
        example_inputs=(x,),
        calibration_data=[(x,)],
        config=_NO_QUANT,
    )
    assert [ev.rule_name for ev in report.rewrites] == [
        "transpose_to_function",
        "compile_time_const_eval",
    ]
    frontend = report.cost_attribution["frontend"]
    assert frontend.nodes_scanned == report.before.num_nodes
    assert frontend.counters["op_index_builds"] == 1
    # Canonicalize ran and mutated the graph, so the multistream gate must
    # rebuild the snapshot rather than reuse the stale frontend one.
    multistream = report.cost_attribution["multistream"]
    assert multistream.counters["op_index_builds"] == 1
    assert multistream.counters["op_index_nodes_scanned"] == report.before.num_nodes
    assert multistream.counters["scans_skipped_no_candidates"] == 1
    assert multistream.nodes_scanned == 0


class _Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_minimal_graph_gates_every_entry_scan() -> None:
    torch.manual_seed(5)
    x = torch.randn(2, 4)
    gm, report = simplify(
        _Identity().eval(),
        example_inputs=(x,),
        calibration_data=[(x,)],
        config=_NO_QUANT,
    )
    assert report.rewrites == []
    assert report.before.num_nodes == 2
    assert report.cost_attribution["frontend"].nodes_scanned == 0
    assert report.cost_attribution["multistream"].nodes_scanned == 0
    structural = report.cost_attribution["structural_attention"]
    # Every structural scan gates on the single frontend snapshot (no pass
    # ever ran to invalidate it): fold, attention, and idiom all skip, and
    # no structural build is counted at all.
    assert structural.nodes_scanned == 0
    assert structural.counters.get("pass_invocations", 0) == 0
    assert structural.counters["scans_skipped_no_candidates"] == 3
    assert structural.counters.get("op_index_builds", 0) == 0
    torch.testing.assert_close(gm(x), x)


def test_disabled_phases_stay_absent() -> None:
    # Boundary: with robotics disabled the multistream phase record must
    # not appear at all (gating never invents a phase), while the frontend
    # canonicalize gate still applies.
    config = SimplificationConfig(
        unified_egraph_mode=False,
        quantization=QuantizationConfig(enabled=False),
    )
    config.robotics.enabled = False
    torch.manual_seed(7)
    x = torch.randn(2, 8)
    _, report = simplify(
        _NoOpNet().eval(),
        example_inputs=(x,),
        calibration_data=[(x,)],
        config=config,
    )
    assert "multistream" not in report.cost_attribution
    assert report.cost_attribution["frontend"].counters[
        "scans_skipped_no_candidates"
    ] == 1
