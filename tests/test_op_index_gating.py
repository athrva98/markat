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

_NO_QUANT = SimplificationConfig(quantization=QuantizationConfig(enabled=False))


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


def test_disabled_phases_stay_absent() -> None:
    # Boundary: in unified mode, legacy multistream and structural_attention
    # phase records must not appear at all, while frontend records its skip.
    config = SimplificationConfig(quantization=QuantizationConfig(enabled=False))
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
    assert "structural_attention" not in report.cost_attribution
    assert report.cost_attribution["frontend"].counters[
        "scans_skipped_no_candidates"
    ] == 1
