# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Corpus runner: full pipeline per model, measurement collection, manifest check.

Every entry is measured through the production pipeline exactly as a user runs
it: :func:`markat.simplify` on a freshly seeded model, then
:func:`markat.export_onnx` with ``verify_ort=True``, then an independent ONNX
Runtime (CPU) session load-and-execute of the written artifact compared against
the original PyTorch model. The measurement feeds the pinned manifest in
:mod:`corpus.manifests`; any drift fails naming the model and the expectation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import os
import platform
import re
from typing import Any

import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

import markat
from _ort_host_probe import describe_host

from corpus.builders import CorpusEntry, fp32_config, int8_orin_config
from corpus.manifests import MANIFESTS, Manifest

#: Recordings of the environment the pinned fidelity floors were measured on.
#: The floors themselves are asserted; these fields are provenance that must
#: stay populated so a floor can always be traced back to a measurement.
_MEASUREMENT_PROVENANCE = {
    "host": describe_host(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "onnxruntime": ort.__version__,
}


def _rule_multiset(events: list[Any]) -> dict[str, int]:
    """Exact ``(phase, rule_name)`` multiset of a rewrite-event list."""
    counts = Counter((event.phase, event.rule_name) for event in events)
    return {f"{phase}:{rule}": count for (phase, rule), count in sorted(counts.items())}


_EGRAPH_RULE_LIST = re.compile(r"applied (\d+) rule\(s\) \(([^)]*)\)")
_TEMPLATE_EVENTS = frozenset({"block_template_instantiation", "block_template_fallback"})


def _egraph_rule_multiset(events: list[Any]) -> dict[str, int]:
    """Per-rule fire counts across every ``algebraic_egraph`` saturation event.

    One saturation event names the rules that fired inside it (the event's
    ``rule_name`` truncates to five). The description always carries the full
    comma-separated list, so the exact per-rule multiset is recoverable.
    Template bookkeeping events share the phase but carry no rule list; their
    counts are pinned separately through ``template_props``.
    """
    counts: Counter[str] = Counter()
    for event in events:
        if event.phase != "algebraic_egraph":
            continue
        if event.rule_name in _TEMPLATE_EVENTS:
            continue
        match = _EGRAPH_RULE_LIST.search(event.description)
        assert match is not None, (
            f"algebraic_egraph event without a parseable rule list: {event.description!r}"
        )
        declared = int(match.group(1))
        fired = [name.strip() for name in match.group(2).split(",") if name.strip()]
        assert len(fired) == declared, (
            f"rule list {fired} does not match the declared count {declared}"
        )
        counts.update(fired)
    return dict(sorted(counts.items()))


def _event_signature(events: list[Any]) -> list[tuple[Any, ...]]:
    """Engine-comparable structured signature of every rewrite event.

    Free-text descriptions contain float costs that are identical across
    engines by construction (bit-identical e-graph states feed the same cost
    model), but the signature deliberately pins the structural fields: phase,
    rule name, node deltas, the stable rewrite id, and lineage targets.
    """
    return [
        (event.phase, event.rule_name, event.nodes_before, event.nodes_after, event.rewrite_id)
        for event in events
    ]


def _entry_config(kind: str) -> Any:
    if kind == "fp32":
        return fp32_config()
    if kind == "int8_orin":
        return int8_orin_config()
    if kind == "smoothquant":
        from corpus.builders import smoothquant_orin_config

        return smoothquant_orin_config()
    if kind == "rotations":
        from corpus.builders import rotations_fp32_config

        return rotations_fp32_config()
    raise ValueError(f"unknown corpus config kind {kind!r}")


def _entry_inputs(entry: CorpusEntry, seed_offset: int = 0) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator()
    generator.manual_seed(entry.seed + seed_offset)
    return tuple(torch.randn(shape, generator=generator) for shape in entry.input_shapes)


@dataclass
class Measurement:
    """Everything one corpus entry measured on this host."""

    name: str
    family: str
    rule_multiset: dict[str, int] = field(default_factory=dict)
    egraph_rule_multiset: dict[str, int] = field(default_factory=dict)
    node_delta: int = 0
    flops_delta: float = 0.0
    param_byte_delta: float = 0.0
    fidelity_sqnr_db: float = float("-inf")
    fidelity_cosine: float = float("-inf")
    template_stats: dict[str, int] | None = None
    graph_props: dict[str, Any] = field(default_factory=dict)
    #: ONNX/QDQ export telemetry (empty audit when no QDQ nodes were planned).
    fusion_audit: dict[str, int] | None = None
    quantize_nodes: int | None = None
    dequantize_nodes: int | None = None
    ort_sqnr_db: float = float("-inf")
    ort_cosine: float = float("-inf")
    #: Loop-hoisting telemetry for the diffusion fixture.
    hoist_props: dict[str, Any] = field(default_factory=dict)
    #: MKT-301 rotation counters measured by invoking the pass directly.
    rotation_props: dict[str, Any] = field(default_factory=dict)


def _primary(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    tensors = [item for item in output if isinstance(item, torch.Tensor)]
    assert tensors, f"no tensor output found in {type(output)}"
    return tensors[0]


def _sqnr_db(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    reference_f = reference.detach().float().reshape(-1)
    candidate_f = candidate.detach().float().reshape(-1)
    noise = reference_f - candidate_f
    signal_power = float(reference_f.pow(2).sum())
    noise_power = float(noise.pow(2).sum())
    if noise_power == 0.0:
        return float("inf")
    return float(10.0 * math.log10(signal_power / noise_power))


def _cosine(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    reference_f = reference.detach().float().reshape(-1)
    candidate_f = candidate.detach().float().reshape(-1)
    if float(reference_f.pow(2).sum()) <= 1e-12 or float(candidate_f.pow(2).sum()) <= 1e-12:
        return 1.0 if float((reference_f - candidate_f).pow(2).sum()) <= 1e-12 else 0.0
    return float(
        F.cosine_similarity(reference_f.unsqueeze(0), candidate_f.unsqueeze(0), dim=1)
    )


def resolve_attr_shape(gm: Any, node: Any) -> tuple[int, ...]:
    from markat.frontend.metadata import resolve_attr

    value = resolve_attr(gm, str(node.target))
    assert isinstance(value, torch.Tensor)
    return tuple(value.shape)


def _graph_properties(entry: CorpusEntry, gm: Any) -> dict[str, Any]:
    """DAG/template-adjacent graph properties pinned by some manifests."""
    modules = dict(gm.named_modules())
    if entry.name == "mixer_shared_qkv_dag":
        # Single-payment property: the shared QKV projection is materialized
        # exactly once and fans out to all three chunk consumers.
        qkv_calls = [
            node
            for node in gm.graph.nodes
            if node.op == "call_module" and isinstance(modules.get(str(node.target)), nn.Linear)
            and str(node.target).endswith("qkv")
        ]
        return {"qkv_projection_calls": len(qkv_calls)}
    if entry.name == "optimization_slice_of_matmul":
        weights = [
            resolve_attr_shape(gm, node)
            for node in gm.graph.nodes
            if node.op == "get_attr"
        ]
        weights += [
            tuple(mod.weight.shape)
            for mod in modules.values()
            if isinstance(mod, nn.Linear)
        ]
        # JSON-stable spelling so the manifest pin compares by value.
        return {"weight_shapes": sorted([list(shape) for shape in weights])}
    if entry.name == "optimization_wide_fanout":
        # Single-payment/consolidation topology: the baseline graph invokes 5
        # Linear modules (1 shared projection + 4 branch Linears); after the
        # affine branch merges the final graph must invoke exactly 1 fused
        # Linear. Counting by module type (not name) is non-vacuous — the
        # merge renames the surviving module, so a name filter would always
        # report 0 even if the consolidation regressed.
        linear_calls = [
            node
            for node in gm.graph.nodes
            if node.op == "call_module" and isinstance(modules.get(str(node.target)), nn.Linear)
        ]
        baseline = entry.baseline_linear_calls
        return {"linear_call_nodes": len(linear_calls), "baseline_linear_calls": baseline}
    return {}


def _run_hoist(entry: CorpusEntry, model: nn.Module, inputs: tuple[torch.Tensor, ...]) -> dict[str, Any]:
    from markat.robotics.loop_hoister import hoist_loop_invariant_conditioning

    _rollout, report = hoist_loop_invariant_conditioning(
        model,
        example_step_inputs=list(inputs),
        varying_inputs=entry.hoist["varying"],
        num_steps=entry.hoist["num_steps"],
        config=fp32_config(),
    )
    return {
        "num_steps": report.num_steps,
        "rollout_flop_reduction_ratio": round(report.rollout_flop_reduction_ratio, 6),
        "hoisted_call_ops": report.hoisted_call_ops,
        "step_call_ops": report.step_call_ops,
        "rollout_sqnr_db": (
            round(report.rollout_fidelity.sqnr_db, 3) if report.rollout_fidelity else None
        ),
    }


def _run_rotations(entry: CorpusEntry) -> dict[str, Any]:
    """Invoke the MKT-301 rotation pass directly on a fresh traced model and report its counters."""
    from torch.fx import symbolic_trace

    from markat.quantization.rotations import rotate_residual_streams

    torch.manual_seed(entry.seed)
    gm = symbolic_trace(entry.build())
    components, skips = rotate_residual_streams(gm)
    matched = [
        {
            "components_matched": len(components),
            "streams_conjugated": len(components),
            "layernorm_fusions": sum(c["layernorm_fusions"] for c in components),
            "fused_linears": sum(c["fused_linears"] for c in components),
            "skips": len(skips),
        }
    ] if components else []
    return {"components": matched, "skips": [{"anchor": a, "reason": r} for a, r in skips]}


def simplify_entry(
    entry: CorpusEntry, model: nn.Module, inputs: tuple[torch.Tensor, ...]
) -> tuple[Any, Any]:
    """Run :func:`markat.simplify` with the entry's pipeline config."""
    config = _entry_config(entry.config_kind)
    return markat.simplify(model, example_inputs=inputs, config=config)


def measure_rules(entry: CorpusEntry, config: Any) -> Measurement:
    """Re-run only the simplify phase with an explicit config (mutation testing).

    Used by the mutation test: a test-local config perturbation (e.g. disabling
    affine folding) must make the manifest's pinned rule multiset fail with the
    named expectation. No export and no ORT execution are needed to observe the
    drift.
    """
    torch.manual_seed(entry.seed)
    model = entry.build()
    inputs = _entry_inputs(entry)
    _gm, report = markat.simplify(model, example_inputs=inputs, config=config)
    measured = Measurement(name=entry.name, family=entry.family)
    measured.rule_multiset = _rule_multiset(report.rewrites)
    measured.egraph_rule_multiset = _egraph_rule_multiset(report.rewrites)
    return measured


def measure_full(entry: CorpusEntry, tmp_dir: Any) -> Measurement:
    """Full pipeline: simplify -> export_onnx(verify_ort=True) -> ORT execution."""
    torch.manual_seed(entry.seed)
    model = entry.build()
    inputs = _entry_inputs(entry)

    with torch.no_grad():
        reference = _primary(model(*inputs))

    gm, report = simplify_entry(entry, model, inputs)

    measured = Measurement(name=entry.name, family=entry.family)
    measured.rule_multiset = _rule_multiset(report.rewrites)
    measured.egraph_rule_multiset = _egraph_rule_multiset(report.rewrites)
    measured.node_delta = report.after.num_nodes - report.before.num_nodes
    measured.flops_delta = round(report.after.estimated_flops - report.before.estimated_flops, 3)
    measured.param_byte_delta = round(
        report.after.parameter_bytes - report.before.parameter_bytes, 3
    )
    if report.fidelity is not None:
        measured.fidelity_sqnr_db = round(report.fidelity.sqnr_db, 3)
        measured.fidelity_cosine = round(report.fidelity.cosine_similarity, 6)
    measured.template_stats = report.template_stats
    measured.graph_props = _graph_properties(entry, gm)
    if entry.name == "rotation_outlier_vit":
        measured.rotation_props = _run_rotations(entry)

    # The diffusion fixture additionally pins the loop-hoisting report.
    if entry.hoist:
        torch.manual_seed(entry.seed)
        fresh_model = entry.build()
        measured.hoist_props = _run_hoist(entry, fresh_model, inputs)

    # Export with ORT verification on, then execute the written artifact in an
    # independent ORT CPU session: the execution gate.
    target_backend = _entry_config(entry.config_kind).target_backend
    artifact = os.path.join(str(tmp_dir), f"{entry.name}.onnx")
    _proto, export_report = markat.export_onnx(
        gm,
        inputs,
        output_path=artifact,
        target_backend=target_backend,
        require_fused_int8=entry.config_kind == "int8_orin",
    )
    assert export_report.onnx_checker_passed is True, entry.name
    assert export_report.ort_fidelity is not None, entry.name
    measured.fusion_audit = dict(export_report.fusion_audit)
    measured.quantize_nodes = export_report.num_quantize_nodes
    measured.dequantize_nodes = export_report.num_dequantize_nodes

    session = ort.InferenceSession(artifact, providers=["CPUExecutionProvider"])
    input_names = [meta.name for meta in session.get_inputs()]
    feeds = {
        name: tensor.detach().cpu().numpy() for name, tensor in zip(input_names, inputs)
    }
    actual = session.run(None, feeds)[0]
    actual_tensor = torch.from_numpy(actual)
    measured.ort_sqnr_db = round(_sqnr_db(reference, actual_tensor), 3)
    measured.ort_cosine = round(_cosine(reference, actual_tensor), 6)
    return measured


def measure_engine_events(entry: CorpusEntry, engine: str) -> list[tuple[Any, ...]]:
    """Re-run the pipeline under one e-graph engine and return event signatures."""
    previous = os.environ.get("MARKAT_EGRAPH")
    previous_require = os.environ.get("MARKAT_REQUIRE_RS")
    try:
        os.environ["MARKAT_EGRAPH"] = engine
        # Forcing the reference engine while the outer environment requires the
        # extension is a selection contradiction; a parity run must be able to
        # force either engine regardless of the outer request.
        if previous_require is not None:
            os.environ.pop("MARKAT_REQUIRE_RS", None)
        from markat.egraph import _rs_bridge

        assert _rs_bridge.requested_engine() == engine
        torch.manual_seed(entry.seed)
        model = entry.build()
        inputs = _entry_inputs(entry)
        _gm, report = simplify_entry(entry, model, inputs)
        return _event_signature(report.rewrites)
    finally:
        if previous is None:
            os.environ.pop("MARKAT_EGRAPH", None)
        else:
            os.environ["MARKAT_EGRAPH"] = previous
        if previous_require is not None:
            os.environ["MARKAT_REQUIRE_RS"] = previous_require


# ---------------------------------------------------------------------------
# Manifest checking
# ---------------------------------------------------------------------------


def _fail(name: str, expectation: str, detail: str) -> None:
    raise AssertionError(f"[{name} :: {expectation}] {detail}")


def _compare_counts(name: str, expectation: str, pinned: dict[str, int], actual: dict[str, int]) -> None:
    """Assert the measured multiset is *exactly* the pinned one.

    The key set must match exactly: a rule that stopped firing fails on the
    missing key, and a rule that starts firing (a drift the per-key loop below
    would silently ignore for unpinned keys) fails on the extra key.
    """
    missing = sorted(set(pinned) - set(actual))
    extra = sorted(set(actual) - set(pinned))
    if missing or extra:
        _fail(
            name,
            expectation,
            f"rule multiset key set drifted: missing={missing} extra={extra} "
            f"(measured multiset: {actual})",
        )
    for key, expected_count in pinned.items():
        actual_count = actual.get(key, 0)
        if actual_count != expected_count:
            _fail(
                name,
                expectation,
                f"{key}: expected {expected_count} fire(s), measured {actual_count} "
                f"(full multiset: {actual})",
            )


def check_manifest(name: str, measured: Measurement, manifest: Manifest | None = None) -> None:
    """Assert every pinned expectation of one corpus entry.

    Each failure names the model and the expectation, per the ticket's
    "any drift fails with the model + expectation named" requirement.
    """
    manifest = manifest if manifest is not None else MANIFESTS[name]
    assert manifest.name == name

    # (a) exact rule-fire multisets
    _compare_counts(name, "rule_multiset", manifest.rule_multiset, measured.rule_multiset)
    _compare_counts(
        name, "egraph_rule_multiset", manifest.egraph_rule_multiset, measured.egraph_rule_multiset
    )

    # (b) fusion counts
    if manifest.fusion_audit is not None:
        assert measured.fusion_audit is not None, name
        for key, expected_count in manifest.fusion_audit.items():
            actual_count = measured.fusion_audit.get(key, 0)
            if actual_count != expected_count:
                _fail(
                    name,
                    "fusion_audit",
                    f"{key}: expected {expected_count}, measured {actual_count} "
                    f"(audit: {measured.fusion_audit})",
                )
    if manifest.qdq_counts is not None:
        expected_q, expected_dq = manifest.qdq_counts
        if (measured.quantize_nodes, measured.dequantize_nodes) != (expected_q, expected_dq):
            _fail(
                name,
                "qdq_counts",
                f"expected ({expected_q}, {expected_dq}) QuantizeLinear/DequantizeLinear, "
                f"measured ({measured.quantize_nodes}, {measured.dequantize_nodes})",
            )

    # (c) artifact deltas
    if measured.node_delta != manifest.node_delta:
        _fail(name, "node_delta", f"expected {manifest.node_delta}, measured {measured.node_delta}")
    if measured.flops_delta != manifest.flops_delta:
        _fail(name, "flops_delta", f"expected {manifest.flops_delta}, measured {measured.flops_delta}")
    if measured.param_byte_delta != manifest.param_byte_delta:
        _fail(
            name,
            "param_byte_delta",
            f"expected {manifest.param_byte_delta}, measured {measured.param_byte_delta}",
        )

    # (d) fidelity floors
    if measured.fidelity_sqnr_db < manifest.sqnr_floor_db:
        _fail(
            name,
            "sqnr_floor",
            f"measured {measured.fidelity_sqnr_db} dB < floor {manifest.sqnr_floor_db} dB",
        )
    if measured.fidelity_cosine < manifest.cosine_floor:
        _fail(
            name,
            "cosine_floor",
            f"measured {measured.fidelity_cosine} < floor {manifest.cosine_floor}",
        )
    if measured.ort_sqnr_db < manifest.ort_sqnr_floor_db:
        _fail(
            name,
            "ort_sqnr_floor",
            f"measured {measured.ort_sqnr_db} dB < floor {manifest.ort_sqnr_floor_db} dB "
            f"[{_MEASUREMENT_PROVENANCE['host']}]",
        )
    if measured.ort_cosine < manifest.ort_cosine_floor:
        _fail(
            name,
            "ort_cosine_floor",
            f"measured {measured.ort_cosine} < floor {manifest.ort_cosine_floor} "
            f"[{_MEASUREMENT_PROVENANCE['host']}]",
        )

    # (e) template / DAG properties
    if manifest.template_props is not None:
        assert measured.template_stats is not None, name
        for key, expected_count in manifest.template_props.items():
            actual_count = measured.template_stats.get(key)
            if actual_count != expected_count:
                _fail(
                    name,
                    "template_props",
                    f"{key}: expected {expected_count}, measured {actual_count} "
                    f"(stats: {measured.template_stats})",
                )
    for key, expected_value in manifest.graph_props.items():
        actual_value = measured.graph_props.get(key)
        if actual_value != expected_value:
            _fail(name, "graph_props", f"{key}: expected {expected_value}, measured {actual_value}")
    if manifest.hoist_props is not None:
        for key, expected_value in manifest.hoist_props.items():
            actual_value = measured.hoist_props.get(key)
            if actual_value != expected_value:
                _fail(
                    name,
                    "hoist_props",
                    f"{key}: expected {expected_value}, measured {actual_value} "
                    f"(hoist telemetry: {measured.hoist_props})",
                )
        rollout_sqnr = measured.hoist_props.get("rollout_sqnr_db")
        if rollout_sqnr is None or rollout_sqnr < manifest.hoist_sqnr_floor_db:
            _fail(
                name,
                "hoist_sqnr_floor",
                f"rollout SQNR {rollout_sqnr} dB < floor {manifest.hoist_sqnr_floor_db} dB",
            )
    for key, expected_value in manifest.rotation_props.items():
        actual_value = measured.rotation_props.get(key)
        if actual_value != expected_value:
            _fail(
                name,
                "rotation_props",
                f"{key}: expected {expected_value}, measured {actual_value} "
                f"(rotation telemetry: {measured.rotation_props})",
            )

    # Provenance: the recorded measurement context must stay populated.
    for key, value in manifest.measured_on.items():
        assert value, f"[{name} :: measured_on] provenance field {key!r} is empty"


def measurement_provenance() -> dict[str, str]:
    return dict(_MEASUREMENT_PROVENANCE)
