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
from dataclasses import dataclass, field, replace
import itertools
import math
import operator
import os
import platform
import re
from typing import Any

import numpy as np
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
    if kind == "int8_orin_tight":
        from corpus.builders import int8_orin_tight_config

        return int8_orin_tight_config()
    if kind == "smoothquant":
        from corpus.builders import smoothquant_orin_config

        return smoothquant_orin_config()
    if kind == "rotations":
        from corpus.builders import rotations_fp32_config

        return rotations_fp32_config()
    if kind == "rotations_fwht":
        from corpus.builders import rotations_fwht_fp32_config

        return rotations_fwht_fp32_config()
    if kind == "gptq":
        from corpus.builders import gptq_config

        return gptq_config()
    raise ValueError(f"unknown corpus config kind {kind!r}")


def _entry_inputs(entry: CorpusEntry, seed_offset: int = 0) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator()
    generator.manual_seed(entry.seed + seed_offset)
    return tuple(torch.randn(shape, generator=generator) for shape in entry.input_shapes)


class _SaturationSpy:
    """E-graph wrapper that records every saturation's triggered rule names.

    The shipped rewrite events name only the rules whose equality survived
    extraction; a rule can fire (add an equivalence) and still lose extraction.
    The wrapper observes both, so a manifest can pin rules the pipeline never
    splices.
    """

    def __init__(self, inner: Any, captured: Counter[str]) -> None:
        self._inner = inner
        self._captured = captured

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def saturate(self, rules: Any, **kwargs: Any) -> list[str]:
        triggered = self._inner.saturate(rules, **kwargs)
        self._captured.update(triggered)
        return triggered


def _simplify_capturing_saturation(
    entry: CorpusEntry,
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    config: Any,
    dynamic_shapes: Any = ...,
) -> tuple[Any, Any, dict[str, int]]:
    """Run :func:`markat.simplify` with the entry's config, capturing saturation fires.

    Returns ``(gm, report, saturation_rule_multiset)``. The capture wraps
    ``pass_runner.make_egraph``, so every saturation in the pipeline — whole
    graph, template representative, and per-block fallback — is observed.
    ``dynamic_shapes=...`` keeps the default (the entry's own declaration);
    passing ``None`` explicitly drops it.
    """
    import markat.egraph.pass_runner as pass_runner

    if dynamic_shapes is ...:
        dynamic_shapes = entry.dynamic_shapes

    captured: Counter[str] = Counter()
    real_make = pass_runner.make_egraph

    def spy_make() -> _SaturationSpy:
        return _SaturationSpy(real_make(), captured)

    pass_runner.make_egraph = spy_make
    try:
        gm, report = markat.simplify(
            model,
            example_inputs=inputs,
            config=config,
            dynamic_shapes=dynamic_shapes,
        )
    finally:
        pass_runner.make_egraph = real_make
    return gm, report, dict(sorted(captured.items()))


@dataclass
class Measurement:
    """Everything one corpus entry measured on this host."""

    name: str
    family: str
    rule_multiset: dict[str, int] = field(default_factory=dict)
    egraph_rule_multiset: dict[str, int] = field(default_factory=dict)
    #: Per-rule fire counts inside every saturation call (shipped or not).
    saturation_rule_multiset: dict[str, int] = field(default_factory=dict)
    node_delta: int = 0
    flops_delta: float = 0.0
    mem_byte_delta: float = 0.0
    param_byte_delta: float = 0.0
    fidelity_sqnr_db: float = float("-inf")
    fidelity_cosine: float = float("-inf")
    template_stats: dict[str, int] | None = None
    graph_props: dict[str, Any] = field(default_factory=dict)
    #: Named lift-refusal skips observed on the final artifact graph.
    lift_skips: dict[str, str] = field(default_factory=dict)
    #: Extractor Solution provenance captured on the reference engine.
    extract_props: dict[str, Any] = field(default_factory=dict)
    #: Dynamic-axis facts: declared dim bounds, artifact axis names, and the
    #: deterministic cost-model FLOPs evaluated at the min/typ/max points.
    dynamic_props: dict[str, Any] = field(default_factory=dict)
    #: Per-layer precision-assignment facts from the planner's quantization map.
    precision_props: dict[str, Any] = field(default_factory=dict)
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
    #: MKT-302 GPTQ telemetry: compensation events/layers and the measured
    #: whole-model SQNR gain over the same pipeline with GPTQ disabled.
    gptq_props: dict[str, Any] = field(default_factory=dict)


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
    if entry.name in ("mixer_shared_qkv_dag", "shared_qkv_deep_dag"):
        # Single-payment property: the shared QKV projection is materialized
        # exactly once and fans out to all three chunk consumers.
        qkv_calls = [
            node
            for node in gm.graph.nodes
            if node.op == "call_module" and isinstance(modules.get(str(node.target)), nn.Linear)
            and str(node.target).endswith("qkv")
        ]
        props: dict[str, Any] = {"qkv_projection_calls": len(qkv_calls)}
        if entry.name == "shared_qkv_deep_dag":
            # The deep DAG keeps every consumer site: consolidation must not
            # silently drop sites, and the shared projection must stay single.
            linear_calls = [
                node
                for node in gm.graph.nodes
                if node.op == "call_module" and isinstance(modules.get(str(node.target)), nn.Linear)
            ]
            props["linear_call_nodes"] = len(linear_calls)
            props["baseline_linear_calls"] = entry.baseline_linear_calls
        return props
    if entry.name == "egraph_slice_prune_1x1_conv":
        # Prune evidence: the static slice's weight selection constant-folds
        # into the weight buffer, so the only surviving selection of a matmul
        # output is the dynamic branch's (its symbolic extents made the lift
        # refuse to normalise it — see ``_observed_lift_skips``).
        return {"matmul_output_slices": _count_matmul_output_slices(gm)}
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
    if entry.name == "robotics_vla_flow_step":
        # Absolute after-graph signature (nodes / call ops); the deltas
        # against the baseline graph are pinned separately by the
        # manifest's node/flops/byte deltas.
        nodes = list(gm.graph.nodes)
        return {
            "num_nodes_after": len(nodes),
            "num_call_ops_after": sum(
                1 for node in nodes if node.op in ("call_module", "call_function", "call_method")
            ),
        }
    return {}


def _count_matmul_output_slices(gm: Any) -> int:
    """Count selection nodes applied to a raw ``matmul`` call or ``Linear`` module.

    Both spellings are the same projection output: the e-graph emits
    ``torch.matmul`` and the linear resynthesis step rewrites a single-use
    ``matmul(x, W)`` back into an ``nn.Linear`` module call.
    """
    matmul_targets = (torch.matmul, operator.matmul, torch.bmm, torch.mm)
    selection_targets = (operator.getitem, torch.narrow)
    modules = dict(gm.named_modules())
    count = 0
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target not in selection_targets:
            continue
        for inp in node.all_input_nodes:
            if inp.op == "call_function" and inp.target in matmul_targets:
                count += 1
            elif inp.op == "call_module" and isinstance(
                modules.get(str(inp.target)), nn.Linear
            ):
                count += 1
    return count


def _observed_lift_skips(entry: CorpusEntry, gm: Any) -> dict[str, str]:
    """Observe the named lift-refusal skips a manifest declares.

    A skip is confirmed by structural evidence on the FINAL artifact graph; a
    skip whose evidence disappeared (the lift started accepting the shape, or
    the pruning regressed) is simply absent, and the manifest check fails on
    the missing name. This keeps a refusal pinned without a test that asserts
    nothing.
    """
    if entry.name != "egraph_slice_prune_1x1_conv":
        return {}
    survivors = _count_matmul_output_slices(gm)
    if survivors != 1:
        return {}
    return {
        "unknown_shape_slice_matmul": (
            "static_slice_bounds refuses non-integer extents: the "
            "declared-dynamic input's selection survives un-pruned in the "
            f"artifact ({survivors} matmul-output selection; the static slice "
            "was pruned and its weight slice constant-folded)"
        )
    }


def _run_extract_stats(entry: CorpusEntry, config: Any) -> dict[str, Any]:
    """Capture the extractor's Solution provenance on the reference engine.

    The expansion count is a deterministic observable of the exact search's
    effort (MKT-217: a pass/fail may never hang off a wall-clock measurement).
    The measurement forces the reference engine, whose B&B search is fully
    deterministic; the native solver reports the same expansion counter over
    the FFI (MKT-1399), and cross-engine parity of the shipped rewrite events
    is the separate parity gate. The config is the caller's (possibly
    perturbed) pipeline config, so a mutated run reports the same
    empty-provenance shape a user would get.
    """
    import markat.egraph.extract as extract_mod

    solutions: list[Any] = []
    real_extract = extract_mod.extract_best

    def capturing_extract(graph: Any, node_cost_fn: Any, roots: Any = None, **kwargs: Any) -> Any:
        selection, solution = extract_mod.extract_best_with_stats(
            graph, node_cost_fn, roots, **kwargs
        )
        solutions.append(solution)
        return selection

    previous = os.environ.get("MARKAT_EGRAPH")
    previous_require = os.environ.get("MARKAT_REQUIRE_RS")
    try:
        os.environ["MARKAT_EGRAPH"] = "python"
        # Forcing the reference engine while the outer environment requires the
        # extension is a selection contradiction; this measurement pins the
        # reference engine's provenance and must be able to force it.
        if previous_require is not None:
            os.environ.pop("MARKAT_REQUIRE_RS", None)
        from markat.egraph import _rs_bridge

        assert _rs_bridge.requested_engine() == "python"
        extract_mod.extract_best = capturing_extract
        try:
            torch.manual_seed(entry.seed)
            model = entry.build()
            inputs = _entry_inputs(entry)
            _gm, _report = markat.simplify(
                model,
                example_inputs=inputs,
                config=config,
                dynamic_shapes=entry.dynamic_shapes,
            )
        finally:
            extract_mod.extract_best = real_extract
    finally:
        if previous is None:
            os.environ.pop("MARKAT_EGRAPH", None)
        else:
            os.environ["MARKAT_EGRAPH"] = previous
        if previous_require is not None:
            os.environ["MARKAT_REQUIRE_RS"] = previous_require

    return {
        "modes": [solution.mode for solution in solutions],
        "exact": [solution.exact for solution in solutions],
        "expansions": sorted(solution.expansions for solution in solutions),
    }


def _dynamic_shape_points(entry: CorpusEntry, gm: Any) -> list[tuple[str, dict[str, int]]]:
    """Every min/typ/max corner of the entry's declared symbol intervals."""
    bounds = dict(gm.meta.get("markat_dim_bounds") or {})
    if not bounds:
        return []
    names = sorted(bounds)
    corners = (("min", 0), ("typical", 1), ("max", 2))
    points = []
    for combo in itertools.product(corners, repeat=len(names)):
        bindings = {name: int(bounds[name][idx]) for name, (_, idx) in zip(names, combo)}
        label = ",".join(f"{name}={corners[idx][0]}" for name, (_, idx) in zip(names, combo))
        points.append((label, bindings))
    return points


def _run_dynamic_props(
    entry: CorpusEntry,
    config: Any,
    gm: Any,
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    proto: Any,
    artifact: str,
) -> dict[str, Any]:
    """Dynamic-axis facts: declared bounds, artifact axis names, cost points, sweep.

    The FLOP evaluations at the declared corners are deterministic shape
    algebra (MKT-217: no timing). The corner sweep additionally executes the
    written artifact at every declared min/typ/max corner — fed by placeholder
    NAME, never by argument position — and pins the output shapes of the model
    output that actually tracks the declared axes, so a baked axis cannot pass
    silently.
    """
    from markat.cost_model import RooflineCostModel

    dim_bounds = {
        name: [int(lo), int(typical), int(hi)]
        for name, (lo, typical, hi) in sorted((gm.meta.get("markat_dim_bounds") or {}).items())
    }
    artifact_dims = {
        inp.name: [
            dim.dim_param if dim.dim_param else dim.dim_value
            for dim in inp.type.tensor_type.shape.dim
        ]
        for inp in proto.graph.input
    }

    session = ort.InferenceSession(artifact, providers=["CPUExecutionProvider"])
    session_inputs = [meta.name for meta in session.get_inputs()]
    # Feed by placeholder name: the artifact's input order is the exporter's,
    # not the model's forward order. A mismatch fails loudly here instead of
    # silently binding the wrong tensor by position.
    placeholder_names = [
        str(node.target) for node in gm.graph.nodes if node.op == "placeholder"
    ]

    cost_model = RooflineCostModel(config.hardware)
    # Evaluate the model at every corner first: the sweep gates the output
    # that actually tracks the declared axes — the first output whose shape
    # varies across corners. A constant shape cannot evidence a dynamic axis.
    corners: list[tuple[str, dict[str, int], tuple[torch.Tensor, ...]]] = []
    for label, bindings in _dynamic_shape_points(entry, gm):
        corner_inputs = _corner_inputs(entry, bindings, gm, inputs)
        with torch.no_grad():
            raw = model(*corner_inputs)
        outputs = raw if isinstance(raw, tuple) else (raw,)
        feeds = {}
        for name in session_inputs:
            if name not in placeholder_names:
                _fail(
                    entry.name,
                    "dynamic_sweep",
                    f"artifact input {name!r} matches no graph placeholder "
                    f"({placeholder_names}); feeding by position would be a guess",
                )
            tensor = corner_inputs[placeholder_names.index(name)]
            feeds[name] = tensor.detach().cpu().numpy()
        actual = session.run(None, feeds)
        assert len(actual) == len(outputs), (
            f"[{entry.name} :: dynamic_sweep] corner {label}: artifact returned "
            f"{len(actual)} output(s), the model has {len(outputs)}"
        )
        for index, (reference, produced) in enumerate(zip(outputs, actual)):
            produced_tensor = torch.from_numpy(produced)
            assert produced_tensor.shape == reference.shape, (
                f"[{entry.name} :: dynamic_sweep] corner {label} output[{index}]: "
                f"shape {tuple(produced_tensor.shape)} != model shape "
                f"{tuple(reference.shape)}"
            )
            assert np.allclose(
                produced_tensor.detach().cpu().numpy(),
                reference.detach().cpu().numpy(),
                rtol=0.0,
                atol=1e-5,
            ), (
                f"[{entry.name} :: dynamic_sweep] corner {label} output[{index}]: "
                "outputs diverged"
            )
        corners.append((label, bindings, outputs))

    sweep_index = 0
    if corners:
        shapes_per_output: list[set[tuple[int, ...]]] = [
            set() for _ in corners[0][2]
        ]
        for _label, _bindings, outputs in corners:
            for index, out in enumerate(outputs):
                shapes_per_output[index].add(tuple(out.shape))
        for index, shapes in enumerate(shapes_per_output):
            if len(shapes) > 1:
                sweep_index = index
                break

    flops_at_points = {}
    sweep_output_shapes = {}
    for label, bindings, outputs in corners:
        flops_at_points[label] = round(
            cost_model.evaluate_graph(gm, bindings=bindings).estimated_flops, 3
        )
        sweep_output_shapes[label] = list(outputs[sweep_index].shape)

    return {
        "dim_bounds": dim_bounds,
        "artifact_input_dims": artifact_dims,
        "flops_at_points": flops_at_points,
        "sweep_output_shapes": sweep_output_shapes,
    }


def _corner_inputs(
    entry: CorpusEntry, bindings: dict[str, int], gm: Any, inputs: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    """Rebuild the entry's inputs with each declared axis at a corner extent.

    The declaration is keyed by forward-argument name; the traced graph names
    its placeholders after those arguments, so position and name agree.
    """
    declaration = entry.dynamic_shapes or {}
    placeholder_names = [str(node.target) for node in gm.graph.nodes if node.op == "placeholder"]
    corner: list[torch.Tensor] = []
    for index, tensor in enumerate(inputs):
        shape = list(tensor.shape)
        arg_name = placeholder_names[index] if index < len(placeholder_names) else str(index)
        for axis, symbol in (declaration.get(arg_name) or {}).items():
            symbol_name = getattr(symbol, "__name__", None) or str(symbol)
            if symbol_name in bindings:
                shape[axis] = bindings[symbol_name]
        corner.append(
            torch.randn(shape, generator=torch.Generator().manual_seed(entry.seed))
        )
    return tuple(corner)


def _hoist_config(entry: CorpusEntry) -> Any:
    """FP32 hoist config for an entry, honouring an optional frontend override.

    The export frontend keeps buffer-derived constant computations (RoPE
    tables) as graph cuts instead of eager-tracer folding them into the
    step side, which is the ingestion path under which boundary
    dedupe/promotion fires -- the multicam flow-step entry pins it.
    """
    config = fp32_config()
    frontend = entry.hoist.get("frontend") if entry.hoist else None
    if frontend is not None:
        config = replace(config, frontend=frontend)
    return config


def _run_hoist(entry: CorpusEntry, model: nn.Module, inputs: tuple[torch.Tensor, ...]) -> dict[str, Any]:
    from markat.robotics.loop_hoister import hoist_loop_invariant_conditioning

    _rollout, report = hoist_loop_invariant_conditioning(
        model,
        example_step_inputs=list(inputs),
        varying_inputs=entry.hoist["varying"],
        num_steps=entry.hoist["num_steps"],
        config=_hoist_config(entry),
    )
    return {
        "num_steps": report.num_steps,
        "rollout_flop_reduction_ratio": round(report.rollout_flop_reduction_ratio, 6),
        "hoisted_call_ops": report.hoisted_call_ops,
        "step_call_ops": report.step_call_ops,
        "rollout_sqnr_db": (
            round(report.rollout_fidelity.sqnr_db, 3) if report.rollout_fidelity else None
        ),
        "boundary_cache_tensors_before": report.boundary_cache_tensors_before,
        "boundary_cache_tensors_after": report.boundary_cache_tensors_after,
        "boundary_promoted_count": report.boundary_promoted_count,
        "boundary_dedupe_rule": (
            report.boundary_dedupe.rule_name if report.boundary_dedupe is not None else None
        ),
        "boundary_promotion_rule": (
            report.boundary_promotion.rule_name
            if report.boundary_promotion is not None
            else None
        ),
    }


def _run_rotations(entry: CorpusEntry) -> dict[str, Any]:
    """Invoke the MKT-301 rotation pass directly on a fresh traced model and report its counters."""
    from torch.fx import symbolic_trace

    from markat.quantization.rotations import rotate_residual_streams

    torch.manual_seed(entry.seed)
    gm = symbolic_trace(entry.build())
    if entry.name == "rotation_fwht_nonlinear":
        # Slice 2: insertion-on telemetry. The calibration batches are the
        # entry's own deterministic inputs (seed-offset generator), the gate
        # runs at its documented default threshold, and the measured gain is
        # reported for the manifest's floor pin.
        calibration = _entry_inputs(entry, seed_offset=1)
        components, skips = rotate_residual_streams(
            gm,
            enable_fwht_insertion=True,
            fwht_min_sqnr_gain_db=3.0,
            calibration_batches=[(calibration[0],), (calibration[0] * 0.5 + 0.25,)],
        )
        gains = [c["sqnr_with_db"] - c["sqnr_without_db"] for c in components]
        matched = [
            {
                "components_matched": len(components),
                "streams_conjugated": len(components),
                "layernorm_fusions": sum(c["layernorm_fusions"] for c in components),
                "fused_linears": sum(c["fused_linears"] for c in components),
                "skips": len(skips),
                "inserted_fwht": sum(c["inserted_fwht"] for c in components),
                "sqnr_gain_db": min(gains) if gains else float("-inf"),
            }
        ] if components else []
        return {"components": matched, "skips": [{"anchor": a, "reason": r} for a, r in skips]}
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
    return markat.simplify(
        model,
        example_inputs=inputs,
        config=config,
        dynamic_shapes=entry.dynamic_shapes,
    )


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
    gm, report, saturation = _simplify_capturing_saturation(entry, model, inputs, config)
    measured = Measurement(name=entry.name, family=entry.family)
    measured.rule_multiset = _rule_multiset(report.rewrites)
    measured.egraph_rule_multiset = _egraph_rule_multiset(report.rewrites)
    measured.saturation_rule_multiset = saturation
    measured.graph_props = _graph_properties(entry, gm)
    measured.lift_skips = _observed_lift_skips(entry, gm)
    measured.precision_props = _precision_props(config, report)
    return measured


def _precision_props(config: Any, report: Any) -> dict[str, Any]:
    """Per-layer precision-assignment facts from the planner's quantization map."""
    qmap = report.quantization_map
    if not qmap:
        return {}
    protected = list(getattr(config.quantization, "protected_module_patterns", []))
    return {
        "scheme_multiset": dict(
            sorted(Counter(decision.scheme.value for decision in qmap.values()).items())
        ),
        "layer_schemes": {
            name: decision.scheme.value for name, decision in sorted(qmap.items())
        },
        "protected_schemes": {
            name: decision.scheme.value
            for name, decision in sorted(qmap.items())
            if any(pattern.lower() in name.lower() for pattern in protected)
        },
    }


def _assert_precision_lock(entry: CorpusEntry, config: Any, precision_props: dict[str, Any]) -> None:
    """The precision-lock invariant: a protected layer never leaves its scheme set.

    ``config.quantization.protected_module_patterns`` names the safety-critical
    modules and ``protected_allowed_schemes`` the only schemes they may take;
    the planner itself enforces this, so the assertion is the corpus's witness
    that the planner kept the lock on this fixture.
    """
    allowed = {scheme.value for scheme in config.quantization.protected_allowed_schemes}
    for layer_name, scheme in precision_props.get("protected_schemes", {}).items():
        assert scheme in allowed, (
            f"[{entry.name} :: precision_lock] protected layer {layer_name!r} was "
            f"assigned {scheme!r}, outside the protected scheme set {sorted(allowed)}"
        )


def _run_precision_lock(entry: CorpusEntry) -> dict[str, Any]:
    """Re-plan the entry's model under INT8 planning and report the assignment.

    The fixture's own pipeline config may keep quantization off (the hoist
    fixture does); the precision-lock behavior is the planner's, measured by
    running the production ``markat.simplify`` with INT8 planning on the same
    seeded model.
    """
    from corpus.builders import int8_orin_config

    spec = entry.precision_lock or {}
    config = int8_orin_config(**spec)
    torch.manual_seed(entry.seed)
    model = entry.build()
    inputs = _entry_inputs(entry)
    _gm, report = markat.simplify(model, example_inputs=inputs, config=config)
    props = _precision_props(config, report)
    _assert_precision_lock(entry, config, props)
    return props


def _run_gptq(entry: CorpusEntry) -> dict[str, Any]:
    """Measure GPTQ vs RTN whole-model fidelity on identical seeded builds.

    The same model and inputs simplify twice — once with
    ``enable_gptq`` on (the entry config) and once with it off — and the
    gain is the difference of the pipeline's own end-to-end fidelity SQNRs.
    Both arms are deterministic functions of the entry seed; no wall-clock
    or host timing enters the pin.
    """
    fidelities: dict[bool, float] = {}
    events = 0
    layers = 0
    for enabled in (True, False):
        config = _entry_config(entry.config_kind)
        config.quantization.enable_gptq = enabled
        torch.manual_seed(entry.seed)
        model = entry.build()
        inputs = _entry_inputs(entry)
        _gm, report = markat.simplify(model, example_inputs=inputs, config=config)
        fidelities[enabled] = (
            float(report.fidelity.sqnr_db) if report.fidelity is not None else float("-inf")
        )
        if enabled:
            fired = [
                event
                for event in report.rewrites
                if event.rule_name == "gptq_hessian_compensation"
            ]
            events = len(fired)
            layers = sum(len(event.target_nodes) for event in fired)
    return {
        "events": events,
        "layers_compensated": layers,
        "sqnr_gain_db": round(fidelities[True] - fidelities[False], 3),
    }


def measure_full(
    entry: CorpusEntry,
    tmp_dir: Any,
    drop_dynamic_shapes: bool = False,
    config: Any = None,
) -> Measurement:
    """Full pipeline: simplify -> export_onnx(verify_ort=True) -> ORT execution.

    ``drop_dynamic_shapes`` re-runs the pipeline WITHOUT the entry's declared
    dynamic axes (mutation testing: the dynamic-axis pins must fail when a
    declared axis is baked to the example extent). ``config`` overrides the
    entry's pipeline config (mutation testing a config perturbation through
    the full pipeline, export and execution gate included).
    """
    dynamic_shapes = None if drop_dynamic_shapes else entry.dynamic_shapes
    config = config if config is not None else _entry_config(entry.config_kind)
    torch.manual_seed(entry.seed)
    model = entry.build()
    inputs = _entry_inputs(entry)

    with torch.no_grad():
        reference = _primary(model(*inputs))

    gm, report, saturation = _simplify_capturing_saturation(entry, model, inputs, config)

    measured = Measurement(name=entry.name, family=entry.family)
    measured.rule_multiset = _rule_multiset(report.rewrites)
    measured.egraph_rule_multiset = _egraph_rule_multiset(report.rewrites)
    measured.saturation_rule_multiset = saturation
    measured.node_delta = report.after.num_nodes - report.before.num_nodes
    measured.flops_delta = round(report.after.estimated_flops - report.before.estimated_flops, 3)
    measured.mem_byte_delta = round(
        report.after.estimated_mem_bytes - report.before.estimated_mem_bytes, 3
    )
    measured.param_byte_delta = round(
        report.after.parameter_bytes - report.before.parameter_bytes, 3
    )
    if report.fidelity is not None:
        measured.fidelity_sqnr_db = round(report.fidelity.sqnr_db, 3)
        measured.fidelity_cosine = round(report.fidelity.cosine_similarity, 6)
    measured.template_stats = report.template_stats
    measured.graph_props = _graph_properties(entry, gm)
    measured.lift_skips = _observed_lift_skips(entry, gm)
    if entry.extract_stats:
        measured.extract_props = _run_extract_stats(entry, config)
    measured.precision_props = _precision_props(config, report)
    if measured.precision_props:
        _assert_precision_lock(entry, config, measured.precision_props)
    if entry.precision_lock:
        measured.precision_props = _run_precision_lock(entry)
    if entry.name == "rotation_outlier_vit" or entry.name == "rotation_fwht_nonlinear":
        measured.rotation_props = _run_rotations(entry)
    if entry.name == "gptq_lowrank_mlp":
        measured.gptq_props = _run_gptq(entry)

    # The diffusion fixture additionally pins the loop-hoisting report.
    if entry.hoist:
        torch.manual_seed(entry.seed)
        fresh_model = entry.build()
        measured.hoist_props = _run_hoist(entry, fresh_model, inputs)

    # Export with ORT verification on, then execute the written artifact in an
    # independent ORT CPU session: the execution gate.
    target_backend = config.target_backend
    artifact = os.path.join(str(tmp_dir), f"{entry.name}.onnx")
    _proto, export_report = markat.export_onnx(
        gm,
        inputs,
        output_path=artifact,
        target_backend=target_backend,
        require_fused_int8=entry.config_kind in ("int8_orin", "int8_orin_tight"),
        dynamic_shapes=dynamic_shapes,
    )
    assert export_report.onnx_checker_passed is True, entry.name
    assert export_report.ort_fidelity is not None, entry.name
    measured.fusion_audit = dict(export_report.fusion_audit)
    measured.quantize_nodes = export_report.num_quantize_nodes
    measured.dequantize_nodes = export_report.num_dequantize_nodes

    if dynamic_shapes is not None:
        measured.dynamic_props = _run_dynamic_props(
            entry, config, gm, model, inputs, _proto, artifact
        )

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
    # Memory-traffic delta is pinned only where a manifest declares it
    # (MKT-236): the masked-attention entry pins its exact post-fix value so
    # a splice that reprices traffic upward fails by name.
    if manifest.mem_byte_delta is not None and (
        measured.mem_byte_delta != manifest.mem_byte_delta
    ):
        _fail(
            name,
            "mem_byte_delta",
            f"expected {manifest.mem_byte_delta}, measured {measured.mem_byte_delta}",
        )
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
    if manifest.lift_skips is not None:
        for skip, reason in manifest.lift_skips.items():
            observed = measured.lift_skips.get(skip)
            if observed is None:
                _fail(
                    name,
                    "lift_skips",
                    f"declared skip {skip!r} was not observed on the artifact: its "
                    f"evidence disappeared (observed skips: {measured.lift_skips or 'none'})",
                )
            if not reason.strip():
                _fail(name, "lift_skips", f"skip {skip!r} documents no refusal reason")
    if manifest.extract_props is not None:
        assert measured.extract_props, (
            f"[{name} :: extract_props] no extractor Solution was captured"
        )
        for key, expected_value in manifest.extract_props.items():
            actual_value = measured.extract_props.get(key)
            if actual_value != expected_value:
                _fail(
                    name,
                    "extract_props",
                    f"{key}: expected {expected_value}, measured {actual_value} "
                    f"(provenance: {measured.extract_props})",
                )
    if manifest.dynamic_props is not None:
        assert measured.dynamic_props, (
            f"[{name} :: dynamic_props] the artifact carries no dynamic-axis "
            "measurement, but the manifest pins one"
        )
        for key, expected_value in manifest.dynamic_props.items():
            actual_value = measured.dynamic_props.get(key)
            if actual_value != expected_value:
                _fail(
                    name,
                    "dynamic_props",
                    f"{key}: expected {expected_value}, measured {actual_value} "
                    f"(dynamic telemetry: {measured.dynamic_props})",
                )
    if manifest.precision_props is not None:
        assert measured.precision_props, (
            f"[{name} :: precision_props] the pipeline produced no quantization "
            "map, but the manifest pins precision assignments"
        )
        for key, expected_value in manifest.precision_props.items():
            actual_value = measured.precision_props.get(key)
            if actual_value != expected_value:
                _fail(
                    name,
                    "precision_props",
                    f"{key}: expected {expected_value}, measured {actual_value} "
                    f"(quantization map: {measured.precision_props})",
                )
    if manifest.saturation_rule_multiset:
        _compare_counts(
            name, "saturation_rule_multiset", manifest.saturation_rule_multiset, measured.saturation_rule_multiset
        )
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
        if isinstance(expected_value, dict) and isinstance(actual_value, dict):
            # Key-subset comparison: measured telemetry may carry extra keys
            # (e.g. the slice-2 sqnr_gain_db measurement, pinned as a floor
            # separately); every pinned key must still match exactly.
            drift = {
                sub: (expected_value[sub], actual_value.get(sub))
                for sub in expected_value
                if actual_value.get(sub) != expected_value[sub]
            }
        elif isinstance(expected_value, list) and isinstance(actual_value, list):
            drift = {
                f"[{index}]": (expected_item, actual_item)
                for index, (expected_item, actual_item) in enumerate(zip(expected_value, actual_value))
                if not isinstance(expected_item, dict) or not isinstance(actual_item, dict)
                or any(actual_item.get(sub) != expected_item[sub] for sub in expected_item)
            }
            if len(actual_value) != len(expected_value):
                drift["[len]"] = (len(expected_value), len(actual_value))
        else:
            drift = {} if actual_value == expected_value else {"value": (expected_value, actual_value)}
        if drift:
            _fail(
                name,
                "rotation_props",
                f"{key}: drift {drift} (rotation telemetry: {measured.rotation_props})",
            )
    if manifest.rotation_sqnr_gain_floor_db is not None:
        measured_components = measured.rotation_props.get("components") or []
        gains = [
            component.get("sqnr_gain_db")
            for component in measured_components
            if isinstance(component, dict) and component.get("sqnr_gain_db") is not None
        ]
        measured_gain = min(gains) if gains else None
        if measured_gain is None or measured_gain < manifest.rotation_sqnr_gain_floor_db:
            _fail(
                name,
                "rotation_sqnr_gain_floor",
                f"insertion SQNR gain {measured_gain} < floor "
                f"{manifest.rotation_sqnr_gain_floor_db} dB (rotation telemetry: {measured.rotation_props})",
            )

    for key, expected_value in manifest.gptq_props.items():
        actual_value = measured.gptq_props.get(key)
        if key == "sqnr_gain_db":
            continue  # floor-pinned below, not equality-pinned
        if actual_value != expected_value:
            _fail(
                name,
                "gptq_props",
                f"{key}: expected {expected_value}, measured {actual_value} "
                f"(gptq telemetry: {measured.gptq_props})",
            )
    if manifest.gptq_sqnr_gain_floor_db is not None:
        measured_gain = measured.gptq_props.get("sqnr_gain_db")
        if measured_gain is None or measured_gain < manifest.gptq_sqnr_gain_floor_db:
            _fail(
                name,
                "gptq_sqnr_gain_floor",
                f"GPTQ SQNR gain {measured_gain} < floor "
                f"{manifest.gptq_sqnr_gain_floor_db} dB (gptq telemetry: {measured.gptq_props})",
            )

    # Provenance: the recorded measurement context must stay populated.
    for key, value in manifest.measured_on.items():
        assert value, f"[{name} :: measured_on] provenance field {key!r} is empty"


def measurement_provenance() -> dict[str, str]:
    return dict(_MEASUREMENT_PROVENANCE)
