# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-206 gating tests: the optimization corpus with pinned expectations.

Every corpus builder runs through the full production pipeline —
``markat.simplify``, then ``export_onnx(..., verify_ort=True)``, then an
independent ONNX Runtime (CPU) session that loads the written artifact and
executes it against the original model's outputs (the execution gate) — and is
checked against its pinned manifest from :mod:`corpus.manifests`. Any drift
fails naming the model and the expectation.

Three layers of tests:

1. ``test_corpus_manifest``: per-builder manifest check (rule multisets,
   fusion counts, Q/DQ pairs, node/FLOP/byte deltas, fidelity floors,
   template/DAG properties, loop-hoisting telemetry) plus the ORT execution
   gate.
2. ``test_corpus_engine_parity``: the pipeline's rewrite events must be
   identical under every installed e-graph engine (``MARKAT_EGRAPH=python``
   reference and the Rust extension when present).
3. Mutation tests: perturbing one fusion through a test-local config must
   fail the corpus with the named expectation — proof the gate bites.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from corpus.builders import CORPUS
from corpus.manifests import MANIFESTS
from corpus.runner import (
    _entry_config,
    check_manifest,
    measure_engine_events,
    measure_full,
    measure_rules,
)

#: Every builder must have a manifest and every manifest a builder.
assert set(CORPUS) == set(MANIFESTS), (
    "corpus builders and manifests are out of sync: "
    f"builders-only={sorted(set(CORPUS) - set(MANIFESTS))} "
    f"manifests-only={sorted(set(MANIFESTS) - set(CORPUS))}"
)


# ---------------------------------------------------------------------------
# 1. Manifest gate (full pipeline + ORT execution)
# ---------------------------------------------------------------------------

#: Corpus entries whose forward defeats symbolic tracing (``*cams`` zip
#: iteration), so simplify's ingest takes the ``torch.export`` fallback and
#: MKT-1307 F1 requires the ``RuntimeWarning`` to fire.
_FALLBACK_ENTRIES = {"robotics_multicam_stems"}


@contextmanager
def _expected_ingest_fallback(name: str) -> Iterator[None]:
    if name in _FALLBACK_ENTRIES:
        with pytest.warns(RuntimeWarning, match="falling back to torch.export"):
            yield
    else:
        yield


@pytest.mark.parametrize("name", sorted(CORPUS))
def test_corpus_manifest(name: str, tmp_path) -> None:
    """Full pipeline per corpus model, checked against its pinned manifest."""
    entry = CORPUS[name]
    with _expected_ingest_fallback(name):
        measured = measure_full(entry, tmp_path)
    check_manifest(name, measured)


# ---------------------------------------------------------------------------
# 2. Both e-graph engines produce identical events
# ---------------------------------------------------------------------------


def _available_engines() -> list[str]:
    from markat.egraph import _rs_bridge

    engines = ["python"]
    if _rs_bridge.rust_extension_available():
        engines.append("rust")
    return engines


_ENGINES = _available_engines()


@pytest.mark.parametrize("engine", _ENGINES)
@pytest.mark.parametrize("name", sorted(CORPUS))
def test_corpus_engine_parity(name: str, engine: str) -> None:
    """Every engine must emit the same rewrite-event signature for a model."""
    from collections import Counter

    entry = CORPUS[name]
    manifest = MANIFESTS[name]
    with _expected_ingest_fallback(name):
        events = measure_engine_events(entry, engine)

    # The engine run must also reproduce the manifest's pinned rule multiset:
    # parity between engines alone would not catch a shared drift.
    counts = Counter((phase, rule) for phase, rule, *_ in events)
    rule_multiset = {
        f"{phase}:{rule}": count for (phase, rule), count in sorted(counts.items())
    }
    for key, expected_count in manifest.rule_multiset.items():
        actual_count = rule_multiset.get(key, 0)
        if actual_count != expected_count:
            pytest.fail(
                f"[{name} :: rule_multiset] engine={engine}: {key} expected "
                f"{expected_count}, measured {actual_count}"
            )

    # Cross-engine identity: compare against every other installed engine.
    for other in (candidate for candidate in _ENGINES if candidate != engine):
        with _expected_ingest_fallback(name):
            other_events = measure_engine_events(entry, other)
        assert events == other_events, (
            f"[{name} :: engine_parity] {engine} and {other} engines disagree: "
            f"{len(events)} vs {len(other_events)} events"
        )


# ---------------------------------------------------------------------------
# 3. Mutation tests: the gate must bite
# ---------------------------------------------------------------------------


def _perturbed_config(name: str, **algebraic_overrides: object) -> object:
    config = _entry_config(CORPUS[name].config_kind)
    return dataclasses.replace(
        config, algebraic=dataclasses.replace(config.algebraic, **algebraic_overrides)
    )


def test_mutation_dropping_conv_bn_fold_fails_the_named_expectation() -> None:
    """Perturbation: disable affine folding on the ResNet-like entry.

    The manifest pins ``conv_bn_fusion`` at 5; with the fold pass disabled the
    pinned multiset must fail, and the failure must name the model and the
    expectation.
    """
    name = "vision_resnet_like"
    config = _perturbed_config(name, enable_affine_folding=False)
    mutated = measure_rules(CORPUS[name], config)
    with pytest.raises(AssertionError) as excinfo:
        check_manifest(name, mutated)
    message = str(excinfo.value)
    assert f"[{name} :: rule_multiset]" in message
    assert "conv_bn_fusion" in message
    # The exact-multiset check names the drifted key set: the dropped fold is
    # the missing key.
    assert "missing=" in message
    assert "'affine_folding:conv_bn_fusion'" in message


def test_mutation_dropping_horizontal_fusion_fails_the_named_expectation() -> None:
    """Perturbation: disable horizontal Linear fusion on the einsum entry.

    The manifest pins ``sibling_linear_fusion`` at 1; disabling the pass must
    fail the corpus naming the model and the expectation.
    """
    name = "attention_einsum_variant"
    config = _perturbed_config(name, enable_horizontal_fusion=False)
    mutated = measure_rules(CORPUS[name], config)
    with pytest.raises(AssertionError) as excinfo:
        check_manifest(name, mutated)
    message = str(excinfo.value)
    assert f"[{name} :: rule_multiset]" in message
    assert "sibling_linear_fusion" in message


# ---------------------------------------------------------------------------
# 3b. Mutation tests for the MKT-228 expectation kinds
# ---------------------------------------------------------------------------


def _partial_manifest(name: str, **pins: object) -> Any:
    """A manifest copy neutralised to "nothing pinned", except the given ``pins``.

    Every floor is neutralised to ``-inf`` (no floor) and every exact-count pin
    to its empty value, so a check failure can only come from the expectation
    kind the mutation targets. Tests whose mutated run keeps firing the
    unaffected non-e-graph rules pass those baseline multisets explicitly.
    """
    neutral: dict[str, Any] = dict(
        rule_multiset={},
        egraph_rule_multiset={},
        saturation_rule_multiset={},
        fusion_audit=None,
        qdq_counts=None,
        node_delta=0,
        flops_delta=0.0,
        param_byte_delta=0.0,
        sqnr_floor_db=float("-inf"),
        cosine_floor=float("-inf"),
        ort_sqnr_floor_db=float("-inf"),
        ort_cosine_floor=float("-inf"),
        template_props=None,
        graph_props={},
        hoist_props=None,
        hoist_sqnr_floor_db=0.0,
        rotation_props={},
        lift_skips=None,
        extract_props=None,
        dynamic_props=None,
        precision_props=None,
    )
    neutral.update(pins)
    return dataclasses.replace(MANIFESTS[name], **neutral)


def test_mutation_disabling_the_egraph_fails_the_lift_skip_pin() -> None:
    """Perturbation: disable the e-graph on the slice-prune entry.

    With saturation off, the static slice is no longer pruned, so BOTH
    selections of a projection output survive the artifact — the named skip's
    evidence disappears and the manifest must fail naming ``lift_skips``.
    """
    name = "egraph_slice_prune_1x1_conv"
    config = _perturbed_config(name, enable_egraph=False)
    mutated = measure_rules(CORPUS[name], config)
    manifest = _partial_manifest(name, lift_skips=MANIFESTS[name].lift_skips)
    with pytest.raises(AssertionError) as excinfo:
        check_manifest(name, mutated, manifest=manifest)
    message = str(excinfo.value)
    assert f"[{name} :: lift_skips]" in message
    assert "unknown_shape_slice_matmul" in message


def test_mutation_disabling_the_egraph_fails_the_saturation_multiset_pin() -> None:
    """Perturbation: disable the e-graph on the slice-prune entry.

    The manifest pins the per-saturation fire multiset (shipped or not); with
    the e-graph off no rule fires at all and the pin must fail naming
    ``saturation_rule_multiset``.
    """
    name = "egraph_slice_prune_1x1_conv"
    config = _perturbed_config(name, enable_egraph=False)
    mutated = measure_rules(CORPUS[name], config)
    manifest = _partial_manifest(
        name, saturation_rule_multiset=MANIFESTS[name].saturation_rule_multiset
    )
    with pytest.raises(AssertionError) as excinfo:
        check_manifest(name, mutated, manifest=manifest)
    message = str(excinfo.value)
    assert f"[{name} :: saturation_rule_multiset]" in message
    assert "missing=" in message
    assert "'slice_matmul'" in message


def test_mutation_disabling_the_egraph_fails_the_extract_props_pin(tmp_path) -> None:
    """Perturbation: disable the e-graph on the shared-QKV deep DAG entry.

    The pin is proven real first: the *unmutated* full pipeline captures
    exactly the pinned Solution provenance. Then, with the e-graph off, no
    extraction runs at all — the captured provenance is empty — and the
    manifest must fail naming ``extract_props`` on that emptiness.
    """
    name = "shared_qkv_deep_dag"
    unmutated = measure_full(CORPUS[name], tmp_path)
    assert unmutated.extract_props == MANIFESTS[name].extract_props

    config = _perturbed_config(name, enable_egraph=False)
    mutated = measure_full(CORPUS[name], tmp_path, config=config)
    assert mutated.extract_props == {"modes": [], "exact": [], "expansions": []}
    manifest = _partial_manifest(
        name,
        # The mutated run keeps its own canonicalize/cleanup events, deltas,
        # and graph properties; pin those to the mutated measurements so the
        # only expectation under test is the extractor provenance.
        rule_multiset=mutated.rule_multiset,
        egraph_rule_multiset=mutated.egraph_rule_multiset,
        saturation_rule_multiset=mutated.saturation_rule_multiset,
        node_delta=mutated.node_delta,
        flops_delta=mutated.flops_delta,
        param_byte_delta=mutated.param_byte_delta,
        graph_props=mutated.graph_props,
        extract_props=MANIFESTS[name].extract_props,
    )
    with pytest.raises(AssertionError) as excinfo:
        check_manifest(name, mutated, manifest=manifest)
    message = str(excinfo.value)
    assert f"[{name} :: extract_props]" in message
    assert "modes" in message
    assert "no extractor Solution was captured" not in message


def test_mutation_unprotecting_heads_fails_the_precision_lock_pin() -> None:
    """Perturbation: drop the protection patterns on the knapsack-stress entry.

    With the protection policy emptied, the knapsack is free to plan INT8 for
    the heads — and does — so the pinned assignment multiset and the protected
    schemes must fail naming ``precision_props``.
    """
    name = "mixed_precision_knapsack_stress"
    base_config = _entry_config(CORPUS[name].config_kind)
    baseline = measure_rules(CORPUS[name], base_config)
    config = dataclasses.replace(
        base_config,
        quantization=dataclasses.replace(
            base_config.quantization,
            protected_module_patterns=[],
        ),
    )
    mutated = measure_rules(CORPUS[name], config)
    manifest = _partial_manifest(
        name,
        # The unprotection does not touch which passes fire, so the neutralised
        # rule multisets are the baseline's measured ones.
        rule_multiset=baseline.rule_multiset,
        egraph_rule_multiset=baseline.egraph_rule_multiset,
        saturation_rule_multiset=baseline.saturation_rule_multiset,
        precision_props=MANIFESTS[name].precision_props,
    )
    with pytest.raises(AssertionError) as excinfo:
        check_manifest(name, mutated, manifest=manifest)
    message = str(excinfo.value)
    assert f"[{name} :: precision_props]" in message
    assert "scheme_multiset" in message


def test_mutation_baking_dynamic_shapes_fails_the_dynamic_props_pin(tmp_path) -> None:
    """Perturbation: run the dynamic-MLP/ViT pipeline without its declaration.

    With no ``dynamic_shapes`` the declared axes bake to the example extents,
    the artifact carries no named axes, and the manifest must fail naming
    ``dynamic_props``.
    """
    name = "dynamic_shapes_mlp_vit"
    mutated = measure_full(CORPUS[name], tmp_path, drop_dynamic_shapes=True)
    with pytest.raises(AssertionError) as excinfo:
        check_manifest(name, mutated)
    message = str(excinfo.value)
    assert f"[{name} :: dynamic_props]" in message


# ---------------------------------------------------------------------------
# 4. Corpus meta properties (ticket acceptance criteria)
# ---------------------------------------------------------------------------


def test_corpus_spans_at_least_six_families_and_fifteen_builders() -> None:
    """Ticket acceptance: >= 15 builders across >= 6 families, all pinned."""
    assert len(CORPUS) >= 15
    families = {entry.family for entry in CORPUS.values()}
    assert len(families) >= 6
    assert all(name in MANIFESTS for name in CORPUS)


def test_manifests_record_measurement_provenance() -> None:
    """Verify the manifest *content*: floors finite and in range, provenance set.

    This checks what each manifest actually pins, not what the ``_manifest``
    helper injects: the provenance record must carry a host string and an
    onnxruntime version, every fidelity floor must be a finite float in
    ``(0, 100]``, and every quantizing builder must pin its Q/DQ evidence
    (fusion audit and Quantize/Dequantize counts) alongside its floors.
    """
    for name, manifest in MANIFESTS.items():
        host = manifest.measured_on.get("host", "")
        ort_version = manifest.measured_on.get("onnxruntime", "")
        assert host.strip(), f"[{name} :: measured_on] host string missing"
        assert ort_version.strip(), f"[{name} :: measured_on] onnxruntime version missing"
        for field_name in (
            "sqnr_floor_db",
            "cosine_floor",
            "ort_sqnr_floor_db",
            "ort_cosine_floor",
        ):
            floor = getattr(manifest, field_name)
            assert isinstance(floor, float) and math.isfinite(floor), (
                f"[{name} :: {field_name}] floor {floor!r} is not a finite float"
            )
            assert 0.0 < floor <= 100.0, (
                f"[{name} :: {field_name}] floor {floor} outside the (0, 100] range"
            )
        if CORPUS[name].config_kind in ("int8_orin", "int8_orin_tight", "smoothquant"):
            assert manifest.fusion_audit is not None, f"[{name} :: fusion_audit] missing"
            assert manifest.qdq_counts is not None, f"[{name} :: qdq_counts] missing"
        else:
            assert manifest.fusion_audit is None and manifest.qdq_counts is None, (
                f"[{name}] pins Q/DQ evidence but its builder does not quantize"
            )
