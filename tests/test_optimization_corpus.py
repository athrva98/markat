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


@pytest.mark.parametrize("name", sorted(CORPUS))
def test_corpus_manifest(name: str, tmp_path) -> None:
    """Full pipeline per corpus model, checked against its pinned manifest."""
    entry = CORPUS[name]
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
        if CORPUS[name].config_kind in ("int8_orin", "smoothquant"):
            assert manifest.fusion_audit is not None, f"[{name} :: fusion_audit] missing"
            assert manifest.qdq_counts is not None, f"[{name} :: qdq_counts] missing"
        else:
            assert manifest.fusion_audit is None and manifest.qdq_counts is None, (
                f"[{name}] pins Q/DQ evidence but its builder does not quantize"
            )
