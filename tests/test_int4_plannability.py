# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-234: INT4_GROUPWISE must be plannable through the production pipeline.

Root cause measured before this fix (probe of the simplified graph's candidate
evaluation): an INT4-only ``candidate_schemes`` request under the default
(generic ORT CPU) target was silently filtered to the empty set by
``SimplificationConfig``'s profile intersection, because the generic profile
did not declare ``INT4_GROUPWISE``. The planner therefore only ever saw the
unconditional FP32 candidate, so the knapsack "assigned FP32 everywhere" --
not because the distortion budget refused INT4 (the MKT-301 slice-3 finding
recorded that mechanism in error), but because no INT4 candidate was ever
generated. INT8 planned fine on the same fixtures only because the generic
profile declares the INT8 schemes.

The fix declares INT4 on the generic profile (weight-only INT4 dequantizes
to a plain FP32 Gemm with uint8 packed initializers, which the export dtype
gate already permits on a QDQ-format profile) while keeping INT4 an explicit
opt-in: it is removed from the *default* candidate list, because the INT4
ONNX lowering is still defective (MKT-235) and the default pipeline must not
start emitting INT4 artifacts until that lands. Explicit INT4 requests are
honoured, and the unchanged planner floors (min SQNR 26.0 dB, max relative
L2 error 0.05) decide where INT4 actually lands: the knapsack proposes and
the measured end-to-end guardrail trims any assignment that misses the
floor.

These tests pin, deterministically (every arm run twice, identical maps):

- ``int4_column_outlier_vit`` (base arm): INT4 on the attention-stream
  projections (fused qkv + ``out`` per block), FP32 on ``fc1``/``fc2``/
  ``embed``/``head`` -- assigning the MLP/head projections INT4 as well
  measurably misses the 26 dB floor (see the guardrail-off arm below), so
  the floor-meeting assignment keeps them FP32. End-to-end SQNR 30.70 dB.
- ``rotation_fwht_nonlinear`` (base and rotation+FWHT arms): INT4 on every
  eligible projection except ``embed``/``head``, SQNR >= 28 dB.
- The guardrail fallback path: with end-to-end verification off, the
  knapsack alone over-assigns INT4 (9 of 10 layers on the column-outlier
  fixture) and misses the floor; with verification on, the measured
  guardrail upgrades layers back to FP32 until the floor is met. No floor
  is loosened anywhere in this module.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import markat
from corpus.builders import CORPUS
from markat.backends.profiles import TargetBackendProfile, resolve_profile
from markat.config import AlgebraicConfig, QuantScheme, QuantizationConfig, SimplificationConfig
from markat.quantization.planner import _evaluate_layer_candidates
from test_rotation_acceptance import (
    SEED_INT4_VIT_INPUTS,
    SEED_INT4_VIT_WEIGHTS,
    _Int4ColumnOutlierViT,
    _entry_inputs,
    _generator,
)

#: The planner floors, pinned literally: this ticket loosens neither.
MIN_SQNR_DB = 26.0
MAX_RELATIVE_L2_ERROR = 0.05
#: The guardrail's own pre-existing acceptance slack (planner.py): an arm is
#: accepted when SQNR >= min - 0.25 dB and rel. L2 <= max * 1.02. Used only
#: for the rotated column-outlier arm, whose measured assignment sits inside
#: that slack (25.94 dB / 0.0505); the primary arms must meet the strict
#: floors above.
GUARDRAIL_MIN_SQNR_DB = MIN_SQNR_DB - 0.25
GUARDRAIL_MAX_RELATIVE_L2_ERROR = MAX_RELATIVE_L2_ERROR * 1.02


def _int4_only_config(
    *,
    rotation: bool = False,
    fwht_insertion: bool = False,
    verify_end_to_end: bool = True,
) -> SimplificationConfig:
    """Production simplify config with an explicit INT4-only candidate set."""
    return SimplificationConfig(
        algebraic=AlgebraicConfig(enable_egraph=False, enable_block_templates=False),
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.INT4_GROUPWISE],
            enable_residual_rotation=rotation,
            enable_residual_fwht_insertion=fwht_insertion,
            enable_smoothquant=False,
            verify_end_to_end=verify_end_to_end,
        ),
    )


def _assignment_map(report) -> dict[str, str]:
    return {
        name: decision.scheme.value
        for name, decision in sorted(report.quantization_map.items())
    }


def _int4_names(assignment: dict[str, str]) -> set[str]:
    return {name for name, scheme in assignment.items() if scheme == "int4_groupwise"}


def _simplify_int4_vit(config: SimplificationConfig):
    torch.manual_seed(SEED_INT4_VIT_WEIGHTS)
    model = _Int4ColumnOutlierViT().eval()
    inputs = (torch.randn((2, 16, 8), generator=_generator(SEED_INT4_VIT_INPUTS)),)
    with torch.no_grad():
        reference = model(*inputs)
    gm, report = markat.simplify(model, example_inputs=inputs, config=config)
    return gm, report, inputs, reference


def _simplify_corpus(name: str, config: SimplificationConfig):
    entry = CORPUS[name]
    torch.manual_seed(entry.seed)
    model = entry.build().eval()
    inputs = _entry_inputs(entry)
    gm, report = markat.simplify(model, example_inputs=inputs, config=config)
    return gm, report


# ---------------------------------------------------------------------------
# Candidate generation: where INT4 was actually pruned (MKT-234 root cause)
# ---------------------------------------------------------------------------


def test_generic_profile_declares_int4_and_explicit_request_is_preserved() -> None:
    generic = resolve_profile(None)
    assert QuantScheme.INT4_GROUPWISE in generic.allowed_schemes

    explicit = SimplificationConfig(
        quantization=QuantizationConfig(candidate_schemes=[QuantScheme.INT4_GROUPWISE])
    )
    assert explicit.quantization.candidate_schemes == [QuantScheme.INT4_GROUPWISE]


def test_int4_is_opt_in_not_a_default_candidate() -> None:
    """Default pipeline behaviour is unchanged: INT4 stays opt-in (MKT-235)."""
    assert QuantScheme.INT4_GROUPWISE not in QuantizationConfig().candidate_schemes
    default = SimplificationConfig()
    assert default.quantization.candidate_schemes == [
        QuantScheme.FP32,
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.INT8_WEIGHT_ONLY,
    ]
    # The planner floors themselves are untouched by this change.
    assert default.quantization.min_sqnr_db == MIN_SQNR_DB
    assert default.quantization.max_relative_l2_error == MAX_RELATIVE_L2_ERROR


def test_profile_without_int4_still_excludes_it() -> None:
    """Boundary: hardware profiles that do not declare INT4 are unaffected."""
    with pytest.raises(ValueError, match="No requested candidate_schemes"):
        SimplificationConfig(
            target_backend=TargetBackendProfile.tensorrt_thor(),
            quantization=QuantizationConfig(candidate_schemes=[QuantScheme.INT4_GROUPWISE]),
        )
    thor = SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_thor(),
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, QuantScheme.INT4_GROUPWISE]
        ),
    )
    assert QuantScheme.INT4_GROUPWISE not in thor.quantization.candidate_schemes


@pytest.mark.parametrize("in_features", [64, 8])
def test_planner_candidate_generation_includes_int4(in_features: int) -> None:
    """Planner-level generation works (incl. group size > in_features)."""
    torch.manual_seed(234)
    lin = nn.Linear(in_features, 16)
    config = QuantizationConfig(candidate_schemes=[QuantScheme.INT4_GROUPWISE])
    _orig_bytes, candidates = _evaluate_layer_candidates("fc", lin, config, profile=None)
    by_scheme = {cand.scheme: cand for cand in candidates}
    assert set(by_scheme) == {QuantScheme.FP32, QuantScheme.INT4_GROUPWISE}
    int4 = by_scheme[QuantScheme.INT4_GROUPWISE]
    assert int4.benefit_score > 0.0
    assert int4.distortion > 0.0
    assert int4.sqnr_db < 120.0
    assert int4.quantized_bytes < _orig_bytes


# ---------------------------------------------------------------------------
# int4_column_outlier_vit: INT4 on the attention-stream projections
# ---------------------------------------------------------------------------

_INT4_VIT_EXPECTED = {
    "blocks.0.fc1": "fp32",
    "blocks.0.fc2": "fp32",
    "blocks.0.out": "int4_groupwise",
    "blocks.1.fc1": "fp32",
    "blocks.1.fc2": "fp32",
    "blocks.1.out": "int4_groupwise",
    "embed": "fp32",
    "fused_horizontal_linear_0": "int4_groupwise",
    "fused_horizontal_linear_1": "int4_groupwise",
    "head": "fp32",
}


def test_int4_vit_assigns_int4_to_attention_stream_projections() -> None:
    """Deterministic map + strict floors on the purpose-built fixture."""
    maps = []
    for _ in range(2):
        _gm, report, _inputs, _reference = _simplify_int4_vit(_int4_only_config())
        maps.append(_assignment_map(report))
        assert maps[-1] == _INT4_VIT_EXPECTED
        assert report.fidelity is not None
        assert report.fidelity.sqnr_db >= MIN_SQNR_DB
        assert report.fidelity.relative_l2_error <= MAX_RELATIVE_L2_ERROR
    assert maps[0] == maps[1]


def test_int4_vit_guardrail_trims_knapsack_overassignment() -> None:
    """Fallback path: without the measured guardrail the knapsack misses the floor.

    This is the measured proof that the floor is enforced, not loosened: the
    knapsack alone assigns INT4 to 9 of 10 layers (all but ``head``) at
    14.46 dB end-to-end, and the guardrail upgrades ``embed``/``fc1``/``fc2``
    back to FP32 until the strict floor is met.
    """
    _gm, report, _inputs, _reference = _simplify_int4_vit(
        _int4_only_config(verify_end_to_end=False)
    )
    assignment = _assignment_map(report)
    assert _int4_names(assignment) == {
        "blocks.0.fc1",
        "blocks.0.fc2",
        "blocks.0.out",
        "blocks.1.fc1",
        "blocks.1.fc2",
        "blocks.1.out",
        "embed",
        "fused_horizontal_linear_0",
        "fused_horizontal_linear_1",
    }
    assert assignment["head"] == "fp32"
    assert report.fidelity is not None
    assert report.fidelity.sqnr_db < MIN_SQNR_DB


def test_int4_vit_rotated_arm_still_plans_int4_within_guardrail() -> None:
    """Rotated arm: deterministic INT4 subset inside the guardrail slack."""
    maps = []
    for _ in range(2):
        _gm, report, _inputs, _reference = _simplify_int4_vit(_int4_only_config(rotation=True))
        maps.append(_assignment_map(report))
        stream = {
            "fused_horizontal_linear_0",
            "fused_horizontal_linear_1",
            "blocks.0.out",
            "blocks.1.out",
        }
        assert _int4_names(maps[-1]) & stream
        assert report.fidelity is not None
        assert report.fidelity.sqnr_db >= GUARDRAIL_MIN_SQNR_DB
        assert report.fidelity.relative_l2_error <= GUARDRAIL_MAX_RELATIVE_L2_ERROR
    assert maps[0] == maps[1]


# ---------------------------------------------------------------------------
# rotation_fwht_nonlinear: INT4 planned broadly, strict floors met
# ---------------------------------------------------------------------------

_FWHT_EXPECTED = {
    "blocks.0.fc1": "int4_groupwise",
    "blocks.0.fc2": "int4_groupwise",
    "blocks.0.out": "int4_groupwise",
    "blocks.1.fc1": "int4_groupwise",
    "blocks.1.fc2": "int4_groupwise",
    "blocks.1.out": "int4_groupwise",
    "blocks.2.fc1": "int4_groupwise",
    "blocks.2.fc2": "int4_groupwise",
    "blocks.2.out": "int4_groupwise",
    "embed": "fp32",
    "fused_horizontal_linear_0": "int4_groupwise",
    "fused_horizontal_linear_1": "int4_groupwise",
    "fused_horizontal_linear_2": "int4_groupwise",
    "head": "fp32",
}


@pytest.mark.parametrize(
    "rotation,fwht_insertion",
    [(False, False), (True, True)],
    ids=["base", "rotated-fwht"],
)
def test_fwht_nonlinear_assigns_int4_and_meets_floors(
    rotation: bool, fwht_insertion: bool
) -> None:
    maps = []
    for _ in range(2):
        _gm, report = _simplify_corpus(
            "rotation_fwht_nonlinear",
            _int4_only_config(rotation=rotation, fwht_insertion=fwht_insertion),
        )
        maps.append(_assignment_map(report))
        assert maps[-1] == _FWHT_EXPECTED
        assert report.fidelity is not None
        assert report.fidelity.sqnr_db >= MIN_SQNR_DB
        assert report.fidelity.relative_l2_error <= MAX_RELATIVE_L2_ERROR
    assert maps[0] == maps[1]


def test_int4_vit_unified_egraph_mode_with_egraph_disabled_fuses_and_plans_int4() -> None:
    """MKT-1828: unified_egraph_mode=True with enable_egraph=False still fuses Q/K/V and plans INT4."""
    cfg = _int4_only_config()
    cfg = SimplificationConfig(
        unified_egraph_mode=True,
        algebraic=AlgebraicConfig(
            enable_egraph=False,
            enable_block_templates=False,
            unified_egraph_mode=True,
        ),
        quantization=cfg.quantization,
    )
    _gm, report, _inputs, _reference = _simplify_int4_vit(cfg)
    assert _assignment_map(report) == _INT4_VIT_EXPECTED
    assert report.fidelity is not None
    assert report.fidelity.sqnr_db >= MIN_SQNR_DB
    assert report.fidelity.relative_l2_error <= MAX_RELATIVE_L2_ERROR

