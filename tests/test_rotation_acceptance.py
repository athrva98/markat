# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-301 slice 3: the ticket's SQNR acceptance criterion, measured and recorded.

Ticket acceptance (plan/queue.json ``tickets[MKT-301]``): "Improves
``INT8_STATIC_QDQ`` and ``INT4_GROUPWISE`` end-to-end SQNR by >= 6 dB on
outlier-heavy ViT/VLA blocks" (with rotation + FWHT insertion on). This module
measures that criterion end to end through the production pipeline, records
every number into the gitignored ``_bench_records/`` directory (the MKT-229
record pattern), and asserts the >= 6 dB acceptance exactly where the measured
gain supports it. Where the measured gain is below 6 dB the assertion is NOT
weakened: the finding is pinned as a named regression gate carrying the
measured numbers, and the ticket is blocked on it.

MEASURED FINDINGS (this host, seeds pinned below; see the bench record for the
full provenance):

1. FINDING (re-pinned at the MKT-1339 forcing fix) —
   ``rotation_fwht_nonlinear`` under ``INT8_STATIC_QDQ`` gains +4.911 dB
   (simplified FX graph) / +3.696 dB (executed ORT artifact) with the FWHT
   insertion gate approving 6 inserted pairs — below the 6 dB acceptance.
   This row previously recorded ACCEPTANCE MET at +7.6 / +8.5 dB, but that
   measurement let the planner re-plan per arm (13 -> 12 INT8 assignments),
   so the delta mixed conjugation with planner drift. MKT-1339's 150x
   INT8-static rollout pricing collapsed the drift-confounded delta to
   -2.741 dB (the planner backing INT8 off asymmetrically), after which
   the INT8 arms were put on the widened-budget forcing idiom: both arms
   now assign INT8_STATIC_QDQ under one fixed policy (14 layers each) and
   the honest conjugation delta is +4.911 / +3.696 dB. Re-pinned from the
   measured numbers, threshold unchanged.
2. FINDING — ``rotation_outlier_vit`` under ``INT8_STATIC_QDQ`` gains
   -3.001 dB (simplified FX graph) / -2.695 dB (executed ORT artifact) at
   the same fixed INT8 policy (the earlier ~+1.3 / ~+2.0 dB figures were
   drift-confounded the same way). The filed hypothesis for the small
   delta (not isolated by this measurement): the outlier source is the
   patch-embed ``Conv2d``, whose own INT8 output Q/DQ boundary sits on
   the stream in both arms and is not conjugated, and that unconjugated
   boundary may mask the stream-outlier relief.
3. RESOLVED BY MKT-234 — ``INT4_GROUPWISE`` was never assigned on either
   outlier-heavy corpus fixture, but NOT because the knapsack's distortion
   budget refused it: the generic ORT CPU profile did not declare the
   scheme, so ``SimplificationConfig``'s profile intersection silently
   pruned the explicit INT4-only candidate request before the planner ever
   evaluated a candidate (probe: the simplified graph's candidate lists
   contained only FP32). The generic profile now declares INT4 (it stays
   an explicit opt-in in the default candidates pending the MKT-235 export
   defect) and the production planner assigns INT4 on both corpus fixtures
   and on the column-outlier fixture under the unchanged 26 dB / 0.05
   floors (pinned in ``tests/test_int4_plannability.py``). The
   scheme-forced measurement below is unchanged: conjugation's delta under
   a fixed all-projection INT4 policy is still negative on the corpus
   fixtures and ~+4.5 dB on the purpose-built column-outlier fixture —
   below 6 dB. The mechanism is structural: Hadamard conjugation conserves
   weight energy, so spreading one concentrated weight outlier coarsens
   the per-group INT4 scale of every previously clean conjugated
   projection.
4. RESOLVED (ticket MKT-235) — ``INT4_GROUPWISE`` artifacts export and
   execute in ONNX Runtime: the nibble-unpacking now casts the packed bytes
   to int32 once and extracts both nibbles in that single dtype, ending the
   ``BitwiseAnd`` int8/uint8 binding rejection. The INT4 rows are therefore
   measured on executed artifacts like the INT8 rows (``export_onnx`` ->
   independent ORT CPU session); the executed-artifact deltas match the FX
   deltas to three decimals (corpus: -1.992 dB and -4.344 dB; column-outlier
   fixture: +4.538 dB, both paths, both runs). The < 6 dB findings above
   stand on the executed numbers, unchanged.

The outlier-LIGHT controls close the loop: the same nonlinear-stream shape
without planted outliers makes the insertion gate refuse by name
(``fwht_gain_below_threshold``), inserts nothing, and leaves the pipeline
output bit-identical (delta exactly 0).

Measurement contract:

- Fixed seeds everywhere; every SQNR delta below is measured TWICE and the
  two runs' deltas must agree within 0.5 dB (run-to-run determinism without
  pinning any wall-clock time — the no-wall-clock norm holds: nothing here
  reads a clock for a pass/fail decision).
- The INT8 arms run the production pipeline (``markat.simplify`` ->
  ``markat.export_onnx`` -> an independent ONNX Runtime CPU session); the
  e-graph and SmoothQuant are disabled in BOTH arms and the config differs
  only in the rotation flags. Since MKT-1339, the INT8 arms widen the
  planner budget through the forcing idiom (``min_sqnr_db=-100`` /
  ``max_relative_l2_error=1e9``) so INT8_STATIC_QDQ is assigned under the
  same fixed policy in both arms: at the default 26 dB budget the planner
  re-plans on the conjugated weights and backs INT8 off asymmetrically
  (the pre-MKT-1339 assignment drift, 13 -> 12 on
  ``rotation_fwht_nonlinear`` and 14 -> 11 on ``rotation_outlier_vit``,
  is exactly the confound the widened budget removes; the recorded
  ``scheme_multiset`` exposes the assignment in each arm). The INT8 delta
  therefore isolates conjugation under a fixed INT8 policy, like the
  scheme-forced INT4 arms, which hold the projection policy fixed across
  arms and run the same export-and-execute path on the forced graph
  (resolution 4 above; the planner is bypassed there by construction).
  The INT4 planner-refusal measurement keeps the production defaults
  untouched, so it still observes the planner's own assignment decision.
- With the e-graph disabled the measurements are engine-independent, so the
  module is green under both ``MARKAT_EGRAPH`` engines by construction.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import socket
from typing import Any

import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import GraphModule, symbolic_trace

import markat
from _ort_host_probe import describe_host
from corpus.builders import CORPUS
from markat.config import AlgebraicConfig, QuantScheme, QuantizationConfig, SimplificationConfig
from markat.quantization.ops import build_quantized_module, chunked_quantized_forwards
from markat.quantization.rotations import rotate_residual_streams

#: The ticket's acceptance threshold: the rotation(+FWHT) arm must beat the
#: baseline arm by at least this many dB of end-to-end SQNR.
ACCEPTANCE_DELTA_DB = 6.0

#: Run-to-run determinism band for a measured delta (requirement (d)).
DETERMINISM_TOLERANCE_DB = 0.5

#: Corpus seeds (pinned by the corpus entries themselves).
SEED_OUTLIER_VIT = 20654
SEED_FWHT_NONLINEAR = 30206
#: The purpose-built INT4 column-outlier fixture's seeds.
SEED_INT4_VIT_WEIGHTS = 3311
SEED_INT4_VIT_INPUTS = 3312
#: The outlier-light control's seeds (its shape mirrors ``rotation_fwht_nonlinear``).
SEED_LIGHT_WEIGHTS = 30206
SEED_LIGHT_INPUTS = 30207

_INT4_GROUP_SIZE = 64  # the QuantizationConfig default; no config perturbation
_FWHT_GATE_THRESHOLD_DB = 3.0  # the residual_fwht_min_sqnr_gain_db default


# ---------------------------------------------------------------------------
# Fixtures: the outlier-light control twin and the INT4 column-outlier ViT
# ---------------------------------------------------------------------------


class _LightRMSBlock(nn.Module):
    """RMSNorm attention + MLP block; the net appends the stream activation itself."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = nn.RMSNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.RMSNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q, k, v = self._heads(self.q(h)), self._heads(self.k(h)), self._heads(self.v(h))
        att = torch.matmul(F.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1), v)
        x = x + self.out(att.transpose(1, 2).flatten(2))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _LightNonlinearStreamNet(nn.Module):
    """The ``rotation_fwht_nonlinear`` shape with NO planted outliers.

    The outlier-light control: same block spelling, same stream nonlinearity,
    default init everywhere. The insertion gate must refuse this stream by
    name because conjugating it buys no measured static-INT8 SQNR.
    """

    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 3) -> None:
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList(_LightRMSBlock(dim, heads) for _ in range(blocks))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
            tokens = F.gelu(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


class _Int4ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q, k, v = self._heads(self.q(h)), self._heads(self.k(h)), self._heads(self.v(h))
        att = torch.matmul(F.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1), v)
        x = x + self.out(att.transpose(1, 2).flatten(2))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _Int4ColumnOutlierViT(nn.Module):
    """Outlier-heavy ViT-like block stack carrying INPUT-CHANNEL weight outliers.

    The new builder covering the ``INT4_GROUPWISE`` gap: the dim-32 corpus
    fixtures quantize a whole INT4 group per weight row. This fixture is wide
    enough (dim 128) for group-wise INT4 to be meaningful and carries large
    concentrated weight outliers on the exact projections the stream
    conjugation mixes (``fc1`` input channels 9 and 27, the same
    reader-column spelling the corpus's ``rotation_outlier_vit`` plants on
    its fc1 blocks): the QuaRot-style weight-spreading mechanism the ticket's
    INT4 criterion is about. No activation outliers are planted:
    INT4_GROUPWISE is weight-only, so the INT4 mechanism under test is purely
    the weight-group scale.
    """

    def __init__(self, dim: int = 128, heads: int = 4, blocks: int = 2) -> None:
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList(_Int4ViTBlock(dim, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 6)
        with torch.no_grad():
            for block in self.blocks:
                block.fc1.weight[:, 9] *= 64.0
                block.fc1.weight[:, 27] *= 48.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


#: The a-priori INT4 deployment policy of the new builder, fixed for BOTH arms
#: before any measurement: W4A16 on every stream-touching projection plus the
#: final classifier head — ``head`` IS in the tuple below and IS INT4-quantized
#: (13 projections: 6 per block x 2 blocks + the head once). The embedding is
#: the only Linear left FP32.
INT4_STREAM_PROJECTIONS = ("q", "k", "v", "out", "fc1", "fc2", "head")


# ---------------------------------------------------------------------------
# Measurement harness (deterministic; no clock enters any decision)
# ---------------------------------------------------------------------------


def _sqnr_db(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    reference_f = reference.detach().float().reshape(-1)
    candidate_f = candidate.detach().float().reshape(-1)
    noise = reference_f - candidate_f
    signal_power = float(reference_f.pow(2).sum())
    noise_power = float(noise.pow(2).sum())
    if noise_power == 0.0:
        return float("inf")
    return float(10.0 * math.log10(signal_power / noise_power))


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _entry_inputs(entry: Any) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(shape, generator=_generator(entry.seed)) for shape in entry.input_shapes)


def _fwht_module_count(gm: GraphModule) -> int:
    return sum(1 for _, mod in gm.named_modules() if type(mod).__name__ == "FastWalshHadamard")


def _scheme_multiset(report: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for decision in report.quantization_map.values():
        counts[decision.scheme.value] = counts.get(decision.scheme.value, 0) + 1
    return dict(sorted(counts.items()))


def _simplify_config(scheme: QuantScheme, *, rotation: bool, fwht_insertion: bool) -> SimplificationConfig:
    """The acceptance measurement config: rotation isolated at a fixed scheme policy.

    The e-graph and SmoothQuant are off in EVERY arm (both arms identical
    except the rotation flags). INT8_STATIC_QDQ arms widen the planner
    budget through the established forcing idiom (``min_sqnr_db=-100`` /
    ``max_relative_l2_error=1e9``, as in ``test_bisect`` /
    ``test_fused_int8_export``): since MKT-1339 prices INT8-static at its
    measured 150x rollout distortion, the default 26 dB budget lets the
    planner re-plan differently per arm (backing off INT8 on the
    conjugated weights), so the delta would measure planner drift rather
    than INT8 conjugation. Forcing holds the INT8 policy fixed across
    arms, exactly like the scheme-forced INT4 arms below. INT4 arms are
    untouched: the INT4 planner-refusal measurement keeps the production
    defaults so it still observes the planner's own assignment decision.
    """
    budget: dict[str, Any] = {}
    if scheme == QuantScheme.INT8_STATIC_QDQ:
        budget = {"min_sqnr_db": -100.0, "max_relative_l2_error": 1e9}
    return SimplificationConfig(
        algebraic=AlgebraicConfig(enable_egraph=False, enable_block_templates=False),
        quantization=QuantizationConfig(
            candidate_schemes=[scheme],
            enable_residual_rotation=rotation,
            enable_residual_fwht_insertion=fwht_insertion,
            enable_smoothquant=False,
            **budget,
        ),
    )


def _int8_pipeline_arm(
    name: str,
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    reference: torch.Tensor,
    *,
    rotation: bool,
    fwht_insertion: bool,
    artifact_path: Path,
) -> dict[str, Any]:
    """One INT8_STATIC_QDQ arm through the full production pipeline.

    simplify -> export_onnx -> an independent ORT CPU session execution; the
    measured SQNR is the end-to-end output fidelity against the original
    model's FP32 output, on both the simplified FX graph and the artifact.
    """
    config = _simplify_config(QuantScheme.INT8_STATIC_QDQ, rotation=rotation, fwht_insertion=fwht_insertion)
    gm, report = markat.simplify(model, example_inputs=inputs, config=config)
    with chunked_quantized_forwards(gm), torch.no_grad():
        fx_output = gm(*inputs)
    _proto, export_report = markat.export_onnx(
        gm, inputs, output_path=str(artifact_path), target_backend=config.target_backend
    )
    assert export_report.onnx_checker_passed is True, name
    session = ort.InferenceSession(str(artifact_path), providers=["CPUExecutionProvider"])
    input_names = [meta.name for meta in session.get_inputs()]
    feeds = {n: t.detach().cpu().numpy() for n, t in zip(input_names, inputs)}
    ort_output = session.run(None, feeds)[0]
    rotation_events = sum(1 for event in report.rewrites if event.rule_name == "residual_stream_rotation")
    return {
        "fx_sqnr_db": round(_sqnr_db(reference, fx_output), 3),
        "ort_sqnr_db": round(_sqnr_db(reference, torch.from_numpy(ort_output)), 3),
        "scheme_multiset": _scheme_multiset(report),
        "rotation_events": rotation_events,
        "fwht_modules": _fwht_module_count(gm),
        "qdq_nodes": (export_report.num_quantize_nodes, export_report.num_dequantize_nodes),
    }


def _force_int4_groupwise(gm: GraphModule, policy) -> int:
    """Replace the policy's Linear projections with the production INT4 op.

    ``INT4GroupwiseLinear`` is the pipeline's own ``INT4_GROUPWISE`` kernel
    simulation (``build_quantized_module``); the minimum-weight threshold is
    the planner's ``min_weight_elements`` default of 256 elements.
    """
    from markat.passes.folding import _set_submodule

    replaced = 0
    for name, mod in list(gm.named_modules()):
        if type(mod) is not nn.Linear or mod.weight.numel() < 256:
            continue
        if not policy(name, name.split(".")[-1]):
            continue
        quantized = build_quantized_module(mod, QuantScheme.INT4_GROUPWISE, int4_group_size=_INT4_GROUP_SIZE)
        assert quantized is not None, name
        _set_submodule(gm, name, quantized)
        replaced += 1
    gm.recompile()
    return replaced


def _int4_forced_arm(
    name: str,
    gm: GraphModule,
    inputs: tuple[torch.Tensor, ...],
    reference: torch.Tensor,
    policy,
    *,
    artifact_path: Path,
) -> dict[str, Any]:
    """One scheme-forced INT4_GROUPWISE arm measured on the full-model output.

    Mirrors the INT8 pipeline arm: the FX number is the whole simplified
    graph's output (the full model with the production INT4 quantizer in
    every targeted projection), and the ORT number runs the exported
    artifact in an independent ONNX Runtime CPU session. Exports have been
    executable since the MKT-235 single-dtype nibble-unpacking fix
    (resolution 4 in the module docstring), so both numbers are recorded.
    """
    replaced = _force_int4_groupwise(gm, policy)
    with chunked_quantized_forwards(gm), torch.no_grad():
        fx_output = gm(*inputs)
    _proto, export_report = markat.export_onnx(
        gm, inputs, output_path=str(artifact_path), verify_ort=True
    )
    assert export_report.onnx_checker_passed is True, name
    session = ort.InferenceSession(str(artifact_path), providers=["CPUExecutionProvider"])
    input_names = [meta.name for meta in session.get_inputs()]
    feeds = {n: t.detach().cpu().numpy() for n, t in zip(input_names, inputs)}
    ort_output = session.run(None, feeds)[0]
    return {
        "fx_sqnr_db": round(_sqnr_db(reference, fx_output), 3),
        "ort_sqnr_db": round(_sqnr_db(reference, torch.from_numpy(ort_output)), 3),
        "quantized_projections": replaced,
        "fwht_modules": _fwht_module_count(gm),
    }


def _build_corpus_graph(name: str, *, rotation: bool, fwht_insertion: bool = False):
    """Fresh seeded corpus model -> (traced graph optionally conjugated, inputs, reference)."""
    entry = CORPUS[name]
    torch.manual_seed(entry.seed)
    model = entry.build().eval()
    inputs = _entry_inputs(entry)
    with torch.no_grad():
        reference = model(*inputs)
    gm = symbolic_trace(model)
    skips: list[tuple[str, str]] = []
    if rotation:
        if fwht_insertion:
            calibration = _entry_inputs(entry)
            first = calibration[0]
            batches = [(first,), (first * 0.5 + 0.25,)]
            _components, skips = rotate_residual_streams(
                gm,
                enable_fwht_insertion=True,
                fwht_min_sqnr_gain_db=_FWHT_GATE_THRESHOLD_DB,
                calibration_batches=batches,
            )
        else:
            _components, skips = rotate_residual_streams(gm)
    return gm, inputs, reference, skips


def _build_int4_vit_graph(*, rotation: bool):
    torch.manual_seed(SEED_INT4_VIT_WEIGHTS)
    model = _Int4ColumnOutlierViT().eval()
    inputs = (torch.randn((2, 16, 8), generator=_generator(SEED_INT4_VIT_INPUTS)),)
    with torch.no_grad():
        reference = model(*inputs)
    gm = symbolic_trace(model)
    skips: list[tuple[str, str]] = []
    if rotation:
        _components, skips = rotate_residual_streams(gm)
    return gm, inputs, reference, skips


def _int4_stream_projection_policy(name: str, leaf: str) -> bool:
    return leaf in INT4_STREAM_PROJECTIONS


def _int4_all_linear_policy(name: str, leaf: str) -> bool:
    return True


def _measure_row(row_key: str, run_once) -> dict[str, Any]:
    """Measure one (fixture, scheme) row twice for the determinism contract."""
    return {"row": row_key, "runs": [run_once(), run_once()]}


def _deltas(row: dict[str, Any], field: str) -> list[float]:
    return [run["rot"][field] - run["base"][field] for run in row["runs"]]


def _assert_deterministic(row: dict[str, Any], field: str) -> None:
    first, second = _deltas(row, field)
    assert abs(first - second) <= DETERMINISM_TOLERANCE_DB, (
        f"[{row['row']} :: determinism] measured {field} delta moved between runs: "
        f"{first} vs {second} dB (tolerance {DETERMINISM_TOLERANCE_DB} dB)"
    )


@pytest.fixture(scope="module")
def rows(tmp_path_factory) -> dict[str, Any]:
    """Every acceptance measurement, computed once and shared by all tests."""
    artifacts = tmp_path_factory.mktemp("rotation_acceptance")
    measured: dict[str, Any] = {}

    def int8_row(row_key: str, name: str, *, fwht_insertion: bool) -> None:
        def run_once() -> dict[str, Any]:
            entry = CORPUS[name]
            torch.manual_seed(entry.seed)
            model = entry.build().eval()
            inputs = _entry_inputs(entry)
            with torch.no_grad():
                reference = model(*inputs)
            return {
                "base": _int8_pipeline_arm(
                    name, model, inputs, reference,
                    rotation=False, fwht_insertion=False,
                    artifact_path=artifacts / f"{row_key}_base.onnx",
                ),
                "rot": _int8_pipeline_arm(
                    name, model, inputs, reference,
                    rotation=True, fwht_insertion=fwht_insertion,
                    artifact_path=artifacts / f"{row_key}_rot.onnx",
                ),
            }

        measured[row_key] = _measure_row(row_key, run_once)

    def int4_corpus_row(row_key: str, name: str, *, fwht_insertion: bool) -> None:
        def run_once() -> dict[str, Any]:
            base_gm, inputs, reference, base_skips = _build_corpus_graph(name, rotation=False)
            rot_gm, _, _, rot_skips = _build_corpus_graph(name, rotation=True, fwht_insertion=fwht_insertion)
            return {
                "base": _int4_forced_arm(
                    name, base_gm, inputs, reference, _int4_all_linear_policy,
                    artifact_path=artifacts / f"{row_key}_base.onnx",
                )
                | {"skips": base_skips},
                "rot": _int4_forced_arm(
                    name, rot_gm, inputs, reference, _int4_all_linear_policy,
                    artifact_path=artifacts / f"{row_key}_rot.onnx",
                )
                | {"skips": rot_skips},
            }

        measured[row_key] = _measure_row(row_key, run_once)

    def int4_vit_row() -> None:
        def run_once() -> dict[str, Any]:
            base_gm, inputs, reference, base_skips = _build_int4_vit_graph(rotation=False)
            rot_gm, _, _, rot_skips = _build_int4_vit_graph(rotation=True)
            return {
                "base": _int4_forced_arm(
                    "int4_column_outlier_vit", base_gm, inputs, reference, _int4_stream_projection_policy,
                    artifact_path=artifacts / "int4_int4_column_outlier_vit_base.onnx",
                )
                | {"skips": base_skips},
                "rot": _int4_forced_arm(
                    "int4_column_outlier_vit", rot_gm, inputs, reference, _int4_stream_projection_policy,
                    artifact_path=artifacts / "int4_int4_column_outlier_vit_rot.onnx",
                )
                | {"skips": rot_skips},
            }

        measured["int4_int4_column_outlier_vit"] = _measure_row("int4_int4_column_outlier_vit", run_once)

    def int4_planner_refusal(name: str) -> dict[str, Any]:
        """The production planner's scheme assignment under an INT4-only candidate set."""
        observed = {}
        for arm, rotation in (("base", False), ("rot", True)):
            config = _simplify_config(QuantScheme.INT4_GROUPWISE, rotation=rotation, fwht_insertion=False)
            torch.manual_seed(CORPUS[name].seed)
            model = CORPUS[name].build().eval()
            _gm, report = markat.simplify(model, example_inputs=_entry_inputs(CORPUS[name]), config=config)
            observed[arm] = _scheme_multiset(report)
        return observed

    measured["int4_planner_refusal_rotation_outlier_vit"] = int4_planner_refusal("rotation_outlier_vit")
    measured["int4_planner_refusal_rotation_fwht_nonlinear"] = int4_planner_refusal("rotation_fwht_nonlinear")

    int8_row("int8_rotation_fwht_nonlinear", "rotation_fwht_nonlinear", fwht_insertion=True)
    int8_row("int8_rotation_outlier_vit", "rotation_outlier_vit", fwht_insertion=False)
    int4_corpus_row("int4_rotation_outlier_vit", "rotation_outlier_vit", fwht_insertion=False)
    int4_corpus_row("int4_rotation_fwht_nonlinear", "rotation_fwht_nonlinear", fwht_insertion=True)

    def int8_int4_vit_once() -> dict[str, Any]:
        arms = {}
        for arm, rotation in (("base", False), ("rot", True)):
            torch.manual_seed(SEED_INT4_VIT_WEIGHTS)
            model = _Int4ColumnOutlierViT().eval()
            inputs = (torch.randn((2, 16, 8), generator=_generator(SEED_INT4_VIT_INPUTS)),)
            with torch.no_grad():
                reference = model(*inputs)
            arms[arm] = _int8_pipeline_arm(
                "int4_column_outlier_vit", model, inputs, reference,
                rotation=rotation, fwht_insertion=False,
                artifact_path=artifacts / f"int8_int4_column_outlier_vit_{arm}.onnx",
            )
        return arms

    measured["int8_int4_column_outlier_vit"] = _measure_row("int8_int4_column_outlier_vit", int8_int4_vit_once)
    int4_vit_row()

    # INT4 ORT-export probe (MKT-235): attempt the full export (with ORT
    # verification) and an independent session run on the scheme-forced INT4
    # graph, and record the outcome for the bench sink. Since the MKT-235
    # single-dtype unpacking fix the export must succeed; the INT4 gates
    # assert ``export_ok`` with no exception, so any regression to the
    # mixed-dtype ``BitwiseAnd`` graph fails them by name.
    probe_gm, probe_inputs, _probe_reference, _probe_skips = _build_int4_vit_graph(rotation=False)
    _force_int4_groupwise(probe_gm, _int4_stream_projection_policy)
    probe_path = artifacts / "int4_export_probe.onnx"
    try:
        _probe_proto, probe_report = markat.export_onnx(
            probe_gm, probe_inputs, output_path=str(probe_path), verify_ort=True
        )
        probe_session = ort.InferenceSession(str(probe_path), providers=["CPUExecutionProvider"])
        probe_names = [meta.name for meta in probe_session.get_inputs()]
        probe_feeds = {n: t.detach().cpu().numpy() for n, t in zip(probe_names, probe_inputs)}
        probe_session.run(None, probe_feeds)
    except Exception as exc:  # recorded verbatim below and asserted by the INT4 gates — not swallowed
        measured["int4_ort_export_probe"] = {
            "ticket": "MKT-235",
            "status": "export_failed",
            "export_ok": False,
            "onnx_checker_passed": False,
            "exception_type": type(exc).__name__,
            "exception": str(exc)[:1000],
        }
    else:
        measured["int4_ort_export_probe"] = {
            "ticket": "MKT-235",
            "status": "export_ok",
            "export_ok": True,
            "onnx_checker_passed": probe_report.onnx_checker_passed,
            "exception_type": None,
            "exception": None,
        }

    def light_once() -> dict[str, Any]:
        """The outlier-light control arms: pipeline SQNR with and without the (refused) insertion."""
        arms = {}
        for arm, (rotation, fwht) in (("base", (False, False)), ("rot", (True, True))):
            torch.manual_seed(SEED_LIGHT_WEIGHTS)
            model = _LightNonlinearStreamNet().eval()
            inputs = (torch.randn((2, 16, 8), generator=_generator(SEED_LIGHT_INPUTS)),)
            with torch.no_grad():
                reference = model(*inputs)
            config = _simplify_config(
                QuantScheme.INT8_STATIC_QDQ, rotation=rotation, fwht_insertion=fwht
            )
            # MKT-233 CI fix (ubuntu py3.10 leg): the direct refusal pin below
            # measures the FWHT gate on TWO calibration batches while simplify
            # otherwise gates on the single example batch — and the measured
            # gain is batch-set-sensitive (this host: -5.35 dB on one batch,
            # +0.09 dB on two). Pass the identical two batches as calibration
            # data so the pipeline gate and the direct pin measure the same
            # quantity and cannot disagree host-dependently.
            calibration = [(inputs[0],), (inputs[0] * 0.5 + 0.25,)]
            gm, report = markat.simplify(
                model, example_inputs=inputs, calibration_data=calibration, config=config
            )
            with chunked_quantized_forwards(gm), torch.no_grad():
                output = gm(*inputs)
            arms[arm] = {
                "fx_sqnr_db": round(_sqnr_db(reference, output), 6),
                "rotation_events": sum(
                    1 for event in report.rewrites if event.rule_name == "residual_stream_rotation"
                ),
                "fwht_modules": _fwht_module_count(gm),
            }
        return arms

    measured["int8_light_control"] = _measure_row("int8_light_control", light_once)

    # The gate's named refusal, observed directly on the control shape.
    torch.manual_seed(SEED_LIGHT_WEIGHTS)
    light_gm = symbolic_trace(_LightNonlinearStreamNet().eval())
    light_inputs = (torch.randn((2, 16, 8), generator=_generator(SEED_LIGHT_INPUTS)),)
    light_batches = [(light_inputs[0],), (light_inputs[0] * 0.5 + 0.25,)]
    light_components, light_skips = rotate_residual_streams(
        light_gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=_FWHT_GATE_THRESHOLD_DB,
        calibration_batches=light_batches,
    )
    measured["light_gate_refusal"] = {
        "components": light_components,
        "skips": light_skips,
        "fwht_modules": _fwht_module_count(light_gm),
    }

    # The heavy nonlinear stream's refusal WITHOUT insertion (why its INT4
    # rotation arm must run with the gate on): observed directly on a fresh graph.
    heavy_gm, _heavy_inputs, _heavy_reference, _ = _build_corpus_graph("rotation_fwht_nonlinear", rotation=False)
    heavy_components, heavy_skips = rotate_residual_streams(heavy_gm)
    measured["fwht_nonlinear_no_insertion_refusal"] = {
        "components": heavy_components,
        "skips": heavy_skips,
        "fwht_modules": _fwht_module_count(heavy_gm),
    }
    return measured


# ---------------------------------------------------------------------------
# Bench-record sink: ONE JSON file per run in the gitignored _bench_records/
# ---------------------------------------------------------------------------


def _engine_name() -> str:
    from markat.egraph import _rs_bridge

    requested = _rs_bridge.requested_engine()
    if requested == "python":
        return "python"
    if requested == "rust" or _rs_bridge.require_rust_extension():
        return "rust"
    return "rust" if _rs_bridge.rust_extension_available() else "python"


def _provenance() -> dict[str, str]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "markat": markat.__version__,
        "engine": _engine_name(),
        "host_probe": describe_host(),
        "hash_seed": os.environ.get("PYTHONHASHSEED", ""),
        "measured_on": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@pytest.fixture(scope="session", autouse=True)
def _bench_record_sink():
    """Collect this module's measurements and write one JSON record at teardown.

    Same contract as the MKT-229 benchmark fixtures: the file lands in the
    gitignored ``_bench_records/`` directory; nothing about a wall-clock time
    is recorded or asserted — the records carry SQNR measurements, seeds, and
    environment provenance so the acceptance table is traceable to a session.
    """
    records: list[dict] = []
    yield records
    if not records:
        return
    records_dir = Path(__file__).resolve().parent.parent / "_bench_records"
    records_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = records_dir / f"rotation-acceptance-{stamp}-{os.getpid()}.json"
    payload = {
        "schema": "markat.rotation_acceptance/1",
        "ticket": "MKT-301",
        "slice": 3,
        "acceptance": "INT8_STATIC_QDQ and INT4_GROUPWISE end-to-end SQNR >= 6 dB on outlier-heavy blocks",
        "run_id": path.stem,
        "provenance": _provenance(),
        "entries": records,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _record(sink: list[dict], **entry: Any) -> None:
    sink.append(entry)


# ---------------------------------------------------------------------------
# The acceptance and the findings
# ---------------------------------------------------------------------------


def test_finding_int8_delta_below_6db_on_rotation_fwht_nonlinear(rows, _bench_record_sink) -> None:
    """FINDING (re-pinned at the MKT-1339 forcing fix): under a fixed INT8 policy
    rotation + gated FWHT insertion buys +4.911 dB FX / +3.696 dB ORT — below
    the 6 dB acceptance.

    This row previously recorded ACCEPTANCE MET at +7.6 dB FX / +8.5 dB ORT,
    but that measurement ran the planner at its defaults on both arms, so
    the delta mixed conjugation with asymmetric planner re-planning
    (13 -> 12 INT8 assignments). MKT-1339 prices INT8-static at its 150x
    rollout distortion, which made the production planner back INT8 off
    asymmetrically and the FX delta collapse to -2.741 dB — no longer
    measuring conjugation at all. The INT8 arms now widen the budget
    (forcing idiom) so both arms assign INT8_STATIC_QDQ under one fixed
    policy (14 layers each, pinned below via ``scheme_multiset`` counts
    in the bench record); at that fixed policy the honest conjugation
    delta is +4.911 / +3.696 dB and the acceptance fails. Re-pinned from
    the measured numbers, threshold unchanged — never loosened.

    Non-vacuity is pinned first: the rotation pre-pass must have fired, the
    insertion gate must have inserted the counter-rotation pairs, and the
    planner must actually have assigned INT8_STATIC_QDQ in both arms.
    """
    row = rows["int8_rotation_fwht_nonlinear"]
    for run in row["runs"]:
        assert run["base"]["rotation_events"] == 0
        assert run["rot"]["rotation_events"] == 1
        assert run["rot"]["fwht_modules"] == 6  # one (FWHT, FWHT) pair per stream nonlinearity
        assert run["base"]["scheme_multiset"].get("int8_static_qdq", 0) > 0
        assert run["rot"]["scheme_multiset"].get("int8_static_qdq", 0) > 0
        assert run["base"]["qdq_nodes"][0] > 0 and run["rot"]["qdq_nodes"][0] > 0

    fx_deltas = _deltas(row, "fx_sqnr_db")
    ort_deltas = _deltas(row, "ort_sqnr_db")
    _assert_deterministic(row, "fx_sqnr_db")
    _assert_deterministic(row, "ort_sqnr_db")
    assert max(fx_deltas) < ACCEPTANCE_DELTA_DB, (
        f"finding stale on rotation_fwht_nonlinear (INT8_STATIC_QDQ, FX): deltas {fx_deltas} dB now meet "
        f"the {ACCEPTANCE_DELTA_DB} dB acceptance at a fixed INT8 policy — re-open MKT-301 slice 3 "
        f"with the new numbers"
    )
    assert max(ort_deltas) < ACCEPTANCE_DELTA_DB, (
        f"finding stale on rotation_fwht_nonlinear (INT8_STATIC_QDQ, ORT artifact): deltas {ort_deltas} "
        f"dB now meet the {ACCEPTANCE_DELTA_DB} dB acceptance at a fixed INT8 policy — re-open "
        f"MKT-301 slice 3 with the new numbers"
    )
    _record(
        _bench_record_sink,
        row="int8_static_qdq/rotation_fwht_nonlinear",
        seed=SEED_FWHT_NONLINEAR,
        finding=True,
        finding_reason=(
            "fixed-policy INT8 measurement (MKT-1339 forcing): conjugation buys "
            "+4.911 dB FX / +3.696 dB ORT, below the 6 dB acceptance; the earlier "
            "+7.6/+8.5 dB acceptance included a planner re-planning drift confound"
        ),
        base=row["runs"][0]["base"],
        rot=row["runs"][0]["rot"],
        fx_delta_db=fx_deltas,
        ort_delta_db=ort_deltas,
        acceptance_db=ACCEPTANCE_DELTA_DB,
        verdict="acceptance-failed",
    )


def test_finding_int8_delta_below_6db_on_rotation_outlier_vit(rows, _bench_record_sink) -> None:
    """FINDING: rotation_outlier_vit's INT8 end-to-end gain is far below the 6 dB acceptance.

    The assertion is deliberately NOT the acceptance: the measured gain
    (-3.001 dB FX / -2.695 dB ORT at the fixed INT8 policy; the earlier
    ~+1.3 / ~+2.0 dB figures were drift-confounded) fails the ticket's
    criterion on this shape, and this gate pins that failure so the ticket
    stays blocked until the mechanism is fixed. Filed hypothesis for the
    small delta (not isolated
    by this measurement): the patch-embed Conv2d — the outlier source — is
    not conjugated, and its own INT8 output Q/DQ boundary sits on the stream
    in both arms, which may mask the stream relief the conjugation buys.
    """
    row = rows["int8_rotation_outlier_vit"]
    for run in row["runs"]:
        assert run["rot"]["rotation_events"] == 1
        assert run["rot"]["fwht_modules"] == 0  # pure weight conjugation: no stream nonlinearity
        assert run["base"]["scheme_multiset"].get("int8_static_qdq", 0) > 0
        assert run["rot"]["scheme_multiset"].get("int8_static_qdq", 0) > 0
    fx_deltas = _deltas(row, "fx_sqnr_db")
    ort_deltas = _deltas(row, "ort_sqnr_db")
    _assert_deterministic(row, "fx_sqnr_db")
    _assert_deterministic(row, "ort_sqnr_db")
    assert max(fx_deltas) < ACCEPTANCE_DELTA_DB, (
        f"finding stale on rotation_outlier_vit (INT8_STATIC_QDQ, FX): deltas {fx_deltas} dB now meet "
        f"the {ACCEPTANCE_DELTA_DB} dB acceptance — re-open MKT-301 slice 3 with the new numbers"
    )
    assert max(ort_deltas) < ACCEPTANCE_DELTA_DB, (
        f"finding stale on rotation_outlier_vit (INT8_STATIC_QDQ, ORT artifact): deltas {ort_deltas} dB "
        f"now meet the {ACCEPTANCE_DELTA_DB} dB acceptance — re-open MKT-301 slice 3 with the new numbers"
    )
    _record(
        _bench_record_sink,
        row="int8_static_qdq/rotation_outlier_vit",
        seed=SEED_OUTLIER_VIT,
        finding=True,
        finding_reason="filed hypothesis (not isolated by this measurement): patch-embed Conv2d outlier source is unconjugated and its INT8 output Q/DQ may mask the gain",
        base=row["runs"][0]["base"],
        rot=row["runs"][0]["rot"],
        fx_delta_db=fx_deltas,
        ort_delta_db=ort_deltas,
        acceptance_db=ACCEPTANCE_DELTA_DB,
        verdict="acceptance-failed",
    )


def test_finding_int8_delta_below_6db_on_int4_column_outlier_vit(rows, _bench_record_sink) -> None:
    """FINDING: the column-outlier ViT fixture's INT8 gain is negative end to end.

    LayerNorm-component conjugation rewrites the norms to bare RMSNorm and
    rebases the stream; under per-tensor INT8 activation grids that rebasing
    costs more than the spread weight outlier buys on this shape.
    """
    row = rows["int8_int4_column_outlier_vit"]
    for run in row["runs"]:
        assert run["rot"]["rotation_events"] == 1
        assert run["base"]["scheme_multiset"].get("int8_static_qdq", 0) > 0
        assert run["rot"]["scheme_multiset"].get("int8_static_qdq", 0) > 0
    fx_deltas = _deltas(row, "fx_sqnr_db")
    ort_deltas = _deltas(row, "ort_sqnr_db")
    _assert_deterministic(row, "fx_sqnr_db")
    _assert_deterministic(row, "ort_sqnr_db")
    assert max(fx_deltas) < ACCEPTANCE_DELTA_DB
    assert max(ort_deltas) < ACCEPTANCE_DELTA_DB
    _record(
        _bench_record_sink,
        row="int8_static_qdq/int4_column_outlier_vit",
        seed=SEED_INT4_VIT_WEIGHTS,
        finding=True,
        finding_reason="LayerNorm-conjugation route: INT8 activation-grid rebasing cost exceeds the weight-outlier relief",
        base=row["runs"][0]["base"],
        rot=row["runs"][0]["rot"],
        fx_delta_db=fx_deltas,
        ort_delta_db=ort_deltas,
        acceptance_db=ACCEPTANCE_DELTA_DB,
        verdict="acceptance-failed",
    )


def test_outlier_light_control_gate_refuses_and_pipeline_is_unchanged(rows, _bench_record_sink) -> None:
    """CONTROL: without planted outliers the insertion gate refuses by name.

    Two observations are pinned: the gate's own refusal (measured gain at or
    below the 3 dB threshold -> the named skip, zero inserted pairs) and the
    pipeline consequence (no rotation event, no FWHT operator, and a
    bit-identical output — the SQNR delta is exactly zero, recorded, and
    deliberately NOT held to the 6 dB acceptance).
    """
    refusal = rows["light_gate_refusal"]
    assert refusal["components"] == []
    assert ("norm", "fwht_gain_below_threshold") in refusal["skips"]
    assert refusal["fwht_modules"] == 0

    row = rows["int8_light_control"]
    for run in row["runs"]:
        assert run["base"]["rotation_events"] == 0
        assert run["rot"]["rotation_events"] == 0  # the refused component emits no rotation event
        assert run["rot"]["fwht_modules"] == 0
    fx_deltas = _deltas(row, "fx_sqnr_db")
    for delta in fx_deltas:
        assert delta == pytest.approx(0.0, abs=1e-6), (
            f"outlier-light control drifted without insertion: delta {delta} dB "
            "(the refused arm must leave the pipeline output unchanged)"
        )
    _record(
        _bench_record_sink,
        row="int8_static_qdq/outlier_light_control",
        seed=SEED_LIGHT_WEIGHTS,
        finding=False,
        gate_refusal=refusal["skips"],
        base=row["runs"][0]["base"],
        rot=row["runs"][0]["rot"],
        fx_delta_db=fx_deltas,
        verdict="gate-refused-no-insertion",
    )


def test_int4_groupwise_planner_assigns_on_outlier_fixtures(rows, _bench_record_sink) -> None:
    """RESOLVED (MKT-234): the production planner assigns INT4_GROUPWISE on the outlier fixtures.

    Root cause of the former fp32-only pins: the generic ORT CPU profile did
    not declare ``INT4_GROUPWISE``, so ``SimplificationConfig``'s profile
    intersection silently pruned the explicit INT4-only candidate request
    and the knapsack never evaluated the scheme (the earlier recording of
    this gate misattributed the refusal to the distortion budget). With the
    scheme declared on the generic profile -- still an explicit opt-in in
    the default candidates pending MKT-235 -- the planner assigns INT4 in
    both rotation arms on both corpus fixtures under the unchanged floors
    (exact maps and SQNR floors are pinned in
    ``tests/test_int4_plannability.py``). The INT8 contrast is kept: the
    planner assigns quantized schemes on the same fixtures either way.
    """
    for name_key, int8_row_key in (
        ("int4_planner_refusal_rotation_outlier_vit", "int8_rotation_outlier_vit"),
        ("int4_planner_refusal_rotation_fwht_nonlinear", "int8_rotation_fwht_nonlinear"),
    ):
        refusal = rows[name_key]
        for arm in ("base", "rot"):
            assert refusal[arm].get("int4_groupwise", 0) > 0, (
                f"[{name_key} :: {arm}] planner assigned {refusal[arm]} — "
                "INT4_GROUPWISE is unplannable again on this fixture"
            )
        contrast = rows[int8_row_key]["runs"][0]["base"]["scheme_multiset"]
        assert contrast.get("int8_static_qdq", 0) > 0, f"[{name_key}] planner assigned nothing quantized"
        _record(
            _bench_record_sink,
            row=f"int4_groupwise/planner/{name_key}",
            finding=False,
            finding_reason=(
                "MKT-234: generic profile now declares INT4_GROUPWISE (explicit opt-in); "
                "the former fp32-only assignment was candidate pruning, not the distortion budget"
            ),
            scheme_multiset=refusal,
            verdict="scheme-plannable",
        )


def test_finding_int4_groupwise_forced_deltas_below_6db_on_corpus_fixtures(
    rows, _bench_record_sink
) -> None:
    """FINDING: scheme-forced INT4_GROUPWISE deltas on the corpus fixtures are negative.

    With the production INT4 quantizer applied to every eligible Linear in
    BOTH arms (arm-symmetric, a-priori policy), conjugation makes end-to-end
    INT4 SQNR WORSE on ``rotation_outlier_vit`` and worse on
    ``rotation_fwht_nonlinear`` even with the FWHT insertion gate approving:
    spreading a concentrated weight outlier conserves its energy and coarsens
    the per-group scale of every previously clean conjugated projection.
    """
    outlier_vit = rows["int4_rotation_outlier_vit"]
    fwht_nonlinear = rows["int4_rotation_fwht_nonlinear"]
    for run in outlier_vit["runs"]:
        assert run["base"]["skips"] == []
        assert run["rot"]["skips"] == []
        assert run["base"]["quantized_projections"] == run["rot"]["quantized_projections"] > 0
    for run in fwht_nonlinear["runs"]:
        assert run["base"]["skips"] == []  # the baseline arm makes no rotation attempt
        assert run["rot"]["skips"] == []
        assert run["rot"]["fwht_modules"] == 6  # gate-approved insertion measured on the calibration batches
        assert run["base"]["quantized_projections"] == run["rot"]["quantized_projections"] > 0
    # and the no-insertion refusal that forces the gate on for this fixture's rotation arm:
    no_insertion = rows["fwht_nonlinear_no_insertion_refusal"]
    assert no_insertion["components"] == []
    assert ("norm", "unsupported_stream_source") in no_insertion["skips"]
    assert no_insertion["fwht_modules"] == 0
    outlier_deltas = _deltas(outlier_vit, "fx_sqnr_db")
    fwht_deltas = _deltas(fwht_nonlinear, "fx_sqnr_db")
    _assert_deterministic(outlier_vit, "fx_sqnr_db")
    _assert_deterministic(fwht_nonlinear, "fx_sqnr_db")
    assert max(outlier_deltas) < ACCEPTANCE_DELTA_DB
    assert max(fwht_deltas) < ACCEPTANCE_DELTA_DB
    # Stronger pin: both corpus INT4 deltas are measured NEGATIVE and deterministic.
    assert max(outlier_deltas) < 0.0, (
        f"finding stale on rotation_outlier_vit (INT4_GROUPWISE, scheme-forced): "
        f"deltas {outlier_deltas} dB no longer negative — re-measure the finding"
    )
    assert max(fwht_deltas) < 0.0, (
        f"finding stale on rotation_fwht_nonlinear (INT4_GROUPWISE, scheme-forced): "
        f"deltas {fwht_deltas} dB no longer negative — re-measure the finding"
    )
    # The same pins on the executed ORT artifacts (MKT-235 made INT4 export
    # executable): measured -1.992 dB (outlier_vit) and -4.344 dB
    # (fwht_nonlinear), identical to the FX deltas at three decimals.
    outlier_ort_deltas = _deltas(outlier_vit, "ort_sqnr_db")
    fwht_ort_deltas = _deltas(fwht_nonlinear, "ort_sqnr_db")
    _assert_deterministic(outlier_vit, "ort_sqnr_db")
    _assert_deterministic(fwht_nonlinear, "ort_sqnr_db")
    assert max(outlier_ort_deltas) < ACCEPTANCE_DELTA_DB
    assert max(fwht_ort_deltas) < ACCEPTANCE_DELTA_DB
    assert max(outlier_ort_deltas) < 0.0, (
        f"finding stale on rotation_outlier_vit (INT4_GROUPWISE, executed artifact): "
        f"deltas {outlier_ort_deltas} dB no longer negative — re-measure the finding"
    )
    assert max(fwht_ort_deltas) < 0.0, (
        f"finding stale on rotation_fwht_nonlinear (INT4_GROUPWISE, executed artifact): "
        f"deltas {fwht_ort_deltas} dB no longer negative — re-measure the finding"
    )
    # MKT-235 regression probe: INT4 export + ORT execution must succeed.
    probe = rows["int4_ort_export_probe"]
    assert probe["ticket"] == "MKT-235"
    assert probe["export_ok"] is True and probe["exception"] is None, (
        f"MKT-235 regressed: INT4 ORT export failed again — recorded probe: {probe!r}"
    )
    assert probe["onnx_checker_passed"] is True, probe
    _record(
        _bench_record_sink,
        row="int4_groupwise/forced/rotation_outlier_vit",
        seed=SEED_OUTLIER_VIT,
        finding=True,
        finding_reason="conjugation spreads the weight outlier's energy into every clean conjugated projection's INT4 group scale",
        int4_ort_export_probe=probe,
        runs=outlier_vit["runs"],
        fx_delta_db=outlier_deltas,
        ort_delta_db=outlier_ort_deltas,
        acceptance_db=ACCEPTANCE_DELTA_DB,
        verdict="acceptance-failed",
    )
    _record(
        _bench_record_sink,
        row="int4_groupwise/forced/rotation_fwht_nonlinear",
        seed=SEED_FWHT_NONLINEAR,
        finding=True,
        finding_reason="same weight-energy-conservation mechanism, with gate-approved FWHT insertion",
        int4_ort_export_probe=probe,
        runs=fwht_nonlinear["runs"],
        fx_delta_db=fwht_deltas,
        ort_delta_db=fwht_ort_deltas,
        acceptance_db=ACCEPTANCE_DELTA_DB,
        verdict="acceptance-failed",
    )


def test_int4_groupwise_forced_delta_on_int4_column_outlier_vit_is_measured_and_recorded(
    rows, _bench_record_sink
) -> None:
    """The purpose-built column-outlier fixture: the closest INT4 attempt, pinned as a finding.

    On the wide column-outlier fixture the selective W4A16 policy (stream
    projections + final head INT4, embedding FP32 — fixed a-priori for both
    arms; ``INT4_STREAM_PROJECTIONS`` includes ``head``) measures a POSITIVE
    delta: the conjugated outlier layer's group scale improves enough to beat
    the collateral spreading on this shape. Both bounds are pinned as a
    finding gate on the FX graph and on the executed ORT artifact alike:
    the delta must stay positive (the prose above) and below the 6 dB
    acceptance (measured +4.538 dB on both paths — SQNR 12.174 -> 16.712 dB,
    a 1.462 dB margin with bit-identical repeated runs, deterministic well
    inside the 0.5 dB band).
    """

    row = rows["int4_int4_column_outlier_vit"]
    for run in row["runs"]:
        assert run["base"]["skips"] == []
        assert run["rot"]["skips"] == []
        expected = 2 * (len(INT4_STREAM_PROJECTIONS) - 1) + 1  # per-block projections x2 + the head once
        assert run["base"]["quantized_projections"] == run["rot"]["quantized_projections"] == expected
    fx_deltas = _deltas(row, "fx_sqnr_db")
    _assert_deterministic(row, "fx_sqnr_db")
    assert max(fx_deltas) < ACCEPTANCE_DELTA_DB, (
        f"finding stale on int4_column_outlier_vit (INT4_GROUPWISE, scheme-forced): "
        f"deltas {fx_deltas} dB now meet the {ACCEPTANCE_DELTA_DB} dB acceptance — "
        "re-open MKT-301 slice 3 with the new numbers"
    )
    assert min(fx_deltas) > 0.0, (
        f"finding stale on int4_column_outlier_vit (INT4_GROUPWISE, scheme-forced): "
        f"deltas {fx_deltas} dB no longer positive — the positive-delta finding prose is stale"
    )
    # The same bounds on the executed ORT artifact (measured +4.538 dB,
    # identical to the FX delta at three decimals).
    ort_deltas = _deltas(row, "ort_sqnr_db")
    _assert_deterministic(row, "ort_sqnr_db")
    assert max(ort_deltas) < ACCEPTANCE_DELTA_DB, (
        f"finding stale on int4_column_outlier_vit (INT4_GROUPWISE, executed artifact): "
        f"deltas {ort_deltas} dB now meet the {ACCEPTANCE_DELTA_DB} dB acceptance — "
        "re-open MKT-301 slice 3 with the new numbers"
    )
    assert min(ort_deltas) > 0.0, (
        f"finding stale on int4_column_outlier_vit (INT4_GROUPWISE, executed artifact): "
        f"deltas {ort_deltas} dB no longer positive — the positive-delta finding prose is stale"
    )
    # MKT-235 regression probe: INT4 export + ORT execution must succeed.
    probe = rows["int4_ort_export_probe"]
    assert probe["ticket"] == "MKT-235"
    assert probe["export_ok"] is True and probe["exception"] is None, (
        f"MKT-235 regressed: INT4 ORT export failed again — recorded probe: {probe!r}"
    )
    assert probe["onnx_checker_passed"] is True, probe
    _record(
        _bench_record_sink,
        row="int4_groupwise/forced/int4_column_outlier_vit",
        seed=SEED_INT4_VIT_WEIGHTS,
        finding=True,
        finding_reason=(
            "positive delta from the conjugated outlier layer's group-scale relief, but below the "
            "6 dB acceptance; policy fixed a-priori (stream projections + final head INT4, "
            "embedding FP32 — INT4_STREAM_PROJECTIONS includes 'head')"
        ),
        int4_ort_export_probe=probe,
        quantized_projections=row["runs"][0]["base"]["quantized_projections"],
        runs=row["runs"],
        fx_delta_db=fx_deltas,
        ort_delta_db=ort_deltas,
        acceptance_db=ACCEPTANCE_DELTA_DB,
        verdict="acceptance-failed",
    )
