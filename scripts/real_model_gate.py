#!/usr/bin/env python
"""MKT-1369: hard real-model CI gate.

Runs a real pretrained policy (default ``lerobot/smolvla_base``, selected with
``--model``) through markat's DEFAULT pipeline --
``hoist_loop_invariant_conditioning`` + ``export_hoisted_bundle`` with the
``tensorrt_thor`` profile -- once per quantization matrix cell, and fails the
process if ANY cell fails. Semantics replicate the #259 evaluation harness
(``compile_pretrained.py`` / ``bench_v4.py``): FP16-cast joint step, example
inputs built from the policy's own observation spec (``prepare_images`` /
``prepare_state`` + tokenizer prompt, seed 7), ``varying_inputs=(0, 1)``,
``num_steps=10``, ``convention="noise_at_one"``.

The quantization matrix is enumerated PROGRAMMATICALLY from
``TargetBackendProfile.tensorrt_thor().allowed_schemes``: a no-quant baseline
cell plus one cell per admitted scheme, in profile order. There is no
hardcoded scheme list here. Each cell uses the default
``SimplificationConfig`` for the Thor profile with only that cell's scheme
forced (``candidate_schemes=[scheme]`` after construction, because an explicit
target profile replaces the candidate list in ``__post_init__``); every other
default -- algebraic/e-graph, structural, robotics, planner thresholds -- is
untouched. No phase is ever disabled as a fallback.

Per cell the gate asserts: the cell completes with no exception; both exported
ONNX graphs pass ``onnx.checker``; ORT-vs-torch rollout fidelity SQNR reaches
the config's own default floor (``QuantizationConfig().min_sqnr_db``, read at
runtime, never a looser local number); the structural census is pristine on
the items verified fixed during the #259 evaluation (step-graph ``ScatterND``
count is 0, RoPE slice-writes eliminated; horizontal -- i.e. structural --
fusion events fire, > 0; fusion is NOT e-graph evidence); and the algebraic
e-graph demonstrably does work beyond the trivial baseline (see the INTERIM
floor note on ``egraph_census`` -- final floors are pinned by the post-#316
measurement slice, not invented here). Verification uses
``export_hoisted_bundle``'s
default provider resolution for the Thor profile (CUDA EP preferred when the
runtime provides it, then CPU); the providers actually used are recorded per
cell. Skipped verification (no fidelity metrics) is a cell failure, never a
pass. Latency is recorded per cell only; nothing is asserted on wall time.

A failing cell records its traceback and the matrix continues; the process
exits 1 if any cell fails. ``--strict`` is accepted so the invocation is
explicit -- the gate has no lax mode.

There is no automatic CI execution of this gate (MKT-1396): contributors run
it manually on their own GPU machines and attach evidence to their PR.
``--proof-out PATH`` additionally writes a deterministic proof text (see
``format_proof``) after the matrix run; the proof contract is parsed by
``scripts/parse_gpu_proof.py`` in CI. Proof writing never changes gate
assertions or the exit code, and no proof is written on the early-return
paths (matrix enumeration or checkpoint load failure), which exit 1 with
their traceback exactly as before.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import onnx
import torch
import torch.nn as nn

import markat
from markat.backends.profiles import TargetBackendProfile
from markat.config import QuantizationConfig, QuantScheme, SimplificationConfig

PROMPT = "Pick up the cube and place it in the basket."
SEED = 7
DEFAULT_MODEL = "lerobot/smolvla_base"
# Pinned checkpoint revision (snapshot present in the local HF cache during
# the #259 evaluation); bump deliberately, never chase a moving main. The pin
# applies only to the default model -- other CLI-selected checkpoints resolve
# at their own HEAD.
CHECKPOINT_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"


def revision_for_model(model_id: str) -> str | None:
    """Pinned revision for the default checkpoint; None (unpinned) otherwise."""
    return CHECKPOINT_REVISION if model_id == DEFAULT_MODEL else None


class JointStep(nn.Module):
    """Single-step velocity model ``v_theta(x_t, t, scene)`` (tensor-signature adapter).

    Mirrors the #259 harness adapter: same computation lerobot performs in
    ``VLAFlowMatching.forward`` up to the velocity, exposing list/camera and
    cache inputs as plain tensors. The returned velocity is cast to the
    ``noisy_actions`` dtype (host contract for reduced-precision trunks).
    """

    def __init__(self, flow: nn.Module) -> None:
        super().__init__()
        self.flow = flow

    def forward(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        image: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        flow = self.flow
        batch = image.shape[0]
        if image.ndim == 5:
            images = [image[:, i] for i in range(image.shape[1])]
        else:
            images = [image]
        img_masks = [torch.ones(batch, dtype=torch.bool, device=image.device) for _ in images]
        prefix_embs, prefix_pad, prefix_att = flow.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        suffix_embs, suffix_pad, suffix_att = flow.embed_suffix(noisy_actions, timestep)
        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        (_, suffix_out), _ = flow.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
        )
        suffix_out = suffix_out[:, -flow.config.chunk_size :].float()
        velocity = flow.action_out_proj(suffix_out)
        return velocity.to(dtype=noisy_actions.dtype)


def cast_flow_fp16(flow: nn.Module) -> nn.Module:
    """Cast the trunk to FP16 (everything except ``action_out_proj``)."""
    flow.vlm_with_expert.half()
    flow.state_proj.half()
    flow.action_in_proj.half()
    flow.action_time_mlp_in.half()
    flow.action_time_mlp_out.half()
    return flow


@dataclass(frozen=True)
class MatrixCell:
    """One cell of the quantization matrix; ``scheme=None`` is the no-quant baseline."""

    scheme: QuantScheme | None

    @property
    def label(self) -> str:
        return "baseline_noquant" if self.scheme is None else self.scheme.value

    @property
    def quantization_enabled(self) -> bool:
        return self.scheme is not None


def enumerate_matrix(
    profile: TargetBackendProfile | None = None,
) -> list[MatrixCell]:
    """Enumerate [no-quant baseline, *profile.allowed_schemes] cells, failing loudly if empty."""
    profile = profile if profile is not None else TargetBackendProfile.tensorrt_thor()
    schemes = list(profile.allowed_schemes)
    if not schemes:
        raise ValueError(
            "quantization matrix is empty: target profile admits no schemes "
            f"(profile={profile.name!r}); refusing to run a gate with no cells"
        )
    if len(set(schemes)) != len(schemes):
        raise ValueError(f"target profile {profile.name!r} lists duplicate schemes: {schemes}")
    cells = [MatrixCell(None)] + [MatrixCell(scheme) for scheme in schemes]
    if [cell.scheme for cell in cells[1:]] != schemes:
        raise RuntimeError("enumerated matrix does not equal the profile scheme list exactly")
    return cells


def default_sqnr_floor_db() -> float:
    """The config's own default SQNR floor, read from config code at runtime."""
    return float(QuantizationConfig().min_sqnr_db)


def build_cell_config(cell: MatrixCell, profile: TargetBackendProfile) -> SimplificationConfig:
    """Default Thor config for one cell, with only the cell's quantization changed."""
    if not cell.quantization_enabled:
        return SimplificationConfig(
            target_backend=profile,
            quantization=QuantizationConfig(enabled=False),
        )
    config = SimplificationConfig(target_backend=profile)
    # An explicit target copies its full allowed list into candidate_schemes in
    # __post_init__; force this cell's single scheme. Everything else stays default.
    config.quantization.candidate_schemes = [cell.scheme]
    return config


def fusion_event_count(hoist_report: Any) -> int:
    """Count STRUCTURAL horizontal-fusion events (scene + step reports).

    This counts ``horizontal_fusion`` structural rewrites. It is evidence that
    structural fusion fired on the real graph; it is NOT algebraic/e-graph
    evidence (see ``egraph_census``).
    """
    total = 0
    for report in (hoist_report.scene_encoder_report, hoist_report.denoise_step_report):
        for event in report.rewrites or []:
            names = f"{getattr(event, 'phase', '')} {getattr(event, 'rule_name', '')}".lower()
            if "fusion" in names:
                total += 1
    return total


# INTERIM e-graph floor (MKT-1369 fix round 1). The #259/#316 record shows
# the e-graph firing only 3 trivial events on this graph -- that is the
# documented trivial baseline. Until the post-#316 measurement slice pins
# final floors from measured runs, each cell must exceed that baseline in
# every dimension: > 3 extraction events, > 3 triggered rules in total, and
# a strictly positive summed node delta. A no-op extraction cannot game
# this: pass_runner emits no event at all when no rule triggered, and an
# identity extraction has nodes_before == nodes_after (zero delta), so
# splitting trivial renames across many extractions still fails on delta.
INTERIM_MIN_EGRAPH_EXTRACTIONS = 3
INTERIM_MIN_EGRAPH_TRIGGERED = 3

_EXTRACTION_RE = re.compile(
    r"Equality saturation applied (\d+) rule\(s\) \((.*)\), reducing subgraph cost"
)


def parse_triggered_rules(description: str) -> tuple[int, list[str]] | None:
    """Parse (total, [rules]) from an extraction event description, or None."""
    match = _EXTRACTION_RE.search(description or "")
    if match is None:
        return None
    total = int(match.group(1))
    body = match.group(2).strip()
    rules = [part.strip() for part in body.split(",")] if body else []
    return total, [rule for rule in rules if rule]


def egraph_census(hoist_report: Any) -> dict[str, Any]:
    """Algebraic e-graph work census from scene + step simplify reports.

    Counts every ``phase="algebraic_egraph"`` event, then aggregates the
    pass_runner extraction events (identifiable by their ``Equality
    saturation applied N rule(s) (...)`` description, which carries the full
    triggered-rule list and per-extraction ``nodes_before``/``nodes_after``):
    extraction count, summed triggered-rule total, distinct rules, and
    ``sum(nodes_before - nodes_after)`` over extraction events only.
    Block-template events repeat whole-graph before/after counts per group,
    so including them in the sum would double-count; they contribute to the
    total event count but not to the extraction aggregates.
    """
    total_events = 0
    extractions = 0
    triggered_total = 0
    distinct: set[str] = set()
    node_delta = 0
    for report in (hoist_report.scene_encoder_report, hoist_report.denoise_step_report):
        for event in report.rewrites or []:
            if getattr(event, "phase", "") != "algebraic_egraph":
                continue
            total_events += 1
            parsed = parse_triggered_rules(getattr(event, "description", "") or "")
            if parsed is None:
                continue
            extractions += 1
            total, rules = parsed
            triggered_total += total
            distinct.update(rules)
            node_delta += int(getattr(event, "nodes_before", 0)) - int(
                getattr(event, "nodes_after", 0)
            )
    return {
        "events": total_events,
        "extractions": extractions,
        "triggered_total": triggered_total,
        "distinct_rules": sorted(distinct),
        "distinct_rule_count": len(distinct),
        "node_delta": node_delta,
    }


def current_egraph_engine() -> str:
    """Engine that will run in this process, mirroring the bridge's selection."""
    from markat.egraph._rs_bridge import requested_engine, rust_extension_available

    if requested_engine() == "python":
        return "python"
    return "rust" if rust_extension_available() else "python"


def egraph_parity_record(
    census: dict[str, Any], engine: str, is_baseline: bool
) -> dict[str, Any]:
    """Both-engines parity record for the baseline cell (values filled by the
    post-#316 measurement slice; today only the running engine's census is
    present, the other engine stays None -- never fabricated)."""
    record: dict[str, Any] = {
        "is_baseline_cell": bool(is_baseline),
        "rust": census if engine == "rust" else None,
        "python": census if engine == "python" else None,
        "status": "awaiting post-#316 measurement slice (both engines)",
    }
    return record


def census_onnx_proto(proto: onnx.ModelProto) -> dict[str, int]:
    """Main-graph op census for one exported ONNX graph."""
    counts = Counter(node.op_type for node in proto.graph.node)
    return {
        "nodes": int(sum(counts.values())),
        "scatternd": int(counts.get("ScatterND", 0)),
    }


def evaluate_cell(label: str, raw: dict[str, Any] | None, floor_db: float) -> dict[str, Any]:
    """Decide pass/fail for one cell from its raw measurements (pure; no I/O)."""
    result: dict[str, Any] = {
        "cell": label,
        "passed": False,
        "reasons": [],
        "sqnr_db": None,
        "floor_db": floor_db,
        "checker_ok": None,
        "checker_error": None,
        "step_scatternd": None,
        "scene_scatternd": None,
        "fusion_events": None,
        "egraph_events": None,
        "egraph_extractions": None,
        "egraph_triggered_total": None,
        "egraph_distinct_rules": None,
        "egraph_node_delta": None,
        "egraph_parity": None,
        "ep": [],
        "ort_skip_reason": None,
        "exception": None,
        "latency_ms": None,
    }
    if raw is None:
        result["reasons"].append("cell raised an exception (see exception field)")
        return result
    for key in (
        "sqnr_db",
        "checker_ok",
        "checker_error",
        "step_scatternd",
        "scene_scatternd",
        "fusion_events",
        "egraph_events",
        "egraph_extractions",
        "egraph_triggered_total",
        "egraph_distinct_rules",
        "egraph_node_delta",
        "egraph_parity",
        "ep",
        "ort_skip_reason",
        "exception",
        "latency_ms",
    ):
        if key in raw:
            result[key] = raw[key]

    reasons: list[str] = []
    if result["exception"]:
        reasons.append(f"exception: {str(result['exception']).splitlines()[0] if str(result['exception']).strip() else result['exception']}")
    if result["checker_ok"] is False:
        reasons.append(f"ONNX checker failed: {result['checker_error']}")
    elif result["checker_ok"] is None:
        reasons.append("ONNX checker did not run")
    sqnr = result["sqnr_db"]
    if sqnr is None:
        reasons.append(
            "ORT rollout fidelity unavailable (verification did not produce SQNR); "
            f"skip_reason={result['ort_skip_reason']!r} ep={result['ep']}"
        )
    elif not (float(sqnr) >= floor_db):
        reasons.append(f"SQNR {float(sqnr):.3f} dB below floor {floor_db:.3f} dB")
    scatternd = result["step_scatternd"]
    if scatternd is None:
        reasons.append("step-graph census unavailable (ScatterND count missing)")
    elif int(scatternd) != 0:
        reasons.append(f"step ONNX ScatterND count {int(scatternd)} != 0")
    fusion = result["fusion_events"]
    if fusion is None:
        reasons.append("structural horizontal-fusion census unavailable")
    elif int(fusion) <= 0:
        reasons.append(
            "structural horizontal-fusion rewrite events == 0 (expected > 0; "
            "structural evidence only, not e-graph evidence)"
        )
    # INTERIM e-graph floor: exceed the documented trivial-3 baseline in
    # every dimension (see INTERIM_* note). Final floors are pinned by the
    # post-#316 measurement slice; nothing here invents them.
    extractions = result["egraph_extractions"]
    triggered = result["egraph_triggered_total"]
    node_delta = result["egraph_node_delta"]
    if extractions is None or triggered is None or node_delta is None:
        reasons.append("algebraic e-graph census unavailable")
    else:
        if int(extractions) <= INTERIM_MIN_EGRAPH_EXTRACTIONS:
            reasons.append(
                f"algebraic e-graph extractions {int(extractions)} <= interim floor "
                f"(must exceed trivial-3 baseline {INTERIM_MIN_EGRAPH_EXTRACTIONS})"
            )
        if int(triggered) <= INTERIM_MIN_EGRAPH_TRIGGERED:
            reasons.append(
                f"algebraic e-graph triggered-rule total {int(triggered)} <= interim "
                f"floor (must exceed trivial-3 baseline {INTERIM_MIN_EGRAPH_TRIGGERED})"
            )
        if int(node_delta) <= 0:
            reasons.append(
                f"algebraic e-graph summed node delta {int(node_delta)} <= 0 "
                "(interim floor: extraction must actually shrink the graph; "
                "no-op extractions have zero delta and cannot pass)"
            )
    result["reasons"] = reasons
    result["passed"] = not reasons
    return result


def run_matrix(
    cells: Sequence[MatrixCell],
    cell_runner: Callable[[MatrixCell], dict[str, Any]],
    floor_db: float | None = None,
    on_cell: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run every cell, recording tracebacks for failures and continuing.

    Raises ``ValueError`` on an empty matrix: a gate with no cells must fail
    loudly, never pass vacuously.
    """
    if not cells:
        raise ValueError("empty quantization matrix: refusing to pass a gate with no cells")
    floor = default_sqnr_floor_db() if floor_db is None else float(floor_db)
    results: list[dict[str, Any]] = []
    for cell in cells:
        started = time.perf_counter()
        try:
            raw = cell_runner(cell)
        except Exception:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            tb_text = traceback.format_exc()
            result = evaluate_cell(cell.label, None, floor)
            result["exception"] = tb_text
            result["latency_ms"] = elapsed_ms
            result["reasons"] = [f"exception: {tb_text.strip().splitlines()[-1]}"]
        else:
            result = evaluate_cell(cell.label, raw, floor)
        results.append(result)
        if on_cell is not None:
            on_cell(result)
    return results


def aggregate_exit_code(results: Sequence[dict[str, Any]]) -> int:
    """Process exit code: 1 if no cells ran or any cell failed, else 0."""
    if not results:
        return 1
    return 0 if all(bool(r.get("passed")) for r in results) else 1


def format_table(results: Sequence[dict[str, Any]]) -> str:
    """Human-readable per-cell summary table."""
    lines = [
        f"{'cell':<24} {'result':<8} {'SQNR dB':>10} {'floor':>8} {'ScatterND':>10} {'fusion':>7} {'egraph ex/trig/delta':>22}  EP / reasons",
        "-" * 140,
    ]
    for r in results:
        sqnr = "n/a" if r.get("sqnr_db") is None else f"{float(r['sqnr_db']):.2f}"
        scatter = "n/a" if r.get("step_scatternd") is None else str(r["step_scatternd"])
        fusion = "n/a" if r.get("fusion_events") is None else str(r["fusion_events"])
        if r.get("egraph_extractions") is None:
            egraph = "n/a"
        else:
            egraph = (
                f"{r['egraph_extractions']}/{r['egraph_triggered_total']}"
                f"/{r['egraph_node_delta']}"
            )
        detail = ",".join(r.get("ep") or []) or (r.get("ort_skip_reason") or "")
        reasons = " | ".join(r.get("reasons") or [])
        lines.append(
            f"{r['cell']:<24} {'PASS' if r.get('passed') else 'FAIL':<8} {sqnr:>10} "
            f"{float(r.get('floor_db') or 0.0):>8.2f} {scatter:>10} {fusion:>7} {egraph:>22}  {detail}"
            + (f" :: {reasons}" if reasons else "")
        )
    passed = sum(1 for r in results if r.get("passed"))
    lines.append(f"cells passed: {passed}/{len(results)}")
    return "\n".join(lines)


PROOF_MAGIC = "markat-gpu-proof/v1"


def _fmt_db(value: Any) -> str:
    """Fixed two-decimal dB rendering; ``n/a`` when the measurement is absent."""
    return "n/a" if value is None else f"{float(value):.2f}"


def _fmt_count(value: Any) -> str:
    """Integer rendering; ``n/a`` when the count is absent."""
    return "n/a" if value is None else str(int(value))


def format_proof(
    results: Sequence[dict[str, Any]],
    exit_code: int,
    *,
    git_sha: str,
    model: str,
    checkpoint_revision: str | None,
    profile: str,
    device: str,
    gpu_name: str,
    compute_capability: str | None,
    python_version: str,
    torch_version: str,
    onnxruntime_version: str,
    sqnr_floor_db: float,
) -> str:
    """Deterministic proof text for one completed matrix run (MKT-1396).

    This text is the contract ``scripts/parse_gpu_proof.py`` validates in
    CI: a fixed ``markat-gpu-proof/v1`` magic line, fixed-order header
    fields, one line per cell in matrix enumeration order, then the
    ``cells passed: X/Y`` and ``exit_code=N`` summary lines. Field order,
    labels and two-decimal rendering are canonical so two runs of the same
    commit produce byte-identical proofs that maintainers can diff.
    """
    lines = [
        PROOF_MAGIC,
        f"git_sha: {git_sha}",
        f"model: {model}",
        f"checkpoint_revision: {checkpoint_revision if checkpoint_revision is not None else 'unpinned'}",
        f"profile: {profile}",
        f"device: {device}",
        f"gpu_name: {gpu_name}",
        f"compute_capability: {compute_capability if compute_capability is not None else 'n/a'}",
        f"python_version: {python_version}",
        f"torch_version: {torch_version}",
        f"onnxruntime_version: {onnxruntime_version}",
        f"sqnr_floor_db: {float(sqnr_floor_db):.2f}",
    ]
    passed = 0
    for result in results:
        passed += 1 if result.get("passed") else 0
        lines.append(
            f"cell: {result.get('cell')} "
            f"result: {'PASS' if result.get('passed') else 'FAIL'} "
            f"sqnr_db={_fmt_db(result.get('sqnr_db'))} "
            f"floor_db={_fmt_db(result.get('floor_db'))} "
            f"scatternd_step={_fmt_count(result.get('step_scatternd'))} "
            f"scatternd_scene={_fmt_count(result.get('scene_scatternd'))} "
            f"fusion_events={_fmt_count(result.get('fusion_events'))} "
            f"egraph_extractions={_fmt_count(result.get('egraph_extractions'))} "
            f"egraph_triggered_total={_fmt_count(result.get('egraph_triggered_total'))} "
            f"egraph_node_delta={_fmt_count(result.get('egraph_node_delta'))}"
        )
    lines.append(f"cells passed: {passed}/{len(results)}")
    lines.append(f"exit_code={int(exit_code)}")
    return "\n".join(lines) + "\n"


def _git_sha_from(git_stdout: str | None, env_value: str | None) -> str:
    """Proof SHA: ``git rev-parse HEAD`` output, else ``MARKAT_GIT_SHA``, else unknown."""
    if git_stdout is not None and git_stdout.strip():
        return git_stdout.strip()
    if env_value is not None and env_value.strip():
        return env_value.strip()
    return "unknown"


def _probe_git_sha() -> str:
    """Resolve the proof SHA from the checkout, falling back to the env override."""
    git_stdout: str | None = None
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        completed = None
    if completed is not None and completed.returncode == 0:
        git_stdout = completed.stdout
    return _git_sha_from(git_stdout, os.environ.get("MARKAT_GIT_SHA"))


def _proof_device_info(device: str) -> tuple[str, str, str | None]:
    """(device label, GPU name, compute capability) for the proof header."""
    if device != "cuda":
        return "CPU", "n/a", None
    try:
        capability = torch.cuda.get_device_capability(0)
        return "CUDA", torch.cuda.get_device_name(0), f"{capability[0]}.{capability[1]}"
    except Exception:
        return "CUDA", "unknown", "unknown"


def _onnxruntime_proof_version() -> str:
    """ONNX Runtime version for the proof header, or ``unavailable`` if unimportable."""
    try:
        import onnxruntime as ort

        return str(ort.__version__)
    except Exception:
        return "unavailable"


def write_proof(
    path: Path,
    results: Sequence[dict[str, Any]],
    exit_code: int,
    *,
    model: str,
    profile_name: str,
    sqnr_floor_db: float,
    device: str,
) -> bool:
    """Write ``format_proof`` output to *path*; False (with a warning) on failure.

    Proof writing is evidence production, never a gate cell: a failure to
    write the proof file is reported on stderr but never changes the gate
    exit code computed from the matrix results.
    """
    device_label, gpu_name, capability = _proof_device_info(device)
    text = format_proof(
        results,
        exit_code,
        git_sha=_probe_git_sha(),
        model=model,
        checkpoint_revision=revision_for_model(model),
        profile=profile_name,
        device=device_label,
        gpu_name=gpu_name,
        compute_capability=capability,
        python_version=platform.python_version(),
        torch_version=str(torch.__version__),
        onnxruntime_version=_onnxruntime_proof_version(),
        sqnr_floor_db=sqnr_floor_db,
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"real_model_gate: WARNING: could not write GPU proof to {path}: {exc}", flush=True)
        return False
    print(f"real_model_gate: wrote GPU proof to {path}", flush=True)
    return True


def _load_policy_inputs(model_id: str, device: str) -> dict[str, Any]:
    """Load the pretrained policy and build harness examples from its observation spec."""
    from huggingface_hub import snapshot_download
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    revision = revision_for_model(model_id)
    snapshot_download(model_id, revision=revision)
    policy = SmolVLAPolicy.from_pretrained(model_id, revision=revision)
    flow = policy.model.to(device).eval()
    cfg = flow.config

    gen = torch.Generator().manual_seed(SEED)
    batch = {"observation.state": (torch.randn(1, 6, generator=gen) * 0.5).to(device)}
    for key in [k for k in cfg.input_features if "images" in k]:
        shape = cfg.input_features[key].shape
        batch[key] = torch.rand(1, *shape, generator=gen).to(device)
    with torch.no_grad():
        images, _img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)

    tokenizer = flow.vlm_with_expert.processor.tokenizer
    ids = tokenizer.encode(PROMPT)[: cfg.tokenizer_max_length]
    lang = torch.zeros(1, cfg.tokenizer_max_length, dtype=torch.long)
    lang[0, : len(ids)] = torch.tensor(ids)
    lang_masks = torch.zeros(1, cfg.tokenizer_max_length, dtype=torch.bool)
    lang_masks[0, : len(ids)] = True
    lang, lang_masks = lang.to(device), lang_masks.to(device)
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=gen).to(device)

    cast_flow_fp16(flow)
    image_stack = torch.stack(images, dim=1).half()
    state16 = state.half()
    examples = (
        noise.half(),
        torch.full((1,), 0.5, device=device),
        image_stack,
        lang,
        lang_masks,
        state16,
    )
    return {
        "joint": JointStep(flow).eval(),
        "examples": examples,
        "scene_inputs": [image_stack, lang, lang_masks, state16],
        "init_action": noise.half(),
        "num_params": int(sum(p.numel() for p in flow.parameters())),
    }


def _check_and_census(path: Path) -> tuple[bool, str | None, dict[str, int]]:
    proto = onnx.load(str(path))
    census = census_onnx_proto(proto)
    try:
        onnx.checker.check_model(proto)
    except Exception as exc:  # checker verdict is a measurement, recorded verbatim
        return False, f"{type(exc).__name__}: {exc}", census
    return True, None, census


def run_real_cell(
    cell: MatrixCell,
    ctx: dict[str, Any],
    profile: TargetBackendProfile,
    out_root: Path,
    num_steps: int,
) -> dict[str, Any]:
    """Hoist + export + verify one matrix cell on the real checkpoint; return raw measurements."""
    started = time.perf_counter()
    config = build_cell_config(cell, profile)
    with torch.no_grad():
        rollout, hoist_report = markat.hoist_loop_invariant_conditioning(
            ctx["joint"],
            example_step_inputs=ctx["examples"],
            varying_inputs=(0, 1),
            num_steps=num_steps,
            config=config,
            convention="noise_at_one",
        )
        bundle = markat.export_hoisted_bundle(
            rollout,
            init_action=ctx["init_action"],
            invariant_scene_inputs=ctx["scene_inputs"],
            output_dir=str(out_root / cell.label),
            target_backend=profile,
            verify_ort_rollout=True,
            convention="noise_at_one",
        )
    scene_ok, scene_err, scene_census = _check_and_census(Path(bundle.scene_onnx_path))
    step_ok, step_err, step_census = _check_and_census(Path(bundle.step_onnx_path))
    checker_ok = bool(scene_ok and step_ok)
    fidelity = bundle.ort_rollout_fidelity
    egraph = egraph_census(hoist_report)
    is_baseline = cell.scheme is None
    return {
        "sqnr_db": float(fidelity.sqnr_db) if fidelity is not None else None,
        "checker_ok": checker_ok,
        "checker_error": None if checker_ok else (scene_err or step_err),
        "step_scatternd": step_census["scatternd"],
        "scene_scatternd": scene_census["scatternd"],
        "fusion_events": fusion_event_count(hoist_report),
        "egraph_events": egraph["events"],
        "egraph_extractions": egraph["extractions"],
        "egraph_triggered_total": egraph["triggered_total"],
        "egraph_distinct_rules": egraph["distinct_rules"],
        "egraph_node_delta": egraph["node_delta"],
        "egraph_parity": (
            egraph_parity_record(egraph, current_egraph_engine(), True)
            if is_baseline
            else None
        ),
        "ep": list(bundle.ort_rollout_providers or ()),
        "ort_skip_reason": bundle.ort_rollout_skip_reason,
        "exception": None,
        "latency_ms": (time.perf_counter() - started) * 1000.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MKT-1369 hard real-model CI gate.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF model id (CLI-selected)")
    parser.add_argument("--out-dir", default="artifacts/real_model_gate")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 if any cell fails (always the behavior; no lax mode exists)",
    )
    parser.add_argument(
        "--proof-out",
        default=None,
        help=(
            "after the matrix run, write the deterministic GPU proof text "
            "accepted by scripts/parse_gpu_proof.py to this path "
            "(evidence only; never changes the exit code)"
        ),
    )
    args = parser.parse_args(argv)

    profile = TargetBackendProfile.tensorrt_thor()
    try:
        cells = enumerate_matrix(profile)
    except ValueError as exc:
        print(f"FAIL: {exc}", flush=True)
        return 1
    floor = default_sqnr_floor_db()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"real_model_gate: model={args.model} device={device} profile={profile.name}", flush=True)
    print(f"real_model_gate: markat={markat.__file__}", flush=True)
    print(f"real_model_gate: sqnr_floor_db={floor}", flush=True)
    print(f"real_model_gate: matrix={[c.label for c in cells]}", flush=True)
    try:
        import onnxruntime as ort

        print(f"real_model_gate: ort_available_providers={ort.get_available_providers()}", flush=True)
    except Exception as exc:
        print(f"real_model_gate: ort probe failed: {type(exc).__name__}: {exc}", flush=True)

    try:
        ctx = _load_policy_inputs(args.model, device)
    except Exception:
        print("FAIL: loading the real checkpoint / building harness inputs failed:", flush=True)
        traceback.print_exc()
        return 1
    print(f"real_model_gate: loaded params={ctx['num_params']}", flush=True)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    def emit(result: dict[str, Any]) -> None:
        print(json.dumps(result, default=str), flush=True)

    results = run_matrix(
        cells,
        lambda cell: run_real_cell(cell, ctx, profile, out_root, args.num_steps),
        floor_db=floor,
        on_cell=emit,
    )
    print(format_table(results), flush=True)
    exit_code = aggregate_exit_code(results)
    if args.proof_out:
        write_proof(
            Path(args.proof_out),
            results,
            exit_code,
            model=args.model,
            profile_name=profile.name,
            sqnr_floor_db=floor,
            device=device,
        )
    summary = {
        "model": args.model,
        "profile": profile.name,
        "device": device,
        "sqnr_floor_db": floor,
        "matrix": [c.label for c in cells],
        "passed": sum(1 for r in results if r.get("passed")),
        "failed": sum(1 for r in results if not r.get("passed")),
        "exit_code": exit_code,
        "cells": results,
    }
    (out_root / "gate_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(f"real_model_gate: exit_code={exit_code}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
