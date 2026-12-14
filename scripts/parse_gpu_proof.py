#!/usr/bin/env python3
"""Strict validator for the manual GPU-gate proof (MKT-1396).

Reads a proof produced by ``scripts/real_model_gate.py --proof-out`` --
from a file argument, from stdin, or (with ``--pr-body``) from the fenced
block under a ``## GPU Proof`` heading in a PR body -- and exits 0 only if
every check passes. Every failure is loud and named.

Standard library only, deliberately: CI runs this script from a checkout
of the PR *base* ref (see docs/gpu-proof.md), so it must verify a proof
before any PR-head code runs and without the torch/markat stack installed.
For the same reason the thresholds below are a documented mirror of the
gate's own constants (``INTERIM_MIN_EGRAPH_EXTRACTIONS`` /
``INTERIM_MIN_EGRAPH_TRIGGERED`` in ``real_model_gate.py``, the emitted
profile name ``TargetBackendProfile.tensorrt_thor().name``, the SQNR
floor ``QuantizationConfig().min_sqnr_db`` read live by the gate's
``default_sqnr_floor_db``, and the ScatterND-zero structural census)
rather than an import of the gate module; importing the gate would drag
torch and markat into the pre-checkout trust boundary. If the gate's
interim floors, profile name, or default SQNR floor ever change, change
the mirrors here in the same PR (tests pin both mirrors against the
live profile/config values so a rename fails loudly in tests).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

PROOF_MAGIC = "markat-gpu-proof/v1"
# Mirror of TargetBackendProfile.tensorrt_thor().name
# (src/markat/backends/profiles.py): the gate emits profile.name verbatim
# (scripts/real_model_gate.py write_proof call), so generated proofs are
# the contract and this parser mirrors the emitted string -- it must
# never be the shorter factory name "tensorrt_thor".
EXPECTED_PROFILE = "tensorrt_thor_sm100"
# Mirror of QuantizationConfig().min_sqnr_db (src/markat/config.py),
# read live by real_model_gate.default_sqnr_floor_db(): the gate always
# evaluates and emits this default floor, so a proof header claiming any
# other floor (in particular a lowered one, even with cell floors edited
# to match and a matching SHA) is not a legitimately generated proof.
EXPECTED_SQNR_FLOOR_DB = 26.0
# Mirror of real_model_gate.INTERIM_MIN_EGRAPH_EXTRACTIONS / _TRIGGERED:
# a cell must exceed the trivial-3 e-graph baseline in every dimension.
INTERIM_MIN_EGRAPH_EXTRACTIONS = 3
INTERIM_MIN_EGRAPH_TRIGGERED = 3

REQUIRED_HEADER_FIELDS = (
    "git_sha",
    "model",
    "checkpoint_revision",
    "profile",
    "device",
    "gpu_name",
    "compute_capability",
    "python_version",
    "torch_version",
    "onnxruntime_version",
    "sqnr_floor_db",
)

SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
COMPUTE_CAPABILITY_RE = re.compile(r"^\d+\.\d+$")
CELL_RE = re.compile(
    r"^cell: (?P<cell>\S+) result: (?P<result>PASS|FAIL) "
    r"sqnr_db=(?P<sqnr_db>\S+) floor_db=(?P<floor_db>\S+) "
    r"scatternd_step=(?P<scatternd_step>\S+) scatternd_scene=(?P<scatternd_scene>\S+) "
    r"fusion_events=(?P<fusion_events>\S+) "
    r"egraph_extractions=(?P<egraph_extractions>\S+) "
    r"egraph_triggered_total=(?P<egraph_triggered_total>\S+) "
    r"egraph_node_delta=(?P<egraph_node_delta>\S+)$"
)
SUMMARY_RE = re.compile(r"^cells passed: (?P<passed>\d+)/(?P<total>\d+)$")
EXIT_CODE_RE = re.compile(r"^exit_code=(?P<exit_code>-?\d+)$")

GENERATION_HINT = (
    "generate a proof on a GPU machine with "
    "`python scripts/real_model_gate.py --model lerobot/smolvla_base --strict "
    "--proof-out proof.txt` (re-run it after any further commit: the proof is "
    "bound to the committed git SHA) and paste the full contents of proof.txt "
    "under a `## GPU Proof` heading in a fenced ```text block in the PR body"
)


class ProofError(ValueError):
    """GPU proof is missing, malformed, or fails a validation rule (named)."""


@dataclass(frozen=True)
class CellProof:
    """One parsed per-cell proof line."""

    cell: str
    result: str
    sqnr_db: float | None
    floor_db: float | None
    scatternd_step: int | None
    scatternd_scene: int | None
    fusion_events: int | None
    egraph_extractions: int | None
    egraph_triggered_total: int | None
    egraph_node_delta: int | None


@dataclass(frozen=True)
class Proof:
    """A fully validated GPU proof."""

    git_sha: str
    model: str
    checkpoint_revision: str
    profile: str
    device: str
    gpu_name: str
    compute_capability: str
    python_version: str
    torch_version: str
    onnxruntime_version: str
    sqnr_floor_db: float
    cells: tuple[CellProof, ...]
    cells_passed: int
    exit_code: int


def extract_proof_block(body: str) -> str:
    """Return the fenced proof block under the ``## GPU Proof`` heading.

    Supports a bare ```` ``` ```` fence or a ```` ```text ```` fence. Raises
    ``ProofError`` with generation instructions when the heading, the
    fence, or its closing fence is missing.
    """
    lines = body.splitlines()
    heading = next(
        (index for index, line in enumerate(lines) if line.strip() == "## GPU Proof"),
        None,
    )
    if heading is None:
        raise ProofError(
            "missing '## GPU Proof' section in PR body; " + GENERATION_HINT
        )
    index = heading + 1
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith("## "):
            break
        if stripped.startswith("```"):
            language = stripped[3:].strip()
            if language not in ("", "text"):
                raise ProofError(
                    f"unsupported GPU proof fence language {language!r} "
                    "(expected a bare fence or ```text); " + GENERATION_HINT
                )
            collected: list[str] = []
            index += 1
            while index < len(lines) and lines[index].strip() != "```":
                collected.append(lines[index])
                index += 1
            if index >= len(lines):
                raise ProofError(
                    "unterminated fenced GPU proof block after '## GPU Proof' "
                    "heading (missing closing fence); " + GENERATION_HINT
                )
            text = "\n".join(collected).strip()
            if not text:
                raise ProofError(
                    "empty GPU proof block after '## GPU Proof' heading; "
                    + GENERATION_HINT
                )
            return text + "\n"
        index += 1
    raise ProofError(
        "missing fenced GPU proof block after '## GPU Proof' heading; "
        + GENERATION_HINT
    )


def _parse_db(token: str, cell: str, field: str) -> float | None:
    if token == "n/a":
        return None
    try:
        value = float(token)
    except ValueError:
        raise ProofError(
            f"malformed GPU proof: cell {cell} field {field}={token!r} "
            "is neither a number nor n/a"
        ) from None
    if not math.isfinite(value):
        raise ProofError(
            f"malformed GPU proof: cell {cell} field {field}={token!r} "
            "is not a finite number"
        )
    return value


def _parse_count(token: str, cell: str, field: str) -> int | None:
    if token == "n/a":
        return None
    try:
        return int(token)
    except ValueError:
        raise ProofError(
            f"malformed GPU proof: cell {cell} field {field}={token!r} "
            "is neither an integer nor n/a"
        ) from None


def parse_proof(text: str, *, expected_sha: str | None = None) -> Proof:
    """Strictly parse and validate proof *text*.

    Structural problems (bad magic, missing/duplicate/unknown header
    fields, malformed or truncated cell/summary lines) raise immediately.
    Semantic rule failures (SHA binding, FAIL cells, SQNR/ScatterND/
    e-graph floors, summary and exit-code consistency) are collected and
    reported together, each with its named reason.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ProofError(
            "malformed GPU proof: empty proof text "
            "(missing 'markat-gpu-proof/v1' header)"
        )
    if lines[0] != PROOF_MAGIC:
        raise ProofError(
            f"malformed GPU proof: bad magic header {lines[0]!r} "
            f"(expected {PROOF_MAGIC!r})"
        )

    header: dict[str, str] = {}
    index = 1
    while index < len(lines) and not lines[index].startswith("cell:"):
        line = lines[index]
        if line.startswith("cells passed:") or line.startswith("exit_code="):
            raise ProofError(
                "malformed GPU proof: truncated proof "
                f"(summary line {line!r} before any cell lines)"
            )
        key, separator, value = line.partition(":")
        if not separator or not value.strip():
            raise ProofError(f"malformed GPU proof: bad header line {line!r}")
        key = key.strip()
        if key not in REQUIRED_HEADER_FIELDS:
            raise ProofError(f"malformed GPU proof: unknown header field {key!r}")
        if key in header:
            raise ProofError(f"malformed GPU proof: duplicate header field {key!r}")
        header[key] = value.strip()
        index += 1
    for field in REQUIRED_HEADER_FIELDS:
        if field not in header:
            raise ProofError(
                f"malformed GPU proof: missing header field {field!r}"
            )

    cells: list[CellProof] = []
    while index < len(lines) and lines[index].startswith("cell:"):
        match = CELL_RE.match(lines[index])
        if match is None:
            raise ProofError(
                f"malformed GPU proof: bad cell line {lines[index]!r}"
            )
        cell = match.group("cell")
        cells.append(
            CellProof(
                cell=cell,
                result=match.group("result"),
                sqnr_db=_parse_db(match.group("sqnr_db"), cell, "sqnr_db"),
                floor_db=_parse_db(match.group("floor_db"), cell, "floor_db"),
                scatternd_step=_parse_count(
                    match.group("scatternd_step"), cell, "scatternd_step"
                ),
                scatternd_scene=_parse_count(
                    match.group("scatternd_scene"), cell, "scatternd_scene"
                ),
                fusion_events=_parse_count(
                    match.group("fusion_events"), cell, "fusion_events"
                ),
                egraph_extractions=_parse_count(
                    match.group("egraph_extractions"), cell, "egraph_extractions"
                ),
                egraph_triggered_total=_parse_count(
                    match.group("egraph_triggered_total"),
                    cell,
                    "egraph_triggered_total",
                ),
                egraph_node_delta=_parse_count(
                    match.group("egraph_node_delta"), cell, "egraph_node_delta"
                ),
            )
        )
        index += 1
    if not cells:
        raise ProofError(
            "malformed GPU proof: no cell lines "
            "(truncated proof: missing per-cell results)"
        )
    names = [cell.cell for cell in cells]
    if len(set(names)) != len(names):
        raise ProofError("malformed GPU proof: duplicate cell line")

    if index >= len(lines):
        raise ProofError(
            "malformed GPU proof: truncated proof "
            "(missing 'cells passed: X/Y' summary)"
        )
    summary = SUMMARY_RE.match(lines[index])
    if summary is None:
        raise ProofError(
            f"malformed GPU proof: bad summary line {lines[index]!r} "
            "(expected 'cells passed: X/Y')"
        )
    cells_passed = int(summary.group("passed"))
    cells_total = int(summary.group("total"))
    index += 1
    if index >= len(lines):
        raise ProofError(
            "malformed GPU proof: truncated proof (missing 'exit_code=N')"
        )
    exit_match = EXIT_CODE_RE.match(lines[index])
    if exit_match is None:
        raise ProofError(
            f"malformed GPU proof: bad exit line {lines[index]!r} "
            "(expected 'exit_code=N')"
        )
    exit_code = int(exit_match.group("exit_code"))
    index += 1
    if index != len(lines):
        raise ProofError(
            "malformed GPU proof: trailing content after 'exit_code=N' line"
        )

    errors: list[str] = []

    git_sha = header["git_sha"]
    if expected_sha is not None and not SHA_RE.match(expected_sha):
        errors.append(f"malformed expected SHA {expected_sha!r}")
    if not SHA_RE.match(git_sha):
        errors.append(
            f"malformed git_sha {git_sha!r} "
            "(proof is not bound to a 40-hex commit SHA)"
        )
    elif expected_sha is not None and git_sha.lower() != expected_sha.lower():
        errors.append(
            f"git_sha mismatch: proof is bound to {git_sha} but the PR head "
            f"is {expected_sha} (stale proof; regenerate it at the head commit)"
        )

    if header["profile"] != EXPECTED_PROFILE:
        errors.append(
            f"unexpected profile {header['profile']!r} "
            f"(expected {EXPECTED_PROFILE!r})"
        )

    try:
        parsed_floor = float(header["sqnr_floor_db"])
    except ValueError:
        parsed_floor = None
    if parsed_floor is None or not math.isfinite(parsed_floor):
        header_floor = None
        errors.append(
            f"malformed header sqnr_floor_db {header['sqnr_floor_db']!r} "
            "(expected a finite number)"
        )
    else:
        header_floor = parsed_floor
        if header_floor != EXPECTED_SQNR_FLOOR_DB:
            errors.append(
                f"unexpected sqnr_floor_db {header_floor:.2f} "
                f"(expected {EXPECTED_SQNR_FLOOR_DB:.2f})"
            )

    device = header["device"]
    if device not in ("CUDA", "CPU"):
        errors.append(f"malformed device {device!r} (expected CUDA or CPU)")
    elif device == "CUDA":
        if header["gpu_name"] in ("", "n/a", "unknown"):
            errors.append("missing GPU name in CUDA proof header")
        if not COMPUTE_CAPABILITY_RE.match(header["compute_capability"]):
            errors.append(
                "malformed compute_capability "
                f"{header['compute_capability']!r} in CUDA proof header"
            )
    elif header["gpu_name"] != "n/a" or header["compute_capability"] != "n/a":
        errors.append(
            "inconsistent CPU proof header "
            "(gpu_name and compute_capability must both be n/a)"
        )

    for cell in cells:
        if cell.result == "FAIL":
            errors.append(f"cell {cell.cell}: FAIL")
        if cell.sqnr_db is None:
            errors.append(f"cell {cell.cell}: sqnr_db unavailable (n/a)")
        elif cell.floor_db is None:
            errors.append(f"cell {cell.cell}: floor_db unavailable (n/a)")
        else:
            if cell.sqnr_db < cell.floor_db:
                errors.append(
                    f"cell {cell.cell}: sqnr_db {cell.sqnr_db:.2f} "
                    f"below floor {cell.floor_db:.2f}"
                )
            if header_floor is not None and cell.floor_db != header_floor:
                errors.append(
                    f"cell {cell.cell}: floor_db {cell.floor_db:.2f} != "
                    f"header sqnr_floor_db {header_floor:.2f}"
                )
        if cell.scatternd_step is None:
            errors.append(f"cell {cell.cell}: scatternd_step unavailable (n/a)")
        elif cell.scatternd_step != 0:
            errors.append(
                f"cell {cell.cell}: scatternd_step != 0 ({cell.scatternd_step})"
            )
        if cell.scatternd_scene is None:
            errors.append(f"cell {cell.cell}: scatternd_scene unavailable (n/a)")
        if cell.fusion_events is None:
            errors.append(f"cell {cell.cell}: fusion_events unavailable (n/a)")
        elif cell.fusion_events <= 0:
            errors.append(
                f"cell {cell.cell}: fusion_events <= 0 ({cell.fusion_events})"
            )
        if cell.egraph_extractions is None:
            errors.append(
                f"cell {cell.cell}: egraph_extractions unavailable (n/a)"
            )
        elif cell.egraph_extractions <= INTERIM_MIN_EGRAPH_EXTRACTIONS:
            errors.append(
                f"cell {cell.cell}: egraph_extractions "
                f"{cell.egraph_extractions} <= {INTERIM_MIN_EGRAPH_EXTRACTIONS} "
                "(interim trivial-baseline floor)"
            )
        if cell.egraph_triggered_total is None:
            errors.append(
                f"cell {cell.cell}: egraph_triggered_total unavailable (n/a)"
            )
        elif cell.egraph_triggered_total <= INTERIM_MIN_EGRAPH_TRIGGERED:
            errors.append(
                f"cell {cell.cell}: egraph_triggered_total "
                f"{cell.egraph_triggered_total} <= {INTERIM_MIN_EGRAPH_TRIGGERED} "
                "(interim trivial-baseline floor)"
            )
        if cell.egraph_node_delta is None:
            errors.append(f"cell {cell.cell}: egraph_node_delta unavailable (n/a)")
        elif cell.egraph_node_delta <= 0:
            errors.append(
                f"cell {cell.cell}: egraph_node_delta "
                f"{cell.egraph_node_delta} <= 0 (interim trivial-baseline floor)"
            )

    pass_count = sum(1 for cell in cells if cell.result == "PASS")
    if cells_total != len(cells):
        errors.append(
            f"summary mismatch: cells passed total {cells_total} "
            f"!= {len(cells)} cell lines"
        )
    if cells_passed != pass_count:
        errors.append(
            f"summary mismatch: cells passed {cells_passed} "
            f"!= {pass_count} PASS cells"
        )
    if cells_passed != cells_total:
        errors.append(
            f"cells passed {cells_passed}/{cells_total}: not all cells passed"
        )
    if exit_code != 0:
        errors.append(f"exit_code={exit_code} != 0")

    if errors:
        raise ProofError("; ".join(errors))

    return Proof(
        git_sha=git_sha,
        model=header["model"],
        checkpoint_revision=header["checkpoint_revision"],
        profile=header["profile"],
        device=device,
        gpu_name=header["gpu_name"],
        compute_capability=header["compute_capability"],
        python_version=header["python_version"],
        torch_version=header["torch_version"],
        onnxruntime_version=header["onnxruntime_version"],
        sqnr_floor_db=float(header["sqnr_floor_db"]),
        cells=tuple(cells),
        cells_passed=cells_passed,
        exit_code=exit_code,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a manual GPU-gate proof (MKT-1396)."
    )
    parser.add_argument(
        "proof_file",
        nargs="?",
        default=None,
        help="proof text file (omit or use '-' to read stdin)",
    )
    parser.add_argument(
        "--pr-body",
        default=None,
        help="read a PR body file and validate the fenced block under "
        "'## GPU Proof' instead of a raw proof file",
    )
    parser.add_argument(
        "--expected-sha",
        default=None,
        help="require the proof git_sha to equal this commit SHA",
    )
    args = parser.parse_args(argv)
    if args.pr_body is not None and args.proof_file is not None:
        parser.error("--pr-body and a proof file cannot be combined")

    try:
        if args.pr_body is not None:
            body = Path(args.pr_body).read_text(encoding="utf-8")
            text = extract_proof_block(body)
        elif args.proof_file is not None and args.proof_file != "-":
            text = Path(args.proof_file).read_text(encoding="utf-8")
        else:
            text = sys.stdin.read()
        proof = parse_proof(text, expected_sha=args.expected_sha)
    except ProofError as exc:
        print(f"FAIL: GPU proof invalid: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"FAIL: GPU proof invalid: cannot read proof input: {exc}", file=sys.stderr)
        return 1
    print(
        f"OK: GPU proof valid: {proof.cells_passed}/{len(proof.cells)} cells "
        f"passed, git_sha={proof.git_sha}, exit_code=0"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
