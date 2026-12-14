#!/usr/bin/env python3
"""Verify current production graphs against the checked-in goldens (MKT-1400).

Recomputes the pinned cells' bundle signatures on CPU through the exact
production path the capture used (``capture_model_goldens.run_cells``)
and diffs them against ``tests/goldens/models/<model>.json``. Exit 0
only when every pinned cell reproduces the golden structure exactly;
on the first divergence the exit code is 1 and the report names the
cell, the graph/section, and the first differing node, tensor, or
initializer. Standard library plus markat/torch imports only (the same
production stack as the capture); no GPU is used or required.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import capture_model_goldens as capture
import graph_signature


def load_golden(path: Path) -> dict[str, Any]:
    """Load and shape-check a golden file, failing loudly on any surprise."""
    golden = json.loads(path.read_text(encoding="utf-8"))
    if golden.get("format") != capture.GOLDEN_FORMAT:
        raise ValueError(
            f"{path}: unexpected golden format {golden.get('format')!r} "
            f"(expected {capture.GOLDEN_FORMAT!r})"
        )
    cells = golden.get("cells")
    if not isinstance(cells, dict) or not cells:
        raise ValueError(f"{path}: golden records no cells")
    pinned = golden.get("pinned_cells") or sorted(cells)
    missing = [label for label in pinned if label not in cells]
    if missing:
        raise ValueError(f"{path}: pinned cell(s) {missing} have no golden signature")
    return golden


def compare_cells(
    expected_cells: dict[str, Any],
    actual_cells: dict[str, Any],
    labels: list[str],
) -> list[str]:
    """First-divergence lines for *labels* (pure; no production run)."""
    lines: list[str] = []
    for label in labels:
        expected = expected_cells.get(label)
        actual = actual_cells.get(label)
        if expected is None:
            lines.append(f"cell {label}: missing from golden")
            continue
        # A golden whose stored aggregate disagrees with its own stored
        # structure is internally inconsistent (tampered or hand-edited).
        stored_sha = expected.get("sha256")
        body = {key: value for key, value in expected.items() if key != "sha256"}
        recomputed = graph_signature.sha256_hex(
            graph_signature.canonical_json(body).encode()
        )
        if stored_sha is not None and stored_sha != recomputed:
            lines.append(
                f"cell {label}: golden sha256 is inconsistent with the stored "
                f"signature (stored {stored_sha[:16]}... recomputed {recomputed[:16]}...)"
            )
            continue
        if actual is None:
            lines.append(f"cell {label}: produced no bundle during verification")
            continue
        if actual == expected:
            continue
        lines.extend(graph_signature.diff_bundle(label, expected, actual))
        if not lines:
            lines.append(f"cell {label}: bundle differs (no section-level diff found)")
    return lines


def verify(
    model: str,
    golden_path: Path,
    out_root: Path,
    *,
    threads: int = capture.DEFAULT_THREADS,
    num_steps: int = capture.DEFAULT_NUM_STEPS,
    labels: list[str] | None = None,
) -> list[str]:
    """Recompute the pinned cells and return divergence lines ([] = pass)."""
    golden = load_golden(golden_path)
    pinned = list(labels) if labels is not None else list(golden["pinned_cells"])
    capture.configure_determinism(threads)
    cells = capture.select_cells(pinned)
    actual, _timings = capture.run_cells(model, cells, out_root, num_steps=num_steps)
    lines = compare_cells(golden["cells"], actual, pinned)
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify model golden-graph pins (MKT-1400).")
    parser.add_argument("--model", default=None, help="HF model id (default: the golden's)")
    parser.add_argument("--golden", default=None, help="golden JSON path (default: convention)")
    parser.add_argument("--cells", default=None, help="comma-separated cells (default: pinned)")
    parser.add_argument("--out-dir", default=capture.DEFAULT_OUT_DIR, help="scratch export directory")
    parser.add_argument("--threads", type=int, default=capture.DEFAULT_THREADS)
    parser.add_argument("--num-steps", type=int, default=capture.DEFAULT_NUM_STEPS)
    args = parser.parse_args(argv)
    golden_path = Path(args.golden) if args.golden else None
    try:
        if golden_path is None:
            if args.model is None:
                parser.error("--model is required when --golden is not given")
            golden_path = capture.golden_path_for_model(args.model)
        golden = load_golden(golden_path)
        model = args.model or golden.get("model")
        if not model:
            raise ValueError(f"{golden_path}: golden records no model id")
        labels = None
        if args.cells:
            labels = [part.strip() for part in args.cells.split(",") if part.strip()]
        lines = verify(
            model,
            golden_path,
            Path(args.out_dir),
            threads=args.threads,
            num_steps=args.num_steps,
            labels=labels,
        )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"FAIL: golden verification could not run: {exc}", flush=True)
        return 1
    if lines:
        print("FAIL: produced graphs diverge from the golden pin:", flush=True)
        for line in lines:
            print(line, flush=True)
        print(
            "FAIL: if this graph change is intentional, recapture with "
            "scripts/capture_model_goldens.py, explain the golden diff in the "
            "PR, and attach a fresh GPU proof (docs/gpu-proof.md).",
            flush=True,
        )
        return 1
    checked = labels or golden["pinned_cells"]
    print(f"OK: golden verified for {model}: cells {checked} reproduce the pin exactly", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
