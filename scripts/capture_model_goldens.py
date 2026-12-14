#!/usr/bin/env python3
"""Capture CPU golden-graph signatures for a real model (MKT-1400).

Runs the SAME production path as the GPU gate -- ``hoist_loop_invariant_
conditioning`` + ``export_hoisted_bundle`` with the ``tensorrt_thor``
profile, per quantization cell enumerated by
``real_model_gate.enumerate_matrix`` -- on CPU, and pins the produced
graph structure (see ``scripts/graph_signature.py`` for the canonical
signature contract) into ``tests/goldens/models/<model>.json``.

CPU capture pins CPU production: the exported graphs are computed
without any GPU, and end-to-end executed fidelity is NOT part of the
golden. At golden-update time the existing GPU proof
(``scripts/real_model_gate.py --proof-out`` under ``## GPU Proof``)
covers executed fidelity; the CPU pin covers production structure on
every later PR, cheaply, on GitHub-hosted runners. Execution metrics
(SQNR, latency, providers) never enter the signature, so ORT rollout
verification is disabled during capture (``verify_ort_rollout=False``);
it runs after the artifacts are written in the exporter and cannot
change the produced graphs.

Determinism: torch threads are fixed (``--threads``, default 4) so
parallel-reduction partitioning cannot vary with host core count, and
the global RNGs are seeded before the matrix runs. The example inputs
come from the gate's own seed-7 generator. The checkpoint revision is
the gate's pin for the default model (``revision_for_model``).
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import onnx
import torch

import graph_signature
import markat
from markat.backends.profiles import TargetBackendProfile

# Importing the gate module reuses its matrix enumeration, per-cell
# config builder, checkpoint loader, and revision pin verbatim -- the
# capture is the gate's production path, not a reimplementation of it.
import real_model_gate as gate

GOLDEN_FORMAT = "markat-model-golden/v1"
# Pinned subset: the unquantized baseline cell only. Measured on this
# host (torch CPU, 4 threads): baseline production is ~266 s, while the
# planner-driven cells are far slower on CPU -- fp32 took ~1862 s and
# produced a bundle byte-identical to baseline, and fp8 took ~8832 s --
# so no second cell can be recomputed inside the 30-minute CI verify
# budget. Full-matrix captures still record every captured cell in the
# golden; CI verification recomputes only the pinned cells. (The fp8
# signature is stored in the SmolVLA golden as a recorded, unpinned
# cell: its scales/zero-points remain covered by the GPU proof at
# golden-update time, not by CPU recompute.)
DEFAULT_PINNED_CELLS = ("baseline_noquant",)
DEFAULT_THREADS = 4
DEFAULT_NUM_STEPS = 10
DEFAULT_OUT_DIR = "artifacts/model_goldens"


def configure_determinism(threads: int) -> None:
    """Fixed thread count + seeded RNGs: capture/verify reproducibility."""
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    torch.set_num_threads(threads)
    torch.manual_seed(gate.SEED)
    random.seed(gate.SEED)


def golden_path_for_model(model: str, root: Path = ROOT) -> Path:
    """``tests/goldens/models/<model-short-name>.json`` for a model id."""
    short = model.rstrip("/").rsplit("/", 1)[-1]
    if not short:
        raise ValueError(f"cannot derive a golden filename from model id {model!r}")
    return root / "tests" / "goldens" / "models" / f"{short}.json"


def select_cells(labels: list[str] | None) -> list[gate.MatrixCell]:
    """Resolve ``--cells`` labels against the gate's programmatic matrix."""
    cells = gate.enumerate_matrix()
    if labels is None:
        wanted = set(DEFAULT_PINNED_CELLS)
    else:
        wanted = set(labels)
    selected = [cell for cell in cells if cell.label in wanted]
    unknown = wanted - {cell.label for cell in cells}
    if unknown:
        raise ValueError(
            f"unknown cell label(s) {sorted(unknown)}; matrix is {[c.label for c in cells]}"
        )
    if not selected:
        raise ValueError("no cells selected for capture")
    return selected


def produce_cell_bundle(
    cell: gate.MatrixCell,
    ctx: dict[str, Any],
    profile: TargetBackendProfile,
    out_root: Path,
    num_steps: int = DEFAULT_NUM_STEPS,
    keep_artifacts: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Hoist + export one cell on CPU; return (bundle signature, timings_s)."""
    cell_dir = out_root / cell.label
    timings: dict[str, float] = {}
    config = gate.build_cell_config(cell, profile)
    print(f"capture: cell={cell.label} hoist starting", flush=True)
    started = time.perf_counter()
    with torch.no_grad():
        rollout, _hoist_report = markat.hoist_loop_invariant_conditioning(
            ctx["joint"],
            example_step_inputs=ctx["examples"],
            varying_inputs=(0, 1),
            num_steps=num_steps,
            config=config,
            convention="noise_at_one",
        )
        timings["hoist_s"] = time.perf_counter() - started
        markat.export_hoisted_bundle(
            rollout,
            init_action=ctx["init_action"],
            invariant_scene_inputs=ctx["scene_inputs"],
            output_dir=str(cell_dir),
            target_backend=profile,
            verify_ort_rollout=False,
            convention="noise_at_one",
        )
    timings["export_s"] = time.perf_counter() - started - timings["hoist_s"]
    hash_started = time.perf_counter()
    bundle = graph_signature.bundle_from_files(cell_dir)
    timings["hash_s"] = time.perf_counter() - hash_started
    timings["total_s"] = time.perf_counter() - started
    if not keep_artifacts:
        shutil.rmtree(cell_dir, ignore_errors=True)
    return bundle, timings


def run_cells(
    model: str,
    cells: list[gate.MatrixCell],
    out_root: Path,
    *,
    num_steps: int = DEFAULT_NUM_STEPS,
    keep_artifacts: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the checkpoint once (CPU) and produce every selected cell."""
    profile = TargetBackendProfile.tensorrt_thor()
    load_started = time.perf_counter()
    ctx = gate._load_policy_inputs(model, "cpu")
    load_s = time.perf_counter() - load_started
    bundles: dict[str, Any] = {}
    timings: dict[str, Any] = {"load_s": load_s}
    for cell in cells:
        bundle, cell_timings = produce_cell_bundle(
            cell, ctx, profile, out_root, num_steps, keep_artifacts
        )
        bundles[cell.label] = bundle
        timings[cell.label] = cell_timings
        scene_nodes = len(bundle["scene"]["nodes"])
        step_nodes = len(bundle["step"]["nodes"])
        print(
            f"capture: cell={cell.label} scene_nodes={scene_nodes} "
            f"step_nodes={step_nodes} total_s={cell_timings['total_s']:.1f} "
            f"sha256={bundle['sha256'][:16]}",
            flush=True,
        )
    return bundles, timings


def _ort_version() -> str:
    try:
        import onnxruntime as ort

        return str(ort.__version__)
    except Exception:
        return "unavailable"


def capture(
    model: str,
    labels: list[str] | None,
    out_path: Path,
    out_root: Path,
    *,
    threads: int = DEFAULT_THREADS,
    num_steps: int = DEFAULT_NUM_STEPS,
    keep_artifacts: bool = False,
    pin_cells: list[str] | None = None,
) -> dict[str, Any]:
    """Capture the selected cells, merge into the golden file, and return it."""
    configure_determinism(threads)
    cells = select_cells(labels)
    bundles, timings = run_cells(
        model, cells, out_root, num_steps=num_steps, keep_artifacts=keep_artifacts
    )
    golden: dict[str, Any] = {
        "format": GOLDEN_FORMAT,
        "model": model,
        "profile": TargetBackendProfile.tensorrt_thor().name,
        "pinned_cells": [],
        "provenance": {},
        "cells": {},
    }
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("format") != GOLDEN_FORMAT or existing.get("model") != model:
            raise ValueError(
                f"{out_path} holds a {existing.get('format')!r} golden for "
                f"{existing.get('model')!r}, refusing to merge a capture for {model!r}"
            )
        golden["cells"] = dict(existing.get("cells") or {})
        golden["provenance"] = dict(existing.get("provenance") or {})
        golden["pinned_cells"] = list(existing.get("pinned_cells") or [])
    golden["cells"].update(bundles)
    cell_timings = dict(golden["provenance"].get("cell_timings_s") or {})
    cell_timings.update({label: timings[label] for label in bundles})
    golden["provenance"] = {
        "git_sha": gate._probe_git_sha(),
        "checkpoint_revision": gate.revision_for_model(model),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "onnx_version": str(onnx.__version__),
        "onnxruntime_version": _ort_version(),
        "markat_version": markat.__version__,
        "capture_device": "cpu",
        "torch_threads": threads,
        "num_steps": num_steps,
        "seed": gate.SEED,
        "load_s": timings["load_s"],
        "cell_timings_s": cell_timings,
    }
    if pin_cells is not None:
        missing = [label for label in pin_cells if label not in golden["cells"]]
        if missing:
            raise ValueError(f"cannot pin cell(s) {missing} that are not captured")
        golden["pinned_cells"] = list(pin_cells)
    else:
        pinned = [label for label in DEFAULT_PINNED_CELLS if label in golden["cells"]]
        if not pinned:
            pinned = sorted(golden["cells"])
        golden["pinned_cells"] = pinned
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(golden, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    return golden


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture model golden-graph signatures (MKT-1400).")
    parser.add_argument("--model", default=gate.DEFAULT_MODEL, help="HF model id")
    parser.add_argument(
        "--cells",
        default=None,
        help="comma-separated cell labels, 'all', or omitted for the pinned subset",
    )
    parser.add_argument("--golden", default=None, help="golden JSON path (default: convention)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="scratch export directory")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--num-steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--keep-artifacts", action="store_true", help="keep exported ONNX files")
    parser.add_argument(
        "--pin-cells",
        default=None,
        help="comma-separated cells to pin for CI verification (default: baseline only)",
    )
    args = parser.parse_args(argv)
    if args.cells == "all":
        labels = None
        # 'all' means every matrix cell; select_cells(None) is the pinned
        # subset, so expand explicitly here.
        labels = [cell.label for cell in gate.enumerate_matrix()]
    elif args.cells:
        labels = [part.strip() for part in args.cells.split(",") if part.strip()]
    else:
        labels = None
    pin_cells = None
    if args.pin_cells:
        pin_cells = [part.strip() for part in args.pin_cells.split(",") if part.strip()]
    out_path = Path(args.golden) if args.golden else golden_path_for_model(args.model)
    try:
        golden = capture(
            args.model,
            labels,
            out_path,
            Path(args.out_dir),
            threads=args.threads,
            num_steps=args.num_steps,
            keep_artifacts=args.keep_artifacts,
            pin_cells=pin_cells,
        )
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"FAIL: capture failed: {type(exc).__name__}: {exc}", flush=True)
        return 1
    print(
        f"capture: wrote {out_path} cells={sorted(golden['cells'])} "
        f"pinned={golden['pinned_cells']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
