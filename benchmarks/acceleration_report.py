# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-401 slice 1: measured Markat-vs-baseline acceleration report.

For each fixture this harness measures, on the machine that runs it:

* BASELINE -- the original model exported to ONNX with plain
  ``torch.onnx.export`` (FP32, no Markat), loaded in an ONNX Runtime CPU
  session and timed (``markat.benchmark.benchmark_onnx_artifact``: warmup
  runs excluded, then individually timed ``session.run`` calls; the reported
  latency is their median / p50).
* MARKAT -- ``markat.simplify`` with INT8_STATIC_QDQ planning on and every
  other setting at its default, then ``markat.export_onnx(verify_ort=True)``,
  timed under the identical ORT CPU protocol. Output fidelity is the SQNR
  (dB) of the executed Markat artifact against the original model's FP32
  output on the same inputs.

Both artifacts are exported first, then benchmarked in alternating rounds
(baseline, Markat, baseline, ...); the reported latency is the median of the
per-round medians. Sequential single-pass timing was measured to flip the
sign of sub-millisecond fixtures when host load drifts between the two
windows, so the rounds are interleaved by construction.

Records land in the gitignored ``_bench_records/`` directory (the MKT-229
record-only pattern): one ``acceleration-<utc>-<pid>.json`` per run with full
provenance. Nothing here asserts a wall-clock bound; the CI-light smoke test
(``tests/test_acceleration_smoke.py``) asserts only deterministic invariants.

Scope is deliberately narrow: CPU / ONNX Runtime graph-level latency and
artifact size only. No kernel-fusion claims and no TensorRT numbers -- the
GPU/TensorRT path is Epic 5. Fixtures use randomly initialized weights
(``weights=None`` / corpus builders), so SQNR here is output fidelity on one
seeded input, not task accuracy on trained weights.

Fixtures: the real torchvision architectures from
``tests/test_real_models.py`` (resnet18, convnext_tiny, vit_b_32 at
``(1, 3, 128, 128)``) plus four corpus builders spanning families
(``vision_resnet_like``, ``attention_vit_mha_stack``,
``optimization_smoothquant_outlier``, and ``mixer_shared_qkv_dag`` -- the
corpus entry built on the shared-QKV projection).

Run from the repository root::

    python benchmarks/acceleration_report.py [--fixtures NAME ...]
        [--warmup 10] [--iters 25] [--markdown-out docs/acceleration.md]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT / "src", ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torchvision  # noqa: E402

import markat  # noqa: E402
from corpus.builders import CORPUS  # noqa: E402
from markat.benchmark import benchmark_onnx_artifact  # noqa: E402
from markat.config import QuantScheme, QuantizationConfig, SimplificationConfig  # noqa: E402

REAL_SEED = 1234  # mirrors tests/test_real_models.py
REAL_INPUT_SHAPE = (1, 3, 128, 128)  # mirrors tests/test_real_models.py
CORPUS_FIXTURE_NAMES = (
    "vision_resnet_like",
    "attention_vit_mha_stack",
    "optimization_smoothquant_outlier",
    "mixer_shared_qkv_dag",
)
MIN_REPORT_ITERS = 20  # the report protocol: median of at least 20 timed runs


@dataclass(frozen=True)
class AccelerationFixture:
    """One measured model: how to build it fresh and what to feed it."""

    name: str
    kind: str  # "torchvision" or "corpus"
    family: str
    seed: int
    build: Callable[[], nn.Module]
    input_shapes: tuple[tuple[int, ...], ...]


def _real_builders() -> dict[str, Callable[[], nn.Module]]:
    return {
        "resnet18": lambda: torchvision.models.resnet18(weights=None),
        "convnext_tiny": lambda: torchvision.models.convnext_tiny(weights=None),
        "vit_b_32": lambda: torchvision.models.vit_b_32(weights=None, image_size=128),
    }


def fixture_registry() -> dict[str, AccelerationFixture]:
    """Every acceleration fixture, real architectures first, then corpus."""
    registry: dict[str, AccelerationFixture] = {}
    for name, build in _real_builders().items():
        registry[name] = AccelerationFixture(
            name=name,
            kind="torchvision",
            family="real_model",
            seed=REAL_SEED,
            build=build,
            input_shapes=(REAL_INPUT_SHAPE,),
        )
    for name in CORPUS_FIXTURE_NAMES:
        entry = CORPUS[name]
        registry[name] = AccelerationFixture(
            name=name,
            kind="corpus",
            family=entry.family,
            seed=entry.seed,
            build=entry.build,
            input_shapes=entry.input_shapes,
        )
    return registry


DEFAULT_FIXTURE_NAMES = tuple(fixture_registry())


def resolve_fixtures(names: Sequence[str] | None) -> list[AccelerationFixture]:
    """Resolve fixture names (default: all), preserving order, rejecting unknowns."""
    registry = fixture_registry()
    selected = list(names) if names else list(DEFAULT_FIXTURE_NAMES)
    resolved: list[AccelerationFixture] = []
    seen: set[str] = set()
    for name in selected:
        if name not in registry:
            raise ValueError(
                f"unknown acceleration fixture {name!r}; available: {sorted(registry)}"
            )
        if name not in seen:
            seen.add(name)
            resolved.append(registry[name])
    return resolved


def markat_config() -> SimplificationConfig:
    """Report config: INT8_STATIC_QDQ planning on, defaults otherwise.

    The candidate set is restricted to FP32 + INT8_STATIC_QDQ so the scheme
    under measurement is the one named in the ticket; every other knob
    (SQNR floor, SmoothQuant, structural/algebraic passes, no explicit
    target backend) stays at its production default. The planner's actual
    per-layer assignment is recorded per fixture regardless.
    """
    return SimplificationConfig(
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ]
        )
    )


def _primary(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    raise ValueError(f"expected a tensor output, got {type(output).__name__}")


def _fresh_model(fixture: AccelerationFixture) -> nn.Module:
    torch.manual_seed(fixture.seed)
    return fixture.build().eval()


def _fresh_inputs(fixture: AccelerationFixture) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator()
    generator.manual_seed(fixture.seed)
    return tuple(torch.randn(shape, generator=generator) for shape in fixture.input_shapes)


def _sqnr_record(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    """SQNR (dB) of ``candidate`` vs ``reference`` in JSON-safe form.

    A bit-identical candidate (or a zero-valued reference, where SQNR is
    undefined) has no finite SQNR: ``sqnr_db`` is then ``None`` and the two
    flags say which case it was, instead of emitting a non-standard JSON
    ``Infinity`` token.
    """
    reference_f = reference.detach().float().reshape(-1)
    candidate_f = candidate.detach().float().reshape(-1)
    noise_power = float((reference_f - candidate_f).pow(2).sum())
    signal_power = float(reference_f.pow(2).sum())
    exact = noise_power == 0.0
    if exact or signal_power == 0.0:
        return {"sqnr_db": None, "sqnr_exact_match": exact, "sqnr_zero_reference": signal_power == 0.0}
    return {
        "sqnr_db": round(10.0 * math.log10(signal_power / noise_power), 3),
        "sqnr_exact_match": False,
        "sqnr_zero_reference": False,
    }


def _export_baseline(model: nn.Module, inputs: tuple[torch.Tensor, ...], path: Path) -> int:
    """Export the original model with plain torch.onnx (FP32, no Markat); return node count."""
    program = torch.onnx.export(model, inputs, dynamo=True, opset_version=19)
    program.save(str(path))
    proto = onnx.load(str(path), load_external_data=False)
    try:
        onnx.checker.check_model(proto)
        return len(proto.graph.node)
    finally:
        del proto


def _session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    options.inter_op_num_threads = 1
    return options


def _ort_output(path: Path, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    session = ort.InferenceSession(
        str(path), sess_options=_session_options(), providers=["CPUExecutionProvider"]
    )
    names = [meta.name for meta in session.get_inputs()]
    feeds = {name: tensor.detach().cpu().numpy() for name, tensor in zip(names, inputs)}
    outputs = session.run(None, feeds)
    if not outputs:
        raise ValueError(f"ONNX artifact {path} produced no outputs")
    return torch.from_numpy(outputs[0])


def _median_round(rounds: list[Any], field: str) -> float:
    return float(statistics.median(getattr(result, field) for result in rounds))


def measure_fixture(
    fixture: AccelerationFixture,
    workdir: Path,
    *,
    warmup: int = 10,
    iters: int = 25,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure one fixture end to end and return its record entry.

    Both artifacts are exported first; benchmarking then alternates between
    them for ``repeats`` rounds and every reported latency statistic is the
    median across rounds (median of per-round medians for the headline p50).
    """
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if iters < 1:
        raise ValueError(f"iters must be at least 1, got {iters}")
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    model = _fresh_model(fixture)
    inputs = _fresh_inputs(fixture)
    with torch.no_grad():
        reference = _primary(model(*inputs)).detach().clone()

    baseline_path = workdir / f"{fixture.name}_baseline.onnx"
    baseline_nodes = _export_baseline(model, inputs, baseline_path)

    gm, report = markat.simplify(
        _fresh_model(fixture), example_inputs=inputs, config=markat_config()
    )
    markat_path = workdir / f"{fixture.name}_markat.onnx"
    _proto, export_report = markat.export_onnx(
        gm, inputs, output_path=markat_path, verify_ort=True
    )
    if not export_report.onnx_checker_passed:
        raise RuntimeError(f"Markat export for {fixture.name} failed the ONNX checker")
    sqnr = _sqnr_record(reference, _ort_output(markat_path, inputs))

    baseline_rounds: list[Any] = []
    markat_rounds: list[Any] = []
    for _round in range(repeats):
        baseline_rounds.append(
            benchmark_onnx_artifact(
                baseline_path, inputs, warmup=warmup, iters=iters,
                session_options=_session_options(),
            )
        )
        markat_rounds.append(
            benchmark_onnx_artifact(
                markat_path, inputs, warmup=warmup, iters=iters,
                session_options=_session_options(),
            )
        )
    baseline_ms = _median_round(baseline_rounds, "latency_ms_p50")
    markat_ms = _median_round(markat_rounds, "latency_ms_p50")

    schemes = Counter(decision.scheme.value for decision in report.quantization_map.values())
    speedup = round(baseline_ms / markat_ms, 6) if markat_ms > 0 else None
    return {
        "fixture": fixture.name,
        "kind": fixture.kind,
        "family": fixture.family,
        "seed": fixture.seed,
        "input_shapes": [list(shape) for shape in fixture.input_shapes],
        "output_shape": list(reference.shape),
        "baseline_ms": round(baseline_ms, 6),
        "markat_ms": round(markat_ms, 6),
        "baseline_ms_mean": round(_median_round(baseline_rounds, "latency_ms_mean"), 6),
        "markat_ms_mean": round(_median_round(markat_rounds, "latency_ms_mean"), 6),
        "baseline_ms_p95": round(_median_round(baseline_rounds, "latency_ms_p95"), 6),
        "markat_ms_p95": round(_median_round(markat_rounds, "latency_ms_p95"), 6),
        "baseline_ms_rounds": [round(r.latency_ms_p50, 6) for r in baseline_rounds],
        "markat_ms_rounds": [round(r.latency_ms_p50, 6) for r in markat_rounds],
        "speedup_ratio": speedup,
        **sqnr,
        "baseline_bytes": baseline_rounds[0].artifact_bytes,
        "markat_bytes": markat_rounds[0].artifact_bytes,
        "bytes_delta": markat_rounds[0].artifact_bytes - baseline_rounds[0].artifact_bytes,
        "bytes_ratio": round(
            markat_rounds[0].artifact_bytes / baseline_rounds[0].artifact_bytes, 6
        ),
        "baseline_nodes": baseline_nodes,
        "markat_nodes": export_report.total_nodes,
        "nodes_delta": export_report.total_nodes - baseline_nodes,
        "quantize_nodes": export_report.num_quantize_nodes,
        "dequantize_nodes": export_report.num_dequantize_nodes,
        "scheme_multiset": dict(sorted(schemes.items())),
        "onnx_checker_passed": True,
        "warmup_iters": warmup,
        "timed_iters": iters,
        "benchmark_repeats": repeats,
        "intra_op_threads": torch.get_num_threads(),
    }


def _engine_name() -> str:
    from markat.egraph import _rs_bridge

    requested = _rs_bridge.requested_engine()
    if requested == "python":
        return "python"
    if requested == "rust" or _rs_bridge.require_rust_extension():
        return "rust"
    return "rust" if _rs_bridge.rust_extension_available() else "python"


def provenance() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", ""),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "torchvision": torchvision.__version__,
        "markat": markat.__version__,
        "engine": _engine_name(),
        "hash_seed": os.environ.get("PYTHONHASHSEED", ""),
        "measured_on": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build_payload(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": "markat.acceleration/1",
        "ticket": "MKT-401",
        "slice": 1,
        "scope": "CPU ONNX Runtime graph-level latency and artifact size; no kernel or TensorRT claims",
        "config": "candidate_schemes=[fp32, int8_static_qdq], all other defaults; export_onnx(verify_ort=True)",
        "provenance": provenance(),
        "entries": entries,
    }


def write_record(entries: list[dict[str, Any]], records_dir: Path | None = None) -> Path:
    """Write one ``acceleration-<utc>-<pid>.json`` record; return its path."""
    records_dir = records_dir or (ROOT / "_bench_records")
    records_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = records_dir / f"acceleration-{stamp}-{os.getpid()}.json"
    text = json.dumps(build_payload(entries), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _fmt_ms(value: float) -> str:
    return f"{value:.3f}"


def _fmt_speedup(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}x"


def _fmt_sqnr(entry: dict[str, Any]) -> str:
    if entry["sqnr_db"] is not None:
        return f"{entry['sqnr_db']:.2f}"
    return "n/a (see notes)"


def render_markdown(payload: dict[str, Any]) -> str:
    """Render the measured report (docs/acceleration.md) from a record payload."""
    prov = payload["provenance"]
    lines = [
        "# Acceleration report (measured, CPU / ONNX Runtime only)",
        "",
        "Measured by `benchmarks/acceleration_report.py` (MKT-401 slice 1) on this machine:",
        "",
        f"- Host: `{prov['hostname']}`; platform: {prov['platform']}",
        f"- CPU: {prov['processor'] or 'unknown'}; {prov['cpu_count']} logical CPUs, "
        f"{prov['torch_threads']} torch/ORT intra-op threads",
        f"- Versions: python {prov['python']}, torch {prov['torch']}, "
        f"onnxruntime {prov['onnxruntime']}, onnx {prov['onnx']}, "
        f"torchvision {prov['torchvision']}, markat {prov['markat']} "
        f"(e-graph engine: {prov['engine']})",
        f"- Measured on: {prov['measured_on']} (UTC). Record schema: `{payload['schema']}`.",
        "",
        "Protocol per fixture: baseline = original model exported with plain "
        "`torch.onnx.export` (FP32, no Markat); Markat = `markat.simplify` "
        "(candidate schemes FP32 + INT8_STATIC_QDQ, every other setting at its "
        "default) then `export_onnx(verify_ort=True)`. Both artifacts are exported "
        "first, then timed in ONNX Runtime (CPU) sessions with the same thread "
        "count in alternating rounds (baseline, Markat, baseline, ...): warmup "
        "runs excluded, each round's median (p50) taken over its timed runs, and "
        "the reported latency the median across rounds. Interleaving matters: "
        "sequential single-pass timing was measured to flip sub-millisecond "
        "fixtures when host load drifted between the two windows. SQNR is the executed "
        "Markat artifact's output fidelity (dB) against the original model's "
        "FP32 output on the same seeded input. Weights are randomly initialized "
        "(`weights=None` / corpus builders): SQNR is output fidelity on one "
        "input, not trained-model accuracy.",
        "",
        "Scope: CPU / ONNX Runtime graph-level latency and artifact size only. "
        "No kernel-fusion claims and no TensorRT/GPU numbers -- that path is "
        "Epic 5. Sub-millisecond corpus fixtures are dominated by runtime and "
        "Q/DQ-node overhead, so their ratios are indicative, not deployment "
        "guidance.",
        "",
        "| Fixture | Kind | Input shapes | Baseline ms | Markat ms | Speedup | "
        "SQNR dB | Baseline bytes | Markat bytes | Bytes change | "
        "Baseline nodes | Markat nodes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in payload["entries"]:
        shapes = "; ".join("x".join(str(dim) for dim in shape) for shape in entry["input_shapes"])
        bytes_change = f"{(entry['bytes_ratio'] - 1.0) * 100.0:+.1f}%"
        lines.append(
            f"| {entry['fixture']} | {entry['kind']} | {shapes} "
            f"| {_fmt_ms(entry['baseline_ms'])} | {_fmt_ms(entry['markat_ms'])} "
            f"| {_fmt_speedup(entry['speedup_ratio'])} | {_fmt_sqnr(entry)} "
            f"| {entry['baseline_bytes']:,} | {entry['markat_bytes']:,} | {bytes_change} "
            f"| {entry['baseline_nodes']} | {entry['markat_nodes']} |"
        )
    lines += [
        "",
        "Notes:",
        "",
        "- Speedup > 1.00x means the Markat artifact was faster on CPU/ORT for "
        "that fixture on this host; < 1.00x means the QDQ/graph overhead cost "
        "more than the quantization saved on this runtime. Latency medians on "
        "shared or busy hosts move between runs -- treat single measurements "
        "as indicative and re-measure with the harness before acting on them.",
        "- Artifact bytes shrink where the planner actually assigns INT8; on "
        "tiny corpus graphs the added QuantizeLinear/DequantizeLinear scales "
        "can outweigh the INT8 weights, so bytes grow (see the per-fixture "
        "`scheme_multiset` and QDQ counts in the JSON record).",
    ]
    zero_ref = [e["fixture"] for e in payload["entries"] if e["sqnr_zero_reference"]]
    if zero_ref:
        joined = ", ".join(f"`{name}`" for name in zero_ref)
        lines.append(
            f"- SQNR is n/a for {joined}: the randomly initialized model's FP32 "
            "reference output is all zeros on this input (zero-initialized "
            "head), so SQNR is undefined; the Markat outputs are bit-identical "
            "(`sqnr_exact_match` in the JSON record). Latency and bytes for "
            "those rows remain measured."
        )
    lines += [
        "",
        "Reproduce: `python benchmarks/acceleration_report.py "
        "--markdown-out docs/acceleration.md` from the repository root. "
        "Each run writes a fresh record under `_bench_records/`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures",
        nargs="*",
        choices=sorted(fixture_registry()),
        default=None,
        help="fixtures to measure (default: all)",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--records-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters < MIN_REPORT_ITERS:
        parser.error(f"--iters must be at least {MIN_REPORT_ITERS} for the report protocol")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    fixtures = resolve_fixtures(args.fixtures)
    entries: list[dict[str, Any]] = []

    def run_all(workdir: Path) -> None:
        for fixture in fixtures:
            entry = measure_fixture(
                fixture, workdir, warmup=args.warmup, iters=args.iters, repeats=args.repeats
            )
            entries.append(entry)
            print(
                f"{entry['fixture']}: baseline {entry['baseline_ms']:.3f} ms, "
                f"markat {entry['markat_ms']:.3f} ms, "
                f"speedup {_fmt_speedup(entry['speedup_ratio'])}, "
                f"sqnr {_fmt_sqnr(entry)} dB",
                flush=True,
            )

    if args.work_dir is not None:
        run_all(args.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="markat-acceleration-") as tmp:
            run_all(Path(tmp))

    record_path = write_record(entries, args.records_dir)
    print(f"record: {record_path}")
    if args.markdown_out is not None:
        payload = json.loads(record_path.read_text(encoding="utf-8"))
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(payload), encoding="utf-8", newline="\n")
        print(f"markdown: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
