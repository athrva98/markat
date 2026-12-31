#!/usr/bin/env python3
# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Corpus-wide TensorRT 10 ``IEngineInspector`` + ``IProfiler`` + CUPTI profiler.

Usage:
  - Aggregate existing per-model ``markat-trt-profile/v1`` JSON files into a
    ranked cross-corpus Pareto ledger (JSON + Markdown):
      python scripts/profile_trt_corpus.py --mode aggregate --in-dir out/ --out-json benchmarks/trt_corpus_profile.json --out-md out/summary.md
  - Profile ONNX artifacts locally on a CUDA + TensorRT host:
      python scripts/profile_trt_corpus.py --mode local --onnx-dir path/to/onnx --out-dir out/
  - Diff two profile JSON files (before/after rewrite verification):
      python scripts/profile_trt_corpus.py --mode diff --before before.json --after after.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from markat.benchmark.trt_profiler import (
    BottleneckFinding,
    CuptiKernelRecord,
    TRT_PROFILE_SCHEMA,
    TrtLayerProfile,
    TrtModelProfileReport,
    diff_trt_profiles,
    profile_onnx_trt,
)


def _report_from_dict(data: Mapping[str, Any]) -> TrtModelProfileReport:
    if data.get("schema") != TRT_PROFILE_SCHEMA:
        raise ValueError(
            f"Unsupported profile schema {data.get('schema')!r}; expected {TRT_PROFILE_SCHEMA!r}"
        )
    layers = tuple(
        TrtLayerProfile(
            name=str(item["name"]),
            layer_type=str(item.get("layer_type", "")),
            precision=str(item.get("precision", "")),
            tactic_name=str(item.get("tactic_name", "")),
            input_formats=tuple(item.get("input_formats", ())),
            output_formats=tuple(item.get("output_formats", ())),
            metadata_ops=tuple(item.get("metadata_ops", ())),
            time_ms=float(item.get("time_ms", 0.0)),
            pct_total=float(item.get("pct_total", 0.0)),
            is_myelin_foreign_node=bool(item.get("is_myelin_foreign_node", False)),
            is_reformat=bool(item.get("is_reformat", False)),
        )
        for item in data.get("layers", ())
    )
    kernels = tuple(
        CuptiKernelRecord(
            name=str(item["name"]),
            total_ns=float(item.get("total_ns", 0.0)),
            count=int(item.get("count", 1)),
            avg_ns=float(item.get("avg_ns", 0.0)),
            pct_gpu=float(item.get("pct_gpu", 0.0)),
            is_memcpy=bool(item.get("is_memcpy", False)),
            memcpy_bytes=int(item.get("memcpy_bytes", 0)),
            nvtx_range=str(item.get("nvtx_range", "")),
        )
        for item in data.get("kernels", ())
    )
    findings = tuple(
        BottleneckFinding(
            category=str(item["category"]),
            severity_ms=float(item.get("severity_ms", 0.0)),
            pct_total=float(item.get("pct_total", 0.0)),
            evidence=str(item.get("evidence", "")),
            suggested_rule_family=str(item.get("suggested_rule_family", "")),
            layer_names=tuple(item.get("layer_names", ())),
        )
        for item in data.get("findings", ())
    )
    return TrtModelProfileReport(
        schema=TRT_PROFILE_SCHEMA,
        model_key=str(data.get("model_key", "")),
        backend=str(data.get("backend", "trt")),
        gpu_name=str(data.get("gpu_name", "")),
        compute_capability=str(data.get("compute_capability", "")),
        tensorrt_version=str(data.get("tensorrt_version", "")),
        fp16_enabled=bool(data.get("fp16_enabled", True)),
        cupti_collector=str(data.get("cupti_collector", "none")),
        total_layer_ms=float(data.get("total_layer_ms", 0.0)),
        total_kernel_ms=float(data.get("total_kernel_ms", 0.0)),
        reformat_ms=float(data.get("reformat_ms", 0.0)),
        reformat_pct=float(data.get("reformat_pct", 0.0)),
        memcpy_bytes=int(data.get("memcpy_bytes", 0)),
        kernel_launch_count=int(data.get("kernel_launch_count", 0)),
        layers=layers,
        kernels=kernels,
        findings=findings,
        notes=tuple(data.get("notes", ())),
    )


def aggregate_profile_reports(reports: Sequence[TrtModelProfileReport]) -> dict[str, Any]:
    """Build a cross-corpus Pareto ledger ranking bottleneck categories by recoverable ms."""
    cat_ms: dict[str, float] = defaultdict(float)
    cat_models: dict[str, set[str]] = defaultdict(set)
    cat_rules: dict[str, str] = {}
    total_ms = 0.0
    total_reformat_ms = 0.0
    for report in reports:
        total_ms += report.total_layer_ms
        total_reformat_ms += report.reformat_ms
        for finding in report.findings:
            cat_ms[finding.category] += finding.severity_ms
            cat_models[finding.category].add(report.model_key)
            cat_rules.setdefault(finding.category, finding.suggested_rule_family)

    ranked_categories = [
        {
            "category": cat,
            "total_ms": ms,
            "pct_corpus": (100.0 * ms / total_ms) if total_ms > 0.0 else 0.0,
            "models_affected": len(cat_models[cat]),
            "suggested_rule_family": cat_rules.get(cat, ""),
        }
        for cat, ms in sorted(cat_ms.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "schema": "markat-trt-corpus-profile/v1",
        "models_profiled": len(reports),
        "total_layer_ms": total_ms,
        "total_reformat_ms": total_reformat_ms,
        "ranked_categories": ranked_categories,
        "models": [
            {
                "model_key": r.model_key,
                "gpu_name": r.gpu_name,
                "tensorrt_version": r.tensorrt_version,
                "fp16_enabled": r.fp16_enabled,
                "cupti_collector": r.cupti_collector,
                "total_layer_ms": r.total_layer_ms,
                "reformat_ms": r.reformat_ms,
                "reformat_pct": r.reformat_pct,
                "kernel_launch_count": r.kernel_launch_count,
                "top_findings": [f.category for f in r.findings[:3]],
            }
            for r in sorted(reports, key=lambda x: (-x.total_layer_ms, x.model_key))
        ],
    }


def render_corpus_markdown(ledger: Mapping[str, Any]) -> str:
    """Render a concise Markdown Pareto summary from :func:`aggregate_profile_reports`."""
    lines = [
        "# TensorRT 10 + CUPTI Corpus Bottleneck Pareto Ledger",
        "",
        f"- **Models profiled:** {ledger['models_profiled']}",
        f"- **Total layer time (ms):** {float(ledger['total_layer_ms']):.3f}",
        f"- **Total Reformat time (ms):** {float(ledger['total_reformat_ms']):.3f}",
        "",
        "| Rank | Category | Total ms | % Corpus | Models Affected | Mapped EPIC 21 Rule Family |",
        "| ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for rank, item in enumerate(ledger.get("ranked_categories", ()), start=1):
        lines.append(
            f"| {rank} | `{item['category']}` | {float(item['total_ms']):.3f} | "
            f"{float(item['pct_corpus']):.1f}% | {item['models_affected']} | "
            f"{item['suggested_rule_family']} |"
        )
    return "\n".join(lines) + "\n"


def _load_feed(npz_path: Path) -> dict[str, Any]:
    with np.load(str(npz_path)) as npz:
        return {key: np.asarray(npz[key]) for key in npz.files}


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TensorRT 10 + CUPTI corpus profiler.")
    parser.add_argument(
        "--mode",
        choices=("local", "aggregate", "diff"),
        required=True,
    )
    parser.add_argument("--onnx-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/trt_profiles"))
    parser.add_argument("--in-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--before", type=Path, default=None)
    parser.add_argument("--after", type=Path, default=None)
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 flag during TRT build.")
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--profile-iters", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/profile_trt_corpus.py``."""
    args = _parse_args(argv)

    if args.mode == "diff":
        if args.before is None or args.after is None:
            print("--mode diff requires --before and --after", file=sys.stderr)
            return 2
        before = _report_from_dict(json.loads(args.before.read_text(encoding="utf-8")))
        after = _report_from_dict(json.loads(args.after.read_text(encoding="utf-8")))
        print(json.dumps(diff_trt_profiles(before, after), indent=2))
        return 0

    if args.mode == "aggregate":
        if args.in_dir is None or not args.in_dir.is_dir():
            print("--mode aggregate requires an existing --in-dir", file=sys.stderr)
            return 2
        reports = [
            _report_from_dict(json.loads(path.read_text(encoding="utf-8")))
            for path in sorted(args.in_dir.glob("*.json"))
        ]
        if not reports:
            print(f"No profile JSON files found in {args.in_dir}", file=sys.stderr)
            return 1
        ledger = aggregate_profile_reports(reports)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        md = render_corpus_markdown(ledger)
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(md, encoding="utf-8")
        print(md)
        return 0

    if args.onnx_dir is None or not args.onnx_dir.is_dir():
        print("--mode local requires an existing --onnx-dir", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_files = sorted(args.onnx_dir.glob("*.onnx"))
    if not onnx_files:
        print(f"No ONNX files found in {args.onnx_dir}", file=sys.stderr)
        return 1
    failures = 0
    for onnx_path in onnx_files:
        feed_path = onnx_path.with_name(f"{onnx_path.stem}_feed.npz")
        if not feed_path.is_file():
            print(f"ERROR missing feed file {feed_path}", file=sys.stderr)
            failures += 1
            continue
        try:
            report = profile_onnx_trt(
                onnx_path,
                _load_feed(feed_path),
                model_key=onnx_path.stem,
                fp16_enable=not args.fp32,
                warmup_iters=args.warmup_iters,
                profile_iters=args.profile_iters,
            )
            out_file = args.out_dir / f"{onnx_path.stem}.json"
            report.write_json(out_file)
            print(
                f"PROFILED {onnx_path.stem}: total={report.total_layer_ms:.3f}ms "
                f"reformat={report.reformat_pct:.1f}% collector={report.cupti_collector} "
                f"findings={[f.category for f in report.findings[:3]]}"
            )
        except Exception as exc:
            print(f"ERROR profiling {onnx_path.stem}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
