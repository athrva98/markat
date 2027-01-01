#!/usr/bin/env python3
# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Corpus-wide TensorRT 10 ``IEngineInspector`` + ``IProfiler`` + CUPTI profiler.

Modes:
  - ``--mode manifest``: Load real models from ``benchmarks/registry_manifest.yaml``,
    export exact baseline ``.ponnx`` choice-0 ONNX artifacts, and profile each on
    native TensorRT 10 (``IEngineInspector`` + ``IProfiler`` + CUPTI/Kineto CUDA).
  - ``--mode colab``: Dispatch a ``--mode manifest`` profiling shard to Google Colab
    (``T4``, ``L4``, or ``A100``) with guaranteed ``colab stop`` cleanup.
  - ``--mode local``: Profile pre-exported ``*.onnx`` + ``*_feed.npz`` pairs.
  - ``--mode aggregate``: Aggregate per-model ``markat-trt-profile/v1`` JSON files
    into a ranked cross-corpus Pareto ledger (JSON + Markdown).
  - ``--mode diff``: Diff two profile JSON files (before/after rewrite verification).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = ROOT / "benchmarks" / "registry_manifest.yaml"
VALID_COLAB_GPUS: tuple[str, ...] = ("T4", "L4", "A100")


def _load_release_gate() -> Any:
    import importlib.util

    script_path = ROOT / "scripts" / "release_registry_gate.py"
    spec = importlib.util.spec_from_file_location("markat_release_gate_for_trt_prof", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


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
        int8_enabled=bool(data.get("int8_enabled", False)),
        cupti_collector=str(data.get("cupti_collector", "none")),
        total_layer_ms=float(data.get("total_layer_ms", 0.0)),
        total_kernel_ms=float(data.get("total_kernel_ms", 0.0)),
        ort_trt_p50_ms=float(data.get("ort_trt_p50_ms", 0.0)),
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
                "int8_enabled": r.int8_enabled,
                "cupti_collector": r.cupti_collector,
                "total_layer_ms": r.total_layer_ms,
                "ort_trt_p50_ms": r.ort_trt_p50_ms,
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
    lines.extend(
        [
            "",
            "## Per-Model Summary",
            "",
            "| Model Key | GPU | Collector | Total Layer ms | ORT TRT p50 ms | Reformat ms (%) | Launches | Top Findings |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for m in ledger.get("models", ()):
        top = ", ".join(f"`{c}`" for c in m.get("top_findings", ())) or "-"
        lines.append(
            f"| `{m['model_key']}` | {m.get('gpu_name', '')} | `{m.get('cupti_collector', 'none')}` | "
            f"{float(m['total_layer_ms']):.3f} | {float(m.get('ort_trt_p50_ms', 0.0)):.3f} | "
            f"{float(m['reformat_ms']):.3f} ({float(m['reformat_pct']):.1f}%) | "
            f"{int(m.get('kernel_launch_count', 0))} | {top} |"
        )
    return "\n".join(lines) + "\n"


def _load_feed(npz_path: Path) -> dict[str, Any]:
    with np.load(str(npz_path)) as npz:
        return {key: np.asarray(npz[key]) for key in npz.files}


def _measure_ort_trt_p50_ms(
    onnx_path: Path,
    feed: Mapping[str, Any],
    *,
    fp16_enable: bool,
    int8_enable: bool = False,
    warmup_iters: int,
    timed_iters: int,
) -> float:
    import os
    import site
    import statistics
    import time

    # Ensure tensorrt_libs is visible to ORT's libonnxruntime_providers_tensorrt.so.
    lib_dirs: list[str] = []
    for base in (*site.getsitepackages(), site.getusersitepackages(), *sys.path):
        bp = Path(base)
        if not bp.is_dir():
            continue
        for sub in ("tensorrt_libs", "tensorrt"):
            cand = bp / sub
            if cand.is_dir():
                lib_dirs.append(str(cand))
    prev_ld = os.environ.get("LD_LIBRARY_PATH")
    if lib_dirs:
        merged_ld = ":".join(list(dict.fromkeys(lib_dirs)) + ([prev_ld] if prev_ld else []))
        os.environ["LD_LIBRARY_PATH"] = merged_ld

    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        with tempfile.TemporaryDirectory(prefix="markat_trt_prof_cache_") as cache_dir:
            trt_opts: dict[str, Any] = {
                "trt_fp16_enable": bool(fp16_enable),
                "trt_timing_cache_enable": True,
                "trt_timing_cache_path": cache_dir,
                "trt_engine_cache_enable": False,
            }
            if int8_enable:
                trt_opts["trt_int8_enable"] = True
            sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=so,
                providers=[("TensorrtExecutionProvider", trt_opts)],
            )
            active = list(sess.get_providers())
            if not active or active[0] != "TensorrtExecutionProvider":
                raise RuntimeError(f"Expected TensorrtExecutionProvider first, got {active}")
            run_feed = {inp.name: np.asarray(feed[inp.name]) for inp in sess.get_inputs()}
            for _ in range(max(0, warmup_iters)):
                sess.run(None, run_feed)
            samples: list[float] = []
            for _ in range(max(1, timed_iters)):
                t0 = time.perf_counter()
                sess.run(None, run_feed)
                samples.append((time.perf_counter() - t0) * 1000.0)
            return float(statistics.median(samples))
    finally:
        if lib_dirs:
            if prev_ld is None:
                os.environ.pop("LD_LIBRARY_PATH", None)
            else:
                os.environ["LD_LIBRARY_PATH"] = prev_ld


def _export_baseline_onnx_from_model(
    model_key: str,
    model_obj: Any,
    example_inputs: tuple[Any, ...],
    out_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    import onnx
    import torch
    import torch.nn as nn
    from markat.ponnx import export_ponnx, materialize_onnx
    from markat.ponnx.materializer import (
        EXTERNAL_DATA_THRESHOLD_BYTES,
        estimate_proto_bytes,
    )

    gate = _load_release_gate()
    if isinstance(model_obj, nn.Module):
        model_obj = model_obj.cpu().eval()
        pm, _ = export_ponnx(
            model_obj,
            example_inputs,
            portable=True,
            max_k=2,
            num_workers=1,
        )
        base_choices = gate._collect_base_choices(pm)
        base_m, _ = materialize_onnx(pm, base_choices)
        onnx_path = out_dir / f"{model_key}.onnx"
        if estimate_proto_bytes(base_m) >= EXTERNAL_DATA_THRESHOLD_BYTES:
            onnx.save_model(
                base_m,
                str(onnx_path),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=f"{model_key}.onnx.data",
            )
        else:
            onnx_path.write_bytes(base_m.SerializeToString())
        input_names = [inp.name for inp in base_m.graph.input]
        feed = {
            name: np.asarray(t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else t)
            for name, t in zip(input_names, example_inputs)
        }
        return onnx_path, feed

    # Pre-exported ONNX model path (tuple of (Path, feed_dict) or Path).
    if isinstance(model_obj, (str, Path)):
        src_path = Path(model_obj)
        loaded = onnx.load(str(src_path), load_external_data=False)
        input_names = [inp.name for inp in loaded.graph.input]
        feed = {
            name: np.asarray(t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else t)
            for name, t in zip(input_names, example_inputs)
        }
        return src_path, feed

    raise TypeError(f"Unsupported loaded model object for {model_key!r}: {type(model_obj).__name__}")


def _cmd_manifest(args: argparse.Namespace) -> int:
    gate = _load_release_gate()
    manifest = gate.load_manifest(args.manifest)
    entries = gate.select_models(manifest, models=args.models, shard=args.shard)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    errors_log: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="markat_trt_prof_export_") as tmp_dir:
        export_dir = Path(tmp_dir)
        for entry in entries:
            key = str(entry["key"])
            out_file = args.out_dir / f"{key}.json"
            try:
                print(f"EXPORTING {key} ...", flush=True)
                model_obj, ex_inputs = gate._load_real_model_and_inputs(entry)
                onnx_path, feed = _export_baseline_onnx_from_model(
                    key, model_obj, ex_inputs, export_dir
                )
                ort_p50 = 0.0
                extra_notes: list[str] = []
                if args.include_ort_p50:
                    try:
                        from markat.benchmark.trt_profiler import _onnx_file_has_qdq

                        has_qdq = _onnx_file_has_qdq(onnx_path)
                        ort_p50 = _measure_ort_trt_p50_ms(
                            onnx_path,
                            feed,
                            fp16_enable=not args.fp32,
                            int8_enable=has_qdq,
                            warmup_iters=args.warmup_iters,
                            timed_iters=args.profile_iters,
                        )
                    except Exception as ort_exc:
                        ort_msg = f"ort_trt_p50_ms unavailable: {type(ort_exc).__name__}: {ort_exc}"
                        extra_notes.append(ort_msg)
                        print(f"WARN {ort_msg} ({key})", flush=True)
                print(f"PROFILING {key} ...", flush=True)
                report = profile_onnx_trt(
                    onnx_path,
                    feed,
                    model_key=key,
                    fp16_enable=not args.fp32,
                    warmup_iters=args.warmup_iters,
                    profile_iters=args.profile_iters,
                    ort_trt_p50_ms=ort_p50,
                    extra_notes=extra_notes,
                )
                report.write_json(out_file)
                print(
                    f"PROFILED {key}: total={report.total_layer_ms:.3f}ms "
                    f"ort_p50={report.ort_trt_p50_ms:.3f}ms "
                    f"reformat={report.reformat_pct:.1f}% "
                    f"launches={report.kernel_launch_count} "
                    f"collector={report.cupti_collector} "
                    f"findings={[f.category for f in report.findings[:3]]}",
                    flush=True,
                )
                # Remove per-model ONNX sidecars promptly to conserve Colab disk.
                for stale in export_dir.glob(f"{key}*"):
                    stale.unlink(missing_ok=True)
            except Exception as exc:
                failures += 1
                msg = f"{type(exc).__name__}: {exc}"
                errors_log.append({"model": key, "error": msg})
                print(f"ERROR profiling {key}: {msg}", flush=True)
    if errors_log:
        (args.out_dir / "_errors.json").write_text(
            json.dumps(errors_log, indent=2) + "\n", encoding="utf-8"
        )
    return 1 if failures else 0


def _build_colab_profiler_commands(
    *,
    gpu: str,
    models: Sequence[str] | None,
    shard: str | None,
    fp32: bool,
    include_ort_p50: bool,
    warmup_iters: int,
    profile_iters: int,
    archive_path: Path,
    runner_script: Path,
    local_tar_out: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    if gpu not in VALID_COLAB_GPUS:
        raise ValueError(f"Unsupported Colab GPU {gpu!r}; expected one of {VALID_COLAB_GPUS}")
    prof_cmd = [
        "python",
        "scripts/profile_trt_corpus.py",
        "--mode",
        "manifest",
        "--out-dir",
        "/content/trt_profiles",
        "--warmup-iters",
        str(warmup_iters),
        "--profile-iters",
        str(profile_iters),
    ]
    if models:
        prof_cmd.extend(["--models", *models])
    if shard is not None:
        prof_cmd.extend(["--shard", shard])
    if fp32:
        prof_cmd.append("--fp32")
    if include_ort_p50:
        prof_cmd.append("--include-ort-p50")

    return {
        "preflight": ["colab", "usage"],
        "new": ["colab", "new", "--gpu", gpu],
        "upload": ["colab", "upload", str(archive_path), "/content/markat_src.tar.gz"],
        "exec": ["colab", "exec", "-f", str(runner_script), "--timeout", str(timeout_seconds)],
        "download": ["colab", "download", "/content/trt_profiles.tar.gz", str(local_tar_out)],
        "stop": ["colab", "stop"],
        "prof_cmd": prof_cmd,
    }


def _render_colab_profiler_script(
    prof_cmd: Sequence[str],
    *,
    extra_pip_packages: Sequence[str] = (),
) -> str:
    pkgs = [
        "onnx",
        "onnxscript",
        "onnx_ir",
        "ml_dtypes",
        "onnxruntime-gpu[cuda,cudnn]==1.23.2",
        "tensorrt-cu12<11",
        "pyyaml",
        "rich",
        "sympy",
        "safetensors",
        "maturin",
        "timm",
        "transformers",
        "huggingface_hub",
    ]
    for pkg in extra_pip_packages:
        if pkg not in pkgs:
            pkgs.append(pkg)
    cmd_spec = [arg if arg != "python" else "__SYS_EXECUTABLE__" for arg in prof_cmd]
    return f"""import os
import shutil
import site
import subprocess
import sys
import tarfile
from pathlib import Path

repo_dir = Path("/content/markat_repo")
if repo_dir.exists():
    shutil.rmtree(repo_dir)
repo_dir.mkdir(parents=True)
subprocess.run(["tar", "-xzf", "/content/markat_src.tar.gz", "-C", str(repo_dir)], check=True)

env = os.environ.copy()
cargo_bin = Path.home() / ".cargo" / "bin"
if cargo_bin.exists():
    env["PATH"] = f"{{cargo_bin}}:{{env['PATH']}}"
if shutil.which("cargo", path=env["PATH"]) is None:
    subprocess.run(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
        shell=True,
        check=True,
        env=env,
    )
    env["PATH"] = f"{{cargo_bin}}:{{env['PATH']}}"

subprocess.run([sys.executable, "-m", "pip", "install", *{pkgs!r}], check=True, env=env)
_search_roots = list(dict.fromkeys([*site.getsitepackages(), site.getusersitepackages(), *sys.path]))
_lib_dirs = []
for _base in _search_roots:
    _bp = Path(_base)
    if not _bp.is_dir():
        continue
    for _sub in ("tensorrt_libs", "tensorrt", "nvidia/cuda_runtime/lib", "nvidia/cudnn/lib", "nvidia/cublas/lib", "nvidia/cufft/lib", "nvidia/curand/lib", "nvidia/nvjitlink/lib", "nvidia/cuda_nvrtc/lib"):
        _cand = _bp / _sub
        if _cand.is_dir():
            _lib_dirs.append(str(_cand))
if _lib_dirs:
    _prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(list(dict.fromkeys(_lib_dirs)) + ([_prev] if _prev else []))

subprocess.run(["maturin", "build", "--release", "--out", str(repo_dir / "dist")], cwd=str(repo_dir), check=True, env=env)
wheels = sorted((repo_dir / "dist").glob("*.whl"))
subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheels[0])], check=True, env=env)

def _stream_run(cmd, **kwargs):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, **kwargs)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()

prof_cmd = [sys.executable if a == "__SYS_EXECUTABLE__" else a for a in {cmd_spec!r}]
rc = _stream_run(prof_cmd, cwd=str(repo_dir), env=env)

out_dir = Path("/content/trt_profiles")
out_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/trt_profiles.tar.gz", "w:gz") as tf:
    for item in sorted(out_dir.glob("*.json")):
        tf.add(item, arcname=item.name)
if rc != 0:
    print(f"PROFILER_EXIT={{rc}} (tarball written for completed models)", flush=True)
    sys.exit(rc)
"""


def _safe_extract_tar(tar_path: Path, out_dir: Path) -> None:
    """Safely extract regular files from *tar_path* into *out_dir* (blocks tar-slip & links)."""
    import shutil

    resolved_root = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Unsafe tar member type rejected: {member.name!r}")
            member_path = (resolved_root / member.name).resolve()
            try:
                member_path.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(f"Tar member escapes output directory: {member.name!r}") from exc
        for member in members:
            if member.isfile():
                src = tf.extractfile(member)
                if src is None:
                    continue
                target = (resolved_root / member.name).resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                with src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def dispatch_colab_profiler(
    *,
    gpu: str,
    models: Sequence[str] | None = None,
    shard: str | None = None,
    out_dir: Path = Path("artifacts/trt_profiles"),
    fp32: bool = False,
    include_ort_p50: bool = False,
    warmup_iters: int = 5,
    profile_iters: int = 10,
    timeout_seconds: int = 3600,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    runner: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Run ``--mode manifest`` TRT+CUPTI profiling on Colab with guaranteed ``colab stop``."""
    exec_cmd: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] = (
        runner
        if runner is not None
        else lambda cmd: subprocess.run(list(cmd), capture_output=True, text=True, check=False)
    )
    gate = _load_release_gate()
    extra_pkgs: list[str] = []
    if manifest_path.is_file():
        selected = gate.select_models(
            gate.load_manifest(manifest_path), models=models, shard=shard
        )
        if any(e.get("loader") == "lerobot" for e in selected):
            extra_pkgs.extend(["lerobot", "num2words"])

    with tempfile.TemporaryDirectory(prefix="markat_trt_prof_colab_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive_path = tmp_path / "markat_src.tar.gz"
        runner_script = tmp_path / "colab_trt_prof_runner.py"
        local_tar = tmp_path / "trt_profiles.tar.gz"
        plan = _build_colab_profiler_commands(
            gpu=gpu,
            models=models,
            shard=shard,
            fp32=fp32,
            include_ort_p50=include_ort_p50,
            warmup_iters=warmup_iters,
            profile_iters=profile_iters,
            archive_path=archive_path,
            runner_script=runner_script,
            local_tar_out=local_tar,
            timeout_seconds=timeout_seconds,
        )
        runner_script.write_text(
            _render_colab_profiler_script(plan["prof_cmd"], extra_pip_packages=extra_pkgs),
            encoding="utf-8",
        )
        if runner is None:
            gate._create_source_archive(archive_path, root=ROOT)

        def _run_checked(cmd: Sequence[str], stage: str) -> subprocess.CompletedProcess[str]:
            proc = exec_cmd(cmd)
            if proc.returncode != 0:
                detail = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
                raise RuntimeError(
                    f"Colab {stage} failed (exit={proc.returncode}): {' '.join(cmd)}\n{detail}"
                )
            return proc

        _run_checked(plan["preflight"], "usage preflight")
        _run_checked(plan["new"], "new")
        exec_error: BaseException | None = None
        try:
            _run_checked(plan["upload"], "upload")
            try:
                _run_checked(plan["exec"], "exec")
            except RuntimeError as exec_exc:
                if "Colab exec failed (exit=" in str(exec_exc):
                    exec_cmd(plan["download"])
                    if local_tar.is_file():
                        _safe_extract_tar(local_tar, out_dir)
                raise
            _run_checked(plan["download"], "download")
            if local_tar.is_file():
                _safe_extract_tar(local_tar, out_dir)
        except BaseException as exc:
            exec_error = exc
            raise
        finally:
            stop_proc = exec_cmd(plan["stop"])
            if stop_proc.returncode != 0 and exec_error is None:
                raise RuntimeError(
                    f"Colab stop failed (exit={stop_proc.returncode}): "
                    f"{stop_proc.stderr or stop_proc.stdout}"
                )
        return plan


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TensorRT 10 + CUPTI corpus profiler.")
    parser.add_argument(
        "--mode",
        choices=("local", "manifest", "colab", "aggregate", "diff"),
        required=True,
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--shard", default=None)
    parser.add_argument("--gpu", default="T4", help=f"Colab GPU ({', '.join(VALID_COLAB_GPUS)}).")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--include-ort-p50", action="store_true")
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
            if not path.name.startswith("_")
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

    if args.mode == "manifest":
        return _cmd_manifest(args)

    if args.mode == "colab":
        dispatch_colab_profiler(
            gpu=args.gpu,
            models=args.models,
            shard=args.shard,
            out_dir=args.out_dir,
            fp32=args.fp32,
            include_ort_p50=args.include_ort_p50,
            warmup_iters=args.warmup_iters,
            profile_iters=args.profile_iters,
            timeout_seconds=args.timeout,
            manifest_path=args.manifest,
        )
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
