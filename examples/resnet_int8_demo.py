# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1301 slice 1: ResNet-18 INT8 Colab demo (tested module, thin notebook).

This module is the code the notebook runs. ``build_model`` constructs a
torchvision ResNet-18, ``run_demo`` simplifies it with Markat's static INT8
QDQ planning, exports ONNX, executes the artifact in ONNX Runtime, and
returns a dict of deterministic observables (artifact bytes, node counts,
per-layer scheme assignments, and output parity against the original FP32
PyTorch model on a fixed seeded input). ``render_summary_table`` formats
that dict as a compact Markdown table for notebooks and terminals.
``tests/test_examples_smoke.py`` gates this exact path in CI; the notebook
in ``examples/01_resnet18_int8.ipynb`` only calls it.

Numbers are fidelity on randomly initialized weights (or ImageNet weights
when ``pretrained=True``) fed seeded noise inputs — they demonstrate the
compiler's size/parity trade-off, not ImageNet accuracy. The default input
is ``(1, 3, 64, 64)`` so the demo stays fast on a plain CPU runtime; the
architecture is fully convolutional with adaptive pooling, so a full-size
``(1, 3, 224, 224)`` input can be passed via ``input_shape``.

Dependencies: ``markat`` (which brings torch and onnxruntime), plus
``torchvision`` for the model zoo — torchvision is not a Markat dependency,
so it is imported lazily with an install hint, as is onnxruntime's file
handling in the baseline export. No timing is ever asserted; ``__main__``
prints one recorded wall-clock line for the operator's information only.

Run from the repository root::

    python examples/resnet_int8_demo.py [--pretrained] [--seed N]
        [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

import markat
from markat.config import QuantScheme, QuantizationConfig, SimplificationConfig
from markat.report import FidelityMetrics

__all__ = [
    "DEFAULT_INPUT_SHAPE",
    "DEFAULT_SEED",
    "build_model",
    "main",
    "render_summary_table",
    "run_demo",
]

DEFAULT_SEED = 1301
#: 64x64 keeps the CPU demo (and its CI smoke test) at a few seconds; the
#: ResNet accepts any spatial size, including full-size 224x224 inputs.
DEFAULT_INPUT_SHAPE: tuple[int, ...] = (1, 3, 64, 64)


def build_model(pretrained: bool = False) -> nn.Module:
    """Build torchvision ResNet-18 in eval mode on CPU.

    ``pretrained=False`` (the default) uses random initialization and never
    touches the network, which is what CI and the headless notebook run use.
    ``pretrained=True`` loads the ImageNet-1K V1 weights and downloads them
    on first use — only appropriate in an interactive session.
    """
    try:
        import torchvision
    except ImportError as exc:
        raise ImportError(
            "torchvision is required to build ResNet-18 (pip install torchvision); "
            "it is preinstalled in Colab but is not a markat dependency"
        ) from exc
    weights = (
        torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    )
    return torchvision.models.resnet18(weights=weights).eval()


def _int8_config() -> SimplificationConfig:
    """Demo config: FP32 + static INT8 QDQ candidates, defaults otherwise.

    Mirrors ``markat_config()`` in ``benchmarks/acceleration_report.py``:
    restricting the candidate set to FP32 + INT8_STATIC_QDQ makes the scheme
    named in the demo the scheme the planner actually considers, while the
    per-layer assignment (recorded in the summary) stays the planner's.
    No explicit target backend: the generic ONNX Runtime CPU profile is the
    honest target for a CPU demo that must run anywhere.
    """
    return SimplificationConfig(
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ]
        )
    )


def _primary_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    raise ValueError(f"expected a tensor output, got {type(output).__name__}")


def _slug(model: nn.Module) -> str:
    return type(model).__name__.lower()


def _export_fp32_baseline(
    model: nn.Module, example: torch.Tensor, path: Path
) -> int:
    """Export the original FP32 model with plain torch.onnx; return node count.

    This is the "before" artifact: what shipping the untouched PyTorch model
    costs in bytes, produced exactly as in ``benchmarks/acceleration_report.py``
    (dynamo exporter, opset 19, ONNX checker enforced). It runs before
    simplification so the baseline comes from the pristine caller model.
    """
    try:
        import onnx
    except ImportError as exc:
        raise ImportError("onnx is required for the FP32 baseline export") from exc
    program = torch.onnx.export(model, example, dynamo=True, opset_version=19)
    program.save(str(path))
    proto = onnx.load(str(path), load_external_data=False)
    try:
        onnx.checker.check_model(proto)
        return len(proto.graph.node)
    finally:
        del proto


def _ort_output(path: Path, example: torch.Tensor) -> torch.Tensor:
    """Execute a written ONNX artifact on the CPU provider; return output 0."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required to execute the exported artifact "
            "(install markat, which depends on onnxruntime)"
        ) from exc
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: example.detach().cpu().numpy()})
    if not outputs:
        raise ValueError(f"ONNX artifact {path} produced no outputs")
    return torch.from_numpy(outputs[0])


def run_demo(
    model: nn.Module | None = None,
    *,
    pretrained: bool = False,
    seed: int = DEFAULT_SEED,
    input_shape: tuple[int, ...] = DEFAULT_INPUT_SHAPE,
    num_calibration_batches: int = 3,
    include_fp32_baseline: bool = True,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Simplify, export, and execute one model; return deterministic observables.

    The reference output is captured from the original FP32 model *before*
    simplification, and parity is computed against that reference after
    executing the written INT8 artifact in ONNX Runtime — so the reported
    SQNR/max-abs-diff describe the shipped artifact vs the untouched model,
    not vs Markat's own simplified torch graph.

    Args:
        model: Optional caller-built model (used as-is, switched to eval
            mode). When ``None``, a ResNet-18 is built via ``build_model``
            after seeding torch with ``seed`` so random initialization is
            reproducible. ``pretrained`` is ignored when ``model`` is given.
        pretrained: Only used when ``model is None``; see ``build_model``.
        seed: Seeds both the internal model build and (via a dedicated
            ``torch.Generator``) the example/calibration inputs, so the
            inputs are identical regardless of prior global RNG state.
        input_shape: Shape of the seeded example and calibration inputs.
        num_calibration_batches: Number of seeded calibration tensors
            (must be >= 1); the first one doubles as the example input.
        include_fp32_baseline: Also export the plain-torch FP32 baseline
            artifact for the before/after byte and node contrast.
        output_dir: Directory for the written artifacts. When ``None``, a
            fresh temporary directory is created and its paths are reported
            in the summary (contents persist for the session).

    Returns:
        Summary dict with artifact bytes/nodes before and after, FX graph
        node counts, per-scheme layer counts, fusion audit, output shape,
        parity metrics (``sqnr_db``, ``max_abs_diff``, ``cosine_similarity``,
        ``relative_l2``), finite-output and checker flags, and artifact paths.
    """
    shape = tuple(input_shape)
    if not shape or any(
        not isinstance(dim, int) or isinstance(dim, bool) or dim < 1 for dim in shape
    ):
        raise ValueError(f"input_shape must be non-empty positive ints, got {input_shape!r}")
    if num_calibration_batches < 1:
        raise ValueError(
            f"num_calibration_batches must be >= 1, got {num_calibration_batches}"
        )

    if model is None:
        torch.manual_seed(seed)
        model = build_model(pretrained=pretrained)
    model.eval()

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(tempfile.mkdtemp(prefix=f"markat_{_slug(model)}_demo_"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(model)
    fp32_path = out_dir / f"{slug}_fp32.onnx"
    int8_path = out_dir / f"{slug}_int8.onnx"

    generator = torch.Generator()
    generator.manual_seed(seed)
    calibration = [
        torch.randn(shape, generator=generator)
        for _ in range(num_calibration_batches)
    ]
    example = calibration[0]
    with torch.no_grad():
        reference = _primary_output(model(example)).detach().clone()

    fp32_bytes: int | None = None
    fp32_nodes: int | None = None
    if include_fp32_baseline:
        fp32_nodes = _export_fp32_baseline(model, example, fp32_path)
        fp32_bytes = fp32_path.stat().st_size

    gm, report = markat.simplify(
        model,
        example_inputs=example,
        calibration_data=calibration,
        config=_int8_config(),
    )
    _proto, export_report = markat.export_onnx(
        gm, example, output_path=int8_path, verify_ort=True
    )
    if not export_report.onnx_checker_passed:
        raise RuntimeError(f"INT8 export failed the ONNX checker: {int8_path}")

    ort_output = _ort_output(int8_path, example)
    fidelity = FidelityMetrics.compute(reference, ort_output)
    scheme_counts = Counter(
        decision.scheme.value for decision in report.quantization_map.values()
    )
    int8_bytes = int(export_report.model_size_bytes)

    return {
        "model": type(model).__name__,
        "seed": seed,
        "input_shape": list(shape),
        "calibration_batches": num_calibration_batches,
        "output_shape": list(ort_output.shape),
        "fp32_baseline_bytes": fp32_bytes,
        "fp32_baseline_nodes": fp32_nodes,
        "int8_bytes": int8_bytes,
        "int8_nodes": int(export_report.total_nodes),
        "bytes_ratio": (int8_bytes / fp32_bytes) if fp32_bytes else None,
        "fx_nodes_before": int(report.before.num_nodes),
        "fx_nodes_after": int(report.after.num_nodes),
        "quantized_layers": len(report.quantization_map),
        "int8_layers": int(scheme_counts.get(QuantScheme.INT8_STATIC_QDQ.value, 0)),
        "scheme_counts": dict(scheme_counts),
        "onnx_checker_passed": bool(export_report.onnx_checker_passed),
        "ort_outputs_finite": bool(torch.isfinite(ort_output).all().item()),
        "max_abs_diff": fidelity.max_abs_error,
        "mean_abs_diff": fidelity.mean_abs_error,
        "relative_l2": fidelity.relative_l2_error,
        "cosine_similarity": fidelity.cosine_similarity,
        "sqnr_db": fidelity.sqnr_db,
        "fusion_audit": dict(export_report.fusion_audit),
        "fp32_baseline_path": str(fp32_path) if fp32_bytes is not None else None,
        "int8_path": str(int8_path),
    }


def _fmt_bytes(value: int | None) -> str:
    return "n/a (skipped)" if value is None else f"{value:,}"


def render_summary_table(summary: dict[str, Any]) -> str:
    """Format a ``run_demo`` summary as a compact Markdown table."""
    ratio = summary["bytes_ratio"]
    ratio_text = "n/a (skipped)" if ratio is None else f"{ratio:.3f}"
    schemes = ", ".join(
        f"{name}: {count}" for name, count in sorted(summary["scheme_counts"].items())
    ) or "none"
    lines = [
        "| Metric | Value |",
        "|---|---|",
        f"| Model | {summary['model']} |",
        f"| Input shape | {summary['input_shape']} |",
        f"| Output shape | {summary['output_shape']} |",
        f"| FP32 baseline artifact (bytes) | {_fmt_bytes(summary['fp32_baseline_bytes'])} |",
        f"| Markat INT8 artifact (bytes) | {_fmt_bytes(summary['int8_bytes'])} |",
        f"| Bytes ratio (INT8 / FP32) | {ratio_text} |",
        f"| FP32 baseline ONNX nodes | {summary['fp32_baseline_nodes']} |",
        f"| Markat INT8 ONNX nodes | {summary['int8_nodes']} |",
        f"| FX graph nodes (simplify) | {summary['fx_nodes_before']} -> {summary['fx_nodes_after']} |",
        f"| INT8_STATIC_QDQ layers | {summary['int8_layers']} of {summary['quantized_layers']} planned |",
        f"| Scheme counts | {schemes} |",
        f"| Output SQNR vs FP32 torch (dB) | {summary['sqnr_db']:.2f} |",
        f"| Max abs diff vs FP32 torch | {summary['max_abs_diff']:.4f} |",
        f"| Cosine similarity vs FP32 torch | {summary['cosine_similarity']:.6f} |",
        f"| Relative L2 vs FP32 torch | {summary['relative_l2']:.4f} |",
        f"| ONNX checker passed | {summary['onnx_checker_passed']} |",
        f"| ORT outputs finite | {summary['ort_outputs_finite']} |",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="resnet_int8_demo",
        description=(
            "ResNet-18 -> Markat INT8_STATIC_QDQ simplify + ONNX export + "
            "ONNX Runtime execution, with deterministic parity observables."
        ),
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="load ImageNet-1K V1 weights (downloads on first use; default is random init)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for written artifacts (default: a fresh temporary directory)",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    summary = run_demo(
        pretrained=args.pretrained, seed=args.seed, output_dir=args.output_dir
    )
    elapsed = time.perf_counter() - started
    print(render_summary_table(summary))
    print(f"INT8 artifact: {summary['int8_path']}")
    if summary["fp32_baseline_path"] is not None:
        print(f"FP32 baseline artifact: {summary['fp32_baseline_path']}")
    # Recorded-only operator information: machine-dependent, never asserted.
    print(f"Recorded wall time: {elapsed:.1f}s (machine-dependent; recorded only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
