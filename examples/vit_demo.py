# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-1301 slice 2: small ViT INT8 + AWQ/GPTQ Colab demo (tested module).

This module is the code the notebook runs. ``build_model`` constructs a
small Vision Transformer from plain torch modules (patch-embed conv,
learned class/position embeddings, transformer blocks with
``nn.MultiheadAttention`` + MLP, final norm and linear classification
head). ``run_demo`` simplifies the same seeded model under three
configurations that differ only in Markat's public opt-in flags —
(a) static INT8 QDQ baseline, (b) baseline + AWQ grid-searched scaling
(``QuantizationConfig.enable_awq_scaling``, MKT-303), (c) baseline +
GPTQ Hessian-compensated rounding (``QuantizationConfig.enable_gptq``,
MKT-302) — exports each ONNX artifact, executes it in ONNX Runtime,
and returns deterministic observables per configuration (artifact
bytes, scheme assignments, AWQ/GPTQ rewrite-event counts from the
simplification report, and output parity against the original FP32
PyTorch model on a fixed seeded input). ``render_summary_table``
formats the summary as compact Markdown tables for notebooks and
terminals. ``tests/test_examples_vit_smoke.py`` gates this exact path
in CI; the notebook in ``examples/02_vit_awq_gptq.ipynb`` only calls it.

Weights are randomly initialized (seeded); there is no pretrained
checkpoint and no accuracy claim. The numbers are output fidelity on
seeded synthetic inputs — a mechanics/size/parity demonstration of
the INT8, AWQ, and GPTQ paths, not benchmark accuracy. AWQ and GPTQ
are genuinely opt-in searches: AWQ only fires when a searched scale
strictly beats unscaled quantization on the calibration profile, and
GPTQ only compensates layers that carry a calibration Hessian on a
supported scheme; the reported event counts are measured, so a model
or seed where a search finds nothing honestly reports zero events
and the plain INT8 result.

Availability: the AWQ/GPTQ opt-in flags landed after markat 0.4.1, so
an older installed markat rejects the AWQ/GPTQ variant configs at
construction (``TypeError``/``AttributeError``). ``run_demo`` records
such a variant as ``status="unavailable"`` with the reason in
``note`` (all measurement fields ``None``, never zeros) and continues
with the remaining variants; the baseline INT8 variant, which needs
only long-standing APIs, always runs. The rendered table shows
unavailable rows explicitly with their reasons.

Sizing: the defaults (``embed_dim=96``, ``depth=3``, image 32x32,
patch 8x8) are sized so the three-configuration notebook path runs
quickly on a plain CPU runtime; ``build_model`` parameters shrink it
to the tiny configuration the CI smoke test uses.

Dependencies: ``markat`` (which brings torch and onnxruntime). No
timing is ever asserted; ``__main__`` prints one recorded wall-clock
line for the operator's information only.

Run from the repository root::

    python examples/vit_demo.py [--seed N] [--output-dir DIR]
        [--embed-dim N] [--depth N] [--image-size N] [--patch-size N]
"""

from __future__ import annotations

import argparse
import copy
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.config import QuantScheme, QuantizationConfig, SimplificationConfig
from markat.report import FidelityMetrics

__all__ = [
    "CONFIG_VARIANTS",
    "DEFAULT_DEPTH",
    "DEFAULT_EMBED_DIM",
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_INPUT_SHAPE",
    "DEFAULT_NUM_CLASSES",
    "DEFAULT_NUM_HEADS",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_SEED",
    "TinyViT",
    "build_model",
    "build_simplification_config",
    "main",
    "render_summary_table",
    "run_demo",
]

DEFAULT_SEED = 1301
#: Notebook-sized defaults: small enough that simplify + export for all
#: three configurations runs in well under two minutes on a CPU runtime.
DEFAULT_EMBED_DIM = 96
DEFAULT_DEPTH = 3
DEFAULT_NUM_HEADS = 4
DEFAULT_IMAGE_SIZE = 32
DEFAULT_PATCH_SIZE = 8
DEFAULT_NUM_CLASSES = 10
DEFAULT_INPUT_SHAPE: tuple[int, ...] = (1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)

#: The three configurations ``run_demo`` compares, in report order.
CONFIG_VARIANTS: tuple[str, ...] = ("base", "awq", "gptq")

_LABELS = {
    "base": "INT8_STATIC_QDQ (baseline)",
    "awq": "INT8_STATIC_QDQ + AWQ",
    "gptq": "INT8_STATIC_QDQ + GPTQ",
}

#: Opt-in flag each non-baseline variant needs, for the unavailable note.
_VARIANT_FLAG = {
    "awq": ("enable_awq_scaling", "AWQ"),
    "gptq": ("enable_gptq", "GPTQ"),
}


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


class _TransformerBlock(nn.Module):
    """Pre-norm transformer block: MHA sub-block + MLP sub-block."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.ln1(x)
        attn_out, _ = self.attn(hidden, hidden, hidden, need_weights=False)
        x = x + attn_out
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class TinyViT(nn.Module):
    """Small Vision Transformer for images of one fixed square size.

    Patch embedding is a strided conv; a learned class token and
    positional embedding are prepended/added; the classification head
    reads the class token after the final LayerNorm. Random init only
    (seeded by the caller, exactly as ``torchvision`` models are in
    slice 1) — no pretrained weights exist for this architecture.
    """

    def __init__(
        self,
        *,
        embed_dim: int = DEFAULT_EMBED_DIM,
        depth: int = DEFAULT_DEPTH,
        num_heads: int = DEFAULT_NUM_HEADS,
        image_size: int = DEFAULT_IMAGE_SIZE,
        patch_size: int = DEFAULT_PATCH_SIZE,
        num_classes: int = DEFAULT_NUM_CLASSES,
        mlp_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = _positive_int("embed_dim", embed_dim)
        self.depth = _positive_int("depth", depth)
        self.num_heads = _positive_int("num_heads", num_heads)
        self.image_size = _positive_int("image_size", image_size)
        self.patch_size = _positive_int("patch_size", patch_size)
        self.num_classes = _positive_int("num_classes", num_classes)
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by "
                f"patch_size ({self.patch_size})"
            )
        self.mlp_dim = (
            4 * self.embed_dim if mlp_dim is None else _positive_int("mlp_dim", mlp_dim)
        )
        num_patches = (self.image_size // self.patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.empty(1, num_patches + 1, self.embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            _TransformerBlock(self.embed_dim, self.num_heads, self.mlp_dim)
            for _ in range(self.depth)
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens[:, 0]))


def build_model(
    *,
    embed_dim: int = DEFAULT_EMBED_DIM,
    depth: int = DEFAULT_DEPTH,
    num_heads: int = DEFAULT_NUM_HEADS,
    image_size: int = DEFAULT_IMAGE_SIZE,
    patch_size: int = DEFAULT_PATCH_SIZE,
    num_classes: int = DEFAULT_NUM_CLASSES,
    mlp_dim: int | None = None,
) -> TinyViT:
    """Build a randomly initialized ``TinyViT`` in eval mode on CPU.

    No network access and no pretrained weights: the caller seeds
    torch first (``run_demo`` does when it builds the model itself),
    so initialization is reproducible. Invalid size combinations
    (non-positive dimensions, ``embed_dim`` not divisible by
    ``num_heads``, ``image_size`` not divisible by ``patch_size``)
    raise ``ValueError``.
    """
    return TinyViT(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        image_size=image_size,
        patch_size=patch_size,
        num_classes=num_classes,
        mlp_dim=mlp_dim,
    ).eval()


def build_simplification_config(variant: str = "base") -> SimplificationConfig:
    """Demo config for one variant: FP32 + static INT8 QDQ candidates.

    Mirrors ``_int8_config()`` in ``examples/resnet_int8_demo.py``:
    restricting the candidate set to FP32 + INT8_STATIC_QDQ makes the
    demo scheme the scheme the planner actually considers, while the
    per-layer assignment stays the planner's. The variants differ
    only in Markat's public opt-in flags — ``"awq"`` sets
    ``QuantizationConfig.enable_awq_scaling=True`` (MKT-303,
    ``src/markat/config.py``) and ``"gptq"`` sets
    ``QuantizationConfig.enable_gptq=True`` (MKT-302); every other
    setting stays at its production default. No explicit target
    backend: the generic ONNX Runtime CPU profile is the honest
    target for a CPU demo that must run anywhere.
    """
    flags: dict[str, bool] = {}
    if variant == "awq":
        flags["enable_awq_scaling"] = True
    elif variant == "gptq":
        flags["enable_gptq"] = True
    elif variant != "base":
        raise ValueError(
            f"unknown config variant {variant!r}; expected one of {CONFIG_VARIANTS}"
        )
    return SimplificationConfig(
        quantization=QuantizationConfig(
            candidate_schemes=[QuantScheme.FP32, QuantScheme.INT8_STATIC_QDQ],
            **flags,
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

    This is the "before" artifact: what shipping the untouched PyTorch
    model costs in bytes, produced exactly as in slice 1 (dynamo
    exporter, opset 19, ONNX checker enforced). It runs before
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


def _event_rollup(report: Any, rule_name: str) -> tuple[int, int, str | None]:
    """Count events of one rule; return (events, target nodes, description)."""
    events = [e for e in report.rewrites if e.rule_name == rule_name]
    targets = sum(len(e.target_nodes) for e in events)
    description = events[0].description if events else None
    return len(events), targets, description


def _unavailable_config(variant: str, exc: BaseException) -> dict[str, Any]:
    """Per-variant record for an opt-in the installed markat rejects.

    Every measurement field is ``None`` (never a zero that could be
    misread as a measurement); the reason — including the literal
    construction error — travels in ``note`` so the rendered table
    and any caller can show exactly why this variant did not run.
    """
    flag, feature = _VARIANT_FLAG[variant]
    return {
        "name": variant,
        "label": _LABELS[variant],
        "status": "unavailable",
        "note": (
            f"installed markat lacks {flag} ({feature} requires a release "
            f"containing AWQ/GPTQ); {type(exc).__name__}: {exc}"
        ),
        "artifact_bytes": None,
        "onnx_nodes": None,
        "bytes_ratio_vs_fp32": None,
        "fx_nodes_before": None,
        "fx_nodes_after": None,
        "quantized_layers": None,
        "int8_layers": None,
        "scheme_counts": {},
        "awq_events": None,
        "awq_target_nodes": None,
        "awq_description": None,
        "gptq_events": None,
        "gptq_layers": None,
        "gptq_description": None,
        "onnx_checker_passed": None,
        "ort_outputs_finite": None,
        "max_abs_diff": None,
        "mean_abs_diff": None,
        "relative_l2": None,
        "cosine_similarity": None,
        "sqnr_db": None,
        "fusion_audit": {},
        "artifact_path": None,
    }


def run_demo(
    model: nn.Module | None = None,
    *,
    seed: int = DEFAULT_SEED,
    embed_dim: int = DEFAULT_EMBED_DIM,
    depth: int = DEFAULT_DEPTH,
    num_heads: int = DEFAULT_NUM_HEADS,
    image_size: int = DEFAULT_IMAGE_SIZE,
    patch_size: int = DEFAULT_PATCH_SIZE,
    num_classes: int = DEFAULT_NUM_CLASSES,
    mlp_dim: int | None = None,
    input_shape: tuple[int, ...] | None = None,
    num_calibration_batches: int = 3,
    include_fp32_baseline: bool = True,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Simplify, export, and execute one model under the three demo configs.

    The reference output is captured from the original FP32 model
    *before* any simplification, and every configuration's parity is
    computed against that reference after executing its written ONNX
    artifact in ONNX Runtime — so the reported SQNR/max-abs-diff
    describe the shipped artifacts vs the untouched model, not vs
    Markat's own simplified torch graphs. Each variant simplifies a
    fresh deep copy of the caller model with the same seeded
    calibration batches, so the three runs are independent and
    comparable; AWQ/GPTQ, when their searches fire, are plain
    weight-scaling / weight-rounding choices on the same INT8 grid,
    so artifact sizes stay in the baseline's neighborhood.

    Both opt-ins consume the calibration profile: ``calibration_data``
    is always supplied (seeded synthetic batches; the first doubles
    as the example input), which is also what lets the GPTQ profiler
    accumulate per-layer Hessians. Without a profile both searches
    are no-ops (AWQ returns no event, GPTQ rounds-to-nearest) — see
    ``QuantizationConfig`` in ``src/markat/config.py``.

    Availability degradation: the AWQ/GPTQ flags postdate markat
    0.4.1, so on an older installed markat, constructing an AWQ/GPTQ
    variant config raises ``TypeError``/``AttributeError``. Only that
    construction is caught, per non-baseline variant: the variant is
    recorded with ``status="unavailable"`` and the reason in ``note``
    (measurement fields ``None``) and the remaining variants still
    run. The baseline variant is never degraded this way — a failure
    to construct it propagates, since the demo cannot measure
    anything without it. Failures inside ``simplify``/export are
    never caught here.

    Args:
        model: Optional caller-built model (used as-is, switched to
            eval mode). When ``None``, a ``TinyViT`` is built via
            ``build_model`` after seeding torch with ``seed`` so
            random initialization is reproducible. The size
            parameters are ignored when ``model`` is given.
        seed: Seeds both the internal model build and (via a
            dedicated ``torch.Generator``) the example/calibration
            inputs, so the inputs are identical regardless of prior
            global RNG state.
        embed_dim/depth/num_heads/image_size/patch_size/num_classes/
            mlp_dim: ``TinyViT`` sizing, only used when ``model`` is
            ``None``.
        input_shape: Shape of the seeded example and calibration
            inputs; defaults to ``(1, 3, image_size, image_size)``
            for a built model, or to the caller model's
            ``image_size`` attribute when one is present. A ViT's
            positional embedding fixes the accepted image size, so a
            spatial mismatch against a ``TinyViT`` raises
            ``ValueError`` instead of failing obscurely in export.
        num_calibration_batches: Number of seeded calibration tensors
            (must be >= 1); the first one doubles as the example input.
        include_fp32_baseline: Also export the plain-torch FP32
            baseline artifact for the before/after byte contrast.
        output_dir: Directory for the written artifacts. When
            ``None``, a fresh temporary directory is created and its
            paths are reported in the summary (contents persist for
            the session).

    Returns:
        Summary dict with model/input/output provenance, the FP32
        baseline bytes/nodes, and a ``configs`` mapping variant name
        (``"base"``/``"awq"``/``"gptq"``) to per-config observables:
        artifact bytes and nodes, bytes ratio vs the FP32 baseline,
        FX node counts, scheme counts, AWQ/GPTQ event counts (and
        GPTQ compensated-layer counts) from the simplification
        report, fusion audit, parity metrics vs the pre-simplify
        FP32 reference, checker/finite flags, and the artifact path.
        Every per-config dict also carries ``status`` (``"ok"`` for a
        measured variant, ``"unavailable"`` when the installed
        markat rejected that variant's config construction) and
        ``note`` (``None`` when ok, else the degradation reason);
        unavailable variants carry ``None`` for every measurement.
    """
    if isinstance(num_calibration_batches, bool) or not isinstance(
        num_calibration_batches, int
    ) or num_calibration_batches < 1:
        raise ValueError(
            f"num_calibration_batches must be an int >= 1, got {num_calibration_batches!r}"
        )

    if model is None:
        torch.manual_seed(seed)
        model = build_model(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            image_size=image_size,
            patch_size=patch_size,
            num_classes=num_classes,
            mlp_dim=mlp_dim,
        )
        shape = (
            (1, 3, model.image_size, model.image_size)
            if input_shape is None
            else tuple(input_shape)
        )
    else:
        model_image_size = getattr(model, "image_size", None)
        if input_shape is None:
            input_shape = (
                (1, 3, model_image_size, model_image_size)
                if isinstance(model_image_size, int)
                else DEFAULT_INPUT_SHAPE
            )
        shape = tuple(input_shape)
    model.eval()
    if (
        not shape
        or any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 1 for dim in shape)
        or len(shape) != 4
        or shape[1] != 3
    ):
        raise ValueError(
            f"input_shape must be (batch, 3, height, width) positive ints, got {shape!r}"
        )
    model_image_size = getattr(model, "image_size", None)
    if isinstance(model_image_size, int) and (shape[2] != model_image_size or shape[3] != model_image_size):
        raise ValueError(
            f"input_shape spatial dims {shape[2:]} must equal the model's "
            f"image_size {model_image_size} (fixed positional embedding), got {shape!r}"
        )

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(tempfile.mkdtemp(prefix=f"markat_{_slug(model)}_demo_"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(model)
    fp32_path = out_dir / f"{slug}_fp32.onnx"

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

    configs: dict[str, Any] = {}
    output_shape: list[int] = []
    for variant in CONFIG_VARIANTS:
        try:
            variant_config = build_simplification_config(variant)
        except (TypeError, AttributeError) as exc:
            if variant == "base":
                raise
            configs[variant] = _unavailable_config(variant, exc)
            continue
        gm, report = markat.simplify(
            copy.deepcopy(model),
            example_inputs=example,
            calibration_data=calibration,
            config=variant_config,
        )
        artifact_path = out_dir / f"{slug}_{variant}.onnx"
        _proto, export_report = markat.export_onnx(
            gm, example, output_path=artifact_path, verify_ort=True
        )
        if not export_report.onnx_checker_passed:
            raise RuntimeError(
                f"{variant} export failed the ONNX checker: {artifact_path}"
            )

        ort_output = _ort_output(artifact_path, example)
        output_shape = list(ort_output.shape)
        fidelity = FidelityMetrics.compute(reference, ort_output)
        scheme_counts = Counter(
            decision.scheme.value for decision in report.quantization_map.values()
        )
        awq_events, awq_targets, awq_description = _event_rollup(
            report, "awq_grid_searched_scaling"
        )
        gptq_events, gptq_layers, gptq_description = _event_rollup(
            report, "gptq_hessian_compensation"
        )
        artifact_bytes = int(export_report.model_size_bytes)
        configs[variant] = {
            "name": variant,
            "label": _LABELS[variant],
            "status": "ok",
            "note": None,
            "artifact_bytes": artifact_bytes,
            "onnx_nodes": int(export_report.total_nodes),
            "bytes_ratio_vs_fp32": (artifact_bytes / fp32_bytes) if fp32_bytes else None,
            "fx_nodes_before": int(report.before.num_nodes),
            "fx_nodes_after": int(report.after.num_nodes),
            "quantized_layers": len(report.quantization_map),
            "int8_layers": int(scheme_counts.get(QuantScheme.INT8_STATIC_QDQ.value, 0)),
            "scheme_counts": dict(scheme_counts),
            "awq_events": awq_events,
            "awq_target_nodes": awq_targets,
            "awq_description": awq_description,
            "gptq_events": gptq_events,
            "gptq_layers": gptq_layers,
            "gptq_description": gptq_description,
            "onnx_checker_passed": bool(export_report.onnx_checker_passed),
            "ort_outputs_finite": bool(torch.isfinite(ort_output).all().item()),
            "max_abs_diff": fidelity.max_abs_error,
            "mean_abs_diff": fidelity.mean_abs_error,
            "relative_l2": fidelity.relative_l2_error,
            "cosine_similarity": fidelity.cosine_similarity,
            "sqnr_db": fidelity.sqnr_db,
            "fusion_audit": dict(export_report.fusion_audit),
            "artifact_path": str(artifact_path),
        }

    model_config = {
        name: getattr(model, name)
        for name in (
            "embed_dim",
            "depth",
            "num_heads",
            "image_size",
            "patch_size",
            "num_classes",
            "mlp_dim",
        )
        if hasattr(model, name)
    }

    return {
        "model": type(model).__name__,
        "seed": seed,
        "model_config": model_config,
        "config_variants": list(CONFIG_VARIANTS),
        "input_shape": list(shape),
        "calibration_batches": num_calibration_batches,
        "output_shape": output_shape,
        "fp32_baseline_bytes": fp32_bytes,
        "fp32_baseline_nodes": fp32_nodes,
        "fp32_baseline_path": str(fp32_path) if fp32_bytes is not None else None,
        "configs": configs,
    }


def _fmt_bytes(value: int | None) -> str:
    return "n/a (skipped)" if value is None else f"{value:,}"


def render_summary_table(summary: dict[str, Any]) -> str:
    """Format a ``run_demo`` summary as compact Markdown tables."""
    ratio_texts = {
        name: (
            "n/a (skipped)"
            if cfg["bytes_ratio_vs_fp32"] is None
            else f"{cfg['bytes_ratio_vs_fp32']:.3f}"
        )
        for name, cfg in summary["configs"].items()
    }
    lines = [
        "| Metric | Value |",
        "|---|---|",
        f"| Model | {summary['model']} |",
        f"| Input shape | {summary['input_shape']} |",
        f"| Output shape | {summary['output_shape']} |",
        f"| FP32 baseline artifact (bytes) | {_fmt_bytes(summary['fp32_baseline_bytes'])} |",
        f"| FP32 baseline ONNX nodes | {summary['fp32_baseline_nodes']} |",
        "",
        "| Config | Artifact bytes | vs FP32 | SQNR (dB) | Max abs diff | "
        "Cosine | Rel L2 | INT8 layers | AWQ events | GPTQ events (layers) | "
        "Checker | ORT finite |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in summary["config_variants"]:
        cfg = summary["configs"][name]
        if cfg.get("status") == "unavailable":
            # Explicit unavailable row: the word, never zeros that
            # could be misread as measurements.
            lines.append(
                f"| {cfg['label']} | unavailable | unavailable | unavailable | "
                "unavailable | unavailable | unavailable | unavailable | "
                "unavailable | unavailable | unavailable | unavailable |"
            )
        else:
            lines.append(
                f"| {cfg['label']} | {cfg['artifact_bytes']:,} | {ratio_texts[name]} | "
                f"{cfg['sqnr_db']:.2f} | {cfg['max_abs_diff']:.4f} | "
                f"{cfg['cosine_similarity']:.6f} | {cfg['relative_l2']:.4f} | "
                f"{cfg['int8_layers']} of {cfg['quantized_layers']} planned | "
                f"{cfg['awq_events']} | {cfg['gptq_events']} ({cfg['gptq_layers']}) | "
                f"{cfg['onnx_checker_passed']} | {cfg['ort_outputs_finite']} |"
            )
    for name in summary["config_variants"]:
        cfg = summary["configs"][name]
        if cfg.get("status") == "unavailable":
            lines.append("")
            lines.append(f"- {cfg['label']}: {cfg['note']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vit_demo",
        description=(
            "Small ViT -> Markat INT8_STATIC_QDQ simplify (+ AWQ / + GPTQ "
            "opt-ins) + ONNX export + ONNX Runtime execution, with "
            "deterministic parity observables per configuration."
        ),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for written artifacts (default: a fresh temporary directory)",
    )
    parser.add_argument("--embed-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument("--num-heads", type=int, default=DEFAULT_NUM_HEADS)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--num-classes", type=int, default=DEFAULT_NUM_CLASSES)
    args = parser.parse_args(argv)

    started = time.perf_counter()
    summary = run_demo(
        seed=args.seed,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        image_size=args.image_size,
        patch_size=args.patch_size,
        num_classes=args.num_classes,
        output_dir=args.output_dir,
    )
    elapsed = time.perf_counter() - started
    print(render_summary_table(summary))
    for name in summary["config_variants"]:
        cfg = summary["configs"][name]
        if cfg.get("status") == "unavailable":
            print(f"{name} artifact: unavailable ({cfg['note']})")
        else:
            print(f"{name} artifact: {cfg['artifact_path']}")
    if summary["fp32_baseline_path"] is not None:
        print(f"FP32 baseline artifact: {summary['fp32_baseline_path']}")
    # Recorded-only operator information: machine-dependent, never asserted.
    print(f"Recorded wall time: {elapsed:.1f}s (machine-dependent; recorded only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
