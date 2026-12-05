"""Golden regression suite for real torchvision architectures.

Runs ``markat.simplify`` end-to-end on three real architectures (random
initialization, ``weights=None``, no downloads) and asserts two things:

1. A checked-in structural signature of the optimized graph
   (``tests/golden/real_models/<model>.json``) covering the graph nodes,
   the remaining module inventory, aggregated rewrite events, cost-model
   stats, and numerical fidelity. Regenerate with ``MARKAT_UPDATE_GOLDENS=1``.
2. Numerical parity of the optimized graph against the original model
   (atol=1e-5) and matching output shapes.

The signatures intentionally exclude generated node names, weight values,
and ``gm.code``: they exist to catch pass/graph regressions, not formatting.
"""

from __future__ import annotations

import difflib
import json
import math
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torchvision
from torchvision.models.convnext import LayerNorm2d

import markat
from markat.config import QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.ir.ops_registry import lookup_op
from markat.report import GraphStats, SimplificationReport

SEED = 1234
INPUT_SHAPE = (1, 3, 128, 128)
GOLDEN_DIR = Path(__file__).parent / "golden" / "real_models"
UPDATE_ENV_VAR = "MARKAT_UPDATE_GOLDENS"

_MODEL_BUILDERS: dict[str, Callable[[], nn.Module]] = {
    "resnet18": lambda: torchvision.models.resnet18(weights=None),
    "convnext_tiny": lambda: torchvision.models.convnext_tiny(weights=None),
    "vit_b_32": lambda: torchvision.models.vit_b_32(weights=None, image_size=128),
}


def _golden_config() -> SimplificationConfig:
    """Config for the golden suite.

    Structure passes that depend on weight *values* (block-diagonal
    detection, low-rank SVD) are disabled: random zero-initialized heads can
    trigger degenerate structure detection, and the goldens should capture
    architecture-driven passes (Conv/BN folding, LayerNorm absorption, MHA
    decomposition), not weight-dependent rewrites. Quantization stays off to
    keep the goldens fast and deterministic.
    """
    return SimplificationConfig(
        quantization=QuantizationConfig(enabled=False),
        structural=StructuralConfig(
            enabled=True,
            enable_block_diagonal_linear=False,
            enable_low_rank_svd=False,
        ),
    )


def _json_scalar(value: Any) -> Any:
    """Convert a config value to a JSON-stable representation."""
    if isinstance(value, (tuple, list)):
        return [_json_scalar(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, str):
        return value
    return str(value)


def _module_config(mod: nn.Module) -> dict[str, Any]:
    """Structural config of one module instance (no weights, no names)."""
    # Markat structural modules first: they are nn.Module subclasses that do
    # not derive from the nn primitives below.
    if isinstance(mod, markat.DecomposedFastAttention):
        return {
            "embed_dim": mod.embed_dim,
            "num_heads": mod.num_heads,
            "is_causal": mod.is_causal,
            "batch_first": mod.batch_first,
            "return_tuple": mod.return_tuple,
        }
    if isinstance(mod, markat.BlockDiagonalLinear):
        return {
            "num_blocks": mod.num_blocks,
            "block_in": mod.block_in,
            "block_out": mod.block_out,
            "bias": mod.bias is not None,
        }
    if isinstance(mod, markat.LowRankLinear):
        return {
            "in_features": mod.in_features,
            "out_features": mod.out_features,
            "rank": mod.rank,
            "bias": mod.proj_up.bias is not None,
        }
    if isinstance(mod, LayerNorm2d):
        # LayerNorm2d subclasses nn.LayerNorm, so it must be checked first.
        return {
            "normalized_shape": _json_scalar(mod.normalized_shape),
            "eps": mod.eps,
            "elementwise_affine": mod.elementwise_affine,
        }
    if isinstance(mod, nn.LayerNorm):
        return {
            "normalized_shape": _json_scalar(mod.normalized_shape),
            "eps": mod.eps,
            "elementwise_affine": mod.elementwise_affine,
        }
    if isinstance(mod, nn.Linear):
        return {
            "in_features": mod.in_features,
            "out_features": mod.out_features,
            "bias": mod.bias is not None,
        }
    if isinstance(mod, nn.Conv2d):
        return {
            "in_channels": mod.in_channels,
            "out_channels": mod.out_channels,
            "kernel_size": _json_scalar(mod.kernel_size),
            "stride": _json_scalar(mod.stride),
            "padding": _json_scalar(mod.padding),
            "dilation": _json_scalar(mod.dilation),
            "groups": mod.groups,
            "bias": mod.bias is not None,
        }
    if isinstance(mod, nn.MultiheadAttention):
        return {
            "embed_dim": mod.embed_dim,
            "num_heads": mod.num_heads,
            "dropout": mod.dropout,
            "batch_first": mod.batch_first,
        }
    if isinstance(mod, nn.AdaptiveAvgPool2d):
        return {"output_size": _json_scalar(mod.output_size)}
    if isinstance(mod, nn.MaxPool2d):
        return {
            "kernel_size": _json_scalar(mod.kernel_size),
            "stride": _json_scalar(mod.stride),
            "padding": _json_scalar(mod.padding),
            "dilation": _json_scalar(mod.dilation),
            "ceil_mode": mod.ceil_mode,
        }
    if isinstance(mod, nn.GELU):
        return {"approximate": mod.approximate}
    if isinstance(mod, nn.ReLU):
        return {"inplace": mod.inplace}
    if isinstance(mod, nn.Flatten):
        return {"start_dim": mod.start_dim, "end_dim": mod.end_dim}
    # Unknown module type: fall back to its JSON-primitive attributes. This
    # keeps the inventory honest for module types this suite has not seen
    # while staying free of weights, buffers, and submodules.
    ignored = {"training", "dump_patches", "call_super_init"}
    config = {
        key: _json_scalar(value)
        for key, value in vars(mod).items()
        if key not in ignored
        and not key.startswith("_")
        and isinstance(value, (int, float, bool, str, tuple, list))
    }
    return dict(sorted(config.items()))


def _canonical_target(modules: dict[str, nn.Module], node: Any) -> str | None:
    """Canonical target name for one FX node (``None`` for ``get_attr``)."""
    descriptor = lookup_op(node)
    if descriptor is not None:
        return descriptor.name
    if node.op == "call_module":
        return type(modules[str(node.target)]).__name__
    if node.op == "call_method":
        return str(node.target)
    if node.op == "call_function":
        module = getattr(node.target, "__module__", None)
        qualname = getattr(node.target, "__qualname__", None)
        if qualname is None:
            return str(node.target)
        return f"{module}.{qualname}" if module else qualname
    return None


def _node_entries(gm: Any) -> list[dict[str, Any]]:
    """Signature of every non-placeholder/output node, in graph order."""
    modules = dict(gm.named_modules())
    entries: list[dict[str, Any]] = []
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        config = None
        if node.op == "call_module":
            config = _module_config(modules[str(node.target)])
        shape = node.meta.get("markat_shape")
        dtype = node.meta.get("markat_dtype")
        entries.append(
            {
                "op": node.op,
                "target": _canonical_target(modules, node),
                "config": config,
                "shape": (
                    [dim if isinstance(dim, int) else str(dim) for dim in shape]
                    if shape is not None
                    else None
                ),
                "dtype": str(dtype) if dtype is not None else None,
                "static_const": bool(node.meta.get("is_static_const", False)),
            }
        )
    return entries


def _module_inventory(gm: Any) -> list[dict[str, Any]]:
    """Sorted (type, config, count) inventory of the invoked modules."""
    modules = dict(gm.named_modules())
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for node in gm.graph.nodes:
        if node.op != "call_module":
            continue
        mod = modules[str(node.target)]
        config = _module_config(mod)
        key = (type(mod).__name__, json.dumps(config, sort_keys=True))
        entry = groups.setdefault(
            key, {"type": type(mod).__name__, "config": config, "count": 0}
        )
        entry["count"] += 1
    return sorted(groups.values(), key=lambda e: (e["type"], json.dumps(e["config"], sort_keys=True)))


def _rewrite_summary(report: SimplificationReport) -> list[dict[str, Any]]:
    """Sorted (phase, rule, count) aggregation of the rewrite events."""
    counts = Counter((event.phase, event.rule_name) for event in report.rewrites)
    return [
        {"phase": phase, "rule": rule, "count": count}
        for (phase, rule), count in sorted(counts.items())
    ]


def _stats_summary(stats: GraphStats) -> dict[str, Any]:
    return {
        "num_nodes": stats.num_nodes,
        "num_call_ops": stats.num_call_ops,
        "estimated_flops": round(stats.estimated_flops, 3),
        "estimated_memory_bytes": round(stats.estimated_mem_bytes, 3),
        "parameter_bytes": round(stats.parameter_bytes, 3),
    }


def _fidelity_summary(report: SimplificationReport) -> dict[str, Any] | None:
    if report.fidelity is None:
        return None
    fidelity = report.fidelity
    # SQNR is the only weight/kernel-dependent entry: it is bucketed to 5 dB
    # so thread-count and BLAS variation between machines do not flip the
    # golden, while real numeric regressions still drop it by tens of dB.
    # Clamp non-finite SQNR (the exact-zero-diff case is capped at 120 by
    # FidelityMetrics.compute) so the golden stays valid JSON.
    sqnr = fidelity.sqnr_db if math.isfinite(fidelity.sqnr_db) else 120.0
    return {
        "sqnr_db": round(sqnr / 5.0) * 5.0,
        "relative_l2": round(fidelity.relative_l2_error, 6),
        "cosine": round(fidelity.cosine_similarity, 6),
    }


def _signature(
    model_name: str, config: SimplificationConfig, gm: Any, report: SimplificationReport
) -> dict[str, Any]:
    return {
        "model": model_name,
        "config": {
            "quantization_enabled": config.quantization.enabled,
            "structural_enabled": config.structural.enabled,
            "enable_block_diagonal_linear": config.structural.enable_block_diagonal_linear,
            "enable_low_rank_svd": config.structural.enable_low_rank_svd,
        },
        "nodes": _node_entries(gm),
        "modules": _module_inventory(gm),
        "rewrites": _rewrite_summary(report),
        "before": _stats_summary(report.before),
        "after": _stats_summary(report.after),
        "fidelity": _fidelity_summary(report),
    }


def _compare_or_update_golden(model_name: str, signature: dict[str, Any]) -> None:
    golden_path = GOLDEN_DIR / f"{model_name}.json"
    actual_text = json.dumps(signature, indent=2, sort_keys=True) + "\n"
    if os.environ.get(UPDATE_ENV_VAR) == "1":
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        # Write bytes so regeneration yields identical LF-terminated files on
        # every platform instead of the text-mode platform newline.
        golden_path.write_bytes(actual_text.encode("utf-8"))
        return
    if not golden_path.exists():
        pytest.fail(
            f"Golden {golden_path} is missing. Regenerate it with "
            f"{UPDATE_ENV_VAR}=1 and commit the result."
        )
    expected_text = golden_path.read_text(encoding="utf-8")
    if actual_text == expected_text:
        return
    diff = "\n".join(
        difflib.unified_diff(
            expected_text.splitlines(),
            actual_text.splitlines(),
            fromfile=f"tests/golden/real_models/{model_name}.json (checked in)",
            tofile=f"{model_name} (computed)",
            lineterm="",
        )
    )
    pytest.fail(
        f"Optimized-graph signature for {model_name} diverged from the "
        f"checked-in golden. If the change is intended, regenerate with "
        f"{UPDATE_ENV_VAR}=1.\n\n{diff}"
    )


@pytest.mark.parametrize("model_name", sorted(_MODEL_BUILDERS))
def test_real_model_golden_signature_and_parity(model_name: str) -> None:
    builder = _MODEL_BUILDERS[model_name]
    torch.manual_seed(SEED)
    model = builder().eval()
    example_input = torch.randn(*INPUT_SHAPE)

    with torch.no_grad():
        reference = model(example_input)

    config = _golden_config()
    gm, report = markat.simplify(model, example_inputs=example_input, config=config)

    _compare_or_update_golden(model_name, _signature(model_name, config, gm, report))

    gm.eval()
    with torch.no_grad():
        optimized = gm(example_input)
    assert optimized.shape == reference.shape
    torch.testing.assert_close(optimized, reference, rtol=0.0, atol=1e-5)
