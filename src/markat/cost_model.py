# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Deterministic FLOP, memory-traffic, and parameter-footprint cost model.

Every number this module produces is a work unit: FLOPs, bytes, or parameter
bytes. No latency or speedup is estimated here; runtime performance is a
property of the target and must be measured on it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import sympy
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import HardwareProfile
from markat.ir.ops_registry import GRID_SAMPLE_TARGETS, lookup_op
from markat.report import GraphStats


def _dtype_bytes(dtype: torch.dtype | None) -> int:
    if dtype is None:
        return 4
    mapping = {
        torch.float64: 8,
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.int64: 8,
        torch.int32: 4,
        torch.int16: 2,
        torch.int8: 1,
        torch.uint8: 1,
        torch.bool: 1,
    }
    return mapping.get(dtype, 4)


DimBounds = Mapping[str, tuple[int | None, int, int | None]]
DimBindings = Mapping[str, int]


def bindings_from_bounds(bounds: DimBounds, mode: str = "typical") -> dict[str, int]:
    """Turn declared symbol intervals into concrete integer bindings.

    ``mode`` selects the lower endpoint (``"min"``), the nominal value
    (``"typical"``), or the upper endpoint (``"max"``). An unbounded endpoint
    falls back to the typical value. Dimensions are clamped to at least 1.
    """
    if mode not in ("min", "typical", "max"):
        raise ValueError("mode must be one of 'min', 'typical', or 'max'")
    resolved: dict[str, int] = {}
    for name, (lo, typical, hi) in bounds.items():
        if mode == "min":
            value = lo if lo is not None else typical
        elif mode == "max":
            value = hi if hi is not None else typical
        else:
            value = typical
        resolved[str(name)] = max(int(value), 1)
    return resolved


def _resolve_dim_value(
    dim: Any, bindings: DimBindings | None = None, default_sym: int = 64
) -> int:
    """Resolve a shape dimension to an int using symbol bindings."""
    if isinstance(dim, int):
        return max(dim, 1)
    if bindings:
        if isinstance(dim, sympy.Symbol):
            value = bindings.get(dim.name)
            if value is not None:
                return max(int(value), 1)
        elif isinstance(dim, sympy.Expr):
            free = dim.free_symbols
            if free and all(symbol.name in bindings for symbol in free):
                substitution = {symbol: bindings[symbol.name] for symbol in free}
                try:
                    return max(int(sympy.simplify(dim.subs(substitution))), 1)
                except (TypeError, ValueError):
                    pass
    try:
        return max(int(dim), 1)
    except (TypeError, ValueError):
        return default_sym


def _numel_from_shape(
    shape: tuple[Any, ...] | torch.Size | None,
    default_sym: int = 64,
    bindings: DimBindings | None = None,
) -> int:
    """Return the element count, resolving symbols through ``bindings``.

    Symbols absent from ``bindings`` keep the conservative ``default_sym``
    fallback; declared symbols are always resolved by the caller.
    """
    if shape is None:
        return 0
    total = 1
    for dim in shape:
        total *= _resolve_dim_value(dim, bindings, default_sym)
    return total


def _owning_graph_module(node: fx.Node) -> fx.GraphModule | None:
    graph = getattr(node, "graph", None)
    return getattr(graph, "owning_module", None)


def _typical_bindings(gm: fx.GraphModule | None) -> dict[str, int]:
    if gm is None:
        return {}
    meta = getattr(gm, "meta", None)
    bounds = meta.get("markat_dim_bounds") if isinstance(meta, dict) else None
    if not bounds:
        return {}
    return bindings_from_bounds(bounds, "typical")


def _merge_bindings(
    bindings: DimBindings | None, gm: fx.GraphModule | None
) -> dict[str, int]:
    """Explicit bindings win; declared symbols missing from them use ``typical``."""
    merged = _typical_bindings(gm)
    if bindings is not None:
        merged.update({str(name): int(value) for name, value in bindings.items()})
    return merged


def extract_node_shape_dtype(node: fx.Node) -> tuple[tuple[Any, ...] | None, torch.dtype | None]:
    """Extract shape and dtype, preferring symbolic `markat_shape` when declared.

    A graph with declared dynamic bounds must use the symbolic Markat shape so
    cost evaluation can resolve it through the bindings. Outside that case a
    symbolic fallback shape may be only a best-effort guess, so the concrete
    ``tensor_meta``/``val`` populated by a partially successful ShapeProp wins.
    """
    markat_shape = node.meta.get("markat_shape")
    markat_dtype = node.meta.get("markat_dtype", torch.float32)
    gm = _owning_graph_module(node)
    gm_meta = getattr(gm, "meta", None)
    declares_dynamics = isinstance(gm_meta, dict) and bool(
        gm_meta.get("markat_dim_bounds")
    )
    has_symbols = markat_shape is not None and any(
        isinstance(dim, sympy.Expr) for dim in markat_shape
    )
    if markat_shape is not None and (declares_dynamics or not has_symbols):
        return tuple(markat_shape), markat_dtype

    meta = node.meta.get("tensor_meta")
    if meta is not None:
        if hasattr(meta, "shape") and hasattr(meta, "dtype"):
            return tuple(meta.shape), meta.dtype
        if isinstance(meta, (tuple, list)) and len(meta) > 0 and hasattr(meta[0], "shape"):
            return tuple(meta[0].shape), meta[0].dtype

    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return tuple(val.shape), val.dtype
    if isinstance(val, (tuple, list)) and len(val) > 0 and isinstance(val[0], torch.Tensor):
        return tuple(val[0].shape), val[0].dtype

    if markat_shape is not None:
        return tuple(markat_shape), markat_dtype
    return None, None


def _expand_einsum_term(term: str, ndim: int) -> list[str] | None:
    """Expand one einsum subscript term (with optional ``...``) into labels."""
    if "..." in term:
        if term.count("...") > 1:
            return None
        prefix, suffix = term.split("...")
        if not (prefix.isalpha() and prefix.isascii() or prefix == "") or not (
            suffix.isalpha() and suffix.isascii() or suffix == ""
        ):
            return None
        ell_ndim = ndim - (len(prefix) + len(suffix))
        if ell_ndim < 0:
            return None
        ell_labels = [f"__ell_{ell_ndim - 1 - i}" for i in range(ell_ndim)]
        return [*prefix, *ell_labels, *suffix]
    if (term and not (term.isalpha() and term.isascii())) or len(term) != ndim:
        return None
    return list(term)


def _einsum_flops(node: fx.Node, in_shapes: list[tuple[int, ...]]) -> float:
    """Compute exact contraction FLOPs for a ``torch.einsum`` FX node."""
    if not node.args or not isinstance(node.args[0], str):
        return 0.0
    eq = node.args[0].replace(" ", "")
    if eq.count("->") > 1:
        return 0.0
    if "->" in eq:
        lhs, rhs = eq.split("->")
    else:
        lhs, rhs = eq, None
    raw_terms = lhs.split(",")
    if not raw_terms or len(raw_terms) != len(in_shapes):
        return 0.0

    expanded_terms: list[list[str]] = []
    dim_sizes: dict[str, int] = {}
    max_ell = 0
    for term, shape in zip(raw_terms, in_shapes):
        labels = _expand_einsum_term(term, len(shape))
        if labels is None:
            return 0.0
        expanded_terms.append(labels)
        for lbl, dim in zip(labels, shape):
            if lbl.startswith("__ell_"):
                max_ell = max(max_ell, int(lbl[6:]) + 1)
            prev = dim_sizes.get(lbl)
            if prev is None:
                dim_sizes[lbl] = dim
            elif prev != dim:
                if prev == 1:
                    dim_sizes[lbl] = dim
                elif dim != 1:
                    return 0.0

    if rhs is not None:
        if "..." in rhs:
            if rhs.count("...") > 1:
                return 0.0
            r_pre, r_suf = rhs.split("...")
            if (r_pre and not (r_pre.isalpha() and r_pre.isascii())) or (
                r_suf and not (r_suf.isalpha() and r_suf.isascii())
            ):
                return 0.0
            out_labels = [
                *r_pre,
                *(f"__ell_{max_ell - 1 - i}" for i in range(max_ell)),
                *r_suf,
            ]
        else:
            if rhs and not (rhs.isalpha() and rhs.isascii()):
                return 0.0
            out_labels = list(rhs)
        if len(set(out_labels)) != len(out_labels) or any(
            lbl not in dim_sizes for lbl in out_labels
        ):
            return 0.0
    else:
        counts: dict[str, int] = {}
        for labels in expanded_terms:
            for lbl in labels:
                if not lbl.startswith("__ell_"):
                    counts[lbl] = counts.get(lbl, 0) + 1
        ell_out = [f"__ell_{max_ell - 1 - i}" for i in range(max_ell)]
        out_labels = ell_out + sorted(lbl for lbl, cnt in counts.items() if cnt == 1)

    if len(expanded_terms) == 1:
        unique_in = set(expanded_terms[0])
        if set(out_labels) == unique_in and len(expanded_terms[0]) == len(unique_in):
            return 0.0
        return float(math.prod(dim_sizes[lbl] for lbl in unique_in))

    def _pair_flops(
        left_labels: list[str], right_labels: list[str], needed: set[str]
    ) -> tuple[list[str], float]:
        pair_all = set(left_labels) | set(right_labels)
        pair_out = [lbl for lbl in pair_all if lbl in needed]
        contracted = pair_all - set(pair_out)
        out_prod = math.prod(dim_sizes[lbl] for lbl in pair_out)
        if not contracted:
            return pair_out, float(out_prod)
        contract_prod = math.prod(dim_sizes[lbl] for lbl in contracted)
        return pair_out, 2.0 * float(out_prod) * float(contract_prod)

    cur = expanded_terms[0]
    total_flops = 0.0
    for step in range(1, len(expanded_terms)):
        needed = set(out_labels)
        for later in expanded_terms[step + 1 :]:
            needed.update(later)
        cur, step_flops = _pair_flops(cur, expanded_terms[step], needed)
        total_flops += step_flops
    return total_flops


def _conv_module_flops(
    mod: nn.Module,
    in_shapes: list[tuple[int, ...]],
    out_shape: tuple[Any, ...] | None,
    bindings: DimBindings,
) -> float:
    """Exact multiply-accumulate FLOPs for convolution modules.

    A forward convolution emits one contraction per output element, so its
    count is indexed by the output spatial extent. A transposed convolution
    instead emits one contraction per ``(input element, out-channel, tap)``,
    so its count is indexed by the *input* spatial extent; indexing it by the
    output would overcount by ``prod(stride)``. That input-extent count
    includes taps that scatter outside the padded border and are discarded,
    so it over-counts by up to those discarded border taps (this matches
    PyTorch's own transposed-conv counter). ``groups`` divides the contracted
    channel count, which makes a depthwise conv fall out naturally as
    ``in_channels // groups == 1``.
    """
    if isinstance(mod, nn.ConvTranspose2d):
        if not in_shapes:
            return 0.0
        in_shape = in_shapes[0]
        if len(in_shape) != 4:
            return 0.0
        batch, c_in, h_in, w_in = in_shape
        k_h, k_w = mod.kernel_size
        return (
            2.0
            * batch
            * c_in
            * h_in
            * w_in
            * (mod.out_channels // mod.groups)
            * k_h
            * k_w
        )
    # Forward convolution: the caller has already selected one of Conv1d/2d/3d.
    rank = len(mod.kernel_size)
    if out_shape is None or len(out_shape) != rank + 2:
        return 0.0
    resolved = tuple(_resolve_dim_value(dim, bindings) for dim in out_shape)
    batch, c_out = resolved[0], resolved[1]
    spatial = resolved[2:]
    return (
        2.0
        * batch
        * c_out
        * math.prod(spatial)
        * (mod.in_channels // mod.groups)
        * math.prod(mod.kernel_size)
    )


def _interpolate_flops(
    node: fx.Node, out_shape: tuple[Any, ...] | None, bindings: DimBindings
) -> float:
    """Work-proportional FLOPs for ``F.interpolate``.

    Nearest-neighbour (and area) resampling copies one source element per
    output element. Every other mode blends a small neighbourhood; bilinear's
    four-tap footprint is used as the documented per-element factor. The 4x
    constant is a nearest/bilinear-scope approximation: bicubic and trilinear
    have larger footprints and are underestimated. Memory traffic keeps the
    default input-read + output-write accounting.
    """
    out_numel = _numel_from_shape(out_shape, bindings=bindings)
    mode = node.kwargs.get("mode")
    if mode is None and len(node.args) >= 4:
        mode = node.args[3]
    taps = 1.0 if str(mode or "nearest") in ("nearest", "nearest-exact", "area") else 4.0
    return taps * float(out_numel)


def _conv_pair(value: Any, default: tuple[int, int]) -> tuple[int, int]:
    """Normalise a conv ``stride``/``padding``/``dilation`` to an ``(h, w)`` pair.

    Ints broadcast to both axes; length-2 int sequences pass through.
    Anything else (including bools) is not a shape the guard's lifting
    accepts, so the documented default applies.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return (value, value)
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        return (int(value[0]), int(value[1]))
    return default


def _grid_sample_flops(
    out_shape: tuple[Any, ...] | None, bindings: DimBindings
) -> float:
    """Work-proportional FLOPs for ``F.grid_sample``.

    Bilinear sampling gathers four neighbours and blends them, which is
    modelled as eight flops per output element including the interpolation
    weights. The 8x constant is a bilinear-scope approximation: bicubic
    sampling uses more taps and is underestimated. Memory traffic keeps the
    default input + grid read + output write accounting.
    """
    return 8.0 * float(_numel_from_shape(out_shape, bindings=bindings))


class RooflineCostModel:
    """Counts deterministic work units: FLOPs, memory traffic, and parameter bytes.

    The name is retained for API compatibility. ``hardware`` is accepted and
    stored but deliberately does not enter any estimate: a cost that depends on
    a declared peak-FLOPs or bandwidth figure is a latency/speedup model, not a
    deterministic work count. Measured runtime data belongs to the benchmark
    harness, not here.
    """

    def __init__(self, hardware: HardwareProfile | None = None) -> None:
        self.hw = hardware or HardwareProfile()

    def matmul_flops(self, shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> float:
        if not shape_a or not shape_b:
            return 0.0
        if len(shape_a) == 1 and len(shape_b) == 1:
            return 2.0 * shape_a[0]
        if len(shape_b) == 1:
            k = shape_b[0]
            m = math.prod(shape_a[:-1]) if len(shape_a) > 1 else 1
            return 2.0 * m * k
        k = shape_a[-1]
        m = shape_a[-2] if len(shape_a) >= 2 else 1
        n = shape_b[-1]
        batch_a = shape_a[:-2]
        batch_b = shape_b[:-2]
        batch = 1
        for da, db in zip(reversed(batch_a), reversed(batch_b)):
            batch *= max(int(da), int(db))
        if len(batch_a) > len(batch_b):
            batch *= math.prod(int(d) for d in batch_a[: len(batch_a) - len(batch_b)])
        elif len(batch_b) > len(batch_a):
            batch *= math.prod(int(d) for d in batch_b[: len(batch_b) - len(batch_a)])
        return float(2 * batch * m * n * k)

    def module_parameter_bytes(self, mod: nn.Module) -> float:
        """Compute effective parameter storage bytes, honoring custom quantized modules."""
        if hasattr(mod, "effective_parameter_bytes"):
            return float(mod.effective_parameter_bytes())
        total = 0
        seen: set[int] = set()
        for p in mod.parameters(recurse=True):
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel() * _dtype_bytes(p.dtype)
        for name, b in mod.named_buffers(recurse=True):
            # Count quantized weight buffers if module stores packed weights as buffers
            if id(b) not in seen and ("qweight" in name or "packed_weight" in name or "scales" in name):
                seen.add(id(b))
                total += b.numel() * _dtype_bytes(b.dtype)
        return float(total)

    def estimate_node_cost(
        self,
        node: fx.Node,
        modules: dict[str, nn.Module],
        bindings: DimBindings | None = None,
    ) -> tuple[float, float]:
        """Return ``(flops, mem_bytes)`` deterministic work units for one FX node.

        Symbolic dimensions resolve through ``bindings`` first. When bindings
        are omitted, declared symbols use their ``typical`` values from
        ``gm.meta['markat_dim_bounds']`` and undeclared symbols keep the
        conservative 64-element fallback.
        """
        if node.op in ("placeholder", "get_attr", "output"):
            return 0.0, 0.0

        resolved = _merge_bindings(bindings, _owning_graph_module(node))
        out_shape, out_dtype = extract_node_shape_dtype(node)
        out_bytes = _numel_from_shape(out_shape, bindings=resolved) * _dtype_bytes(out_dtype)

        in_bytes = 0
        in_shapes: list[tuple[int, ...]] = []
        for arg in node.all_input_nodes:
            s, dt = extract_node_shape_dtype(arg)
            if s is not None:
                norm_s = tuple(_resolve_dim_value(d, resolved) for d in s)
                in_shapes.append(norm_s)
                in_bytes += _numel_from_shape(norm_s, bindings=resolved) * _dtype_bytes(dt)

        flops = 0.0
        mem_bytes = float(in_bytes + out_bytes)

        if node.op == "call_module":
            submod = modules.get(str(node.target))
            if submod is not None:
                param_bytes = self.module_parameter_bytes(submod)
                mem_bytes += param_bytes
                if hasattr(submod, "estimate_flops"):
                    flops = float(submod.estimate_flops(in_shapes))
                elif isinstance(submod, nn.Linear):
                    batch_tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
                    flops = 2.0 * batch_tokens * submod.in_features * submod.out_features
                elif isinstance(submod, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d)):
                    flops = _conv_module_flops(submod, in_shapes, out_shape, resolved)
                elif isinstance(submod, nn.MultiheadAttention):
                    # Q, K, V, Out projections + dense QK^T and Score*V
                    if in_shapes:
                        if submod.batch_first and len(in_shapes[0]) == 3:
                            bsz, seq_q, d = in_shapes[0]
                            seq_k = in_shapes[1][1] if len(in_shapes) > 1 and len(in_shapes[1]) == 3 else seq_q
                        elif len(in_shapes[0]) == 3:
                            seq_q, bsz, d = in_shapes[0]
                            seq_k = in_shapes[1][0] if len(in_shapes) > 1 and len(in_shapes[1]) == 3 else seq_q
                        else:
                            bsz, seq_q, seq_k, d = 1, 64, 64, submod.embed_dim
                        proj_flops = 2.0 * bsz * (seq_q * d * d + 2 * seq_k * d * d + seq_q * d * d)
                        attn_flops = 4.0 * bsz * seq_q * seq_k * d
                        # Add explicit mask traffic if 4th/attn_mask arg is passed
                        flops = proj_flops + attn_flops
                elif isinstance(
                    submod,
                    (
                        nn.LayerNorm,
                        nn.BatchNorm1d,
                        nn.BatchNorm2d,
                        nn.GroupNorm,
                        nn.InstanceNorm2d,
                        nn.RMSNorm,
                    ),
                ):
                    flops = 5.0 * _numel_from_shape(out_shape, bindings=resolved)
                else:
                    flops = float(_numel_from_shape(out_shape, bindings=resolved))

        elif node.op in ("call_function", "call_method"):
            # Registry-driven classification: resolve the target through the
            # canonical operator registry (identity-keyed for call_function
            # targets, name-keyed for call_method) and dispatch on the
            # canonical descriptor name. Formulas, guard order, and the
            # unknown-op fallback are identical to the pre-registry
            # name-string classification this replaces.
            descriptor = lookup_op(node)
            op_name = descriptor.name if descriptor is not None else None
            target_name = getattr(node.target, "__name__", str(node.target))
            if node.target is F.interpolate or target_name == "interpolate":
                flops = _interpolate_flops(node, out_shape, resolved)
            elif node.target in GRID_SAMPLE_TARGETS:
                flops = _grid_sample_flops(out_shape, resolved)
            elif op_name in ("matmul", "mm", "bmm", "addmm"):
                if op_name == "addmm" and len(in_shapes) >= 3:
                    flops = self.matmul_flops(in_shapes[1], in_shapes[2])
                elif len(in_shapes) >= 2:
                    flops = self.matmul_flops(in_shapes[0], in_shapes[1])
            elif op_name == "linear":
                if len(in_shapes) >= 2 and len(in_shapes[1]) >= 2:
                    batch_tokens = math.prod(in_shapes[0][:-1])
                    out_f, in_f = in_shapes[1][0], in_shapes[1][1]
                    flops = 2.0 * batch_tokens * in_f * out_f
            elif op_name == "einsum" or node.target is torch.einsum:
                flops = _einsum_flops(node, in_shapes)
            elif op_name == "scaled_dot_product_attention":
                if len(in_shapes) >= 3 and len(in_shapes[0]) == 4:
                    bsz, heads, seq_q, head_dim = in_shapes[0]
                    seq_k = in_shapes[1][2]
                    is_causal = bool(node.kwargs.get("is_causal", False))
                    causal_factor = 0.5 if is_causal and seq_q == seq_k else 1.0
                    flops = 4.0 * bsz * heads * seq_q * seq_k * head_dim * causal_factor
                    # Flash/fused SDPA avoids materializing SxS intermediate score matrix in HBM!
            elif op_name == "conv2d_functional":
                # Exact multiply-accumulate FLOPs (MKT-240): the same
                # formula ``_conv_module_flops`` applies to nn.Conv2d
                # modules and the guard applies to the conv2d e-node, so
                # a 1x1 conv and the matmul it rewrites to price
                # identically. The previous output-element default
                # understated a huge convolution by orders of magnitude
                # while the guard priced its real MACs. The output extent
                # is derived from the operands and stride/padding/
                # dilation exactly as the guard derives it -- spliced
                # conv nodes can carry stale input-shaped output
                # metadata -- and traffic is inputs (bias included) plus
                # that derived output, matching the guard's operand sum.
                # Operands without rank-4 shapes keep the guard's
                # zero-FLOP unknown-shape fallback.
                if (
                    len(in_shapes) >= 2
                    and len(in_shapes[0]) == 4
                    and len(in_shapes[1]) == 4
                ):
                    stride_arg = node.kwargs.get(
                        "stride", node.args[3] if len(node.args) > 3 else 1
                    )
                    padding_arg = node.kwargs.get(
                        "padding", node.args[4] if len(node.args) > 4 else 0
                    )
                    dilation_arg = node.kwargs.get(
                        "dilation", node.args[5] if len(node.args) > 5 else 1
                    )
                    groups_arg = node.kwargs.get(
                        "groups", node.args[6] if len(node.args) > 6 else 1
                    )
                    groups = (
                        int(groups_arg)
                        if isinstance(groups_arg, int)
                        and not isinstance(groups_arg, bool)
                        and groups_arg > 0
                        else 1
                    )
                    stride_h, stride_w = _conv_pair(stride_arg, (1, 1))
                    padding_h, padding_w = _conv_pair(padding_arg, (0, 0))
                    dilation_h, dilation_w = _conv_pair(dilation_arg, (1, 1))
                    if stride_h > 0 and stride_w > 0:
                        batch, channels = in_shapes[0][0], in_shapes[0][1]
                        out_channels, _, kernel_h, kernel_w = in_shapes[1]
                        out_h = max(
                            (in_shapes[0][2] + 2 * padding_h - dilation_h * (kernel_h - 1) - 1)
                            // stride_h
                            + 1,
                            0,
                        )
                        out_w = max(
                            (in_shapes[0][3] + 2 * padding_w - dilation_w * (kernel_w - 1) - 1)
                            // stride_w
                            + 1,
                            0,
                        )
                        out_numel = batch * out_channels * out_h * out_w
                        flops = float(
                            2
                            * out_numel
                            * (channels // groups)
                            * kernel_h
                            * kernel_w
                        )
                        mem_bytes = float(
                            in_bytes + out_numel * _dtype_bytes(out_dtype)
                        )
            elif op_name in ("contiguous", "clone"):
                flops = 0.0
                mem_bytes = float(in_bytes + out_bytes)
            elif (descriptor is not None and descriptor.layout_only) or op_name in (
                "getitem",
                "split",
                "chunk",
                "narrow",
            ):
                # Metadata-only view operations unless materialization happens; charge small memory/launch cost
                flops = 0.0
                mem_bytes = float(out_bytes) * 0.15
            else:
                flops = float(_numel_from_shape(out_shape, bindings=resolved))

        return flops, mem_bytes

    def evaluate_graph(
        self, gm: fx.GraphModule, bindings: DimBindings | None = None
    ) -> GraphStats:
        """Aggregate graph costs at explicit ``bindings`` or declared typicals."""
        modules = dict(gm.named_modules())
        resolved = _merge_bindings(bindings, gm)
        total_flops = 0.0
        total_mem = 0.0
        call_ops = 0

        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method", "call_module"):
                call_ops += 1
                f, m = self.estimate_node_cost(node, modules, bindings=resolved)
                total_flops += f
                total_mem += m

        param_bytes = self.module_parameter_bytes(gm)
        return GraphStats(
            num_nodes=len(gm.graph.nodes),
            num_call_ops=call_ops,
            estimated_flops=total_flops,
            estimated_mem_bytes=total_mem,
            parameter_bytes=param_bytes,
        )
