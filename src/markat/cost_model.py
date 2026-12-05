# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Roofline FLOP, memory-bandwidth, and parameter-footprint cost model."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from markat.config import HardwareProfile
from markat.ir.ops_registry import lookup_op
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


def _numel_from_shape(shape: tuple[Any, ...] | torch.Size | None, default_sym: int = 64) -> int:
    if shape is None:
        return 0
    total = 1
    for dim in shape:
        if isinstance(dim, int):
            total *= max(dim, 1)
        else:
            # Symbolic dimension (SymInt / sympy.Expr): evaluate with nominal size
            try:
                total *= max(int(dim), 1)
            except Exception:
                total *= default_sym
    return total


def extract_node_shape_dtype(node: fx.Node) -> tuple[tuple[Any, ...] | None, torch.dtype | None]:
    """Extract shape and dtype from FX `tensor_meta` or `val` metadata."""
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

    markat_shape = node.meta.get("markat_shape")
    markat_dtype = node.meta.get("markat_dtype", torch.float32)
    if markat_shape is not None:
        return tuple(markat_shape), markat_dtype
    return None, None


class RooflineCostModel:
    """Estimates FLOPs, memory traffic, parameter bytes, and roofline latency."""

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
        self, node: fx.Node, modules: dict[str, nn.Module]
    ) -> tuple[float, float, float]:
        """Return (flops, mem_bytes, latency_ms) for a single FX node."""
        if node.op in ("placeholder", "get_attr", "output"):
            return 0.0, 0.0, 0.0

        out_shape, out_dtype = extract_node_shape_dtype(node)
        out_bytes = _numel_from_shape(out_shape) * _dtype_bytes(out_dtype)

        in_bytes = 0
        in_shapes: list[tuple[int, ...]] = []
        for arg in node.all_input_nodes:
            s, dt = extract_node_shape_dtype(arg)
            if s is not None:
                norm_s = tuple(int(d) if isinstance(d, int) else 64 for d in s)
                in_shapes.append(norm_s)
                in_bytes += _numel_from_shape(norm_s) * _dtype_bytes(dt)

        flops = 0.0
        speedup_mult = 1.0
        mem_bytes = float(in_bytes + out_bytes)

        if node.op == "call_module":
            submod = modules.get(str(node.target))
            if submod is not None:
                param_bytes = self.module_parameter_bytes(submod)
                mem_bytes += param_bytes
                if hasattr(submod, "estimate_flops"):
                    flops = float(submod.estimate_flops(in_shapes))
                    speedup_mult = float(getattr(submod, "compute_speedup_factor", 1.0))
                elif isinstance(submod, nn.Linear):
                    batch_tokens = math.prod(in_shapes[0][:-1]) if in_shapes else 1
                    flops = 2.0 * batch_tokens * submod.in_features * submod.out_features
                elif isinstance(submod, nn.Conv2d):
                    if out_shape is not None and len(out_shape) == 4:
                        b, c_out, h_out, w_out = (int(x) if isinstance(x, int) else 32 for x in out_shape)
                        k_h, k_w = submod.kernel_size
                        flops = (
                            2.0
                            * b
                            * c_out
                            * h_out
                            * w_out
                            * (submod.in_channels // submod.groups)
                            * k_h
                            * k_w
                        )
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
                elif isinstance(submod, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                    flops = 5.0 * _numel_from_shape(out_shape)
                else:
                    flops = float(_numel_from_shape(out_shape))

        elif node.op in ("call_function", "call_method"):
            # Registry-driven classification: resolve the target through the
            # canonical operator registry (identity-keyed for call_function
            # targets, name-keyed for call_method) and dispatch on the
            # canonical descriptor name. Formulas, guard order, and the
            # unknown-op fallback are identical to the pre-registry
            # name-string classification this replaces.
            descriptor = lookup_op(node)
            op_name = descriptor.name if descriptor is not None else None
            if op_name in ("matmul", "mm", "bmm", "addmm"):
                if op_name == "addmm" and len(in_shapes) >= 3:
                    flops = self.matmul_flops(in_shapes[1], in_shapes[2])
                elif len(in_shapes) >= 2:
                    flops = self.matmul_flops(in_shapes[0], in_shapes[1])
            elif op_name == "linear":
                if len(in_shapes) >= 2:
                    batch_tokens = math.prod(in_shapes[0][:-1])
                    out_f, in_f = in_shapes[1][0], in_shapes[1][1]
                    flops = 2.0 * batch_tokens * in_f * out_f
            elif op_name == "scaled_dot_product_attention":
                if len(in_shapes) >= 3 and len(in_shapes[0]) == 4:
                    bsz, heads, seq_q, head_dim = in_shapes[0]
                    seq_k = in_shapes[1][2]
                    is_causal = bool(node.kwargs.get("is_causal", False))
                    causal_factor = 0.5 if is_causal and seq_q == seq_k else 1.0
                    flops = 4.0 * bsz * heads * seq_q * seq_k * head_dim * causal_factor
                    # Flash/fused SDPA avoids materializing SxS intermediate score matrix in HBM!
            elif op_name in ("reshape", "view", "transpose", "permute", "getitem", "split", "chunk"):
                # Metadata-only view operations unless materialization happens; charge small memory/launch cost
                flops = 0.0
                mem_bytes = float(out_bytes) * 0.15
            elif op_name in ("contiguous", "clone"):
                flops = 0.0
                mem_bytes = float(in_bytes + out_bytes)
            else:
                flops = float(_numel_from_shape(out_shape))

        compute_ms = (flops / max(speedup_mult, 1e-3)) / (self.hw.peak_tflops_fp32 * 1e9)
        mem_ms = mem_bytes / (self.hw.memory_bandwidth_gbps * 1e6)
        launch_ms = self.hw.kernel_launch_overhead_us * 1e-3
        latency_ms = max(compute_ms, mem_ms) + launch_ms
        return flops, mem_bytes, latency_ms

    def evaluate_graph(self, gm: fx.GraphModule) -> GraphStats:
        modules = dict(gm.named_modules())
        total_flops = 0.0
        total_mem = 0.0
        total_lat = 0.0
        call_ops = 0

        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method", "call_module"):
                call_ops += 1
                f, m, l = self.estimate_node_cost(node, modules)
                total_flops += f
                total_mem += m
                total_lat += l

        param_bytes = self.module_parameter_bytes(gm)
        return GraphStats(
            num_nodes=len(gm.graph.nodes),
            num_call_ops=call_ops,
            estimated_flops=total_flops,
            estimated_mem_bytes=total_mem,
            parameter_bytes=param_bytes,
            estimated_latency_ms=total_lat,
        )
