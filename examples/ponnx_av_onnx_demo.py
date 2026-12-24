# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Reproducible ONNX -> .ponnx ChoiceGraph demo for pre-exported AV models.

Example:
    python examples/ponnx_av_onnx_demo.py --repo AXERA-TECH/bevformer --file bevformer_tiny_fixed.onnx --backend cuda
    python examples/ponnx_av_onnx_demo.py --repo AutowareFoundation/diffusion_planner --file diffusion_planner_encoder.onnx --backend cuda
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from markat.ponnx.onnx_importer import import_onnx_to_ponnx
from markat.resolve import resolve_ponnx


def _make_inputs(model_path: str) -> dict[str, np.ndarray]:
    model = onnx.load(model_path, load_external_data=False)
    inits = {i.name for i in model.graph.initializer}
    rng = np.random.default_rng(0)
    feeds: dict[str, np.ndarray] = {}
    for vi in model.graph.input:
        if vi.name in inits:
            continue
        dims = [int(d.dim_value) if d.dim_value > 0 else 1 for d in vi.type.tensor_type.shape.dim]
        et = vi.type.tensor_type.elem_type
        if et == onnx.TensorProto.FLOAT16:
            feeds[vi.name] = rng.standard_normal(dims).astype(np.float16)
        elif et == onnx.TensorProto.INT64:
            feeds[vi.name] = np.zeros(dims, dtype=np.int64)
        elif et == onnx.TensorProto.INT32:
            feeds[vi.name] = np.zeros(dims, dtype=np.int32)
        elif et == onnx.TensorProto.UINT8:
            feeds[vi.name] = rng.integers(0, 255, size=dims, dtype=np.uint8)
        elif et == onnx.TensorProto.BOOL:
            feeds[vi.name] = np.zeros(dims, dtype=bool)
        else:
            feeds[vi.name] = rng.standard_normal(dims).astype(np.float32) * 0.5
    return feeds


def _bench(model_or_path: str | bytes, feeds: dict[str, np.ndarray], providers: list[str], warmup: int, runs: int) -> tuple[float, list[np.ndarray]]:
    sess = ort.InferenceSession(model_or_path, providers=providers)
    for _ in range(warmup):
        outs = sess.run(None, feeds)
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        outs = sess.run(None, feeds)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), outs


def _parity(ref_outs: list[np.ndarray], cand_outs: list[np.ndarray]) -> tuple[float, float, bool]:
    worst_sqnr = float("inf")
    worst_cos = 1.0
    all_fin = True
    for r, c in zip(ref_outs, cand_outs):
        if not np.issubdtype(r.dtype, np.floating):
            continue
        rf = r.astype(np.float64).ravel()
        cf = c.astype(np.float64).ravel()
        if not np.all(np.isfinite(cf)):
            all_fin = False
            continue
        err = rf - cf
        sp = float(np.sum(rf * rf))
        ep = float(np.sum(err * err))
        if sp > 0 and ep > 0:
            worst_sqnr = min(worst_sqnr, float(10.0 * np.log10(sp / ep)))
        rn = float(np.linalg.norm(rf))
        cn = float(np.linalg.norm(cf))
        if rn > 0 and cn > 0:
            worst_cos = min(worst_cos, float(np.dot(rf, cf) / (rn * cn)))
    sqnr = worst_sqnr if np.isfinite(worst_sqnr) else 999.0
    return sqnr, worst_cos, all_fin


def main() -> None:
    parser = argparse.ArgumentParser(description="Import an AV ONNX model into .ponnx and resolve.")
    parser.add_argument("--repo", default="AXERA-TECH/bevformer")
    parser.add_argument("--file", default="bevformer_tiny_fixed.onnx")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-chunk-nodes", type=int, default=64)
    parser.add_argument("--budget", type=int, default=6)
    args = parser.parse_args()

    model_path = hf_hub_download(args.repo, args.file)
    feeds = _make_inputs(model_path)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.backend == "cuda" else ["CPUExecutionProvider"]

    base_ms, base_outs = _bench(model_path, feeds, providers, warmup=3, runs=12)
    ponnx_model, _ = import_onnx_to_ponnx(
        model_path,
        precision_choices=("fp16",),
        validate=False,
        max_chunk_nodes=args.max_chunk_nodes,
    )
    n_sites = sum(1 for n in ponnx_model.graph.node if n.op_type == "ChoiceSite")
    res = resolve_ponnx(
        ponnx_model,
        backend=args.backend,
        input_feed=feeds,
        budget=args.budget,
        check_output_finite=True,
    )
    mkt_ms, mkt_outs = _bench(res.winning_model.SerializeToString(), feeds, providers, warmup=3, runs=12)
    sqnr, cos, finite = _parity(base_outs, mkt_outs)

    print(f"Model:    {args.repo}/{args.file} ({n_sites} ChoiceSites)")
    print(f"Backend:  {args.backend}")
    print(f"Base p50: {base_ms:.3f} ms")
    print(f"Markat:   {mkt_ms:.3f} ms ({base_ms / mkt_ms:.2f}x)")
    print(f"Parity:   SQNR={sqnr:.2f} dB, cos={cos:.6f}, finite={finite}")


if __name__ == "__main__":
    main()
