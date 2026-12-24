# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Reproducible .ponnx ChoiceGraph vision demo (CUDA EP, TensorRT EP FP16, or CPU EP).

Example:
    python examples/ponnx_vision_demo.py --model facebook/deit-small-patch16-224 --ep trt-fp16
    python examples/ponnx_vision_demo.py --model facebook/dinov2-base --ep cuda
    python examples/ponnx_vision_demo.py --model facebook/deit-small-patch16-224 --ep cpu
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForImageClassification

from markat.ponnx import export_ponnx, validate_ponnx
from markat.ponnx.materializer import materialize_onnx


class _LogitsWrapper(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x).logits


def _providers_for(ep: str) -> list[Any]:
    if ep == "trt-fp16":
        return [
            ("TensorrtExecutionProvider", {"trt_fp16_enable": True}),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    if ep == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _bench(model_bytes: bytes, feeds: dict[str, np.ndarray], providers: list[Any], warmup: int, runs: int) -> tuple[float, np.ndarray]:
    sess = ort.InferenceSession(model_bytes, providers=providers)
    for _ in range(warmup):
        out = sess.run(None, feeds)[0]
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = sess.run(None, feeds)[0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), out


def _parity(ref: np.ndarray, cand: np.ndarray) -> tuple[float, float, bool]:
    rf = ref.astype(np.float64).ravel()
    cf = cand.astype(np.float64).ravel()
    finite = bool(np.all(np.isfinite(cf)))
    if not finite:
        return 0.0, 0.0, False
    err = rf - cf
    sp = float(np.sum(rf * rf))
    ep = float(np.sum(err * err))
    sqnr = float(10.0 * np.log10(sp / ep)) if (sp > 0 and ep > 0) else 999.0
    rn = float(np.linalg.norm(rf))
    cn = float(np.linalg.norm(cf))
    cos = float(np.dot(rf, cf) / (rn * cn)) if (rn > 0 and cn > 0) else 0.0
    return sqnr, cos, True


def _all_choice_map(ponnx_model: Any, idx: int) -> dict[str, int]:
    choices: dict[str, int] = {}
    for node in ponnx_model.graph.node:
        if node.op_type == "ChoiceSite":
            for attr in node.attribute:
                if attr.name in ("site_id", "choice_group_id"):
                    choices[attr.s.decode()] = idx
    return choices


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Markat .ponnx FP16 vs baseline ORT/TRT.")
    parser.add_argument("--model", default="facebook/deit-small-patch16-224")
    parser.add_argument("--ep", choices=("cpu", "cuda", "trt-fp16"), default="cpu")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    model = _LogitsWrapper(AutoModelForImageClassification.from_pretrained(args.model).eval())
    torch.manual_seed(0)
    x = torch.randn(1, 3, args.size, args.size)

    with torch.no_grad():
        ponnx_model, _ = export_ponnx(
            model,
            (x,),
            enable_precision_choices=True,
            precision_choices=("fp16",),
        )
    report = validate_ponnx(ponnx_model)
    assert report.valid, f"Invalid .ponnx: {report.errors}"

    base_model, _ = materialize_onnx(ponnx_model, _all_choice_map(ponnx_model, 0))
    cand_model, _ = materialize_onnx(ponnx_model, _all_choice_map(ponnx_model, 1))

    inits = {i.name for i in base_model.graph.initializer}
    inp_name = next(vi.name for vi in base_model.graph.input if vi.name not in inits)
    feeds = {inp_name: x.numpy()}

    providers = _providers_for(args.ep)
    ref_ms, ref_out = _bench(base_model.SerializeToString(), feeds, providers, args.warmup, args.runs)
    mkt_ms, mkt_out = _bench(cand_model.SerializeToString(), feeds, providers, args.warmup, args.runs)
    sqnr, cos, finite = _parity(ref_out, mkt_out)
    speedup = ref_ms / mkt_ms if mkt_ms > 0 else 0.0

    print(f"Model:    {args.model}")
    print(f"EP:       {args.ep}")
    print(f"Base p50: {ref_ms:.3f} ms")
    print(f"Markat:   {mkt_ms:.3f} ms ({speedup:.2f}x)")
    print(f"Parity:   SQNR={sqnr:.2f} dB, cos={cos:.6f}, finite={finite}")


if __name__ == "__main__":
    main()
