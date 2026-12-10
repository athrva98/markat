# Acceleration report (measured, CPU / ONNX Runtime only)

Measured by `benchmarks/acceleration_report.py` (MKT-401 slice 1) on this machine:

- Host: `Nonstopeagle`; platform: Windows-11-10.0.26300-SP0
- CPU: Intel64 Family 6 Model 198 Stepping 2, GenuineIntel; 24 logical CPUs, 24 torch/ORT intra-op threads
- Versions: python 3.12.12, torch 2.13.0+cpu, onnxruntime 1.32.0, onnx 1.22.0, torchvision 0.28.0+cpu, markat 0.4.1 (e-graph engine: rust)
- Measured on: 2026-12-10T10:55:10+00:00 (UTC). Record schema: `markat.acceleration/1`.

Protocol per fixture: baseline = original model exported with plain `torch.onnx.export` (FP32, no Markat); Markat = `markat.simplify` (candidate schemes FP32 + INT8_STATIC_QDQ, every other setting at its default) then `export_onnx(verify_ort=True)`. Both artifacts are exported first, then timed in ONNX Runtime (CPU) sessions with the same thread count in alternating rounds (baseline, Markat, baseline, ...): warmup runs excluded, each round's median (p50) taken over its timed runs, and the reported latency the median across rounds. Interleaving matters: sequential single-pass timing was measured to flip sub-millisecond fixtures when host load drifted between the two windows. SQNR is the executed Markat artifact's output fidelity (dB) against the original model's FP32 output on the same seeded input. Weights are randomly initialized (`weights=None` / corpus builders): SQNR is output fidelity on one input, not trained-model accuracy.

Scope: CPU / ONNX Runtime graph-level latency and artifact size only. No kernel-fusion claims and no TensorRT/GPU numbers -- that path is Epic 5. Sub-millisecond corpus fixtures are dominated by runtime and Q/DQ-node overhead, so their ratios are indicative, not deployment guidance.

| Fixture | Kind | Input shapes | Baseline ms | Markat ms | Speedup | SQNR dB | Baseline bytes | Markat bytes | Bytes change | Baseline nodes | Markat nodes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| resnet18 | torchvision | 1x3x128x128 | 8.956 | 8.980 | 1.00x | 33.19 | 46,803,032 | 12,021,485 | -74.3% | 49 | 215 |
| convnext_tiny | torchvision | 1x3x128x128 | 34.455 | 67.889 | 0.51x | 28.75 | 114,795,177 | 30,249,580 | -73.6% | 298 | 840 |
| vit_b_32 | torchvision | 1x3x128x128 | 34.291 | 36.263 | 0.95x | n/a (see notes) | 353,691,268 | 243,091,830 | -31.3% | 524 | 682 |
| vision_resnet_like | corpus | 2x3x32x32 | 0.130 | 0.254 | 0.51x | 58.69 | 59,799 | 90,539 | +51.4% | 15 | 45 |
| attention_vit_mha_stack | corpus | 2x3x16x16 | 0.638 | 0.866 | 0.74x | 34.43 | 254,375 | 417,012 | +63.9% | 121 | 261 |
| optimization_smoothquant_outlier | corpus | 2x32 | 0.027 | 0.018 | 1.50x | 32.73 | 21,582 | 35,874 | +66.2% | 6 | 18 |
| mixer_shared_qkv_dag | corpus | 2x16x16 | 0.098 | 0.110 | 0.89x | 39.27 | 18,105 | 44,924 | +148.1% | 17 | 37 |

Notes:

- Speedup > 1.00x means the Markat artifact was faster on CPU/ORT for that fixture on this host; < 1.00x means the QDQ/graph overhead cost more than the quantization saved on this runtime. Latency medians on shared or busy hosts move between runs -- treat single measurements as indicative and re-measure with the harness before acting on them.
- Artifact bytes shrink where the planner actually assigns INT8; on tiny corpus graphs the added QuantizeLinear/DequantizeLinear scales can outweigh the INT8 weights, so bytes grow (see the per-fixture `scheme_multiset` and QDQ counts in the JSON record).
- SQNR is n/a for `vit_b_32`: the randomly initialized model's FP32 reference output is all zeros on this input (zero-initialized head), so SQNR is undefined; the Markat outputs are bit-identical (`sqnr_exact_match` in the JSON record). Latency and bytes for those rows remain measured.

Reproduce: `python benchmarks/acceleration_report.py --markdown-out docs/acceleration.md` from the repository root. Each run writes a fresh record under `_bench_records/`.
