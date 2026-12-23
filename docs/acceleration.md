# Acceleration Report (`.ponnx` ChoiceGraph, Real Weights)

Verified end-to-end with Markat `0.5.0` using the `.ponnx` ChoiceGraph compiler and stratified Rust e-graph engine (`crates/markat-egraph`).

- **Protocol:** real HuggingFace weights (`weights != None`), unprofiled `p50` latency (`enable_profiling=False`), comparing `.ponnx` baseline candidate `0` against `resolve_ponnx()` winning graph on the same device and execution provider.
- **Compiler path:** `.ponnx` ChoiceGraph only (no legacy pre-`.ponnx` passes).

## Modern Production Models (Latency + Numerical Parity, Tesla T4)

Measured with `export_ponnx(..., enable_precision_choices=True, precision_choices=("fp32", "fp16"))` and `resolve_ponnx(..., backend="cuda", budget=20)` on real pretrained HuggingFace weights (`NVIDIA Tesla T4`, `ORT 1.32.0`, `CUDAExecutionProvider`). Numerical parity is measured on the executed resolved graph against the PyTorch FP32 reference output on seeded input (`torch.manual_seed(42)`).

| Model | Input | Hardware | Baseline → Resolved `p50` | Speedup | SQNR | Cosine | Max Abs Diff | Rel L2 | Sites | ORT Opt Nodes (Casts) |
|---|---|---|---|---|---|---|---|---|---|---|
| `facebook/dinov2-base` | 224×224 | Tesla T4 | 18.89 → 6.17 ms | **3.06x** | 39.50 dB | 0.999963 | 6.32e-03 | 1.06e-02 | 15 | 526 → 530 (2 casts) |
| `google/vit-base-patch16-224` | 224×224 | Tesla T4 | 14.46 → 4.98 ms | **2.91x** | 59.86 dB | 0.999999 | 5.24e-03 | 1.02e-03 | 15 | 499 → 503 (2 casts) |
| `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | 448×448 | Tesla T4 | 77.71 → 29.84 ms | **2.60x** | 51.93 dB | 0.999997 | 1.28e-02 | 2.53e-03 | 15 | 789 → 791 (2 casts) |
| `nvidia/segformer-b2-finetuned-ade-512-512` | 512×512 | Tesla T4 | 55.89 → 27.07 ms | **2.06x** | 65.69 dB | 1.000000 | 3.56e-02 | 5.19e-04 | 34 | 848 → 874 (26 casts) |
| `depth-anything/Depth-Anything-V2-Small-hf` | 518×518 | Tesla T4 | 60.50 → 31.57 ms | **1.92x** | 65.70 dB | 1.000000 | 6.16e-03 | 5.19e-04 | 38 | 600 → 624 (22 casts) |
| `timm/repvit_m1.dist_in1k` | 224×224 | Tesla T4 | 5.47 → 3.82 ms | **1.43x** | 50.55 dB | 0.999996 | 1.02e-02 | 2.97e-03 | 94 | 380 → 414 (34 casts) |
| `microsoft/swinv2-tiny-patch4-window16-256` | 256×256 | Tesla T4 | 10.88 → 8.38 ms | **1.30x** | 53.50 dB | 0.999998 | 7.48e-04 | 2.11e-03 | 46 | 733 → 880 (50 casts) |
| `timm/fastvit_t8.apple_in1k` | 256×256 | Tesla T4 | 3.48 → 3.29 ms | **1.06x** | 60.50 dB | 1.000000 | 4.08e-03 | 9.44e-04 | 26 | 254 → 261 (7 casts) |

## Additional Verified GPU & TPU Latency Results

Earlier sweep records measured latency only (numerical parity metrics were not recorded in those runs and are intentionally left out rather than estimated):

| Model | Hardware | Baseline → Resolved `p50` | Speedup |
|---|---|---|---|
| `facebook/dinov2-small` | NVIDIA L4 | 28.01 → 11.87 ms | **2.36x** |
| `facebook/dinov2-small` | Tesla T4 | 53.80 → 26.73 ms | **2.01x** |
| `timm/convnext_tiny.in12k_ft_in1k` | Tesla T4 | 6.04 → 3.01 ms | **2.01x** |
| `facebook/dinov2-base` | NVIDIA L4 | 63.49 → 33.34 ms | **1.90x** |
| `timm/regnety_032.ra_in1k` | Tesla T4 | 6.46 → 3.76 ms | **1.72x** |
| `microsoft/resnet-50` | Tesla T4 | 4.72 → 2.82 ms | **1.67x** |
| `timm/edgenext_small.usi_in1k` | Tesla T4 | 4.61 → 3.31 ms | **1.39x** |
| `timm/poolformerv2_s12.sail_in1k` | Tesla T4 | 3.11 → 2.58 ms | **1.20x** |
| `google/mobilenet_v2_1.0_224` | NVIDIA L4 | 1.91 → 1.60 ms | **1.20x** |
| `facebook/dinov2-base` | Google TPU `v5e1` | 3.48 → 3.28 ms | **1.06x** |
| `microsoft/resnet-50` | Google TPU `v5e1` | 0.465 → 0.449 ms | **1.04x** |
| `facebook/deit-tiny-patch16-224` | Google TPU `v5e1` | 0.406 → 0.393 ms (`cand_last` 1.12x) | **1.03x** |
| `google/mobilenet_v2_1.0_224` | Google TPU `v5e1` | 0.321 → 0.312 ms | **1.03x** |

## Notes

- All timings above are measured on real accelerator hardware (`Tesla T4`, `NVIDIA L4`, and `Google TPU v5e1`) with real pretrained weights.
- `cand_last` denotes pinning every `ChoiceSite` to its last candidate (uniform reduced precision: FP16 on GPU, BF16 on TPU).
- The previous `0.4.1` CPU-only report used randomly initialized `weights=None` models and legacy pre-`.ponnx` INT8 QDQ passes; it has been replaced because it did not reflect the `.ponnx` ChoiceGraph compiler or real hardware execution.
