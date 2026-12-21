# Acceleration Report (`.ponnx` ChoiceGraph, Real Weights)

Verified end-to-end with Markat `0.5.0` using the `.ponnx` ChoiceGraph compiler and stratified Rust e-graph engine (`crates/markat-egraph`).

- **Protocol:** real HuggingFace weights (`weights != None`), unprofiled `p50` latency (`enable_profiling=False`), comparing `.ponnx` baseline candidate `0` against `resolve_ponnx()` winning graph on the same device and execution provider.
- **Compiler path:** `.ponnx` ChoiceGraph only (no legacy pre-`.ponnx` passes).

## Verified GPU & TPU Results

| Model | Hardware | Baseline → Resolved `p50` | Speedup |
|---|---|---|---|
| `google/vit-base-patch16-224` | Tesla T4 | 15.49 → 5.31 ms | **2.92x** |
| `facebook/dinov2-base` | Tesla T4 | 142.06 → 56.78 ms | **2.50x** |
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
