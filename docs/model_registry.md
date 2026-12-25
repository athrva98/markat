# Markat Model Registry

Single living source of truth for verified **`.ponnx` ChoiceGraph** compilation, latency, and numerical parity measurements across autonomous-vehicle (AV), robotics, vision, and dense-prediction models.

Every row in this registry comes from **real runtime measurements** (`resolve_ponnx()` on real hardware). No estimates or extrapolations are recorded.

---

## Measurement Protocol

- **Compiler path:** `.ponnx` ChoiceGraph with the stratified Rust e-graph engine (`crates/markat-egraph` / `markat._egraph_rs`). No legacy pre-`.ponnx` passes are used in these measurements.
- **Latency:** Unprofiled `p50` (`enable_profiling=False`), comparing `.ponnx` baseline candidate `0` against the `resolve_ponnx()` winning graph on the same device and execution provider.
- **Numerical parity:** Measured on the executed resolved graph against the PyTorch FP32 reference output (or original ONNX FP32 reference for direct ONNX imports) on seeded inputs (`torch.manual_seed(42)`).
- **`cand_last`:** Denotes pinning every `ChoiceSite` to its last candidate (uniform reduced precision: FP16 on GPU, BF16 on TPU).

---

## 1. Autonomous Vehicle Perception, Prediction & ML Planning (Tesla T4)

All runs below execute on NVIDIA **Tesla T4** with `onnxruntime-gpu` (`CUDAExecutionProvider`, FP16 ChoiceGraph candidates).

### Verified End-to-End Speedup & Parity

| Model / Module | Domain | Source / Weights | Shape / Nodes | Sites | Baseline → Resolved `p50` | Speedup | SQNR | Cosine | Finite | Notes |
|---|---|---|---|---:|---|---:|---:|---:|---|---|
| **`WayFormer` Perceiver IO** | Trajectory Prediction | `GALLERVICH/WayFormer-head` (`brier_fde=1.45.ckpt`, real weights) | `B=16, L=192, D=256` | 7 | `18.389 → 8.318 ms` | **2.21x** | 62.42 dB | 1.000000 | `True` | 2 real trained self-attn + FFN blocks loaded |
| **`WayFormer` Perceiver IO** | Trajectory Prediction | `GALLERVICH/WayFormer-head` (`brier_fde=1.45.ckpt`, real weights) | `B=64, L=192, D=256` | 7 | `68.882 → 31.932 ms` | **2.16x** | 62.40 dB | 1.000000 | `True` | 2 real trained self-attn + FFN blocks loaded |
| **`sparsedrive_backbone.onnx`** | E2E AV Backbone | `hous-lab/sparsedrive-trt-edge` | `6×3×384×704`, 175 nodes | 1 | `159.168 → 84.534 ms` | **1.88x** | 51.81 dB | 0.999997 | `True` | Direct ONNX-to-`.ponnx` import |
| **`HiVT` `MLPDecoder`** | Trajectory Prediction | `ZikangZhou/HiVT` | `N=512, C=256, K=6, T=30` | 8 | `3.715 → 1.993 ms` | **1.86x** | 65.27 dB | 1.000000 | `True` | `torch_geometric 2.8.1` |
| **`HiVT` `TemporalEncoder` stack** | Trajectory Prediction | `ZikangZhou/HiVT` | `T=20, N=256, C=128, L=4` | 5 | `6.792 → 3.796 ms` | **1.79x** | 63.04 dB | 1.000000 | `True` | 4-layer temporal self-attention stack |
| **`QCNet` `MLPLayer`** | Trajectory Prediction | `ZikangZhou/QCNet` | `N=4096, 256→1024→256` | 3 | `4.360 → 2.453 ms` | **1.78x** | 65.86 dB | 1.000000 | `True` | `torch_geometric 2.8.1` |
| **`diffusion_planner_encoder.onnx`** | ML Motion Planner | `AutowareFoundation/diffusion_planner` | 1,530 nodes (28.8 MB) | 1 | `27.277 → 17.347 ms` | **1.57x** | 45.02 dB | 0.999984 | `True` | Unlocked by PR #745 (`Concat` / shared `Resize` inputs) |
| **`bevformer_tiny_fixed.onnx`** | BEV Perception | `AXERA-TECH/bevformer` | `1×6×3×480×800`, 1,450 nodes | 23 | `216.004 → 140.829 ms` | **1.53x** | 68.49 dB | 1.000000 | `True` | Multi-stage `max_chunk_nodes=64` (PR #744 + PR #748); up from `0.30x` single-chunk |
| **`uniad` `stage6.onnx`** | E2E AV Planning | `PeterBaker/uniad-trt-model` | 366 nodes (12.9 MB) | 1 | `41.166 → 30.655 ms` | **1.34x** | 75.50 dB | 1.000000 | `True` | Direct ONNX-to-`.ponnx` import |
| **`QCNet` `MLPLayer`** | Trajectory Prediction | `ZikangZhou/QCNet` | `N=2048, 128→512→128` | 3 | `1.116 → 0.890 ms` | **1.25x** | 65.76 dB | 1.000000 | `True` | `torch_geometric 2.8.1` |
| **`HiVT` `MLPDecoder`** | Trajectory Prediction | `ZikangZhou/HiVT` | `N=128, C=128, K=6, T=30` | 8 | `0.807 → 0.774 ms` | **1.04x** | 61.59 dB | 1.000000 | `True` | Launch-bound at small batch |

### Known AV Gaps & Tracked Follow-Ups

| Model / Module | Source | Status | Exact Blocker / Next Action |
|---|---|---|---|
| `QCNet` `FourierEmbedding` | `ZikangZhou/QCNet` | `export_fail` | `torch.stack(act_0)` site-boundary metadata gap (list of tensors missing element specs) |
| `openpilot` `big_driving_supercombo.onnx` | `commaai/openpilot_driving_models` | `oom_t4` | `org.tinygrad:Contiguous` lowered (PR #744) and `Concat` mixed-dtype fixed (PR #748); baseline CUDA runs (`23.692 ms`), `resolve_ponnx()` exceeds T4 12 GB CPU RAM (needs L4/A100) |
| `sparsedrive_head/map/motion_plan_sim.onnx` | `hous-lab/sparsedrive-trt-edge` | `custom_op` | Requires TensorRT plugin `custom_op:DeformableAggregationPlugin` (isolated into singleton chunks by PR #744) |
| `uniad` `stage1.onnx` | `PeterBaker/uniad-trt-model` | `custom_op` | Requires `mmcv:ModulatedDeformConv2d` / `mmcv:MultiScaleDeformableAttention` |
| `diffusion_planner_decoder.onnx` / `diffusion_planner.onnx` | `AutowareFoundation/diffusion_planner` | `input_shape` | Dummy zero/ones `sampled_trajectories` shape mismatch inside `/dit/Reshape_1` and `/model/decoder/Reshape_2` |

---

## 2. Vision, Foundation & Dense Prediction (Tesla T4)

Measured with `export_ponnx(..., enable_precision_choices=True, precision_choices=("fp32", "fp16"))` and `resolve_ponnx(..., backend="cuda", budget=20)` on real pretrained Hugging Face weights (`bench_10_matrix_t4.json` + `bench_verify_743.json`, plus `vit-base-patch16-224` and `eva02_base_patch14_448` from the `0.5.0` T4 sweep).

| Model | Input | Sites (Groups) | Baseline → Resolved `p50` | Speedup | SQNR | Cosine | Finite | ORT Opt Nodes (Casts) |
|---|---|---:|---|---:|---:|---:|---|---|
| `facebook/dinov2-base` | `1×3×224×224` | 14 (3) | `21.768 → 7.164 ms` | **3.04x** | 42.49 dB | 0.999972 | `True` | 521 → 525 (2) |
| `google/vit-base-patch16-224` | `1×3×224×224` | 15 (—) | `14.46 → 4.98 ms` | **2.91x** | 59.86 dB | 0.999999 | `True` | 499 → 503 (2) |
| `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | `1×3×448×448` | 15 (—) | `77.71 → 29.84 ms` | **2.60x** | 51.93 dB | 0.999997 | `True` | 789 → 791 (2) |
| `timm/convnext_small.fb_in22k_ft_in1k_384` | `1×3×384×384` | 6 (4) | `27.469 → 11.347 ms` | **2.42x** | 39.51 dB | 0.999958 | `True` | 632 → 634 (2) |
| `nvidia/mit-b2` | `1×3×512×512` | 29 (13) | `31.814 → 16.106 ms` | **1.98x** | 44.14 dB | 0.999981 | `True` | 814 → 826 (10) |
| `depth-anything/Depth-Anything-V2-Small-hf` | `1×3×518×518` | 38 (23) | `67.411 → 34.438 ms` | **1.96x** | 67.29 dB | 1.000000 | `True` | 600 → 610 (9) |
| `facebook/convnext-tiny-224` | `1×3×224×224` | 25 (13) | `6.075 → 3.110 ms` | **1.95x** | 45.08 dB | 0.999984 | `True` | 323 → 327 (4) |
| `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` | `1×3×336×336` | 15 (4) | `7.927 → 4.640 ms` | **1.71x** | 46.29 dB | 0.999988 | `True` | 681 → 685 (4) |
| `facebook/deit-small-patch16-224` | `1×3×224×224` | 15 (4) | `6.342 → 3.753 ms` | **1.69x** | 49.57 dB | 0.999997 | `True` | 499 → 502 (2) |
| `microsoft/swinv2-tiny-patch4-window16-256` | `1×3×256×256` | 27 (18) | `11.034 → 7.172 ms` | **1.54x** | 52.48 dB | 0.999997 | `True` | 719 → 822 (6) |
| `timm/poolformerv2_s12.sail_in1k` | `1×3×224×224` | 45 (18) | `3.145 → 2.160 ms` | **1.46x** | 54.25 dB | 0.999998 | `True` | 278 → 312 (34) |
| `apple/mobilevit-small` | `1×3×256×256` | 44 (30) | `4.032 → 2.791 ms` | **1.44x** | 52.35 dB | 0.999999 | `True` | 403 → 409 (6) |
| `timm/convnextv2_pico.fcmae_ft_in1k` | `1×3×224×224` | 5 (4) | `5.215 → 3.922 ms` | **1.33x** | 37.25 dB | 0.999907 | `True` | 262 → 264 (2) |
| `timm/fastvit_sa12.apple_in1k` | `1×3×256×256` | 18 (11) | `4.119 → 3.463 ms` | **1.19x** | 6.33 dB* | 0.899410* | `True` | 322 → 328 (6) |
| `microsoft/cvt-13` | `1×3×224×224` | 27 (14) | `7.242 → 6.171 ms` | **1.17x** | 44.52 dB | 0.999983 | `True` | 723 → 737 (14) |
| `facebook/deit-tiny-patch16-224` | `1×3×224×224` | 15 (4) | `3.159 → 2.756 ms` | **1.15x** | 54.58 dB | 0.999998 | `True` | 499 → 503 (2) |
| `timm/mobilenetv4_conv_medium.e500_r256_in1k` | `1×3×256×256` | 50 (24) | `2.333 → 2.168 ms` | **1.08x** | 49.23 dB | 1.000000 | `True` | 156 (20) |
| `timm/ghostnet_100.in1k` | `1×3×224×224` | 70 (59) | `2.631 → 2.446 ms` | **1.08x** | 45.89 dB | 0.999987 | `True` | 213 (4) |
| `google/mobilenet_v2_1.0_224` | `1×3×224×224` | 32 (24) | `1.573 → 1.512 ms` | **1.04x** | 40.39 dB | 0.999955 | `True` | 100 → 132 (32) |
| `timm/repvit_m2_3.dist_450e_in1k` | `1×3×224×224` | 167 (73) | `7.999 → 8.033 ms` | **1.00x** | 52.56 dB | 0.999997 | `True` | 851 → 865 (14) |
| `timm/densenet121.ra_in1k` | `1×3×224×224` | 13 (13) | `4.794 → 4.878 ms` | **0.98x** | 57.21 dB | 0.999999 | `True` | 368 → 370 (2) |
| `timm/repvit_m1.dist_in1k` | `1×3×224×224` | 60 (41) | `3.533 → 3.685 ms` | **0.96x** | 55.91 dB | 0.999999 | `True` | 380 → 383 (3) |
| `timm/edgenext_small.usi_in1k` | `1×3×224×224` | 21 (14) | `3.184 → 3.359 ms` | **0.95x** | 55.09 dB | 0.999998 | `True` | 438 → 444 (6) |
| `timm/fastvit_t8.apple_in1k` | `1×3×256×256` | 16 (10) | `2.420 → 2.577 ms` | **0.94x** | 64.44 dB | 1.000000 | `True` | 254 → 258 (4) |

\* **`fastvit_sa12` note:** The `6.33 dB` figure is an ORT CUDA EP FP32 issue, not a Markat regression (PyTorch vs FX ingest = `999.00 dB`, PyTorch vs ORT CPU = `109.60 dB`, ORT CUDA FP32 baseline = `6.25 dB`).

### Pending Re-Verification After PR #746 / #747

| Model | Prior Issue | Fixing PR |
|---|---|---|
| `google/efficientnet-b3`, `timm/regnety_032.ra_in1k` | FP16 overflow returned `finite=False` when CUDA probe returned `None` | PR #746 (fail-closed `_passes_parity` + CPU EP fallback) |
| `nvidia/segformer-b2/b0`, `microsoft/swin-tiny`, `timm/coatnet_nano`, `microsoft/resnet-50` | Mixed `(float, float16)` dtype errors across site boundaries | PR #746 (`_prec_of_exit_cast`, `Pow`/`Clip`/`Pad` guards) + PR #747 (`ConstantOfShape`, `ScatterND`/`Where`) |

---

## 3. Additional Verified GPU (L4 / T4) & Google TPU `v5e1` Latency Results

Earlier `0.5.0` real-weight sweep records measured latency only (numerical parity metrics were not recorded in those runs and are intentionally omitted rather than estimated):

| Model | Hardware | Baseline → Resolved `p50` | Speedup |
|---|---|---|---:|
| `facebook/dinov2-small` | NVIDIA L4 | `28.01 → 11.87 ms` | **2.36x** |
| `facebook/dinov2-small` | Tesla T4 | `53.80 → 26.73 ms` | **2.01x** |
| `timm/convnext_tiny.in12k_ft_in1k` | Tesla T4 | `6.04 → 3.01 ms` | **2.01x** |
| `facebook/dinov2-base` | NVIDIA L4 | `63.49 → 33.34 ms` | **1.90x** |
| `timm/regnety_032.ra_in1k` | Tesla T4 | `6.46 → 3.76 ms` | **1.72x** |
| `microsoft/resnet-50` | Tesla T4 | `4.72 → 2.82 ms` | **1.67x** |
| `timm/edgenext_small.usi_in1k` | Tesla T4 | `4.61 → 3.31 ms` | **1.39x** |
| `timm/poolformerv2_s12.sail_in1k` | Tesla T4 | `3.11 → 2.58 ms` | **1.20x** |
| `google/mobilenet_v2_1.0_224` | NVIDIA L4 | `1.91 → 1.60 ms` | **1.20x** |
| `facebook/dinov2-base` | Google TPU `v5e1` | `3.48 → 3.28 ms` | **1.06x** |
| `microsoft/resnet-50` | Google TPU `v5e1` | `0.465 → 0.449 ms` | **1.04x** |
| `facebook/deit-tiny-patch16-224` | Google TPU `v5e1` | `0.406 → 0.393 ms` (`cand_last` 1.12x) | **1.03x** |
| `google/mobilenet_v2_1.0_224` | Google TPU `v5e1` | `0.321 → 0.312 ms` | **1.03x** |

---

## 4. Head-to-Head vs `onnx/optimizer` (Tesla T4)

Same GPU (`Tesla T4`), same `input_feed`, same warmup/runs, comparing ORT-CUDA FP32 baseline vs `onnxoptimizer 0.4.2` (`get_fuse_and_elimination_passes()`, 39 passes) vs Markat (`resolve_ponnx()` FP16 ChoiceGraph):

| Model | Baseline `p50` | `onnx/optimizer` `p50` | Markat `p50` | Markat vs Base | Markat vs `onnx/optimizer` | SQNR | Cosine | Finite |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `facebook/dinov2-base` | `18.451 ms` | `18.456 ms` (1.00x) | **`6.521 ms`** | **2.83x** | **2.83x** | 49.22 dB | 0.999995 | `True` |
| `nvidia/mit-b2` (`512×512`) | `29.947 ms` | `30.047 ms` (1.00x) | **`15.603 ms`** | **1.92x** | **1.93x** | 43.03 dB | 0.999975 | `True` |
| `AXERA-TECH/bevformer_tiny_fixed.onnx` (23 sites) | `211.158 ms` | `212.353 ms` (0.99x) | **`134.762 ms`** | **1.57x** | **1.58x** | 68.55 dB | 1.000000 | `True` |
| `facebook/convnext-tiny-224` | `10.526 ms` | `7.373 ms` (1.43x) | **`4.636 ms`** | **2.27x** | **1.59x** | 45.08 dB | 0.999984 | `True` |
| `microsoft/swin-tiny-patch4-window7-224` | `12.076 ms` | `6.819 ms` (1.77x) | **`5.414 ms`** | **2.23x** | **1.26x** | 54.72 dB | 0.999998 | `True` |
| `AutowareFoundation/diffusion_planner_encoder.onnx` | `27.277 ms`* | *ORT crash (`FusedMatMul dimension mismatch`)* | **`17.347 ms`*** | **1.57x*** | — | 45.02 dB* | 0.999984* | `True`* |

\* **`autoware_dp_encoder` note:** In the comparison script, `onnx/optimizer`'s `MatmulTransposeFusion` produced a graph that failed at ORT runtime (`Compute MatMul dimension mismatch` at `/encoder/neighbor_encoder/token_pre_project/fc1/MatMul/MatmulTransposeFusion/`), aborting that block before running Markat. The Markat row (`27.277 → 17.347 ms`, `1.57x`, `45.02 dB`) is from the prior isolated Tesla T4 run recorded in Section 1.

---

## 5. TensorRT EP FP16 (Myelin) vs Markat FP16 (Tesla T4)

Measured on NVIDIA **Tesla T4** with `onnxruntime-gpu 1.32.0` + TensorRT 10 (`libnvinfer.so.10`, `trt_fp16_enable=True` verified active on all runs). Compares CUDA EP FP32 baseline, native TensorRT EP FP16 (Myelin) baseline, and Markat's `.ponnx` FP16 graph executed on TensorRT EP FP16:

| Model | Sites | CUDA EP Base | TRT EP FP16 (Myelin) Base | Markat FP16 on TRT EP FP16 | vs Myelin FP16 | vs CUDA Base | SQNR | Cosine | Finite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `facebook/deit-small-patch16-224` | 15 | `9.717 ms` | `3.346 ms` (46.80 dB) | **`2.533 ms`** | **1.32x** | **3.84x** | 46.80 dB | 0.999990 | `True` |
| `facebook/dinov2-base` | 15 | `18.804 ms` | `6.943 ms` (38.59 dB) | **`5.813 ms`** | **1.19x** | **3.23x** | 35.59 dB | 0.999910 | `True` |
| `facebook/convnext-tiny-224` | 25 | `9.958 ms` | `3.245 ms` (44.88 dB) | **`2.863 ms`** | **1.13x** | **3.48x** | 45.22 dB | 0.999985 | `True` |
| `microsoft/swin-tiny-patch4-window7-224` | 21 | `12.176 ms` | `2.503 ms` (48.46 dB) | **`2.234 ms`** | **1.12x** | **5.45x** | 50.49 dB | 0.999996 | `True` |
| `nvidia/mit-b2` (`512×512`) | 29 | `31.752 ms` | `8.196 ms` (43.33 dB) | **`7.793 ms`** | **1.05x** | **4.07x** | 42.82 dB | 0.999974 | `True` |
| `timm/poolformerv2_s12.sail_in1k` | 45 | `6.497 ms` | `2.530 ms` (50.80 dB) | **`2.519 ms`** | 1.00x | **2.58x** | 48.20 dB | 0.999994 | `True` |
| `WayFormer` Perceiver IO (`B=16`, real weights) | 7 | `23.452 ms` | `5.420 ms` (56.68 dB) | `5.600 ms` | 0.97x | **4.19x** | 56.68 dB | 0.999999 | `True` |

*(Reproduce with `python examples/ponnx_vision_demo.py --model facebook/deit-small-patch16-224 --ep trt-fp16`.)*

### OpenVINO EP (CPU) & MLAS (Windows Local CPU)

Measured locally with `onnxruntime-openvino 1.24.1` + `openvino 2025.4.1` (`OpenVINOExecutionProvider` with `device_type="CPU"`, provider activation verified on both baseline and Markat sessions). Compares baseline candidate `0` (FP32) against all-FP16 candidate `1` (without `resolve_ponnx()` Stage-2 monotonicity fallback):

| Model | MLAS Base | MLAS All-FP16 | MLAS Ratio | MLAS SQNR | OpenVINO Base | OpenVINO All-FP16 | OV Ratio | OV SQNR | OV Cosine | Finite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `microsoft/swin-tiny-patch4-window7-224` | `57.029 ms` | `111.601 ms` | 0.51x | 56.21 dB | `24.515 ms` | **`21.761 ms`** | **1.13x** | 55.26 dB | 0.999999 | `True` |
| `facebook/deit-small-patch16-224` | `37.581 ms` | `60.738 ms` | 0.62x | 55.07 dB | `68.029 ms` | **`67.059 ms`** | **1.01x** | 55.17 dB | 0.999999 | `True` |
| `facebook/convnext-tiny-224` | `36.711 ms` | `40.895 ms` | 0.90x | 49.59 dB | `22.609 ms` | `23.035 ms` | 0.98x | 48.35 dB | 0.999993 | `True` |
| `facebook/dinov2-base` | `252.244 ms` | `286.003 ms` | 0.88x | 49.88 dB | `107.252 ms` | `115.972 ms` | 0.92x | 59.37 dB | 1.000000 | `True` |

*(Note: Pinning all sites to FP16 without monotonicity fallback regresses on x86 MLAS — reinforcing why `resolve_ponnx()` enforces `L(c*) <= L(c_base)`. OpenVINO EP is 1.6x–2.3x faster than MLAS on `convnext_tiny`, `swin_tiny`, and `dinov2_base`. Separately, on ORT `1.32.0` MLAS below:)*

### CPU-Native `.ponnx` INT8 Candidates (`1.1.0`, Local Windows CPU)

Measured locally comparing baseline candidate `0` (FP32) against pinned `int8_dynamic` (`DynamicQuantizeLinear + MatMulInteger`, targeting ORT MLAS) and calibrated `int8_static_qdq` (`uint8` asymmetric activations + `int8` per-channel weights, depthwise `Conv` `group > 1` kept FP32, targeting OpenVINO LPT) with `onnxruntime-openvino 1.24.1` + `openvino 2025.4.1` (`OpenVINOExecutionProvider` with `device_type="CPU"` verified active):

| Model | Sites (`MMI` / `QL`) | MLAS Base | MLAS `int8_dynamic` | MLAS `dyn` SQNR / Cos | OV Base | OV `int8_static_qdq` | OV `sqdq` SQNR / Cos | Finite |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `facebook/deit-small-patch16-224` | 14 (73 / 50) | `32.315 ms` | `38.857 ms` (0.83x) | 17.22 dB / 0.990504 | `65.500 ms` | **`45.162 ms` (1.45x)** | 18.37 dB / 0.992925 | `True` |
| `facebook/convnext-tiny-224` | 23 (37 / 41) | `40.574 ms` | **`35.817 ms` (1.13x)** | 16.87 dB / 0.989893 | `21.040 ms` | **`9.530 ms` (2.21x)** | 17.36 dB / 0.991054 | `True` |
| `microsoft/swin-tiny-patch4-window7-224` | 18 (76 / 53) | `56.523 ms` | **`34.992 ms` (1.62x)** | 13.26 dB / 0.979974 | `19.859 ms` | **`10.751 ms` (1.85x)** | 13.79 dB / 0.980671 | `True` |
| `facebook/dinov2-base`* | 13 (72 / 49) | `145.951 ms` | **`76.969 ms` (1.90x)** | 0.54 dB / 0.527038 | `516.991 ms` | **`131.569 ms` (3.93x)** | 0.57 dB / 0.533053 | `True` |

*(Cross-dialect check on the same artifacts: `int8_static_qdq` regresses on MLAS at `0.30x–0.58x` (`deit_small` `19.10 dB`, `convnext_tiny` `17.95 dB`, `swin_tiny` `13.22 dB`, `dinov2_base` `0.53 dB`), while `int8_dynamic` regresses on OpenVINO EP for `deit_small` (`0.36x`, `18.57 dB`), `convnext_tiny` (`0.52x`, `17.03 dB`), and `swin_tiny` (`0.42x`, `13.54 dB`), with `dinov2_base` at `1.91x` (`0.60 dB`). `int8_dynamic` uses `qdq_safe=True` so adjacent weight pairs satisfy `|w_q[2k]| + |w_q[2k+1]| <= 128` for saturation-free x86 AVX2 `vpmaddubsw` execution.)*

\* **`dinov2-base` outlier note:** The low `int8_dynamic` parity was verified bit-exact against float-simulated `MatMulInteger` (`357.45 dB`, `cos = 1.000000` prior to `qdq_safe=True`) — it reflects inherent per-tensor activation quantization loss on DINOv2's high-magnitude outlier channels rather than an arithmetic or kernel bug. Pass `min_sqnr_db` / `min_cosine` to `resolve_ponnx()` to fall back to FP32 when strict accuracy floors apply.

### CPU / MLAS (`CPUExecutionProvider`, ORT 1.32.0)

| Model | Baseline `p50` | Markat FP16 `p50` | Speedup | SQNR | Cosine | Finite | Reproduce |
|---|---:|---:|---:|---:|---:|---|---|
| `facebook/deit-small-patch16-224` | `67.059 ms` | **`45.960 ms`** | **1.46x** | 53.26 dB | 0.999999 | `True` | `python examples/ponnx_vision_demo.py --model facebook/deit-small-patch16-224 --ep cpu` |

---

## 6. Parallel E-Graph & `.ponnx` Compilation (`1.0.1`, Local 24-Thread CPU)

All rows below verify **exact determinism** (`deterministic_match=True` / SHA-256 byte-identical `.ponnx` output) across thread and worker counts with zero `unsafe` Rust.

### Tuned Rust E-Graph Micro-Benchmarks (`scratch/pyd_101_tuned`, commit `50eb4c5`)

| Benchmark | Workload | `1T` | `2T` | `4T` | `8T` | Exact Match |
|---|---|---:|---:|---:|---:|---|
| Intra-rule saturation | `10k_nodes` (`double_neg`) | `17.175 ms` (1.00x) | `21.337 ms` (0.80x) | `21.006 ms` (0.82x) | `28.187 ms` (0.61x) | `True` |
| Intra-rule saturation | `25k_nodes` (`double_neg`) | `56.235 ms` (1.00x) | `61.139 ms` (0.92x) | `59.072 ms` (0.95x) | `66.712 ms` (0.84x) | `True` |
| Pareto-K tree | `depth=10`, 41 nodes, frontier=4 | `0.813 ms` (1.00x) | — | **`0.745 ms` (1.09x)** | **`0.740 ms` (1.10x)** | `True` |
| Pareto-K shared DAG | 57 classes, 165 nodes, 3 roots, frontier=3 | `4.957 ms` (1.00x) | `4.884 ms` (1.01x) | **`4.665 ms` (1.06x)** | `6.165 ms` (0.80x) | `True` |

*(Gating Pareto parallelism on `has_sharing && nodes >= 64 || nodes >= 128` capped at 8 threads eliminated the pre-tune `depth=10` tree thread-spawn regression of `1.02 → 6.98 ms` / `0.15x`.)*

### Real Hugging Face `export_ponnx()` Byte-Identity & Wall Time

| Model | Repo | Build | Sites (Groups / Cands) | `1w` | `4w` | `8w` | Best vs `1w` | SHA-256 (16 hex) | Byte-Identical |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `mit_b2_512` | `nvidia/mit-b2` | Tuned (`50eb4c5`) | 29 (13 / 58) | `36.918 s` | `35.895 s` (1.03x) | **`30.999 s`** | **1.19x** | `a050d7e959fcd09a` | `True` |
| `swin_tiny_224` | `microsoft/swin-tiny-patch4-window7-224` | Tuned (`50eb4c5`) | 21 (18 / 42) | `75.652 s` | **`73.434 s`** (1.03x) | `74.585 s` (1.01x) | **1.03x** | `85b708c9db5d5349` | `True` |
| `convnext_tiny_224` | `facebook/convnext-tiny-224` | Pre-tune | 25 (13 / 50) | `23.706 s` | `25.351 s` (0.94x) | **`22.201 s`** | **1.07x** | `7804b41037ea0c3f` | `True` |
| `deit_small_224` | `facebook/deit-small-patch16-224` | Pre-tune | 15 (4 / 30) | `25.811 s` | `25.070 s` (1.03x) | **`24.998 s`** | **1.03x** | `7fa24857abf23cbb` | `True` |

*(Note: End-to-end `export_ponnx()` wall time is dominated by sequential PyTorch FX lifting and ONNX tracing (~22s on `deit-small`), while the GIL-released Rust e-graph search accounts for ~1–2s. The Pareto thread-gating fix in PR #759 (`50eb4c5`) turned `swin_tiny_224` from a pre-tune `0.93x/0.91x` regression into `1.03x/1.01x` and lifted `mit_b2_512` from `1.05x` to `1.19x` at 8 workers, with 100% byte-identical `.ponnx` output across all tested worker counts.)*

---

## 7. How to Add a Model

Every PR adding or updating a row in this registry must record **real hardware measurements**:

1. **Model / Module**, **Domain**, and exact **Source / Weights** (Hugging Face repo ID, checkpoint filename, or GitHub commit).
2. **Input shape / node count** and **ChoiceSite count**.
3. **Baseline → Resolved `p50` ms** and **Speedup** on the named hardware target.
4. **Executed numerical parity:** `SQNR dB`, `Cosine`, and `Finite`.
5. **Notes / PR reference** (or exact blocker if status is `export_fail` / `oom` / `custom_op`).
