# Markat Model Registry

Single living source of truth for verified **`.ponnx` ChoiceGraph** compilation, latency, and numerical parity measurements across autonomous-vehicle (AV), robotics, vision, and dense-prediction models.

Every row in this registry comes from **real runtime measurements** on real hardware. Sections explicitly marked as **`cand_last` diagnostic** pin every `ChoiceSite` to its last candidate rather than running monotonic `resolve_ponnx()` Stage-2 fallback. No estimates or extrapolations are recorded.

---

## Measurement Protocol

- **Compiler path:** `.ponnx` ChoiceGraph with the stratified Rust e-graph engine (`crates/markat-egraph` / `markat._egraph_rs`). No legacy pre-`.ponnx` passes are used in these measurements.
- **Latency:** Unprofiled `p50` (`enable_profiling=False`), comparing `.ponnx` baseline candidate `0` against the `resolve_ponnx()` winning graph on the same device and execution provider.
- **Numerical parity:** Measured on the executed resolved graph against the PyTorch FP32 reference output (or original ONNX FP32 reference for direct ONNX imports) on seeded inputs (`torch.manual_seed(42)`).
- **`cand_last`:** Denotes pinning every `ChoiceSite` to its last candidate (uniform reduced precision: FP16 on GPU, BF16 on TPU).

---

## 1. Autonomous Vehicle Perception, Prediction & ML Planning (Tesla T4, `v0.5.0`–`v1.0.0` Era)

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

## 2. Vision, Foundation & Dense Prediction (Tesla T4, `v0.5.0`–`v1.0.0` Era)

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
| `nvidia/segformer-b2-finetuned-ade-512-512`, `nvidia/segformer-b0-finetuned-ade-512-512`, `microsoft/swin-tiny-patch4-window7-224`, `timm/coatnet_nano_rw_224.sw_in1k`, `microsoft/resnet-50` | Mixed `(float, float16)` dtype errors across site boundaries | PR #746 (`_prec_of_exit_cast`, `Pow`/`Clip`/`Pad` guards) + PR #747 (`ConstantOfShape`, `ScatterND`/`Where`) |

---

## 3. Additional Verified GPU (L4 / T4) & Google TPU `v5e1` Latency Results (`v0.5.0`)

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
| `facebook/deit-tiny-patch16-224` | Google TPU `v5e1` | `0.406 → 0.393 ms` (diagnostic `cand_last`: 1.12x, not `resolve_ponnx()`) | **1.03x** |
| `google/mobilenet_v2_1.0_224` | Google TPU `v5e1` | `0.321 → 0.312 ms` | **1.03x** |

---

## 4. Head-to-Head vs `onnx/optimizer` (Tesla T4, `v0.5.0`–`v1.0.0` Era)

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

## 5. TensorRT EP FP16 (Myelin) vs Markat FP16 (Tesla T4, `v1.0.0`–`v1.1.0`)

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

### OpenVINO EP (CPU) & MLAS Diagnostic `cand_last` (Local Windows CPU, `v1.0.0`–`v1.1.0`)

Measured locally with `onnxruntime-openvino 1.24.1` + `openvino 2025.4.1` (`OpenVINOExecutionProvider` with `device_type="CPU"`, provider activation verified on both baseline and Markat sessions). **Diagnostic `cand_last` only** — compares baseline candidate `0` (FP32) against pinned all-FP16 candidate `1` **without** `resolve_ponnx()` Stage-2 monotonicity fallback:

| Model | MLAS Base | MLAS All-FP16 | MLAS Ratio | MLAS SQNR | OpenVINO Base | OpenVINO All-FP16 | OV Ratio | OV SQNR | OV Cosine | Finite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `microsoft/swin-tiny-patch4-window7-224` | `57.029 ms` | `111.601 ms` | 0.51x | 56.21 dB | `24.515 ms` | **`21.761 ms`** | **1.13x** | 55.26 dB | 0.999999 | `True` |
| `facebook/deit-small-patch16-224` | `37.581 ms` | `60.738 ms` | 0.62x | 55.07 dB | `68.029 ms` | **`67.059 ms`** | **1.01x** | 55.17 dB | 0.999999 | `True` |
| `facebook/convnext-tiny-224` | `36.711 ms` | `40.895 ms` | 0.90x | 49.59 dB | `22.609 ms` | `23.035 ms` | 0.98x | 48.35 dB | 0.999993 | `True` |
| `facebook/dinov2-base` | `252.244 ms` | `286.003 ms` | 0.88x | 49.88 dB | `107.252 ms` | `115.972 ms` | 0.92x | 59.37 dB | 1.000000 | `True` |

*(Note: Pinning all sites to FP16 without monotonicity fallback regresses on x86 MLAS — reinforcing why `resolve_ponnx()` enforces `L(c*) <= L(c_base)`. OpenVINO EP is 1.6x–2.3x faster than MLAS on `convnext_tiny`, `swin_tiny`, and `dinov2_base`. Separately, on ORT `1.32.0` MLAS below:)*

### CPU-Native `.ponnx` INT8 Diagnostic `cand_last` Candidates (`v1.1.0`, Local Windows CPU)

Measured locally comparing baseline candidate `0` (FP32) against pinned **`cand_last`** `int8_dynamic` (`DynamicQuantizeLinear + MatMulInteger`, targeting ORT MLAS) and calibrated **`cand_last`** `int8_static_qdq` (`uint8` asymmetric activations + `int8` per-channel weights, depthwise `Conv` `group > 1` kept FP32, targeting OpenVINO LPT) **without** `resolve_ponnx()` monotonicity/SQNR gating, using `onnxruntime-openvino 1.24.1` + `openvino 2025.4.1` (`OpenVINOExecutionProvider` with `device_type="CPU"` verified active):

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

### Tuned Rust E-Graph Micro-Benchmarks (`v1.0.1`, commit `50eb4c5`)

| Benchmark | Workload | `1T` | `2T` | `4T` | `8T` | Exact Match |
|---|---|---:|---:|---:|---:|---|
| Intra-rule saturation | `10k_nodes` (`double_neg`) | `17.175 ms` (1.00x) | `21.337 ms` (0.80x) | `21.006 ms` (0.82x) | `28.187 ms` (0.61x) | `True` |
| Intra-rule saturation | `25k_nodes` (`double_neg`) | `56.235 ms` (1.00x) | `61.139 ms` (0.92x) | `59.072 ms` (0.95x) | `66.712 ms` (0.84x) | `True` |
| Pareto-K tree | `depth=10`, 41 nodes, frontier=4 | `0.813 ms` (1.00x) | — | **`0.745 ms` (1.09x)** | **`0.740 ms` (1.10x)** | `True` |
| Pareto-K shared DAG | 57 classes, 165 nodes, 3 roots, frontier=3 | `4.957 ms` (1.00x) | `4.884 ms` (1.01x) | **`4.665 ms` (1.06x)** | `6.165 ms` (0.80x) | `True` |

*(Gating Pareto parallelism on `has_sharing && nodes >= 64 || nodes >= 128` capped at 8 threads eliminated the pre-tune `depth=10` tree thread-spawn regression of `1.02 → 6.98 ms` / `0.15x`.)*

### Real Hugging Face `export_ponnx()` Byte-Identity & Wall Time — Tuned (`v1.0.1`, commit `50eb4c5`)

| Model | Repo | Sites (Groups / Cands) | `1w` | `4w` | `8w` | Best vs `1w` | SHA-256 (16 hex) | Byte-Identical |
|---|---|---:|---:|---:|---:|---:|---|---|
| `mit_b2_512` | `nvidia/mit-b2` | 29 (13 / 58) | `36.918 s` | `35.895 s` (1.03x) | **`30.999 s`** | **1.19x** | `a050d7e959fcd09a` | `True` |
| `swin_tiny_224` | `microsoft/swin-tiny-patch4-window7-224` | 21 (18 / 42) | `75.652 s` | **`73.434 s`** (1.03x) | `74.585 s` (1.01x) | **1.03x** | `85b708c9db5d5349` | `True` |

### Real Hugging Face `export_ponnx()` Byte-Identity & Wall Time — Pre-tune (`v1.0.1`, before `50eb4c5`)

| Model | Repo | Sites (Groups / Cands) | `1w` | `4w` | `8w` | Best vs `1w` | SHA-256 (16 hex) | Byte-Identical |
|---|---|---:|---:|---:|---:|---:|---|---|
| `convnext_tiny_224` | `facebook/convnext-tiny-224` | 25 (13 / 50) | `23.706 s` | `25.351 s` (0.94x) | **`22.201 s`** | **1.07x** | `7804b41037ea0c3f` | `True` |
| `deit_small_224` | `facebook/deit-small-patch16-224` | 15 (4 / 30) | `25.811 s` | `25.070 s` (1.03x) | **`24.998 s`** | **1.03x** | `7fa24857abf23cbb` | `True` |

*(Note: End-to-end `export_ponnx()` wall time is dominated by sequential PyTorch FX lifting and ONNX tracing (~22s on `deit-small`), while the GIL-released Rust e-graph search accounts for ~1–2s. The Pareto thread-gating fix in PR #759 (`50eb4c5`) turned `swin_tiny_224` from a pre-tune `0.93x/0.91x` regression into `1.03x/1.01x` and lifted `mit_b2_512` from `1.05x` to `1.19x` at 8 workers, with 100% byte-identical `.ponnx` output across all tested worker counts.)*

---

## 7. EPIC 20 Expansion: Detection, Robotics, SLAM, Audio & Edge Backbones (`v1.1.x` / `epic20-dev`, `#765`)

All rows below are **real hardware measurements** on `epic20-dev` (with the `torch.export` inline-guard fix, divergent `choice_group_id` split fix, and mutable-op functionalization fix):

- **GPU:** NVIDIA **Tesla T4** (`onnxruntime-gpu 1.32.0` + TensorRT 10 `libnvinfer.so.10`, `trt_fp16_enable=True` verified active on every TRT row).
- **OpenVINO EP CPU:** Local Windows CPU (`onnxruntime-openvino 1.24.1` + `openvino 2025.4.1`, `device_type="CPU"`, `OpenVINOExecutionProvider` verified active on both baseline and calibrated `int8_static_qdq` sessions).
- **ORT MLAS CPU:** Local Windows CPU (`CPUExecutionProvider`, `int8_dynamic` with `qdq_safe=True`).

### 7.1 Phase 1 — Quick-Win Models (13 Models, `#766`/`#768`/`#769`/`#770`/`#771`/`#772`/`#773`)

#### Tesla T4 — CUDA EP & TensorRT 10 EP FP16 vs Myelin

| Model | Input | Sites (Groups) | CUDA Base → Resolved | CUDA Speedup (SQNR) | TRT Myelin FP16 | Markat TRT FP16 | vs Myelin | vs CUDA Base | TRT SQNR / Cos | Finite |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `timm/mobilenetv3_large_100.ra_in1k` | `1×3×224×224` | 39 (27) | `2.461 → 1.789 ms` | **1.38x** (47.80 dB) | `1.235 ms` | **`1.052 ms`** | **1.17x** | **2.34x** | 47.49 dB / 0.999991 | `True` |
| `timm/mobilenetv4_hybrid_medium.e500_r224_in1k` | `1×3×224×224` | 58 (27) | `5.058 → 3.614 ms` | **1.40x** (45.89 dB) | `1.489 ms` | **`1.323 ms`** | **1.13x** | **3.82x** | 45.21 dB / 0.999999 | `True` |
| `timm/tiny_vit_5m_224.dist_in22k_ft_in1k` | `1×3×224×224` | 29 (19) | `6.445 → 3.235 ms` | **1.99x** (39.15 dB) | `2.180 ms` | **`1.935 ms`** | **1.13x** | **3.33x** | 39.33 dB / 0.999948 | `True` |
| `moonshine-ai/moonshine-tiny` (`encoder`) | `1×16000` | 10 (5) | `3.396 → 3.240 ms` | **1.05x** (56.39 dB) | `1.147 ms` | **`1.024 ms`** | **1.12x** | **3.32x** | 46.86 dB / 0.999990 | `True` |
| `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` | `1×3×518×518` | 41 (23) | `77.296 → 36.269 ms` | **2.13x** (63.19 dB) | `26.513 ms` | **`23.912 ms`** | **1.11x** | **3.23x** | 52.36 dB / 0.999999 | `True` |
| `facebook/sam2.1-hiera-tiny` (`vision_encoder`) | `1×3×1024×1024` | 26 (22) | `217.369 → 80.802 ms` | **2.69x** (46.87 dB) | `40.155 ms` | **`38.511 ms`** | **1.04x** | **5.64x** | 41.11 dB / 0.999961 | `True` |
| `openai/whisper-tiny` (`encoder`) | `1×80×3000` | 7 (4) | `20.328 → 8.520 ms` | **2.39x** (57.10 dB) | `3.492 ms` | **`3.491 ms`** | **1.00x** | **5.82x** | 47.95 dB / 0.999992 | `True` |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `1×1024×128` | 16 (5) | `142.252 → 59.250 ms` | **2.40x** (74.83 dB) | `41.440 ms` | `41.559 ms` | `1.00x` | **3.42x** | 65.47 dB / 1.000000 | `True` |
| `usyd-community/vitpose-base-simple` | `1×3×256×192` | 15 (4) | `13.864 → 5.660 ms` | **2.45x** (50.06 dB) | `4.465 ms` | `4.818 ms` | `0.93x` | **2.88x** | 45.96 dB / 0.999989 | `True` |
| `PekingU/rtdetr_v2_r18vd`\* | `1×3×640×640` | 85 (39) | `25.176 → 19.064 ms` | **1.32x** (66.34 dB) | `6.091 ms` | `6.831 ms` | `0.89x` | **3.69x** | 59.84 dB / 1.000000 | `True` |
| `timm/efficientformerv2_s0.snap_dist_in1k` | `1×3×224×224` | 12 (12) | `4.526 → 3.074 ms` | **1.47x** (25.61 dB) | `1.296 ms` | `1.523 ms` | `0.85x` | **2.97x** | 24.38 dB / 0.998206 | `True` |
| `ustc-community/dfine-small-coco`\* | `1×3×640×640` | 115 (63) | `16.076 → 13.139 ms` | **1.22x** (73.23 dB) | `5.114 ms` | `10.040 ms` | `0.51x` | **1.60x** | 22.80 dB / 0.997416 | `True` |
| `google/siglip2-base-patch16-224` (`vision_model`) | `1×3×224×224` | — | *OOM (`rc=-9`) on 12 GB Colab CPU RAM* | — | — | — | — | — | — | — |

#### Local CPU — ORT MLAS (`int8_dynamic`) & OpenVINO EP (`int8_static_qdq`)

| Model | MLAS Base → `int8_dynamic` | MLAS Ratio (SQNR / Cos) | OV Base → `int8_static_qdq` | OV Speedup | OV SQNR / Cos | Finite |
|---|---|---|---:|---:|---|---|
| `timm/efficientformerv2_s0.snap_dist_in1k` | `15.120 ms` (0 `MMI`) | — (sqdq: 9.19 dB) | `14.721 → 4.355 ms` | **3.38x** | 9.29 dB / 0.941256 | `True` |
| `usyd-community/vitpose-base-simple` | `180.636 → 59.461 ms` | **3.04x** (22.86 dB / 0.997430) | `52.413 → 17.449 ms` | **3.00x** | 21.33 dB / 0.996876 | `True` |
| `google/siglip2-base-patch16-224` (`vision_model`)† | `195.575 → 101.384 ms` | **1.93x** (2.70 dB / 0.732870) | `48.209 → 20.477 ms` | **2.35x** | 2.71 dB / 0.734685 | `True` |
| `timm/tiny_vit_5m_224.dist_in22k_ft_in1k` | `43.663 → 21.346 ms` | **2.05x** (7.75 dB / 0.939471) | `10.417 → 5.439 ms` | **1.92x** | 6.90 dB / 0.929593 | `True` |
| `moonshine-ai/moonshine-tiny` (`encoder`) | `10.864 → 6.738 ms` | **1.61x** (26.25 dB / 0.998814) | `9.160 → 5.037 ms` | **1.82x** | 25.63 dB / 0.998633 | `True` |
| `timm/mobilenetv4_hybrid_medium.e500_r224_in1k` | `14.641 → 10.334 ms` | **1.42x** (56.55 dB / 0.999999) | `6.509 → 3.849 ms` | **1.69x** | 21.39 dB / 0.999693 | `True` |
| `timm/mobilenetv3_large_100.ra_in1k` | `2.207 → 2.683 ms` | 0.82x (40.67 dB / 0.999957) | `2.881 → 1.891 ms` | **1.52x** | 19.74 dB / 0.994768 | `True` |
| `openai/whisper-tiny` (`encoder`) | `263.436 → 204.856 ms` | **1.29x** (20.47 dB / 0.995504) | `44.886 → 31.688 ms` | **1.42x** | 20.46 dB / 0.995493 | `True` |
| `facebook/sam2.1-hiera-tiny` (`vision_encoder`) | `2010.164 → 758.077 ms` | **2.65x** (16.29 dB / 0.988215) | `365.608 → 271.239 ms` | **1.35x** | 16.42 dB / 0.988554 | `True` |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `2081.441 → 1656.227 ms` | **1.26x** (44.19 dB / 0.999984) | `781.062 → 666.761 ms` | **1.17x** | 44.48 dB / 0.999985 | `True` |
| `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` | `1295.584 → 942.649 ms` | **1.37x** (35.52 dB / 0.999993) | `402.129 → 389.163 ms` | **1.03x** | 42.92 dB / 0.999975 | `True` |
| `PekingU/rtdetr_v2_r18vd`\* | `200.124 → 264.133 ms` | 0.76x (33.29 dB / 0.999961) | *`ov_fail`: `Cos(7)` `float64`* | — | — | — |
| `ustc-community/dfine-small-coco`\* | `135.718 → 165.048 ms` | 0.82x (31.96 dB / 0.999927) | *`ov_fail`: `Cos(7)` `float64`* | — | — | — |

\* **`rtdetr_v2_r18vd` / `dfine-small-coco` note:** Baseline ONNX vs PyTorch FP32 is `15.48 dB` / `15.30 dB` (cos `0.994111` / `0.990086`). On OpenVINO EP CPU, both fail on `Cos(7)` (`TensorProto.DOUBLE` sinusoidal positional embedding).

† **`siglip2-base-patch16-224` note:** Low per-tensor INT8 SQNR (`2.70–2.71 dB`) reflects high-magnitude outlier channels in the vision encoder (similar to `dinov2-base`); `min_sqnr_db` / `min_cosine` gates in `resolve_ponnx()` fall back to FP32 when strict accuracy floors apply.

---

### 7.2 Phase 2 — Embodied Robotics Policies & Visual SLAM (`#767`/`#768`)

#### Local CPU — ORT MLAS (`int8_dynamic`) & OpenVINO EP (`int8_static_qdq`)

| Model | Sites (MLAS / OV) | MLAS Base → `int8_dynamic` | MLAS Ratio (SQNR / Cos) | OV Base → `int8_static_qdq` | OV Speedup | OV SQNR / Cos | Finite |
|---|---|---|---|---:|---|---|---|
| `ETH-CVG/lightglue_superpoint` (matcher, `N=128`)‡ | 11 / 11 | `86.037 → 40.394 ms` | **2.13x** (21.73 dB / 0.996649) | `85.970 → 23.050 ms` | **3.73x** | 18.94 dB / 0.993607 | `True` |
| `lerobot/act_aloha_sim_insertion_human` | 7 / 25 | `60.254 → 73.560 ms` | 0.82x (31.85 dB / 0.999674) | `56.936 → 19.450 ms` | **2.93x** | 18.17 dB / 0.992342 | `True` |
| `lerobot/act_aloha_sim_transfer_cube_human` | 7 / 25 | `94.320 → 46.605 ms` | **2.02x** (35.85 dB / 0.999878) | `51.355 → 20.352 ms` | **2.52x** | 28.64 dB / 0.999391 | `True` |
| `lerobot/diffusion_pusht` (`unet_step`) | 14 / 14 | `99.294 → 49.305 ms` | **2.01x** (59.02 dB / 0.999999) | `135.272 → 82.052 ms` | **1.65x** | 49.46 dB / 0.999995 | `True` |
| `magic-leap-community/superpoint` (dense) | 1 / 4 | `26.284 ms` (0 `MMI`) | — (119.94 dB vs PT) | `19.554 → 14.984 ms` | **1.30x** | 27.17 dB / 0.999165 | `True` |
| `lerobot/smolvla_base` (`vision_model`)§ | 12 / 13 | `181.364 → 89.262 ms` | **2.03x** (12.96 dB / 0.975146) | `99.063 → 83.966 ms` | **1.18x** | 10.94 dB / 0.959280 | `True` |

#### Tesla T4 — CUDA EP & TensorRT 10 EP FP16 vs Myelin

| Model | Sites (Groups) | CUDA Base → Resolved | CUDA Speedup (SQNR) | TRT Myelin FP16 | Markat TRT FP16 | vs Myelin | vs CUDA Base | TRT SQNR / Cos | Finite |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `lerobot/smolvla_base` (`vision_model`)§ | 14 (3) | `19.050 → 8.955 ms` | **2.13x** (48.63 dB) | `6.136 ms` | **`4.441 ms`** | **1.38x** | **4.29x** | 40.46 dB / 0.999955 | `True` |
| `ETH-CVG/lightglue_superpoint` (matcher, `N=128`)‡ | 11 (3) | `6.417 → 6.602 ms` | `0.97x` (31.85 dB) | `2.883 ms` | **`2.876 ms`** | **1.00x** | **2.23x** | 29.07 dB / 0.999381 | `True` |
| `lerobot/act_aloha_sim_insertion_human` | 30 (17) | `11.891 → 10.397 ms` | **1.14x** (51.21 dB) | `3.660 ms` | `3.831 ms` | `0.96x` | **3.10x** | 44.65 dB / 0.999984 | `True` |
| `magic-leap-community/superpoint` (dense) | 4 (4) | `4.871 → 2.524 ms` | **1.93x** (59.53 dB) | `1.322 ms` | `1.444 ms` | `0.92x` | **3.37x** | 51.39 dB / 0.999996 | `True` |
| `lerobot/act_aloha_sim_transfer_cube_human` | 30 (17) | `12.022 → 7.392 ms` | **1.63x** (63.20 dB) | `3.827 ms` | `4.352 ms` | `0.88x` | **2.76x** | 54.07 dB / 0.999998 | `True` |
| `lerobot/diffusion_pusht` (`unet_step`) | — | *OOM (`rc=-9`) on 12 GB Colab CPU RAM* | — | — | — | — | — | — | — |

‡ **`lightglue_superpoint` note:** Unlocked by functionalizing `torch.export` in-place `aten.copy_` slice mutations inside `sigmoid_log_double_softmax()` via `_functionalize_mutable_graph()` inside `export_ponnx()` (`src/markat/ponnx/exporter.py`; `0.0 dB` all-zeros → `97.12 dB` CPU / `99.01 dB` CUDA vs PyTorch) and reshaping 0D singleton calibration inputs inside `_collect_onnx_internal_activation_ranges()` (`src/markat/ponnx/exporter.py`).

§ **`smolvla_base` note:** `vision_model` was unlocked by pinning `dtype=meta_val.dtype` on implicit integer `aten.full` nodes in `_unwrap_exported_program()` (`src/markat/frontend/ingest.py`; `110.99 dB` CPU / `108.33 dB` CUDA vs PyTorch). Its `lm_expert` submodule expects 320-dim cross-attention KV projections inside `SmolVLMWithExpertModel` rather than standalone `LlamaModel` inputs.

---

### 7.3 Phase 3 — Hard Compiler Stress Tests, Detection, VLM, Audio & SLMs (19 Models, `#766`/`#768`/`#769`/`#770`/`#771`/`#772`/`#773`)

Across EPIC 20 Phases 1–3, **38 unique real-weight Hugging Face models** verified `valid_ponnx=True` (ORT MLAS), **35 unique** verified on OpenVINO EP CPU (`ov_active=True`), and **34 unique** verified on Tesla T4 CUDA EP + TensorRT 10 EP FP16 (`trt_active_base=True`, `trt_active_markat=True`).

#### Tesla T4 — CUDA EP & TensorRT 10 EP FP16 vs Myelin

| Model | Sites (Groups) | CUDA Base → Resolved | CUDA Speedup (SQNR) | TRT Myelin FP16 | Markat TRT FP16 | vs Myelin | vs CUDA Base | TRT SQNR / Cos | Finite |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `hustvl/yolos-tiny` | 15 (4) | `15.767 → 8.550 ms` | **1.84x** (55.70 dB) | `4.829 ms` | **`2.904 ms`** | **1.66x** | **5.43x** | 50.88 dB / 0.999996 | `True` |
| `openai/clip-vit-base-patch16` (`vision_model`) | 14 (3) | `14.542 → 5.137 ms` | **2.83x** (44.87 dB) | `4.965 ms` | **`4.287 ms`** | **1.16x** | **3.39x** | 32.65 dB / 0.999730 | `True` |
| `laion/clap-htsat-unfused` (`audio_model`) | 22 (17) | `10.313 → 4.533 ms` | **2.28x** (38.32 dB) | `2.272 ms` | **`2.202 ms`** | **1.03x** | **4.68x** | 39.30 dB / 0.999941 | `True` |
| `HuggingFaceTB/SmolVLM-256M-Instruct` (`vision_model`) | 14 (3) | `85.548 → 33.592 ms` | **2.55x** (45.10 dB) | `18.484 ms` | **`18.164 ms`** | **1.02x** | **4.71x** | 37.81 dB / 0.999918 | `True` |
| `amazon/chronos-t5-tiny` (`encoder`) | 8 (3) | `1.182 → 1.076 ms` | **1.10x** (60.82 dB) | `0.464 ms` | **`0.455 ms`** | **1.02x** | **2.60x** | 55.45 dB / 0.999999 | `True` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` (prefill)¶ | 31 (2) | `16.619 → 14.866 ms` | **1.12x** (-5.80 dB) | `5.898 ms` | **`5.824 ms`** | **1.01x** | **2.85x** | 0.43 dB / 0.342428 | `True` |
| `facebook/wav2vec2-base-960h` | 23 (12) | `11.634 → 8.434 ms` | **1.38x** (45.58 dB) | `4.160 ms` | **`4.121 ms`** | **1.01x** | **2.82x** | 35.04 dB / 0.999855 | `True` |
| `facebook/sam2.1-hiera-small` (`vision_encoder`) | 30 (22) | `48.979 → 28.181 ms` | **1.74x** (48.14 dB) | `9.026 ms` | **`9.059 ms`** | **1.00x** | **5.41x** | 41.12 dB / 0.999961 | `True` |
| `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | 41 (23) | `60.701 → 32.311 ms` | **1.88x** (58.88 dB) | `20.099 ms` | **`20.073 ms`** | **1.00x** | **3.02x** | 55.32 dB / 0.999999 | `True` |
| `facebook/hubert-base-ls960` | 23 (12) | `13.077 → 7.319 ms` | **1.79x** (38.64 dB) | `4.152 ms` | `4.202 ms` | `0.99x` | **3.11x** | 36.30 dB / 0.999883 | `True` |
| `google/owlvit-base-patch16` (`vision_model`, `768²`) | 14 (3) | `242.318 → 107.809 ms` | **2.25x** (53.62 dB) | `39.245 ms` | `40.193 ms` | `0.98x` | **6.03x** | 39.46 dB / 0.999943 | `True` |
| `openmmlab/upernet-convnext-tiny` | 40 (21) | `122.558 → 63.116 ms` | **1.94x** (61.14 dB) | `49.050 ms` | `50.051 ms` | `0.98x` | **2.45x** | 54.72 dB / 0.999998 | `True` |
| `SenseTime/deformable-detr` | 73 (22) | `64.420 → 64.414 ms` | **1.00x** (66.32 dB) | `47.961 ms` | `49.392 ms` | `0.97x` | **1.30x** | 58.66 dB / 0.999999 | `True` |
| `openai/whisper-small` (`encoder`) | 15 (4) | `128.762 → 48.572 ms` | **2.65x** (51.10 dB) | `20.841 ms` | `22.142 ms` | `0.94x` | **5.82x** | 44.15 dB / 0.999981 | `True` |
| `facebook/mask2former-swin-tiny-coco-panoptic` | 66 (37) | `63.797 → 53.719 ms` | **1.19x** (61.03 dB) | `16.155 ms` | `17.125 ms` | `0.94x` | **3.73x** | 47.59 dB / 0.999991 | `True` |
| `facebook/detr-resnet-50` | 67 (21) | `17.839 → 13.272 ms` | **1.34x** (61.27 dB) | `4.410 ms` | `6.831 ms` | `0.65x` | **2.61x** | 55.66 dB / 0.999999 | `True` |
| `usyd-community/vitpose-plus-small` (`dataset_index=0`) | 17 (6) | `8.206 → 5.556 ms` | **1.48x** (53.82 dB) | `1.737 ms` | `3.137 ms` | `0.55x` | **2.62x** | 46.54 dB / 0.999989 | `True` |
| `Intel/dpt-hybrid-midas` | — | *OOM (`rc=-9`) on 12 GB Colab CPU RAM* | — | — | — | — | — | — | — |

#### Local CPU — ORT MLAS (`int8_dynamic`) & OpenVINO EP (`int8_static_qdq`)

| Model | MLAS Base → `int8_dynamic` | MLAS Ratio (SQNR / Cos) | OV Base → `int8_static_qdq` | OV Speedup | OV SQNR / Cos | Finite |
|---|---|---|---:|---:|---|---|
| `amazon/chronos-t5-tiny` (`encoder`) | `2.236 → 2.251 ms` | 0.99x (34.07 dB / 0.999804) | `10.074 → 1.129 ms` | **8.92x** | 33.87 dB / 0.999795 | `True` |
| `openai/clip-vit-base-patch16` (`vision_model`) | `62.455 → 26.672 ms` | **2.34x** (9.51 dB / 0.946112) | `84.366 → 29.312 ms` | **2.88x** | 9.20 dB / 0.938399 | `True` |
| `openmmlab/upernet-convnext-tiny` | `384.645 → 352.024 ms` | **1.09x** (37.30 dB / 0.999957) | `410.700 → 166.904 ms` | **2.46x** | 28.39 dB / 0.999287 | `True` |
| `laion/clap-htsat-unfused` (`audio_model`) | `114.675 → 58.834 ms` | **1.95x** (17.81 dB / 0.991724) | `58.907 → 26.915 ms` | **2.19x** | 16.40 dB / 0.988509 | `True` |
| `Intel/dpt-hybrid-midas` | `251.650 → 405.956 ms` | 0.62x (34.89 dB / 0.999982) | `266.943 → 136.443 ms` | **1.96x** | 37.46 dB / 0.999975 | `True` |
| `usyd-community/vitpose-plus-small` (`dataset_index=0`) | `47.674 → 33.717 ms` | **1.41x** (25.66 dB / 0.998723) | `33.728 → 18.784 ms` | **1.80x** | 25.36 dB / 0.998545 | `True` |
| `hustvl/yolos-tiny` | `63.707 → 39.016 ms` | **1.63x** (30.38 dB / 0.999542) | `48.999 → 29.330 ms` | **1.67x** | 29.15 dB / 0.999415 | `True` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` (prefill) | `27.785 → 24.500 ms` | **1.13x** (16.08 dB / 0.987607) | `52.210 → 32.547 ms` | **1.60x** | 15.61 dB / 0.986648 | `True` |
| `facebook/wav2vec2-base-960h` | `52.756 → 30.853 ms` | **1.71x** (13.28 dB / 0.977461) | `52.520 → 33.704 ms` | **1.56x** | 13.95 dB / 0.979719 | `True` |
| `facebook/hubert-base-ls960` | `43.812 → 40.996 ms` | **1.07x** (16.72 dB / 0.989545) | `53.705 → 34.574 ms` | **1.55x** | 13.54 dB / 0.978380 | `True` |
| `facebook/sam2.1-hiera-small` (`vision_encoder`) | `290.283 → 210.511 ms` | **1.38x** (17.75 dB / 0.991593) | `90.311 → 64.012 ms` | **1.41x** | 17.29 dB / 0.990649 | `True` |
| `facebook/detr-resnet-50` | `90.050 → 72.688 ms` | **1.24x** (33.02 dB / 0.999774) | `90.451 → 64.698 ms` | **1.40x** | 31.26 dB / 0.999630 | `True` |
| `SenseTime/deformable-detr` | `474.302 → 476.596 ms` | **1.00x** (39.77 dB / 0.999947) | `161.082 → 115.578 ms` | **1.39x** | 22.46 dB / 0.997271 | `True` |
| `openai/whisper-small` (`encoder`) | `388.255 → 210.932 ms` | **1.84x** (18.76 dB / 0.993480) | `306.757 → 226.948 ms` | **1.35x** | 18.44 dB / 0.992989 | `True` |
| `google/owlvit-base-patch16` (`vision_model`, `768²`) | `664.121 → 388.806 ms` | **1.71x** (15.44 dB / 0.985668) | `561.200 → 429.306 ms` | **1.31x** | 15.37 dB / 0.985385 | `True` |
| `facebook/mask2former-swin-tiny-coco-panoptic` | `306.177 → 356.595 ms` | 0.86x (26.39 dB / 0.998857) | `119.113 → 104.637 ms` | **1.14x** | 26.71 dB / 0.998944 | `True` |
| `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | `611.258 → 499.800 ms` | **1.22x** (38.77 dB / 0.999983) | `364.764 → 388.542 ms` | 0.94x | 30.92 dB / 0.999965 | `True` |
| `HuggingFaceTB/SmolVLM-256M-Instruct` (`vision_model`) | `926.557 → 660.006 ms` | **1.40x** (6.86 dB / 0.893305) | `438.753 → 514.269 ms` | 0.85x | 6.87 dB / 0.893931 | `True` |
| `Qwen/Qwen2.5-0.5B-Instruct` (prefill) | `75.771 ms` (`112.37 dB` vs PT) | *`valid_ponnx=True`; `m_dyn` hit 2 GiB proto limit* | — | — | — | `True` (base) |

¶ **`SmolLM2-135M-Instruct` FP16 note:** Prior to the v1.2 RMSNorm FP32 fence, raw FP32 baseline matched PyTorch at `122.39 dB` (`cos=1.0`), while both TensorRT Myelin FP16 (`0.43 dB`) and CUDA FP16 (`-5.80 dB`) degraded logit parity in pure FP16. With the v1.2 RMSNorm FP32 fence (see Section 8 below), **CUDA EP FP16 SQNR is restored to `70.39 dB` (`cos=1.0`, `finite=True`)**. Under TensorRT 10 EP with global `trt_fp16_enable=True`, TensorRT overrides FP32 reduction nodes to FP16 on both baseline and Markat graphs (`0.19 dB`); pass `min_sqnr_db` / `min_cosine` to `resolve_ponnx()` or disable global TRT FP16 when strict accuracy floors apply.

---

## 8. v1.2 E-Graph Structural Depth & Blocker Fixes (MKT-1836, MKT-1850)

Measured directly on `v1.2-dev` (`dece303` on Tesla T4 / `8c63892` on local CPU) with the rebuilt safe Rust extension (`44` unified ported rules at those commits; `50` on current `HEAD`), plus complete `aten.*` / `timm.BatchNormAct2d` lifting, `swiglu_horizontal_fuse`, `geglu_horizontal_fuse`, `layernorm_affine_absorption_linear[_no_bias]`, `rmsnorm_affine_absorption_linear`, `decomposed_attn` FX lowering, `w_neg` / `w_matmul` weight recipes, Option A precision slot reservation + `c_uniform_base_prec` seed, `OUTPUT_TYPE_MISMATCH` guard, `int8_static_qdq` derived-weight calibration, `stage2.py` `ModelProto` RAM-leak fix & strict Welch CI gate, `>2 GiB` end-to-end external-data streaming hash/spill, FP16 RMSNorm FP32 reduction fencing, and `torch 2.13+` `get_attr` unwrapping.

### 8.1 E-Graph Structural Audit (6 Real HF Models, Before vs After)

| Model | Frontend | Lifted Ops (Before → After) | Pareto Sites ≥2 (Before → After) | Lowered Alt Sites (Before → After) | Lowering Errors (Before → After) |
|---|---|---:|---:|---:|---:|
| `hustvl/yolos-tiny` | `torch.export` | `0.0% → 98.5%` | `0 → 15` | `0 → 15/15` | `12 (mid) → 0` |
| `openai/clip-vit-base-patch16` (`vision_model`) | `torch.export` | `0.0% → 98.5%` | `0 → 13` | `0 → 13/13` | `12 (mid) → 0` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `torch.export` | `0.0% → 88.5%` | `0 → 39` | `0 → 39/39` | `0 → 0` |
| `timm/mobilenetv3_large_100.ra_in1k` | `fx` | `47.4% → 94.6%` | `0 → 28` | `0 → 28/28` | `0 → 0` |
| `facebook/deit-small-patch16-224` | `torch.export` | `0.0% → 97.4%` | `0 → 19` | `0 → 19/19` | `12 (mid) → 0` |
| `lerobot/smolvla_base` (`vision_model`) | `torch.export` | `0.0% → 90.7%` | `0 → 26` | `0 → 26/26` | `12 (mid) → 0` |

### 8.2 Local CPU `resolve_ponnx()` (FP32, MLAS-Resolved, Interleaved A-B Timing)

| Model | Nodes (`base → resolved`) | Groups Flipped | MLAS `base → resolved` (Speedup) | MLAS SQNR / Cos | Cross-EP OpenVINO `base → resolved` (Ratio)* | OV SQNR / Cos | Finite |
|---|---:|---:|---|---|---|---:|---|
| `timm/mobilenetv3_large_100.ra_in1k` | `210 → 164` (`-46`) | `21/21` | `57.380 → 50.419 ms` (**`1.138x`**) | `122.18 dB / 1.0` | `3.545 → 3.458 ms` (**`1.025x`**) | `119.48 dB / 1.0` | `True` |
| `hustvl/yolos-tiny` | `668 → 638` (`-30`) | `4/4` | `244.175 → 242.247 ms` (**`1.008x`**) | `123.35 dB / 1.0` | `11.798 → 12.275 ms` (`0.961x`) | `125.16 dB / 1.0` | `True` |
| `openai/clip-vit-base-patch16` (`vision_model`) | `578 → 542` (`-36`) | `2/2` | `448.894 → 359.482 ms` (**`1.249x`**) | `119.69 dB / 1.0` | `129.661 → 126.980 ms` (**`1.021x`**) | `118.17 dB / 1.0` | `True` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `2849 → 2848` | `12/12` | `229.699 → 234.453 ms` (`0.980x`) | `150.00 dB / 1.0` | `71.883 → 73.150 ms` (`0.983x`) | `138.80 dB / 1.0` | `True` |
| `Qwen/Qwen2.5-0.5B-Instruct` (`>2 GiB` external data) | `2375 → 2494` | — | *Export/validate/spill + MLAS `150.0 dB / 1.0` verified; protobuf streaming-hash & `OrtEpOracle` spill pass; 16 GB laptop hit ORT `bad allocation` during multi-eval `resolve_ponnx()`* | `150.00 dB / 1.0` | — (skipped) | — | `True` |

*Resolved with `resolve_ponnx(backend="cpu", budget=20, min_sqnr_db=40.0)` and timed with 20 interleaved `(base, resolved)` pairs (16 pairs on OpenVINO EP) to eliminate laptop thermal/frequency drift. \*OpenVINO EP rows evaluate the MLAS-resolved graph cross-EP (not separately resolved with `backend="openvino"`). `HuggingFaceTB/SmolLM2-135M-Instruct` now exports cleanly under `torch 2.13.0+cpu` via `_unwrap_exported_program()` plain `get_attr` copying.*

### 8.3 Tesla T4 `resolve_ponnx()` (CUDA EP Resolved, `budget=20, min_sqnr_db=35.0`, VM `0b74f4`)

| Model | Nodes (`base → resolved`) | Groups Flipped | Rejected | CUDA `base → resolved` (Speedup) | CUDA SQNR / Cos | Cross-EP TRT10 vs Myelin (Informational)* | TRT10 SQNR | Finite |
|---|---:|---:|---:|---|---|---|---:|---|
| `timm/mobilenetv3_large_100.ra_in1k` | `210 → 214` | `27/27` | `0` | `2.467 → 1.706 ms` (**`1.446x`**, v1.1: `1.11x`) | `48.45 dB / 0.999993` | `1.632 → 1.643 ms` (`0.993x`) | `47.72 dB` | `True` |
| `hustvl/yolos-tiny` | `668 → 709` | `5/6` | `0` | `6.368 → 3.225 ms` (**`1.975x`**, v1.1: `1.58x`) | `58.49 dB / 0.999999` | `1.003 → 2.091 ms` (`0.480x`) | `51.34 dB` | `True` |
| `facebook/deit-small-patch16-224` | `724 → 786` | `7/9` | `0` | `6.412 → 2.513 ms` (**`2.552x`**, v1.1: `1.69x`) | `58.42 dB / 0.999999` | `2.212 → 3.128 ms` (`0.707x`) | `52.08 dB` | `True` |
| `openai/clip-vit-base-patch16` (`vision_model`) | `578 → 616` | `1/5` | `0` | `13.740 → 4.527 ms` (**`3.035x`**, prior: `0.98x`) | `56.88 dB / 0.999999` | `5.568 → 5.107 ms` (**`1.090x`**) | `47.22 dB` | `True` |
| `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (`vision_model`) | `1025 → 1025` | `8/15` | `0` | `40.969 → 15.203 ms` (**`2.695x`**) | `43.96 dB / 0.999980` | `9.276 → 9.485 ms` (`0.978x`) | `37.71 dB` | `True` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `2872 / 2874` | — | — | *`resolve_ponnx()` hit Colab T4 12.7 GB CPU RAM limit (`rc=-9`); prior unverified T4 CUDA timing is omitted (not traceable to a reachable commit)* | **`70.39 dB / 1.0`** *(was `-5.80 dB`)* | *Unverified prior TRT10 timing omitted (not traceable to a reachable commit)* | `0.19 dB**` | `True` |

*\*Cross-EP TRT10 rows evaluate the CUDA-resolved graph under `TensorrtExecutionProvider` (`trt_fp16_enable=True`) without running a separate `resolve_ponnx(backend="trt")` pass; `yolos_tiny` and `deit_small_224` reflect CUDA-tuned graph choices plus cold/warm TRT10 variance. `SmolVLM2-500M-Video-Instruct` (`vision_model`) previously failed with `OUTPUT_TYPE_MISMATCH` (`site_0021`) and now validates and resolves cleanly at `2.695x` (`rejected_for_parity=0`). \*\*`SmolLM2-135M` TRT10 global `trt_fp16_enable=True` overrides FP32 RMSNorm reduction nodes to FP16 on both baseline and Markat graphs (`0.19 dB`), while CUDA EP respects the FP32 fence (`70.39 dB`, `cos=1.0`).*

---

## 9. Release-Verified Model Matrix (Auto-Rendered)

Rendered deterministically by `scripts/release_registry_gate.py --mode render-docs` from `benchmarks/release_registry_proof.json`:

<!-- RELEASE_REGISTRY_START -->
<!-- RELEASE_REGISTRY_END -->

---

## 10. How to Add a Model

Every PR adding or updating a row in this registry must record **real hardware measurements**:

1. **Model / Module**, **Domain**, and exact **Source / Weights** (Hugging Face repo ID, checkpoint filename, or GitHub commit).
2. **Input shape / node count** and **ChoiceSite count**.
3. **Baseline → Resolved `p50` ms** and **Speedup** on the named hardware target.
4. **Executed numerical parity:** `SQNR dB`, `Cosine`, and `Finite`.
5. **Notes / PR reference** (or exact blocker if status is `export_fail` / `oom` / `custom_op`).
