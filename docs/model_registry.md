# Markat Model Registry

Single living source of truth for verified **`.ponnx` ChoiceGraph** compilation, latency, and numerical parity measurements across autonomous-vehicle (AV), robotics, vision, and dense-prediction models.

Every row in this registry comes from **real runtime measurements** on real hardware. Sections explicitly marked as **`cand_last` diagnostic** pin every `ChoiceSite` to its last candidate rather than running monotonic `resolve_ponnx()` Stage-2 fallback. No estimates or extrapolations are recorded.

---

## Measurement Protocol

- **Compiler path:** `.ponnx` ChoiceGraph with the stratified Rust e-graph engine (`crates/markat-egraph` / `markat._egraph_rs`). No legacy pre-`.ponnx` passes are used in these measurements.
- **Latency:** Unprofiled `p50` (`enable_profiling=False`), comparing `.ponnx` baseline candidate `0` against the `resolve_ponnx()` winning graph on the same device and execution provider.
- **Numerical parity:** Measured on the executed resolved graph against the PyTorch FP32 reference output (or original ONNX FP32 reference for direct ONNX imports) on seeded inputs (`torch.manual_seed(42)`).
- **`cand_last`:** Denotes pinning every `ChoiceSite` to its last candidate (uniform reduced precision: FP16 on GPU, BF16 on TPU).
- **Historical vs. current baseline:** Sections 1–8 preserve historical `v0.5.0`–`v1.2-dev` measurements. Section 9 preserves the `develop` (`#779`) zero-emulation baseline and controlled `.yaml` target-profile ablation suite. Section 10 is the authoritative auto-rendered **`v1.2.0`** release-verified matrix (**74 models / 299 exact-EP pairs**, explicitly distinguishing `trt (FP16)` vs `trt (FP32)`).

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

## 9. Exact-EP Zero-Emulation Re-Benchmark & Controlled `.yaml` Ablations (`develop`, `#779`)

All measurements in this section were executed strictly on each target's **exact native Execution Provider** with zero backend emulation (`emulated=false`), zero silent CPU fallback (`fallback_to_cpu=false`, `session.disable_cpu_ep_fallback="1"`), paired interleaved timing, and `resolve_ponnx()` (never `cand_last`).

### 9.1 Controlled `.yaml` Target Profile Ablations (All 5 Native EPs)

Paired `with_yaml` vs `no_yaml` `resolve_ponnx()` runs across 6 representative models on every native EP (raw JSON outputs archived outside git). **Provenance:** recorded on the pre-Phase-2-RCA baseline commit **`20876f4`** (before `297741e` `HardSwish` jaxort lowering and `ef4960d` OpenVINO `IsNaN` lowering; note that the 6-model ablation JSONs use the short alias `deit_small_224` for `deit_small_patch16_224`). All failures and variance are reported verbatim:

#### TensorRT 10 EP (`Tesla T4`) (`colab_ablation_trt.json`)

| Model | `with_yaml` Status | `with_yaml` Base / Speedup / SQNR / Elapsed | `no_yaml` Status | `no_yaml` Base / Speedup / SQNR / Elapsed |
|---|---|---|---|---|
| `deit_small_224` | `ok` | 3.343 ms / 1.002x / 150.00 dB / 171.7s | `ok` | 3.353 ms / 1.002x / 150.00 dB / 892.9s |
| `convnext_tiny_224` | `ok` | 3.282 ms / 0.998x / 150.00 dB / 360.2s | `ok` | 3.332 ms / 0.996x / 54.97 dB / 835.9s |
| `swin_tiny_224` | `ok` | 2.841 ms / 0.997x / 150.00 dB / 592.6s | `ok` | 2.828 ms / 1.000x / 150.00 dB / 1258.7s |
| `mobilenetv3_large_100` | `ok` | 1.590 ms / 1.003x / 150.00 dB / 681.3s | `ok` | 1.688 ms / 0.995x / 63.24 dB / 980.6s |
| `yolos_tiny` | `ok` | 5.228 ms / 0.994x / 150.00 dB / 214.5s | `ok` | 5.265 ms / 1.005x / 150.00 dB / 772.5s |
| `vitpose_base_simple` | `ok` | 3.476 ms / 1.005x / 150.00 dB / 371.7s | `error` | OOM SIGKILL (-9) during TRT ModelImporter errors on illegal DynamicQu... |

#### CUDA EP (`Tesla T4`) (`colab_ablation_cuda.json`)

| Model | `with_yaml` Status | `with_yaml` Base / Speedup / SQNR / Elapsed | `no_yaml` Status | `no_yaml` Base / Speedup / SQNR / Elapsed |
|---|---|---|---|---|
| `deit_small_224` | `ok` | 6.129 ms / 1.909x / 49.14 dB / 30.5s | `ok` | 6.943 ms / 1.888x / 46.48 dB / 39.5s |
| `convnext_tiny_224` | `ok` | 7.475 ms / 1.714x / 49.92 dB / 27.2s | `ok` | 7.232 ms / 1.709x / 50.01 dB / 33.4s |
| `swin_tiny_224` | `ok` | 12.119 ms / 1.803x / 53.88 dB / 39.6s | `ok` | 6.526 ms / 1.499x / 53.43 dB / 51.5s |
| `mobilenetv3_large_100` | `ok` | 2.457 ms / 1.130x / 47.69 dB / 17.2s | `ok` | 2.463 ms / 1.123x / 47.69 dB / 13.8s |
| `yolos_tiny` | `ok` | 14.540 ms / 1.660x / 55.98 dB / 18.1s | `ok` | 14.688 ms / 1.749x / 41.30 dB / 22.3s |
| `vitpose_base_simple` | `ok` | 11.689 ms / 2.100x / 50.29 dB / 59.3s | `ok` | 12.215 ms / 2.116x / 50.05 dB / 101.4s |

#### CUDA EP (`RTX 5060`, local) (`ablation_cuda.json`)

| Model | `with_yaml` Status | `with_yaml` Base / Speedup / SQNR / Elapsed | `no_yaml` Status | `no_yaml` Base / Speedup / SQNR / Elapsed |
|---|---|---|---|---|
| `deit_small_224` | `ok` | 3.706 ms / 0.971x / 150.00 dB / 35.1s | `ok` | 3.814 ms / 1.107x / 48.23 dB / 77.1s |
| `convnext_tiny_224` | `ok` | 4.345 ms / 1.011x / 150.00 dB / 43.2s | `ok` | 3.826 ms / 0.983x / 150.00 dB / 86.2s |
| `swin_tiny_224` | `ok` | 10.657 ms / 0.893x / 150.00 dB / 44.9s | `ok` | 7.380 ms / 1.038x / 150.00 dB / 68.7s |
| `mobilenetv3_large_100` | `ok` | 5.002 ms / 1.231x / 45.40 dB / 81.7s | `ok` | 4.899 ms / 1.236x / 45.40 dB / 71.4s |
| `yolos_tiny` | `ok` | 7.084 ms / 1.001x / 150.00 dB / 21.2s | `ok` | 7.197 ms / 1.238x / 54.93 dB / 25.9s |
| `vitpose_base_simple` | `ok` | 5.924 ms / 0.976x / 150.00 dB / 76.6s | `ok` | 5.783 ms / 0.998x / 150.00 dB / 102.0s |

#### OpenVINO EP (`CPU`, local) (`ablation_openvino.json`)

| Model | `with_yaml` Status | `with_yaml` Base / Speedup / SQNR / Elapsed | `no_yaml` Status | `no_yaml` Base / Speedup / SQNR / Elapsed |
|---|---|---|---|---|
| `deit_small_224` | `error` | CPU EP fallback rejected (`disable_cpu_ep_fallback=1`) | `error` | CPU EP fallback rejected (`disable_cpu_ep_fallback=1`) |
| `convnext_tiny_224` | `ok` | 23.220 ms / 2.293x / 35.71 dB / 116.0s | `ok` | 21.065 ms / 2.047x / 35.71 dB / 116.2s |
| `swin_tiny_224` | `ok` | 15.450 ms / 1.036x / 150.00 dB / 160.1s | `ok` | 13.793 ms / 0.969x / 150.00 dB / 160.1s |
| `mobilenetv3_large_100` | `ok` | 3.556 ms / 1.391x / 35.91 dB / 48.9s | `ok` | 2.912 ms / 1.021x / 150.00 dB / 47.3s |
| `yolos_tiny` | `ok` | 49.428 ms / 1.457x / 35.15 dB / 112.6s | `ok` | 49.788 ms / 1.472x / 35.15 dB / 110.1s |
| `vitpose_base_simple` | `ok` | 56.721 ms / 1.443x / 36.59 dB / 300.1s | `ok` | 56.068 ms / 1.483x / 35.41 dB / 266.9s |

#### MLAS (`CPU`, local) (`ablation_cpu.json`)

| Model | `with_yaml` Status | `with_yaml` Base / Speedup / SQNR / Elapsed | `no_yaml` Status | `no_yaml` Base / Speedup / SQNR / Elapsed |
|---|---|---|---|---|
| `deit_small_224` | `ok` | 318.109 ms / 1.031x / 150.00 dB / 59.2s | `ok` | 369.867 ms / 1.028x / 150.00 dB / 85.2s |
| `convnext_tiny_224` | `ok` | 263.142 ms / 0.980x / 150.00 dB / 54.3s | `ok` | 270.558 ms / 1.047x / 150.00 dB / 74.0s |
| `swin_tiny_224` | `ok` | 564.396 ms / 0.995x / 150.00 dB / 129.4s | `ok` | 685.443 ms / 1.045x / 150.00 dB / 177.6s |
| `mobilenetv3_large_100` | `ok` | 47.072 ms / 0.801x / 150.00 dB / 18.4s | `ok` | 52.854 ms / 0.966x / 150.00 dB / 22.2s |
| `yolos_tiny` | `ok` | 829.029 ms / 1.097x / 150.00 dB / 123.0s | `ok` | 898.398 ms / 1.111x / 150.00 dB / 154.5s |
| `vitpose_base_simple` | `ok` | 681.875 ms / 0.936x / 150.00 dB / 151.7s | `ok` | 782.736 ms / 1.079x / 150.00 dB / 274.6s |

#### JAX/XLA (`TPU v5e1`) (`colab_ablation_tpu.json`)

| Model | `with_yaml` Status | `with_yaml` Base / Speedup / SQNR / Elapsed | `no_yaml` Status | `no_yaml` Base / Speedup / SQNR / Elapsed |
|---|---|---|---|---|
| `deit_small_224` | `ok` | 0.409 ms / 1.000x / 150.00 dB / 133.8s | `ok` | 0.409 ms / 0.983x / 150.00 dB / 70.6s |
| `convnext_tiny_224` | `ok` | 0.688 ms / 0.989x / 150.00 dB / 69.3s | `ok` | 0.722 ms / 1.004x / 150.00 dB / 87.8s |
| `swin_tiny_224` | `error` | NotImplementedError: GatherND is not implemented. | `error` | NotImplementedError: GatherND is not implemented. |
| `mobilenetv3_large_100` | `error` | NotImplementedError: HardSwish is not implemented. | `error` | NotImplementedError: HardSwish is not implemented. |
| `yolos_tiny` | `error` | NotImplementedError: Resize is not implemented. | `error` | NotImplementedError: Resize is not implemented. |
| `vitpose_base_simple` | `error` | TypeError: add got incompatible shapes for broadcasting: (1, 192, 768... | `error` | TypeError: add got incompatible shapes for broadcasting: (1, 192, 768... |

### 9.2 Exact-EP Zero-Emulation Re-Benchmark Summary

Aggregated from **29 shard JSONs** covering **297 unique `(model, backend)` pairs** across **74 exported models** (sorted by run timestamp so re-verified runs override stale rows; zero emulation, `fallback_to_cpu=False`, `session.disable_cpu_ep_fallback="1"`). **Provenance:** shards executed across the Phase 2 RCA branch **`142eaf8..c7a3ec4`** (with Section 9.3 live TPU diagnostic at **`f669a73`**). Because these shards include the post-`20876f4` RCA fixes (`297741e` `HardSwish` jaxort lowering, `ef4960d` OpenVINO `IsNaN` lowering, `4d0ff15` OpenVINO `Mish` lowering, `c197c40` jaxort `HardSigmoid`/`Slice`), models that errored in Section 9.1 (such as `mobilenetv3_large_100@tpu` and `deit_small_patch16_224@openvino`, aliased as `deit_small_224` in Section 9.1) appear with measured execution rows in Section 9.4.

| Backend | Total | `ok` | `failed` | `error` | `timeout` |
|---|---:|---:|---:|---:|---:|
| `cuda` | 73 | 71 | 1 | 1 | 0 |
| `trt` | 72 | 42 | 27 | 2 | 1 |
| `openvino` | 73 | 55 | 18 | 0 | 0 |
| `cpu` | 74 | 43 | 27 | 0 | 4 |
| `tpu` | 5 | 1 | 3 | 1 | 0 |
| **Total** | **297** | **212** | **76** | **4** | **5** |

### 9.3 Live TPU `v5e1` `matmul_precision` Diagnostic (`TPU_MATMUL_DIAG`)

Live measurement on Google TPU `v5e1` proved that the `~25 dB` parity on `mobilenet_v2_1_0_224` and `resnet_50` came from JAX's default BF16 matmul precision (`f669a73` defaults `JaxXlaOracle` TPU FP32 matmul precision to `"high"`):

| Model | Default (BF16) | `high` | `highest` | Cosine (`high`) |
|---|---:|---:|---:|---:|
| `mobilenet_v2_1_0_224` | 24.96 dB | **70.04 dB** | **111.44 dB** | 1.000000 |
| `resnet_50` | 25.72 dB | **69.34 dB** | **111.23 dB** | 1.000000 |

### 9.4 Complete Exact-EP Matrix (All Exported Models)

| Model | `cuda` (`T4`) | `trt` (`T4`) | `openvino` (`CPU`) | `cpu` (`MLAS`) | `tpu` (`v5e1`) |
|---|---|---|---|---|---|
| `act_aloha_insertion` | `ok` **1.905x** (51.14 dB) | `ok` **1.005x** (46.81 dB) | `ok` **1.540x** (37.02 dB) | `ok` **1.561x** (35.72 dB) | — |
| `act_aloha_transfer_cube` | `ok` **1.726x** (62.82 dB) | `ok` **1.010x** (58.04 dB) | `ok` **2.205x** (35.44 dB) | `ok` **1.120x** (150.00 dB) | — |
| `ast_audioset` | `ok` **2.466x** (53.79 dB) | `ok` **1.015x** (44.77 dB) | `failed` 0.978x (114.76 dB) | `timeout` (600.0s) | — |
| `bevformer_tiny` | `ok` **1.327x** (69.04 dB) | `failed` 0.994x (-inf) | `ok` **1.002x** (122.45 dB) | `ok` **1.095x** (150.00 dB) | — |
| `chronos_t5_tiny_encoder` | `ok` **1.201x** (60.79 dB) | `ok` **1.016x** (55.45 dB) | `ok` **6.756x** (35.94 dB) | `ok` **1.004x** (150.00 dB) | — |
| `clap_htsat_audio` | `ok` **1.558x** (41.08 dB) | `failed` 1.000x (33.27 dB) | `ok` **1.639x** (36.39 dB) | `ok` **1.351x** (150.00 dB) | — |
| `clip_vit_base_patch16` | `ok` **3.548x** (47.06 dB) | `failed` 1.013x (32.41 dB) | `ok` **2.586x** (35.42 dB) | `ok` **1.065x** (150.00 dB) | — |
| `coatnet_nano` | `ok` **1.455x** (48.47 dB) | `ok` **1.001x** (44.39 dB) | `ok` **2.922x** (35.92 dB) | `ok` **1.064x** (35.72 dB) | — |
| `convnext_small_384` | `ok` **2.390x** (39.94 dB) | `ok` **1.004x** (39.11 dB) | `ok` **1.018x** (90.67 dB) | `failed` 0.687x (150.00 dB) | — |
| `convnext_tiny_224` | `ok` **1.683x** (49.78 dB) | `failed` 1.000x (48.55 dB) | `ok` **1.320x** (35.47 dB) | `ok` **1.326x** (37.05 dB) | — |
| `convnext_tiny_timm` | `ok` **1.603x** (51.73 dB) | `ok` **1.001x** (39.64 dB) | `ok` **1.201x** (40.94 dB) | `failed` 0.885x (41.47 dB) | — |
| `convnextv2_pico` | `ok` **1.086x** (36.40 dB) | `ok` **1.001x** (36.50 dB) | `ok` **1.158x** (35.34 dB) | `failed` 0.949x (150.00 dB) | — |
| `cvt_13` | `ok` **1.305x** (55.05 dB) | `failed` 0.994x (48.11 dB) | `ok` **3.154x** (35.03 dB) | `ok` **1.153x** (150.00 dB) | — |
| `deit_small_patch16_224` | `ok` **1.885x** (49.07 dB) | `failed` 0.999x (41.89 dB) | `failed` 0.942x (107.16 dB) | `failed` 0.904x (150.00 dB) | — |
| `deit_tiny_patch16_224` | `ok` **1.585x** (50.34 dB) | `ok` **1.015x** (44.88 dB) | `ok` **1.069x** (112.30 dB) | `failed` 0.852x (150.00 dB) | `ok` **1.020x** (39.47 dB) |
| `densenet121` | `ok` **1.259x** (55.38 dB) | `ok` **1.666x** (45.69 dB) | `ok` **1.618x** (36.63 dB) | `ok` **1.045x** (150.00 dB) | — |
| `depth_anything_v2_metric_indoor_small` | `ok` **1.965x** (59.39 dB) | `ok` **1.002x** (55.43 dB) | `failed` 0.983x (120.80 dB) | `failed` 0.983x (150.00 dB) | — |
| `depth_anything_v2_metric_outdoor_small` | `ok` **1.950x** (61.56 dB) | `failed` 0.993x (55.05 dB) | `failed` 0.976x (123.82 dB) | `ok` **1.169x** (35.52 dB) | — |
| `depth_anything_v2_small` | `ok` **2.004x** (68.40 dB) | `ok` **1.024x** (59.25 dB) | `ok` **1.003x** (128.81 dB) | `failed` 0.986x (150.00 dB) | — |
| `detr_resnet_50` | `ok` **1.351x** (51.21 dB) | `ok` **1.006x** (49.79 dB) | `ok` **1.436x** (35.08 dB) | `failed` 0.967x (150.00 dB) | — |
| `diffusion_planner_encoder` | `error`: CPU EP fallback rejected (`disable_cpu_ep_fallback=1`) | `failed` 0.958x (55.97 dB) | `failed` 0.900x (121.68 dB) | `failed` 0.923x (150.00 dB) | — |
| `diffusion_pusht_unet` | `ok` **4.163x** (70.19 dB) | `error`: OOM SIGKILL (`exit -9`) | `ok` **1.112x** (49.01 dB) | `failed` 0.952x (150.00 dB) | — |
| `dinov2_base` | `ok` **3.489x** (42.24 dB) | `failed` 0.995x (37.62 dB) | `ok` **1.001x** (108.72 dB) | `failed` 0.899x (150.00 dB) | `error`: NotImplementedError: Resize is not implemented. |
| `dinov2_small` | `ok` **2.048x** (48.08 dB) | `ok` **1.006x** (42.24 dB) | `ok` **2.663x** (35.33 dB) | `ok` **1.179x** (150.00 dB) | — |
| `dpt_hybrid_midas` | `ok` **2.347x** (62.95 dB) | `timeout` (1200.9s) | `ok` **3.492x** (35.51 dB) | `ok` **1.253x** (38.47 dB) | — |
| `edgenext_small` | `ok` **1.312x** (53.16 dB) | `failed` 0.992x (52.63 dB) | `ok` **1.856x** (36.42 dB) | `failed` 0.919x (150.00 dB) | — |
| `efficientnet_b3` | `ok` **1.081x** (57.45 dB) | `ok` **1.002x** (53.41 dB) | `ok` **1.556x** (35.23 dB) | `failed` 0.878x (150.00 dB) | — |
| `eva02_base_patch14_448` | `ok` **2.672x** (51.46 dB) | `ok` **1.000x** (46.17 dB) | `ok` **1.009x** (109.36 dB) | `ok` **1.034x** (150.00 dB) | — |
| `eva02_tiny_patch14_336` | `ok` **1.548x** (50.14 dB) | `ok` **1.008x** (43.42 dB) | `ok` **10.257x** (35.96 dB) | `ok` **1.146x** (150.00 dB) | — |
| `fastvit_t8` | `ok` **1.172x** (48.52 dB) | `failed` 1.004x (33.70 dB) | `ok` **1.800x** (36.58 dB) | `failed` 0.870x (150.00 dB) | — |
| `ghostnet_100` | `ok` **1.075x** (45.88 dB) | `ok` **1.016x** (46.81 dB) | `ok` **1.958x** (35.17 dB) | `ok` **1.037x** (150.00 dB) | — |
| `hubert_base_ls960` | `ok` **2.573x** (41.14 dB) | `failed` 0.996x (35.71 dB) | `ok` **1.010x** (95.16 dB) | `ok` **1.121x** (150.00 dB) | — |
| `mask2former_swin_tiny` | `ok` **1.242x** (50.91 dB) | `ok` **1.180x** (39.95 dB) | `failed` 0.987x (117.23 dB) | `failed` 0.971x (150.00 dB) | — |
| `mit_b2` | `ok` **1.934x** (47.89 dB) | `ok` **1.095x** (41.70 dB) | `ok` **1.048x** (110.79 dB) | `failed` 0.909x (150.00 dB) | — |
| `mobilenet_v2_1_0_224` | `ok` **1.176x** (36.17 dB) | `ok` **1.040x** (37.16 dB) | `ok` **1.106x** (107.74 dB) | `ok` **1.034x** (150.00 dB) | `failed` 1.017x (24.96 dB) |
| `mobilenetv3_large_100` | `ok` **1.051x** (53.27 dB) | `ok` **1.003x** (50.02 dB) | `ok` **1.606x** (38.90 dB) | `ok` **1.198x** (150.00 dB) | `failed` 0.983x (38.07 dB) |
| `mobilenetv4_conv_medium` | `ok` **1.332x** (67.86 dB) | `failed` 0.985x (52.37 dB) | `ok` **2.845x** (36.13 dB) | `ok` **1.068x** (57.26 dB) | — |
| `mobilenetv4_hybrid_medium` | `ok` **1.093x** (61.10 dB) | `ok` **1.003x** (55.97 dB) | `failed` 0.928x (38.57 dB) | `failed` 0.821x (150.00 dB) | — |
| `mobilevit_small` | `ok` **1.460x** (45.10 dB) | `ok` **1.005x** (45.18 dB) | `ok` **1.517x** (42.80 dB) | `ok` **1.071x** (150.00 dB) | — |
| `moonshine_tiny_encoder` | `ok` **1.302x** (56.07 dB) | `ok` **1.012x** (48.68 dB) | `ok` **1.894x** (35.93 dB) | `ok` **1.261x** (150.00 dB) | — |
| `openpilot_supercombo` | `ok` **1.060x** (59.32 dB) | `error`: CPU EP fallback rejected (`disable_cpu_ep_fallback=1`) | `ok` **1.024x** (68.75 dB) | `ok` **1.106x** (150.00 dB) | — |
| `owlvit_base_patch16` | `ok` **2.403x** (52.72 dB) | `failed` 0.987x (39.52 dB) | `failed` 0.981x (110.54 dB) | `ok` **1.045x** (150.00 dB) | — |
| `poolformerv2_s12` | `ok` **1.049x** (55.79 dB) | `ok` **1.006x** (50.81 dB) | `failed` 0.961x (47.07 dB) | `ok` **1.034x** (150.00 dB) | — |
| `qwen2_5_0_5b_instruct` | — | — | `ok` **1.036x** (110.01 dB) | `timeout` (600.0s) | — |
| `regnety_032` | `ok` **1.411x** (57.29 dB) | `ok` **1.033x** (48.10 dB) | `ok` **1.102x** (35.34 dB) | `ok` **1.068x** (150.00 dB) | — |
| `repvit_m1` | `ok` **1.219x** (42.32 dB) | `failed` 0.997x (42.12 dB) | `ok` **1.529x** (43.38 dB) | `ok` **1.054x** (150.00 dB) | — |
| `repvit_m2_3` | `ok` **1.162x** (37.16 dB) | `failed` 0.998x (38.79 dB) | `ok` **1.461x** (35.16 dB) | `ok` **1.211x** (150.00 dB) | — |
| `resnet_50` | `ok` **1.745x** (36.94 dB) | `failed` 0.996x (34.53 dB) | `failed` 0.994x (111.98 dB) | `ok` **1.060x** (150.00 dB) | `failed` 1.029x (25.72 dB) |
| `rtdetr_v2_r18vd` | `ok` **1.013x** (125.11 dB) | `failed` 1.009x (24.35 dB) | — | `ok` **1.095x** (150.00 dB) | — |
| `sam2_1_hiera_small` | `ok` **1.925x** (48.24 dB) | `ok` **1.009x** (41.10 dB) | `failed` 0.946x (107.54 dB) | `timeout` (600.0s) | — |
| `sam2_1_hiera_tiny` | `ok` **2.096x** (46.84 dB) | `ok` **1.016x** (41.30 dB) | `failed` 0.977x (103.06 dB) | `timeout` (600.0s) | — |
| `segformer_b0` | `ok` **1.642x** (64.93 dB) | `failed` 0.996x (59.56 dB) | `ok` **1.419x** (35.14 dB) | `ok` **1.164x** (38.58 dB) | — |
| `segformer_b2` | `ok` **2.375x** (66.24 dB) | `ok` **1.007x** (56.27 dB) | `ok` **1.506x** (36.36 dB) | `ok` **1.147x** (40.13 dB) | — |
| `siglip2_base_patch16_224` | `ok` **3.250x** (43.61 dB) | `failed` 0.998x (37.49 dB) | `failed` 0.975x (103.39 dB) | `ok` **1.113x** (150.00 dB) | — |
| `smollm2_135m_instruct` | `failed` 0.997x (122.78 dB) | — | `ok` **1.631x** (35.01 dB) | `ok` **1.001x** (150.00 dB) | — |
| `smolvla_base_vision` | `ok` **2.821x** (44.93 dB) | `ok` **1.032x** (42.49 dB) | `ok` **1.011x** (108.48 dB) | `ok` **1.221x** (150.00 dB) | — |
| `smolvlm2_500m_video_vision` | `ok` **2.866x** (44.88 dB) | `ok` **1.002x** (41.43 dB) | `ok` **1.000x** (108.73 dB) | `failed` 0.955x (150.00 dB) | — |
| `smolvlm_256m_vision` | `ok` **2.822x** (39.87 dB) | `failed` 0.997x (38.88 dB) | `failed` 0.943x (103.87 dB) | `ok` **1.242x** (150.00 dB) | — |
| `sparsedrive_backbone` | `ok` **2.158x** (57.72 dB) | `ok` **1.003x** (47.85 dB) | `failed` 0.976x (118.95 dB) | `failed` 0.893x (150.00 dB) | — |
| `superpoint_dense` | `ok` **1.989x** (48.22 dB) | `failed` 0.963x (40.25 dB) | `failed` 0.952x (112.44 dB) | `ok` **1.023x** (150.00 dB) | — |
| `swin_tiny_224` | `ok` **1.728x** (53.80 dB) | `ok` **1.005x** (48.12 dB) | `ok` **1.123x** (36.97 dB) | `failed` 0.839x (150.00 dB) | — |
| `swinv2_tiny_256` | `ok` **1.406x** (50.88 dB) | `ok` **1.002x** (47.30 dB) | `ok` **1.783x** (38.16 dB) | `failed` 0.962x (150.00 dB) | — |
| `tiny_vit_5m_224` | `ok` **1.284x** (45.68 dB) | `ok` **1.004x** (40.15 dB) | `ok` **1.489x** (36.93 dB) | `failed` 0.973x (150.00 dB) | — |
| `uniad_stage6` | `ok` **1.444x** (62.48 dB) | `failed` 0.999x (46.17 dB) | `ok` **1.013x** (60.88 dB) | `ok` **1.547x** (40.33 dB) | — |
| `upernet_convnext_tiny` | `ok` **1.964x** (62.68 dB) | `ok` **1.018x** (54.74 dB) | `ok` **2.418x** (35.77 dB) | `ok` **1.062x** (36.55 dB) | — |
| `vit_base_patch16_224` | `ok` **3.571x** (54.00 dB) | `failed` 0.998x (46.46 dB) | `ok` **1.050x** (112.79 dB) | `failed` 0.895x (150.00 dB) | — |
| `vitpose_base_simple` | `ok` **3.867x** (47.20 dB) | `ok` **1.012x** (40.22 dB) | `failed` 0.982x (112.69 dB) | `failed` 0.889x (150.00 dB) | — |
| `vitpose_plus_small` | `ok` **1.975x** (54.07 dB) | `failed` 1.000x (49.93 dB) | `ok` **1.324x** (35.04 dB) | `failed` 0.976x (150.00 dB) | — |
| `wav2vec2_base_960h` | `ok` **2.789x** (47.63 dB) | `failed` 1.002x (34.35 dB) | `ok` **1.456x** (35.92 dB) | `ok` **1.027x** (150.00 dB) | — |
| `wayformer_perceiver_b16` | `ok` **1.772x** (65.82 dB) | `ok` **1.004x** (57.40 dB) | `ok` **1.800x** (35.43 dB) | `ok` **1.538x** (39.19 dB) | — |
| `wayformer_perceiver_b64` | `ok` **1.791x** (66.10 dB) | `failed` 1.000x (57.49 dB) | `ok` **1.786x** (37.64 dB) | `ok` **1.075x** (150.00 dB) | — |
| `whisper_small_encoder` | `ok` **3.008x** (51.39 dB) | `ok` **1.113x** (43.82 dB) | `ok` **1.008x** (109.72 dB) | `failed` 0.974x (150.00 dB) | — |
| `whisper_tiny_encoder` | `ok` **2.587x** (56.93 dB) | `ok` **1.003x** (47.61 dB) | `ok` **1.013x** (114.87 dB) | `ok` **1.061x** (150.00 dB) | — |
| `yolos_tiny` | `ok` **1.858x** (48.83 dB) | `ok` **1.005x** (45.28 dB) | `failed` 0.969x (106.87 dB) | `failed` 0.955x (150.00 dB) | — |

*(Rows marked `failed` indicate either `< 1.000x` latency ratio or SQNR below the manifest floor, e.g. `35.0 dB` on `clap_htsat_audio`, `clip_vit_base_patch16`, `fastvit_t8`, `rtdetr_v2_r18vd`, and `wav2vec2_base_960h@trt`, and `24.96`/`25.72 dB` on pre-`f669a73` `mobilenet_v2_1_0_224`/`resnet_50@tpu`. `tpu` rows reflect pre-`f669a73` live runs; `TPU_MATMUL_DIAG` above documents the live fix verification.)*

### 9.5 Unexported Manifest Models (6 of 80)

| Model | Repo | Status | Exact Blocker |
|---|---|---|---|
| `deformable_detr` | `SenseTime/deformable-detr` | `export_error` | `IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2)` inside `torch.jit._trace` legacy TorchScript fallback |
| `hivt_mlp_decoder_n512` | `ZikangZhou/HiVT` | `adapter_missing` | External upstream AV repository checkout adapter not yet wired |
| `hivt_temporal_encoder` | `ZikangZhou/HiVT` | `adapter_missing` | External upstream AV repository checkout adapter not yet wired |
| `hivt_mlp_decoder_n128` | `ZikangZhou/HiVT` | `adapter_missing` | External upstream AV repository checkout adapter not yet wired |
| `qcnet_mlp_layer_n4096` | `ZikangZhou/QCNet` | `adapter_missing` | External upstream AV repository checkout adapter not yet wired |
| `qcnet_mlp_layer_n2048` | `ZikangZhou/QCNet` | `adapter_missing` | External upstream AV repository checkout adapter not yet wired |

---

## 10. Release-Verified Model Matrix (Auto-Rendered)

Rendered deterministically by `scripts/release_registry_gate.py --mode render-docs` from `benchmarks/release_registry_proof.json`:

<!-- RELEASE_REGISTRY_START -->

### Release-Verified Model Registry (`v1.2.0`, `cf47ea7405c4`)

- **Schema:** `markat-release-registry-proof/v1`
- **Manifest SHA-256:** `992f3092482983c9dea40259042f24351644af977787eb62359b11266f025cd2`
- **Timestamp (UTC):** `2026-12-31T04:24:40Z`
- **Verified Rows:** 299

| Model Key | Domain | Source | Backend | Active EPs | Base `p50` (ms) | Resolved `p50` (ms) | Speedup | SQNR (dB) | Cosine | Finite | Status |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `act_aloha_insertion` | `robotics_policy` | `lerobot/act_aloha_sim_insertion_human` | `cpu` | `CPUExecutionProvider` | 95.072 | 95.072 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `act_aloha_insertion` | `robotics_policy` | `lerobot/act_aloha_sim_insertion_human` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 13.422 | 7.841 | 1.71x | 50.43 | 0.999996 | `True` | `ok` |
| `act_aloha_insertion` | `robotics_policy` | `lerobot/act_aloha_sim_insertion_human` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 72.309 | 72.309 | 1.00x | 122.54 | 1.000000 | `True` | `ok` |
| `act_aloha_insertion` | `robotics_policy` | `lerobot/act_aloha_sim_insertion_human` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 4.860 | 4.860 | 1.00x | 42.86 | 0.999976 | `True` | `ok` |
| `act_aloha_transfer_cube` | `robotics_policy` | `lerobot/act_aloha_sim_transfer_cube_human` | `cpu` | `CPUExecutionProvider` | 63.392 | 54.125 | 1.17x | 40.03 | 0.999960 | `True` | `ok` |
| `act_aloha_transfer_cube` | `robotics_policy` | `lerobot/act_aloha_sim_transfer_cube_human` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 16.227 | 7.016 | 2.31x | 62.18 | 1.000000 | `True` | `ok` |
| `act_aloha_transfer_cube` | `robotics_policy` | `lerobot/act_aloha_sim_transfer_cube_human` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 137.266 | 97.557 | 1.41x | 35.08 | 0.999856 | `True` | `ok` |
| `act_aloha_transfer_cube` | `robotics_policy` | `lerobot/act_aloha_sim_transfer_cube_human` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 4.947 | 4.947 | 1.00x | 56.30 | 0.999999 | `True` | `ok` |
| `ast_audioset` | `audio_speech` | `MIT/ast-finetuned-audioset-10-10-0.4593` | `cpu` | `CPUExecutionProvider` | 1188.562 | 1188.562 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `ast_audioset` | `audio_speech` | `MIT/ast-finetuned-audioset-10-10-0.4593` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 119.551 | 48.201 | 2.48x | 53.70 | 0.999998 | `True` | `ok` |
| `ast_audioset` | `audio_speech` | `MIT/ast-finetuned-audioset-10-10-0.4593` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 366.709 | 366.709 | 1.00x | 114.76 | 1.000000 | `True` | `ok` |
| `ast_audioset` | `audio_speech` | `MIT/ast-finetuned-audioset-10-10-0.4593` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 33.370 | 33.370 | 1.00x | 44.70 | 0.999983 | `True` | `ok` |
| `chronos_t5_tiny_encoder` | `timeseries_slm` | `amazon/chronos-t5-tiny` | `cpu` | `CPUExecutionProvider` | 2.653 | 2.653 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `chronos_t5_tiny_encoder` | `timeseries_slm` | `amazon/chronos-t5-tiny` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 1.395 | 1.395 | 1.00x | 126.82 | 1.000000 | `True` | `ok` |
| `chronos_t5_tiny_encoder` | `timeseries_slm` | `amazon/chronos-t5-tiny` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 6.521 | 1.159 | 5.63x | 36.20 | 0.999882 | `True` | `ok` |
| `chronos_t5_tiny_encoder` | `timeseries_slm` | `amazon/chronos-t5-tiny` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 0.480 | 0.480 | 1.00x | 55.45 | 0.999999 | `True` | `ok` |
| `clap_htsat_audio` | `audio_speech` | `laion/clap-htsat-unfused` | `cpu` | `CPUExecutionProvider` | 124.319 | 124.319 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `clap_htsat_audio` | `audio_speech` | `laion/clap-htsat-unfused` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 9.793 | 5.622 | 1.74x | 38.17 | 0.999924 | `True` | `ok` |
| `clap_htsat_audio` | `audio_speech` | `laion/clap-htsat-unfused` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 84.704 | 51.972 | 1.63x | 36.39 | 0.999886 | `True` | `ok` |
| `clap_htsat_audio` | `audio_speech` | `laion/clap-htsat-unfused` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.107 | 3.107 | 1.00x | 35.44 | 0.999857 | `True` | `ok` |
| `clip_vit_base_patch16` | `edge_vlm` | `openai/clip-vit-base-patch16` | `cpu` | `CPUExecutionProvider` | 102.911 | 102.911 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `clip_vit_base_patch16` | `edge_vlm` | `openai/clip-vit-base-patch16` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 14.343 | 4.100 | 3.50x | 49.33 | 0.999994 | `True` | `ok` |
| `clip_vit_base_patch16` | `edge_vlm` | `openai/clip-vit-base-patch16` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 108.982 | 108.982 | 1.00x | 104.56 | 1.000000 | `True` | `ok` |
| `clip_vit_base_patch16` | `edge_vlm` | `openai/clip-vit-base-patch16` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 5.794 | 5.794 | 1.00x | 36.06 | 0.999877 | `True` | `ok` |
| `coatnet_nano` | `vision_backbone` | `timm/coatnet_nano_rw_224.sw_in1k` | `cpu` | `CPUExecutionProvider` | 26.787 | 26.787 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `coatnet_nano` | `vision_backbone` | `timm/coatnet_nano_rw_224.sw_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 7.719 | 5.520 | 1.40x | 50.83 | 0.999996 | `True` | `ok` |
| `coatnet_nano` | `vision_backbone` | `timm/coatnet_nano_rw_224.sw_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 62.096 | 35.232 | 1.76x | 35.94 | 0.999875 | `True` | `ok` |
| `coatnet_nano` | `vision_backbone` | `timm/coatnet_nano_rw_224.sw_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.146 | 3.146 | 1.00x | 47.79 | 0.999992 | `True` | `ok` |
| `convnext_small_384` | `vision_backbone` | `timm/convnext_small.fb_in22k_ft_in1k_384` | `cpu` | `CPUExecutionProvider` | 371.800 | 371.800 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `convnext_small_384` | `vision_backbone` | `timm/convnext_small.fb_in22k_ft_in1k_384` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 30.315 | 12.714 | 2.38x | 39.96 | 0.999961 | `True` | `ok` |
| `convnext_small_384` | `vision_backbone` | `timm/convnext_small.fb_in22k_ft_in1k_384` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 75.122 | 75.122 | 1.00x | 90.67 | 1.000000 | `True` | `ok` |
| `convnext_small_384` | `vision_backbone` | `timm/convnext_small.fb_in22k_ft_in1k_384` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 9.831 | 9.831 | 1.00x | 39.61 | 0.999955 | `True` | `ok` |
| `convnext_tiny_224` | `vision_backbone` | `facebook/convnext-tiny-224` | `cpu` | `CPUExecutionProvider` | 74.784 | 74.784 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `convnext_tiny_224` | `vision_backbone` | `facebook/convnext-tiny-224` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.994 | 4.109 | 1.70x | 50.67 | 0.999996 | `True` | `ok` |
| `convnext_tiny_224` | `vision_backbone` | `facebook/convnext-tiny-224` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 21.760 | 12.747 | 1.71x | 36.80 | 0.999896 | `True` | `ok` |
| `convnext_tiny_224` | `vision_backbone` | `facebook/convnext-tiny-224` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.278 | 3.239 | 1.01x | 47.88 | 0.999994 | `True` | `ok` |
| `convnext_tiny_timm` | `vision_backbone` | `timm/convnext_tiny.in12k_ft_in1k` | `cpu` | `CPUExecutionProvider` | 67.113 | 67.113 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `convnext_tiny_timm` | `vision_backbone` | `timm/convnext_tiny.in12k_ft_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.220 | 3.943 | 1.58x | 49.03 | 0.999994 | `True` | `ok` |
| `convnext_tiny_timm` | `vision_backbone` | `timm/convnext_tiny.in12k_ft_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 24.890 | 17.518 | 1.42x | 40.95 | 0.999960 | `True` | `ok` |
| `convnext_tiny_timm` | `vision_backbone` | `timm/convnext_tiny.in12k_ft_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.347 | 3.347 | 1.00x | 47.46 | 0.999991 | `True` | `ok` |
| `convnextv2_pico` | `vision_backbone` | `timm/convnextv2_pico.fcmae_ft_in1k` | `cpu` | `CPUExecutionProvider` | 32.361 | 32.361 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `convnextv2_pico` | `vision_backbone` | `timm/convnextv2_pico.fcmae_ft_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.796 | 5.708 | 1.19x | 36.31 | 0.999893 | `True` | `ok` |
| `convnextv2_pico` | `vision_backbone` | `timm/convnextv2_pico.fcmae_ft_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 9.448 | 9.448 | 1.00x | 89.68 | 1.000000 | `True` | `ok` |
| `convnextv2_pico` | `vision_backbone` | `timm/convnextv2_pico.fcmae_ft_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.964 | 2.964 | 1.00x | 36.44 | 0.999900 | `True` | `ok` |
| `cvt_13` | `vision_backbone` | `microsoft/cvt-13` | `cpu` | `CPUExecutionProvider` | 106.944 | 79.478 | 1.35x | 35.11 | 0.999846 | `True` | `ok` |
| `cvt_13` | `vision_backbone` | `microsoft/cvt-13` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 8.772 | 8.772 | 1.00x | 120.03 | 1.000000 | `True` | `ok` |
| `cvt_13` | `vision_backbone` | `microsoft/cvt-13` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 44.989 | 44.989 | 1.00x | 115.78 | 1.000000 | `True` | `ok` |
| `cvt_13` | `vision_backbone` | `microsoft/cvt-13` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.662 | 3.662 | 1.00x | 47.51 | 0.999991 | `True` | `ok` |
| `deit_small_patch16_224` | `vision_backbone` | `facebook/deit-small-patch16-224` | `cpu` | `CPUExecutionProvider` | 72.391 | 72.391 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `deit_small_patch16_224` | `vision_backbone` | `facebook/deit-small-patch16-224` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 8.270 | 4.992 | 1.66x | 48.70 | 0.999993 | `True` | `ok` |
| `deit_small_patch16_224` | `vision_backbone` | `facebook/deit-small-patch16-224` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 94.689 | 94.689 | 1.00x | 107.16 | 1.000000 | `True` | `ok` |
| `deit_small_patch16_224` | `vision_backbone` | `facebook/deit-small-patch16-224` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.319 | 3.319 | 1.00x | 41.87 | 0.999968 | `True` | `ok` |
| `deit_tiny_patch16_224` | `vision_backbone` | `facebook/deit-tiny-patch16-224` | `cpu` | `CPUExecutionProvider` | 37.071 | 37.071 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `deit_tiny_patch16_224` | `vision_backbone` | `facebook/deit-tiny-patch16-224` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.250 | 3.922 | 1.59x | 50.57 | 0.999996 | `True` | `ok` |
| `deit_tiny_patch16_224` | `vision_backbone` | `facebook/deit-tiny-patch16-224` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 57.129 | 57.129 | 1.00x | 112.30 | 1.000000 | `True` | `ok` |
| `deit_tiny_patch16_224` | `vision_backbone` | `facebook/deit-tiny-patch16-224` | `tpu` | `TPU:0` | 0.443 | 0.431 | 1.03x | 35.02 | 0.999843 | `True` | `ok` |
| `deit_tiny_patch16_224` | `vision_backbone` | `facebook/deit-tiny-patch16-224` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 1.993 | 1.993 | 1.00x | 44.88 | 0.999984 | `True` | `ok` |
| `densenet121` | `vision_backbone` | `timm/densenet121.ra_in1k` | `cpu` | `CPUExecutionProvider` | 45.906 | 45.906 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `densenet121` | `vision_backbone` | `timm/densenet121.ra_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 9.932 | 7.684 | 1.29x | 52.61 | 0.999997 | `True` | `ok` |
| `densenet121` | `vision_backbone` | `timm/densenet121.ra_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 19.146 | 12.524 | 1.53x | 46.02 | 0.999989 | `True` | `ok` |
| `densenet121` | `vision_backbone` | `timm/densenet121.ra_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 7.194 | 7.194 | 1.00x | 49.50 | 0.999995 | `True` | `ok` |
| `depth_anything_v2_metric_indoor_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | `cpu` | `CPUExecutionProvider` | 711.626 | 588.545 | 1.21x | 38.77 | 0.999983 | `True` | `ok` |
| `depth_anything_v2_metric_indoor_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 62.934 | 32.340 | 1.95x | 58.90 | 1.000000 | `True` | `ok` |
| `depth_anything_v2_metric_indoor_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 276.450 | 276.450 | 1.00x | 120.80 | 1.000000 | `True` | `ok` |
| `depth_anything_v2_metric_indoor_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 19.051 | 19.051 | 1.00x | 55.29 | 0.999999 | `True` | `ok` |
| `depth_anything_v2_metric_outdoor_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` | `cpu` | `CPUExecutionProvider` | 718.990 | 654.163 | 1.10x | 35.52 | 0.999993 | `True` | `ok` |
| `depth_anything_v2_metric_outdoor_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 65.387 | 33.431 | 1.96x | 59.15 | 1.000000 | `True` | `ok` |
| `depth_anything_v2_metric_outdoor_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 240.299 | 240.299 | 1.00x | 123.82 | 1.000000 | `True` | `ok` |
| `depth_anything_v2_metric_outdoor_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 20.488 | 20.488 | 1.00x | 54.04 | 0.999999 | `True` | `ok` |
| `depth_anything_v2_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Small-hf` | `cpu` | `CPUExecutionProvider` | 1132.500 | 1132.500 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `depth_anything_v2_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Small-hf` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 65.341 | 33.353 | 1.96x | 65.59 | 1.000000 | `True` | `ok` |
| `depth_anything_v2_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Small-hf` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 249.623 | 249.623 | 1.00x | 128.81 | 1.000000 | `True` | `ok` |
| `depth_anything_v2_small` | `dense_depth` | `depth-anything/Depth-Anything-V2-Small-hf` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 20.417 | 20.417 | 1.00x | 57.41 | 1.000000 | `True` | `ok` |
| `detr_resnet_50` | `object_detection` | `facebook/detr-resnet-50` | `cpu` | `CPUExecutionProvider` | 369.393 | 369.393 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `detr_resnet_50` | `object_detection` | `facebook/detr-resnet-50` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 47.963 | 38.789 | 1.24x | 47.75 | 0.999992 | `True` | `ok` |
| `detr_resnet_50` | `object_detection` | `facebook/detr-resnet-50` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 207.110 | 207.110 | 1.00x | 113.82 | 1.000000 | `True` | `ok` |
| `detr_resnet_50` | `object_detection` | `facebook/detr-resnet-50` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 15.720 | 15.720 | 1.00x | 45.99 | 0.999988 | `True` | `ok` |
| `diffusion_pusht_unet` | `robotics_policy` | `lerobot/diffusion_pusht` | `cpu` | `CPUExecutionProvider` | 41.064 | 41.064 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `diffusion_pusht_unet` | `robotics_policy` | `lerobot/diffusion_pusht` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 80.920 | 80.920 | 1.00x | 127.34 | 1.000000 | `True` | `ok` |
| `diffusion_pusht_unet` | `robotics_policy` | `lerobot/diffusion_pusht` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 22.707 | 20.273 | 1.12x | 49.01 | 0.999994 | `True` | `ok` |
| `diffusion_pusht_unet` | `robotics_policy` | `lerobot/diffusion_pusht` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 5.202 | 5.202 | 1.00x | 68.22 | 1.000000 | `True` | `ok` |
| `dinov2_base` | `vision_backbone` | `facebook/dinov2-base` | `cpu` | `CPUExecutionProvider` | 127.053 | 127.053 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `dinov2_base` | `vision_backbone` | `facebook/dinov2-base` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 20.807 | 6.219 | 3.35x | 41.78 | 0.999967 | `True` | `ok` |
| `dinov2_base` | `vision_backbone` | `facebook/dinov2-base` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 122.921 | 122.921 | 1.00x | 108.72 | 1.000000 | `True` | `ok` |
| `dinov2_base` | `vision_backbone` | `facebook/dinov2-base` | `tpu` | `TPU:0` | 1.513 | 1.513 | 1.00x | 76.15 | 1.000000 | `True` | `ok` |
| `dinov2_base` | `vision_backbone` | `facebook/dinov2-base` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 7.391 | 7.391 | 1.00x | 38.19 | 0.999925 | `True` | `ok` |
| `dinov2_small` | `vision_backbone` | `facebook/dinov2-small` | `cpu` | `CPUExecutionProvider` | 192.662 | 192.662 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `dinov2_small` | `vision_backbone` | `facebook/dinov2-small` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 9.434 | 5.435 | 1.74x | 47.82 | 0.999992 | `True` | `ok` |
| `dinov2_small` | `vision_backbone` | `facebook/dinov2-small` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 197.607 | 38.805 | 5.09x | 35.33 | 0.999854 | `True` | `ok` |
| `dinov2_small` | `vision_backbone` | `facebook/dinov2-small` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.519 | 3.502 | 1.00x | 42.69 | 0.999973 | `True` | `ok` |
| `dpt_hybrid_midas` | `dense_depth` | `Intel/dpt-hybrid-midas` | `cpu` | `CPUExecutionProvider` | 491.871 | 491.871 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `dpt_hybrid_midas` | `dense_depth` | `Intel/dpt-hybrid-midas` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 80.714 | 36.323 | 2.22x | 59.71 | 1.000000 | `True` | `ok` |
| `dpt_hybrid_midas` | `dense_depth` | `Intel/dpt-hybrid-midas` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 482.367 | 482.367 | 1.00x | 120.19 | 1.000000 | `True` | `ok` |
| `dpt_hybrid_midas` | `dense_depth` | `Intel/dpt-hybrid-midas` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 25.610 | 25.610 | 1.00x | 52.17 | 0.999999 | `True` | `ok` |
| `edgenext_small` | `vision_backbone` | `timm/edgenext_small.usi_in1k` | `cpu` | `CPUExecutionProvider` | 27.914 | 27.914 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `edgenext_small` | `vision_backbone` | `timm/edgenext_small.usi_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.092 | 4.728 | 1.29x | 53.69 | 0.999998 | `True` | `ok` |
| `edgenext_small` | `vision_backbone` | `timm/edgenext_small.usi_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 13.697 | 8.471 | 1.62x | 35.50 | 0.999860 | `True` | `ok` |
| `edgenext_small` | `vision_backbone` | `timm/edgenext_small.usi_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.190 | 2.190 | 1.00x | 52.31 | 0.999997 | `True` | `ok` |
| `efficientnet_b3` | `vision_backbone` | `google/efficientnet-b3` | `cpu` | `CPUExecutionProvider` | 97.808 | 97.808 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `efficientnet_b3` | `vision_backbone` | `google/efficientnet-b3` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 8.201 | 8.201 | 1.00x | 124.48 | 1.000000 | `True` | `ok` |
| `efficientnet_b3` | `vision_backbone` | `google/efficientnet-b3` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 18.050 | 13.563 | 1.33x | 35.40 | 0.999865 | `True` | `ok` |
| `efficientnet_b3` | `vision_backbone` | `google/efficientnet-b3` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 5.064 | 5.064 | 1.00x | 52.83 | 0.999998 | `True` | `ok` |
| `eva02_base_patch14_448` | `vision_backbone` | `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | `cpu` | `CPUExecutionProvider` | 421.810 | 360.270 | 1.17x | 36.79 | 0.999897 | `True` | `ok` |
| `eva02_base_patch14_448` | `vision_backbone` | `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 86.628 | 33.059 | 2.62x | 51.77 | 0.999997 | `True` | `ok` |
| `eva02_base_patch14_448` | `vision_backbone` | `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 334.014 | 334.014 | 1.00x | 109.36 | 1.000000 | `True` | `ok` |
| `eva02_base_patch14_448` | `vision_backbone` | `timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 21.433 | 21.433 | 1.00x | 45.72 | 0.999987 | `True` | `ok` |
| `eva02_tiny_patch14_336` | `vision_backbone` | `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` | `cpu` | `CPUExecutionProvider` | 55.659 | 55.659 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `eva02_tiny_patch14_336` | `vision_backbone` | `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 9.177 | 6.075 | 1.51x | 49.27 | 0.999994 | `True` | `ok` |
| `eva02_tiny_patch14_336` | `vision_backbone` | `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 172.146 | 41.674 | 4.13x | 35.96 | 0.999873 | `True` | `ok` |
| `eva02_tiny_patch14_336` | `vision_backbone` | `timm/eva02_tiny_patch14_336.mim_in22k_ft_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.034 | 3.034 | 1.00x | 44.36 | 0.999982 | `True` | `ok` |
| `fastvit_t8` | `vision_backbone` | `timm/fastvit_t8.apple_in1k` | `cpu` | `CPUExecutionProvider` | 20.202 | 20.202 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `fastvit_t8` | `vision_backbone` | `timm/fastvit_t8.apple_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 4.576 | 3.899 | 1.17x | 48.57 | 0.999996 | `True` | `ok` |
| `fastvit_t8` | `vision_backbone` | `timm/fastvit_t8.apple_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 7.079 | 4.742 | 1.49x | 36.46 | 0.999913 | `True` | `ok` |
| `fastvit_t8` | `vision_backbone` | `timm/fastvit_t8.apple_in1k` | `trt (FP32)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 10.043 | 10.043 | 1.00x | 106.35 | 1.000000 | `True` | `ok` |
| `ghostnet_100` | `vision_backbone` | `timm/ghostnet_100.in1k` | `cpu` | `CPUExecutionProvider` | 15.904 | 15.904 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `ghostnet_100` | `vision_backbone` | `timm/ghostnet_100.in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 2.946 | 2.740 | 1.08x | 47.91 | 0.999992 | `True` | `ok` |
| `ghostnet_100` | `vision_backbone` | `timm/ghostnet_100.in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 4.481 | 3.400 | 1.32x | 35.23 | 0.999850 | `True` | `ok` |
| `ghostnet_100` | `vision_backbone` | `timm/ghostnet_100.in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.044 | 2.044 | 1.00x | 50.19 | 0.999995 | `True` | `ok` |
| `hivt_mlp_decoder_n128` | `av_prediction` | `ZikangZhou/HiVT` | `cpu` | `CPUExecutionProvider` | 2.729 | 2.729 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `hivt_mlp_decoder_n128` | `av_prediction` | `ZikangZhou/HiVT` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 0.550 | 0.550 | 1.00x | 131.84 | 1.000000 | `True` | `ok` |
| `hivt_mlp_decoder_n128` | `av_prediction` | `ZikangZhou/HiVT` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 2.738 | 1.998 | 1.37x | 37.57 | 0.999913 | `True` | `ok` |
| `hivt_mlp_decoder_n128` | `av_prediction` | `ZikangZhou/HiVT` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 0.402 | 0.402 | 1.00x | 60.38 | 1.000000 | `True` | `ok` |
| `hivt_mlp_decoder_n512` | `av_prediction` | `ZikangZhou/HiVT` | `cpu` | `CPUExecutionProvider` | 8.526 | 8.526 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `hivt_mlp_decoder_n512` | `av_prediction` | `ZikangZhou/HiVT` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 1.216 | 1.048 | 1.16x | 67.53 | 1.000000 | `True` | `ok` |
| `hivt_mlp_decoder_n512` | `av_prediction` | `ZikangZhou/HiVT` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 10.615 | 8.995 | 1.18x | 38.53 | 0.999930 | `True` | `ok` |
| `hivt_mlp_decoder_n512` | `av_prediction` | `ZikangZhou/HiVT` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 0.947 | 0.947 | 1.00x | 62.74 | 1.000000 | `True` | `ok` |
| `hivt_temporal_encoder` | `av_prediction` | `ZikangZhou/HiVT` | `cpu` | `CPUExecutionProvider` | 91.535 | 63.771 | 1.44x | 35.45 | 0.999857 | `True` | `ok` |
| `hivt_temporal_encoder` | `av_prediction` | `ZikangZhou/HiVT` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.061 | 3.468 | 1.75x | 62.10 | 1.000000 | `True` | `ok` |
| `hivt_temporal_encoder` | `av_prediction` | `ZikangZhou/HiVT` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 23.385 | 19.442 | 1.20x | 35.96 | 0.999873 | `True` | `ok` |
| `hivt_temporal_encoder` | `av_prediction` | `ZikangZhou/HiVT` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.471 | 2.471 | 1.00x | 58.74 | 0.999999 | `True` | `ok` |
| `hubert_base_ls960` | `audio_speech` | `facebook/hubert-base-ls960` | `cpu` | `CPUExecutionProvider` | 100.680 | 100.680 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `hubert_base_ls960` | `audio_speech` | `facebook/hubert-base-ls960` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 11.693 | 4.688 | 2.49x | 40.38 | 0.999955 | `True` | `ok` |
| `hubert_base_ls960` | `audio_speech` | `facebook/hubert-base-ls960` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 41.641 | 41.641 | 1.00x | 95.16 | 1.000000 | `True` | `ok` |
| `hubert_base_ls960` | `audio_speech` | `facebook/hubert-base-ls960` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 4.179 | 4.179 | 1.00x | 35.71 | 0.999866 | `True` | `ok` |
| `mask2former_swin_tiny` | `dense_segmentation` | `facebook/mask2former-swin-tiny-coco-panoptic` | `cpu` | `CPUExecutionProvider` | 775.221 | 775.221 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `mask2former_swin_tiny` | `dense_segmentation` | `facebook/mask2former-swin-tiny-coco-panoptic` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 67.644 | 67.644 | 1.00x | 118.36 | 1.000000 | `True` | `ok` |
| `mask2former_swin_tiny` | `dense_segmentation` | `facebook/mask2former-swin-tiny-coco-panoptic` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 151.754 | 151.754 | 1.00x | 117.23 | 1.000000 | `True` | `ok` |
| `mask2former_swin_tiny` | `dense_segmentation` | `facebook/mask2former-swin-tiny-coco-panoptic` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 27.331 | 27.331 | 1.00x | 40.12 | 0.999955 | `True` | `ok` |
| `mit_b2` | `dense_segmentation` | `nvidia/mit-b2` | `cpu` | `CPUExecutionProvider` | 288.425 | 286.960 | 1.01x | 35.08 | 0.999845 | `True` | `ok` |
| `mit_b2` | `dense_segmentation` | `nvidia/mit-b2` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 32.166 | 16.539 | 1.94x | 47.53 | 0.999992 | `True` | `ok` |
| `mit_b2` | `dense_segmentation` | `nvidia/mit-b2` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 57.093 | 57.093 | 1.00x | 110.79 | 1.000000 | `True` | `ok` |
| `mit_b2` | `dense_segmentation` | `nvidia/mit-b2` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 10.459 | 10.459 | 1.00x | 41.41 | 0.999964 | `True` | `ok` |
| `mobilenet_v2_1_0_224` | `vision_backbone` | `google/mobilenet_v2_1.0_224` | `cpu` | `CPUExecutionProvider` | 7.222 | 7.222 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `mobilenet_v2_1_0_224` | `vision_backbone` | `google/mobilenet_v2_1.0_224` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 2.402 | 2.033 | 1.18x | 36.17 | 0.999880 | `True` | `ok` |
| `mobilenet_v2_1_0_224` | `vision_backbone` | `google/mobilenet_v2_1.0_224` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 7.927 | 7.927 | 1.00x | 107.74 | 1.000000 | `True` | `ok` |
| `mobilenet_v2_1_0_224` | `vision_backbone` | `google/mobilenet_v2_1.0_224` | `tpu` | `TPU:0` | 0.371 | 0.371 | 1.00x | 70.08 | 1.000000 | `True` | `ok` |
| `mobilenet_v2_1_0_224` | `vision_backbone` | `google/mobilenet_v2_1.0_224` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 0.750 | 0.750 | 1.00x | 36.63 | 0.999892 | `True` | `ok` |
| `mobilenetv3_large_100` | `vision_backbone` | `timm/mobilenetv3_large_100.ra_in1k` | `cpu` | `CPUExecutionProvider` | 6.280 | 6.280 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `mobilenetv3_large_100` | `vision_backbone` | `timm/mobilenetv3_large_100.ra_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 2.502 | 2.335 | 1.07x | 47.05 | 0.999990 | `True` | `ok` |
| `mobilenetv3_large_100` | `vision_backbone` | `timm/mobilenetv3_large_100.ra_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 4.574 | 3.666 | 1.25x | 36.48 | 0.999894 | `True` | `ok` |
| `mobilenetv3_large_100` | `vision_backbone` | `timm/mobilenetv3_large_100.ra_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 1.561 | 1.561 | 1.00x | 49.20 | 0.999995 | `True` | `ok` |
| `mobilenetv4_conv_medium` | `vision_backbone` | `timm/mobilenetv4_conv_medium.e500_r256_in1k` | `cpu` | `CPUExecutionProvider` | 16.025 | 16.025 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `mobilenetv4_conv_medium` | `vision_backbone` | `timm/mobilenetv4_conv_medium.e500_r256_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 3.640 | 2.986 | 1.22x | 64.75 | 1.000000 | `True` | `ok` |
| `mobilenetv4_conv_medium` | `vision_backbone` | `timm/mobilenetv4_conv_medium.e500_r256_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 9.000 | 2.488 | 3.62x | 37.80 | 0.999961 | `True` | `ok` |
| `mobilenetv4_conv_medium` | `vision_backbone` | `timm/mobilenetv4_conv_medium.e500_r256_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 1.749 | 1.749 | 1.00x | 56.44 | 1.000000 | `True` | `ok` |
| `mobilenetv4_hybrid_medium` | `vision_backbone` | `timm/mobilenetv4_hybrid_medium.e500_r224_in1k` | `cpu` | `CPUExecutionProvider` | 15.918 | 15.918 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `mobilenetv4_hybrid_medium` | `vision_backbone` | `timm/mobilenetv4_hybrid_medium.e500_r224_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 5.319 | 5.319 | 1.00x | 119.46 | 1.000000 | `True` | `ok` |
| `mobilenetv4_hybrid_medium` | `vision_backbone` | `timm/mobilenetv4_hybrid_medium.e500_r224_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 9.473 | 7.147 | 1.33x | 38.66 | 0.999998 | `True` | `ok` |
| `mobilenetv4_hybrid_medium` | `vision_backbone` | `timm/mobilenetv4_hybrid_medium.e500_r224_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.670 | 2.670 | 1.00x | 43.03 | 1.000000 | `True` | `ok` |
| `mobilevit_small` | `vision_backbone` | `apple/mobilevit-small` | `cpu` | `CPUExecutionProvider` | 44.908 | 34.544 | 1.30x | 71.01 | 1.000000 | `True` | `ok` |
| `mobilevit_small` | `vision_backbone` | `apple/mobilevit-small` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 7.957 | 5.470 | 1.45x | 45.10 | 0.999986 | `True` | `ok` |
| `mobilevit_small` | `vision_backbone` | `apple/mobilevit-small` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 14.328 | 13.060 | 1.10x | 70.14 | 1.000000 | `True` | `ok` |
| `mobilevit_small` | `vision_backbone` | `apple/mobilevit-small` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.691 | 2.691 | 1.00x | 45.15 | 0.999985 | `True` | `ok` |
| `moonshine_tiny_encoder` | `audio_speech` | `moonshine-ai/moonshine-tiny` | `cpu` | `CPUExecutionProvider` | 10.206 | 10.206 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `moonshine_tiny_encoder` | `audio_speech` | `moonshine-ai/moonshine-tiny` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 3.682 | 2.910 | 1.27x | 55.97 | 0.999999 | `True` | `ok` |
| `moonshine_tiny_encoder` | `audio_speech` | `moonshine-ai/moonshine-tiny` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 7.676 | 4.973 | 1.54x | 36.46 | 0.999887 | `True` | `ok` |
| `moonshine_tiny_encoder` | `audio_speech` | `moonshine-ai/moonshine-tiny` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 1.200 | 1.200 | 1.00x | 48.68 | 0.999993 | `True` | `ok` |
| `owlvit_base_patch16` | `edge_vlm` | `google/owlvit-base-patch16` | `cpu` | `CPUExecutionProvider` | 755.451 | 724.567 | 1.04x | 35.33 | 0.999854 | `True` | `ok` |
| `owlvit_base_patch16` | `edge_vlm` | `google/owlvit-base-patch16` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 233.646 | 100.014 | 2.34x | 53.62 | 0.999998 | `True` | `ok` |
| `owlvit_base_patch16` | `edge_vlm` | `google/owlvit-base-patch16` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 594.350 | 594.350 | 1.00x | 110.54 | 1.000000 | `True` | `ok` |
| `owlvit_base_patch16` | `edge_vlm` | `google/owlvit-base-patch16` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 36.645 | 36.645 | 1.00x | 39.22 | 0.999940 | `True` | `ok` |
| `poolformerv2_s12` | `vision_backbone` | `timm/poolformerv2_s12.sail_in1k` | `cpu` | `CPUExecutionProvider` | 33.344 | 33.344 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `poolformerv2_s12` | `vision_backbone` | `timm/poolformerv2_s12.sail_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.418 | 4.703 | 1.36x | 53.71 | 0.999998 | `True` | `ok` |
| `poolformerv2_s12` | `vision_backbone` | `timm/poolformerv2_s12.sail_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 16.320 | 13.935 | 1.17x | 37.57 | 0.999916 | `True` | `ok` |
| `poolformerv2_s12` | `vision_backbone` | `timm/poolformerv2_s12.sail_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.541 | 2.541 | 1.00x | 47.91 | 0.999993 | `True` | `ok` |
| `qwen2_5_0_5b_instruct` | `timeseries_slm` | `Qwen/Qwen2.5-0.5B-Instruct` | `cpu` | `CPUExecutionProvider` | 155.250 | 155.250 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `qwen2_5_0_5b_instruct` | `timeseries_slm` | `Qwen/Qwen2.5-0.5B-Instruct` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 11.425 | 10.213 | 1.12x | 50.81 | 0.999996 | `True` | `ok` |
| `qwen2_5_0_5b_instruct` | `timeseries_slm` | `Qwen/Qwen2.5-0.5B-Instruct` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 157.511 | 157.511 | 1.00x | 110.01 | 1.000000 | `True` | `ok` |
| `qwen2_5_0_5b_instruct` | `timeseries_slm` | `Qwen/Qwen2.5-0.5B-Instruct` | `trt (FP32)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 5.953 | 5.953 | 1.00x | 51.08 | 0.999996 | `True` | `ok` |
| `regnety_032` | `vision_backbone` | `timm/regnety_032.ra_in1k` | `cpu` | `CPUExecutionProvider` | 23.178 | 23.178 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `regnety_032` | `vision_backbone` | `timm/regnety_032.ra_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 10.307 | 6.330 | 1.63x | 58.35 | 0.999999 | `True` | `ok` |
| `regnety_032` | `vision_backbone` | `timm/regnety_032.ra_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 14.915 | 12.056 | 1.24x | 35.20 | 0.999852 | `True` | `ok` |
| `regnety_032` | `vision_backbone` | `timm/regnety_032.ra_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.710 | 3.710 | 1.00x | 56.00 | 0.999999 | `True` | `ok` |
| `repvit_m1` | `vision_backbone` | `timm/repvit_m1.dist_in1k` | `cpu` | `CPUExecutionProvider` | 22.155 | 22.155 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `repvit_m1` | `vision_backbone` | `timm/repvit_m1.dist_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 5.382 | 4.439 | 1.21x | 42.32 | 0.999972 | `True` | `ok` |
| `repvit_m1` | `vision_backbone` | `timm/repvit_m1.dist_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 8.320 | 5.799 | 1.43x | 35.90 | 0.999877 | `True` | `ok` |
| `repvit_m1` | `vision_backbone` | `timm/repvit_m1.dist_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.791 | 2.791 | 1.00x | 43.79 | 0.999979 | `True` | `ok` |
| `repvit_m2_3` | `vision_backbone` | `timm/repvit_m2_3.dist_450e_in1k` | `cpu` | `CPUExecutionProvider` | 93.325 | 93.325 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `repvit_m2_3` | `vision_backbone` | `timm/repvit_m2_3.dist_450e_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 11.578 | 11.578 | 1.00x | 114.71 | 1.000000 | `True` | `ok` |
| `repvit_m2_3` | `vision_backbone` | `timm/repvit_m2_3.dist_450e_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 26.497 | 26.497 | 1.00x | 113.91 | 1.000000 | `True` | `ok` |
| `repvit_m2_3` | `vision_backbone` | `timm/repvit_m2_3.dist_450e_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 7.068 | 7.068 | 1.00x | 38.86 | 0.999937 | `True` | `ok` |
| `resnet_50` | `vision_backbone` | `microsoft/resnet-50` | `cpu` | `CPUExecutionProvider` | 18.172 | 18.172 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `resnet_50` | `vision_backbone` | `microsoft/resnet-50` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 8.083 | 4.864 | 1.66x | 37.35 | 0.999908 | `True` | `ok` |
| `resnet_50` | `vision_backbone` | `microsoft/resnet-50` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 15.597 | 15.597 | 1.00x | 111.98 | 1.000000 | `True` | `ok` |
| `resnet_50` | `vision_backbone` | `microsoft/resnet-50` | `tpu` | `TPU:0` | 0.807 | 0.807 | 1.00x | 69.28 | 1.000000 | `True` | `ok` |
| `resnet_50` | `vision_backbone` | `microsoft/resnet-50` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.516 | 2.516 | 1.00x | 35.05 | 0.999850 | `True` | `ok` |
| `rtdetr_v2_r18vd` | `object_detection` | `PekingU/rtdetr_v2_r18vd` | `cpu` | `CPUExecutionProvider` | 439.686 | 439.686 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `rtdetr_v2_r18vd` | `object_detection` | `PekingU/rtdetr_v2_r18vd` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 25.269 | 25.269 | 1.00x | 120.03 | 1.000000 | `True` | `ok` |
| `rtdetr_v2_r18vd` | `object_detection` | `PekingU/rtdetr_v2_r18vd` | `trt (FP32)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 18.974 | 18.974 | 1.00x | 119.78 | 1.000000 | `True` | `ok` |
| `sam2_1_hiera_small` | `dense_segmentation` | `facebook/sam2.1-hiera-small` | `cpu` | `CPUExecutionProvider` | 1514.668 | 1514.668 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `sam2_1_hiera_small` | `dense_segmentation` | `facebook/sam2.1-hiera-small` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 196.052 | 101.626 | 1.93x | 48.14 | 0.999992 | `True` | `ok` |
| `sam2_1_hiera_small` | `dense_segmentation` | `facebook/sam2.1-hiera-small` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 459.774 | 459.774 | 1.00x | 107.54 | 1.000000 | `True` | `ok` |
| `sam2_1_hiera_small` | `dense_segmentation` | `facebook/sam2.1-hiera-small` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 39.502 | 39.502 | 1.00x | 42.25 | 0.999970 | `True` | `ok` |
| `sam2_1_hiera_tiny` | `dense_segmentation` | `facebook/sam2.1-hiera-tiny` | `cpu` | `CPUExecutionProvider` | 1201.248 | 1201.248 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `sam2_1_hiera_tiny` | `dense_segmentation` | `facebook/sam2.1-hiera-tiny` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 169.142 | 78.459 | 2.16x | 46.87 | 0.999990 | `True` | `ok` |
| `sam2_1_hiera_tiny` | `dense_segmentation` | `facebook/sam2.1-hiera-tiny` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 373.778 | 373.778 | 1.00x | 103.06 | 1.000000 | `True` | `ok` |
| `sam2_1_hiera_tiny` | `dense_segmentation` | `facebook/sam2.1-hiera-tiny` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 36.718 | 36.718 | 1.00x | 41.04 | 0.999961 | `True` | `ok` |
| `segformer_b0` | `dense_segmentation` | `nvidia/segformer-b0-finetuned-ade-512-512` | `cpu` | `CPUExecutionProvider` | 87.803 | 83.419 | 1.05x | 38.51 | 0.999930 | `True` | `ok` |
| `segformer_b0` | `dense_segmentation` | `nvidia/segformer-b0-finetuned-ade-512-512` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 16.652 | 9.523 | 1.75x | 59.12 | 1.000000 | `True` | `ok` |
| `segformer_b0` | `dense_segmentation` | `nvidia/segformer-b0-finetuned-ade-512-512` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 40.028 | 24.231 | 1.65x | 36.30 | 0.999884 | `True` | `ok` |
| `segformer_b0` | `dense_segmentation` | `nvidia/segformer-b0-finetuned-ade-512-512` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 7.328 | 7.328 | 1.00x | 59.27 | 1.000000 | `True` | `ok` |
| `segformer_b2` | `dense_segmentation` | `nvidia/segformer-b2-finetuned-ade-512-512` | `cpu` | `CPUExecutionProvider` | 380.469 | 312.321 | 1.22x | 38.51 | 0.999956 | `True` | `ok` |
| `segformer_b2` | `dense_segmentation` | `nvidia/segformer-b2-finetuned-ade-512-512` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 69.740 | 28.234 | 2.47x | 66.03 | 1.000000 | `True` | `ok` |
| `segformer_b2` | `dense_segmentation` | `nvidia/segformer-b2-finetuned-ade-512-512` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 200.212 | 200.212 | 1.00x | 125.63 | 1.000000 | `True` | `ok` |
| `segformer_b2` | `dense_segmentation` | `nvidia/segformer-b2-finetuned-ade-512-512` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 15.545 | 15.545 | 1.00x | 55.97 | 0.999999 | `True` | `ok` |
| `siglip2_base_patch16_224` | `edge_vlm` | `google/siglip2-base-patch16-224` | `cpu` | `CPUExecutionProvider` | 114.407 | 106.389 | 1.08x | 44.12 | 0.999981 | `True` | `ok` |
| `siglip2_base_patch16_224` | `edge_vlm` | `google/siglip2-base-patch16-224` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 17.220 | 4.497 | 3.83x | 39.00 | 0.999937 | `True` | `ok` |
| `siglip2_base_patch16_224` | `edge_vlm` | `google/siglip2-base-patch16-224` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 315.988 | 315.988 | 1.00x | 103.39 | 1.000000 | `True` | `ok` |
| `siglip2_base_patch16_224` | `edge_vlm` | `google/siglip2-base-patch16-224` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 5.757 | 5.757 | 1.00x | 36.62 | 0.999891 | `True` | `ok` |
| `smollm2_135m_instruct` | `timeseries_slm` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `cpu` | `CPUExecutionProvider` | 86.831 | 86.831 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `smollm2_135m_instruct` | `timeseries_slm` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 13.357 | 12.437 | 1.07x | 66.39 | 1.000000 | `True` | `ok` |
| `smollm2_135m_instruct` | `timeseries_slm` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 168.217 | 168.217 | 1.00x | 121.69 | 1.000000 | `True` | `ok` |
| `smollm2_135m_instruct` | `timeseries_slm` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `trt (FP32)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 6.383 | 6.383 | 1.00x | 66.33 | 1.000000 | `True` | `ok` |
| `smolvla_base_vision` | `robotics_vla` | `lerobot/smolvla_base` | `cpu` | `CPUExecutionProvider` | 907.422 | 907.422 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `smolvla_base_vision` | `robotics_vla` | `lerobot/smolvla_base` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 84.363 | 30.129 | 2.80x | 45.29 | 0.999985 | `True` | `ok` |
| `smolvla_base_vision` | `robotics_vla` | `lerobot/smolvla_base` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 314.530 | 314.530 | 1.00x | 108.48 | 1.000000 | `True` | `ok` |
| `smolvla_base_vision` | `robotics_vla` | `lerobot/smolvla_base` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 22.363 | 22.363 | 1.00x | 42.40 | 0.999971 | `True` | `ok` |
| `smolvlm2_500m_video_vision` | `edge_vlm` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `cpu` | `CPUExecutionProvider` | 940.724 | 940.724 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `smolvlm2_500m_video_vision` | `edge_vlm` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 88.553 | 31.298 | 2.83x | 44.62 | 0.999983 | `True` | `ok` |
| `smolvlm2_500m_video_vision` | `edge_vlm` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 363.248 | 363.248 | 1.00x | 108.73 | 1.000000 | `True` | `ok` |
| `smolvlm2_500m_video_vision` | `edge_vlm` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 22.722 | 22.722 | 1.00x | 42.59 | 0.999972 | `True` | `ok` |
| `smolvlm_256m_vision` | `edge_vlm` | `HuggingFaceTB/SmolVLM-256M-Instruct` | `cpu` | `CPUExecutionProvider` | 1614.235 | 1614.235 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `smolvlm_256m_vision` | `edge_vlm` | `HuggingFaceTB/SmolVLM-256M-Instruct` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 85.582 | 30.492 | 2.81x | 39.92 | 0.999949 | `True` | `ok` |
| `smolvlm_256m_vision` | `edge_vlm` | `HuggingFaceTB/SmolVLM-256M-Instruct` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 322.600 | 322.600 | 1.00x | 103.87 | 1.000000 | `True` | `ok` |
| `smolvlm_256m_vision` | `edge_vlm` | `HuggingFaceTB/SmolVLM-256M-Instruct` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 22.795 | 22.795 | 1.00x | 38.67 | 0.999933 | `True` | `ok` |
| `sparsedrive_backbone` | `av_backbone` | `hous-lab/sparsedrive-trt-edge` | `cpu` | `CPUExecutionProvider` | 430.370 | 430.370 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `sparsedrive_backbone` | `av_backbone` | `hous-lab/sparsedrive-trt-edge` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 167.687 | 86.406 | 1.94x | 57.72 | 0.999999 | `True` | `ok` |
| `sparsedrive_backbone` | `av_backbone` | `hous-lab/sparsedrive-trt-edge` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 392.453 | 392.453 | 1.00x | 118.95 | 1.000000 | `True` | `ok` |
| `sparsedrive_backbone` | `av_backbone` | `hous-lab/sparsedrive-trt-edge` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 50.353 | 50.353 | 1.00x | 47.85 | 0.999992 | `True` | `ok` |
| `superpoint_dense` | `slam_keypoint` | `magic-leap-community/superpoint` | `cpu` | `CPUExecutionProvider` | 44.666 | 44.666 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `superpoint_dense` | `slam_keypoint` | `magic-leap-community/superpoint` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 15.775 | 8.203 | 1.92x | 48.22 | 0.999992 | `True` | `ok` |
| `superpoint_dense` | `slam_keypoint` | `magic-leap-community/superpoint` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 57.934 | 57.934 | 1.00x | 112.44 | 1.000000 | `True` | `ok` |
| `superpoint_dense` | `slam_keypoint` | `magic-leap-community/superpoint` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 5.608 | 5.608 | 1.00x | 40.25 | 0.999953 | `True` | `ok` |
| `swin_tiny_224` | `vision_backbone` | `microsoft/swin-tiny-patch4-window7-224` | `cpu` | `CPUExecutionProvider` | 52.338 | 52.338 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `swin_tiny_224` | `vision_backbone` | `microsoft/swin-tiny-patch4-window7-224` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 9.336 | 5.502 | 1.70x | 53.55 | 0.999998 | `True` | `ok` |
| `swin_tiny_224` | `vision_backbone` | `microsoft/swin-tiny-patch4-window7-224` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 25.164 | 25.164 | 1.00x | 114.14 | 1.000000 | `True` | `ok` |
| `swin_tiny_224` | `vision_backbone` | `microsoft/swin-tiny-patch4-window7-224` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.903 | 2.903 | 1.00x | 48.27 | 0.999993 | `True` | `ok` |
| `swinv2_tiny_256` | `vision_backbone` | `microsoft/swinv2-tiny-patch4-window16-256` | `cpu` | `CPUExecutionProvider` | 131.564 | 131.564 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `swinv2_tiny_256` | `vision_backbone` | `microsoft/swinv2-tiny-patch4-window16-256` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 12.048 | 8.328 | 1.45x | 51.60 | 0.999997 | `True` | `ok` |
| `swinv2_tiny_256` | `vision_backbone` | `microsoft/swinv2-tiny-patch4-window16-256` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 45.906 | 45.906 | 1.00x | 114.01 | 1.000000 | `True` | `ok` |
| `swinv2_tiny_256` | `vision_backbone` | `microsoft/swinv2-tiny-patch4-window16-256` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.691 | 3.691 | 1.00x | 45.34 | 0.999985 | `True` | `ok` |
| `tiny_vit_5m_224` | `vision_backbone` | `timm/tiny_vit_5m_224.dist_in22k_ft_in1k` | `cpu` | `CPUExecutionProvider` | 51.844 | 51.844 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `tiny_vit_5m_224` | `vision_backbone` | `timm/tiny_vit_5m_224.dist_in22k_ft_in1k` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.498 | 5.056 | 1.29x | 44.29 | 0.999984 | `True` | `ok` |
| `tiny_vit_5m_224` | `vision_backbone` | `timm/tiny_vit_5m_224.dist_in22k_ft_in1k` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 12.670 | 9.735 | 1.30x | 36.93 | 0.999906 | `True` | `ok` |
| `tiny_vit_5m_224` | `vision_backbone` | `timm/tiny_vit_5m_224.dist_in22k_ft_in1k` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.421 | 2.421 | 1.00x | 39.52 | 0.999945 | `True` | `ok` |
| `uniad_stage6` | `av_planning` | `PeterBaker/uniad-trt-model` | `cpu` | `CPUExecutionProvider` | 147.600 | 107.927 | 1.37x | 40.33 | 0.999997 | `True` | `ok` |
| `uniad_stage6` | `av_planning` | `PeterBaker/uniad-trt-model` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 39.854 | 28.419 | 1.40x | 62.48 | 1.000000 | `True` | `ok` |
| `uniad_stage6` | `av_planning` | `PeterBaker/uniad-trt-model` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 128.056 | 128.056 | 1.00x | 127.04 | 1.000000 | `True` | `ok` |
| `uniad_stage6` | `av_planning` | `PeterBaker/uniad-trt-model` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 24.666 | 24.666 | 1.00x | 46.17 | 1.000000 | `True` | `ok` |
| `upernet_convnext_tiny` | `dense_segmentation` | `openmmlab/upernet-convnext-tiny` | `cpu` | `CPUExecutionProvider` | 521.458 | 448.210 | 1.16x | 37.30 | 0.999957 | `True` | `ok` |
| `upernet_convnext_tiny` | `dense_segmentation` | `openmmlab/upernet-convnext-tiny` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 131.593 | 67.506 | 1.95x | 63.48 | 1.000000 | `True` | `ok` |
| `upernet_convnext_tiny` | `dense_segmentation` | `openmmlab/upernet-convnext-tiny` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 434.657 | 434.657 | 1.00x | 119.36 | 1.000000 | `True` | `ok` |
| `upernet_convnext_tiny` | `dense_segmentation` | `openmmlab/upernet-convnext-tiny` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 60.301 | 60.301 | 1.00x | 54.89 | 0.999998 | `True` | `ok` |
| `vit_base_patch16_224` | `vision_backbone` | `google/vit-base-patch16-224` | `cpu` | `CPUExecutionProvider` | 93.464 | 93.464 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `vit_base_patch16_224` | `vision_backbone` | `google/vit-base-patch16-224` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 17.460 | 5.164 | 3.38x | 54.38 | 0.999998 | `True` | `ok` |
| `vit_base_patch16_224` | `vision_backbone` | `google/vit-base-patch16-224` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 83.609 | 83.609 | 1.00x | 112.79 | 1.000000 | `True` | `ok` |
| `vit_base_patch16_224` | `vision_backbone` | `google/vit-base-patch16-224` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 6.343 | 6.343 | 1.00x | 47.83 | 0.999992 | `True` | `ok` |
| `vitpose_base_simple` | `human_pose` | `usyd-community/vitpose-base-simple` | `cpu` | `CPUExecutionProvider` | 109.824 | 109.824 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `vitpose_base_simple` | `human_pose` | `usyd-community/vitpose-base-simple` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 14.208 | 4.511 | 3.15x | 51.62 | 0.999997 | `True` | `ok` |
| `vitpose_base_simple` | `human_pose` | `usyd-community/vitpose-base-simple` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 152.127 | 152.127 | 1.00x | 112.69 | 1.000000 | `True` | `ok` |
| `vitpose_base_simple` | `human_pose` | `usyd-community/vitpose-base-simple` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 4.775 | 4.775 | 1.00x | 42.22 | 0.999970 | `True` | `ok` |
| `vitpose_plus_small` | `human_pose` | `usyd-community/vitpose-plus-small` | `cpu` | `CPUExecutionProvider` | 79.850 | 51.950 | 1.54x | 150.00 | 1.000000 | `True` | `ok` |
| `vitpose_plus_small` | `human_pose` | `usyd-community/vitpose-plus-small` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 11.894 | 5.533 | 2.15x | 54.16 | 0.999998 | `True` | `ok` |
| `vitpose_plus_small` | `human_pose` | `usyd-community/vitpose-plus-small` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 34.812 | 34.812 | 1.00x | 114.59 | 1.000000 | `True` | `ok` |
| `vitpose_plus_small` | `human_pose` | `usyd-community/vitpose-plus-small` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 3.272 | 3.272 | 1.00x | 49.93 | 0.999995 | `True` | `ok` |
| `wav2vec2_base_960h` | `audio_speech` | `facebook/wav2vec2-base-960h` | `cpu` | `CPUExecutionProvider` | 76.501 | 76.501 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `wav2vec2_base_960h` | `audio_speech` | `facebook/wav2vec2-base-960h` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 12.038 | 5.126 | 2.35x | 47.70 | 0.999992 | `True` | `ok` |
| `wav2vec2_base_960h` | `audio_speech` | `facebook/wav2vec2-base-960h` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 48.435 | 32.252 | 1.50x | 35.92 | 0.999879 | `True` | `ok` |
| `wav2vec2_base_960h` | `audio_speech` | `facebook/wav2vec2-base-960h` | `trt (FP32)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 12.394 | 12.394 | 1.00x | 105.51 | 1.000000 | `True` | `ok` |
| `wayformer_perceiver_b16` | `av_prediction` | `GALLERVICH/WayFormer-head` | `cpu` | `CPUExecutionProvider` | 50.678 | 50.678 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `wayformer_perceiver_b16` | `av_prediction` | `GALLERVICH/WayFormer-head` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 6.327 | 3.530 | 1.79x | 65.98 | 1.000000 | `True` | `ok` |
| `wayformer_perceiver_b16` | `av_prediction` | `GALLERVICH/WayFormer-head` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 24.956 | 19.630 | 1.27x | 41.31 | 0.999963 | `True` | `ok` |
| `wayformer_perceiver_b16` | `av_prediction` | `GALLERVICH/WayFormer-head` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 2.914 | 2.914 | 1.00x | 57.25 | 0.999999 | `True` | `ok` |
| `wayformer_perceiver_b64` | `av_prediction` | `GALLERVICH/WayFormer-head` | `cpu` | `CPUExecutionProvider` | 162.370 | 108.687 | 1.49x | 38.70 | 0.999935 | `True` | `ok` |
| `wayformer_perceiver_b64` | `av_prediction` | `GALLERVICH/WayFormer-head` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 24.533 | 13.276 | 1.85x | 66.16 | 1.000000 | `True` | `ok` |
| `wayformer_perceiver_b64` | `av_prediction` | `GALLERVICH/WayFormer-head` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 54.736 | 33.431 | 1.64x | 37.45 | 0.999914 | `True` | `ok` |
| `wayformer_perceiver_b64` | `av_prediction` | `GALLERVICH/WayFormer-head` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 8.289 | 8.289 | 1.00x | 57.34 | 0.999999 | `True` | `ok` |
| `whisper_small_encoder` | `audio_speech` | `openai/whisper-small` | `cpu` | `CPUExecutionProvider` | 1064.756 | 1064.756 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `whisper_small_encoder` | `audio_speech` | `openai/whisper-small` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 130.539 | 43.779 | 2.98x | 51.13 | 0.999996 | `True` | `ok` |
| `whisper_small_encoder` | `audio_speech` | `openai/whisper-small` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 366.662 | 366.662 | 1.00x | 109.72 | 1.000000 | `True` | `ok` |
| `whisper_small_encoder` | `audio_speech` | `openai/whisper-small` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 25.155 | 25.155 | 1.00x | 43.63 | 0.999978 | `True` | `ok` |
| `whisper_tiny_encoder` | `audio_speech` | `openai/whisper-tiny` | `cpu` | `CPUExecutionProvider` | 104.424 | 104.424 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `whisper_tiny_encoder` | `audio_speech` | `openai/whisper-tiny` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 19.145 | 7.094 | 2.70x | 57.09 | 0.999999 | `True` | `ok` |
| `whisper_tiny_encoder` | `audio_speech` | `openai/whisper-tiny` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 47.910 | 47.910 | 1.00x | 114.87 | 1.000000 | `True` | `ok` |
| `whisper_tiny_encoder` | `audio_speech` | `openai/whisper-tiny` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 5.051 | 5.004 | 1.01x | 47.60 | 0.999991 | `True` | `ok` |
| `yolos_tiny` | `object_detection` | `hustvl/yolos-tiny` | `cpu` | `CPUExecutionProvider` | 107.644 | 107.644 | 1.00x | 150.00 | 1.000000 | `True` | `ok` |
| `yolos_tiny` | `object_detection` | `hustvl/yolos-tiny` | `cuda` | `CUDAExecutionProvider`, `CPUExecutionProvider` | 15.282 | 7.990 | 1.91x | 49.36 | 0.999994 | `True` | `ok` |
| `yolos_tiny` | `object_detection` | `hustvl/yolos-tiny` | `openvino` | `OpenVINOExecutionProvider`, `CPUExecutionProvider` | 38.998 | 38.998 | 1.00x | 106.87 | 1.000000 | `True` | `ok` |
| `yolos_tiny` | `object_detection` | `hustvl/yolos-tiny` | `trt (FP16)` | `TensorrtExecutionProvider`, `CPUExecutionProvider` | 5.279 | 5.279 | 1.00x | 44.56 | 0.999983 | `True` | `ok` |

<!-- RELEASE_REGISTRY_END -->

---

## 11. How to Add a Model

Every PR adding or updating a row in this registry must record **real hardware measurements**:

1. **Model / Module**, **Domain**, and exact **Source / Weights** (Hugging Face repo ID, checkpoint filename, or GitHub commit).
2. **Input shape / node count** and **ChoiceSite count**.
3. **Baseline → Resolved `p50` ms** and **Speedup** on the named hardware target.
4. **Executed numerical parity:** `SQNR dB`, `Cosine`, and `Finite`.
5. **Notes / PR reference** (or exact blocker if status is `export_fail` / `oom` / `custom_op`).
