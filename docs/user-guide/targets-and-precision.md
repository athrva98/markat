# Targets and Precision

Hardware targets are explicit compiler inputs via `TargetBackendProfile`. Leaving `target_backend=None` resolves through `resolve_profile(None)` to generic ONNX Runtime CPU.

> **Verification status:** Markat's **measured** target results (Tesla T4, NVIDIA L4, Google TPU `v5e1`, OpenVINO EP CPU, and ORT MLAS CPU) are tracked in the Model Registry. Profiles for **Qualcomm QNN HTP**, **Jetson Orin (`SM87`)**, and **Jetson Thor (`SM100`)** are **static configuration priors** — they have **not** yet been benchmarked on physical hardware.

## Declarative YAML Capability Descriptors & Live EP Micro-Probe

Built-in target legality and candidate-menu descriptors live under `src/markat/backends/targets/*.yaml` (`mlas_cpu`, `openvino_cpu`, `cuda_gpu`, `tensorrt_gpu`, `tpu_xla`, `qnn_htp`). They declare **legality and candidate menus only** (no latency priors) — runtime speed decisions stay with live measurement in `resolve_ponnx()`:

```python
from markat.backends import TargetBackendProfile, probe_ep_capabilities

profile = TargetBackendProfile.from_yaml("openvino_cpu")  # or TargetBackendProfile.mlas_cpu()
probe = probe_ep_capabilities("CPUExecutionProvider")
print(profile.ponnx_precision_candidates, probe.supported_precision_candidates)
```

`probe_ep_capabilities()` executes cached 1-op ONNX micro-probes (`ir_version=10`, opset 17) checking `fp16`, `bf16`, `int8_dynamic` (`DynamicQuantizeLinear + MatMulInteger`), and `int8_static_qdq` (`QuantizeLinear + DequantizeLinear + MatMul`) directly on the attached execution provider.

## Target Backend Profiles

| Profile | Execution Provider | QDQ Dialect | Measured on Real Hardware? | Key Config Priors |
|---|---|---|---|---|
| `resolve_profile(None)` | `CPUExecutionProvider` | Dynamic + static | Yes (ORT CPU) | `FP32`/`FP16` compute, portable QDQ export |
| `TargetBackendProfile.tensorrt_orin()` | `TensorrtExecutionProvider` | Symmetric INT8 | No (static prior only) | 32-element tile alignment, FMHA sparse break-even 65%, bounded static `scan` unrolled |
| `TargetBackendProfile.tensorrt_thor()` | `TensorrtExecutionProvider` | INT8 + FP8 | No (static prior only) | 64-element tile alignment, `FP8_E4M3_QDQ` & `BF16` matmul admitted |
| `TargetBackendProfile.qnn_htp()` | `QnnExecutionProvider` | Asymmetric UINT8 | No (static prior only) | 32-element tile alignment, static QDQ only, ONNX `If` not admitted |
| `TargetBackendProfile.mlas_cpu()` | `CPUExecutionProvider` | Dynamic + static | Yes (ORT MLAS CPU) | `ponnx_precision_candidates: [int8_dynamic]`, `symmetric_weight_asymmetric_act` |
| `TargetBackendProfile.openvino_ep_cpu()` | `OpenVINOExecutionProvider` | Dynamic + static | Yes (OpenVINO EP CPU) | `ponnx_precision_candidates: [int8_static_qdq, int8_dynamic]`, `symmetric_weight_asymmetric_act` |
| `TargetBackendProfile.openvino_cpu()` | `CPUExecutionProvider` | Dynamic + static | No (legacy alias prior) | 8-element tile alignment, `INT8_DYNAMIC` admitted |

For live GPU/TPU tuning, `.ponnx` + `resolve_ponnx()` measures candidate graphs directly on the attached runtime rather than relying on analytical profile estimates.

## Capability Matrix

Export gating runs before `torch.onnx.export` and again on the produced ONNX graph before serialization:

| Profile | `conv_dtypes` | `matmul_dtypes` | `quant_format` | `int8_kernels` | `ponnx_precision_candidates` |
|---|---|---|---|---|---|
| `tensorrt_gpu` (`tensorrt_gpu.yaml`) | `FP32`, `FP16` | `FP32`, `FP16`, `BF16` | `qdq` | `True` | `fp16`, `int8_static_qdq` |
| `cuda_gpu` (`cuda_gpu.yaml`) | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `True` | `fp16` |
| `tensorrt_orin()` / `tensorrt_thor()` | `FP32`, `FP16` | `FP32`, `FP16`, `BF16` | `qdq` | `True` | `fp16` |
| `qnn_htp()` | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `True` | `fp16` |
| `TargetBackendProfile.mlas_cpu()` (`mlas_cpu.yaml`) | `FP32` | `FP32` | `qdq` | `True` | `int8_dynamic` |
| `openvino_cpu()` | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `True` | `fp16` |
| `resolve_profile(None)` (generic ORT CPU) | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `False` | `fp16` |

- **`resolve_profile(None)` vs `TargetBackendProfile.mlas_cpu()`:** Leaving `target_backend=None` resolves to the built-in generic ORT CPU singleton (`generic_ort_cpu`: `conv_dtypes`/`matmul_dtypes` allow `FP32` and `FP16`, `int8_kernels=False`, `ponnx_precision_candidates=("fp16",)`). By contrast, `TargetBackendProfile.mlas_cpu()` loads `targets/mlas_cpu.yaml` (`conv_dtypes`/`matmul_dtypes` restricted to `FP32`, `int8_kernels=True`, `ponnx_precision_candidates=("int8_dynamic",)`, `qdq_symmetry="symmetric_weight_asymmetric_act"`).

- **ONNX `Conv` never carries `BF16`:** The ONNX schema admits only `float16`, `float`, and `double`, so BF16 `Conv`/`ConvTranspose` weights are rejected for every profile.
- **`BF16` Linear/MatMul is gated per provider:** Accepted only on profiles that declare `torch.bfloat16` in `matmul_dtypes`.

## Precision Schemes

In the `.ponnx` ChoiceGraph path, `export_ponnx(..., enable_precision_choices=True, precision_choices=..., calibration_data=..., probe_ep=...)` reads `target_profile.ponnx_precision_candidates` (no hardcoded backend branches) and emits zero-duplication candidates for:

- **`fp16` / `bf16`:** Whole-site reduced floating-point precision via lazy `w_cast_fp16` / `w_cast_bf16` recipes.
- **`int8_qdq`:** Weight-only per-channel INT8 QDQ (`w_quant_int8` / `w_quant_int8_scale`).
- **`int8_dynamic`:** CPU-native `DynamicQuantizeLinear + MatMulInteger` lowering for 2D FP32 `MatMul` (including 3D+ Transformer `Transpose(w, [1, 0]) -> MatMul` via lazy `w_transpose` recipes) and `Gemm` (`alpha=1, beta=1, transA=0`), targeting ORT MLAS. Uses `qdq_safe=True` so adjacent weight pairs satisfy `|w_q[2k]| + |w_q[2k+1]| <= 128`, keeping non-VNNI x86 AVX2 `vpmaddubsw` accumulation saturation-free.
- **`int8_static_qdq`:** Calibrated activation `QuantizeLinear`/`DequantizeLinear` (measuring both outer FX site inputs and internal ONNX tensors via `calibration_data`) plus per-channel symmetric `int8` weight `DequantizeLinear`, targeting OpenVINO LPT / TensorRT / QNN. Supports `symmetric_per_channel` (`int8` activation zero-point `0`), `symmetric_weight_asymmetric_act`, and `asymmetric_static` (`uint8` activation zero-point anchored so `0.0` stays inside `[lo, hi]`). Depthwise `Conv` layers (`group > 1`) stay in FP32 to avoid per-tensor activation collapse across high-variance residual channels.

All precision candidates remain gated by `check_output_finite=True` (and optional `min_sqnr_db` / `min_cosine`) in `resolve_ponnx()`. When `probe_ep=True`, `export_ponnx()` intersects the profile's candidate menu with `probe_ep_capabilities(profile.ep_name).supported_precision_candidates`.

For static calibration-driven quantization (`QuantScheme`), `markat.simplify` also supports `FP32`, `FP16`, `BF16`, `FP8_E4M3_QDQ`, `INT8_STATIC_QDQ`, `INT8_DYNAMIC`, `INT8_WEIGHT_ONLY`, and `INT4_GROUPWISE`. Safety-critical module name patterns (`action_head`, `pose_head`, `steer`, `bbox_head`, `depth_head`) stay in floating point by default.
