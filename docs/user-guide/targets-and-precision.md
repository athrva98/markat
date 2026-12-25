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
| `TargetBackendProfile.openvino_cpu()` | `CPUExecutionProvider` | Dynamic + static | No (static prior only) | 8-element tile alignment, `INT8_DYNAMIC` admitted |

For live GPU/TPU tuning, `.ponnx` + `resolve_ponnx()` measures candidate graphs directly on the attached runtime rather than relying on analytical profile estimates.

## Capability Matrix

Export gating runs before `torch.onnx.export` and again on the produced ONNX graph before serialization:

| Profile | `conv_dtypes` | `matmul_dtypes` | `quant_format` | `int8_kernels` |
|---|---|---|---|---|
| `tensorrt_orin()` / `tensorrt_thor()` | `FP32`, `FP16` | `FP32`, `FP16`, `BF16` | `qdq` | `True` |
| `qnn_htp()` | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `True` |
| `openvino_cpu()` | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `True` |
| `resolve_profile(None)` | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `False` |

- **ONNX `Conv` never carries `BF16`:** The ONNX schema admits only `float16`, `float`, and `double`, so BF16 `Conv`/`ConvTranspose` weights are rejected for every profile.
- **`BF16` Linear/MatMul is gated per provider:** Accepted only on profiles that declare `torch.bfloat16` in `matmul_dtypes`.

## Precision Schemes

In the `.ponnx` ChoiceGraph path, `export_ponnx(..., enable_precision_choices=True, precision_choices=...)` emits zero-duplication candidates for `fp16`, `bf16`, and weight-only `int8_qdq`, gated by `check_output_finite=True` (and optional `min_sqnr_db` / `min_cosine`) in `resolve_ponnx()`.

For static calibration-driven quantization (`QuantScheme`), `markat.simplify` also supports `FP32`, `FP16`, `BF16`, `FP8_E4M3_QDQ`, `INT8_STATIC_QDQ`, `INT8_DYNAMIC`, `INT8_WEIGHT_ONLY`, and `INT4_GROUPWISE`. Safety-critical module name patterns (`action_head`, `pose_head`, `steer`, `bbox_head`, `depth_head`) stay in floating point by default.
