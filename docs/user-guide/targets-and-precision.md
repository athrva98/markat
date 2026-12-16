# Targets and Precision

Hardware targets are explicit compiler inputs via `TargetBackendProfile`. Leaving `target_backend=None` resolves through `resolve_profile(None)` to an explicit generic ONNX Runtime CPU profile.

## Target Backend Profiles

| Profile | Execution Provider | QDQ Dialect | Key Constraints |
|---|---|---|---|
| `TargetBackendProfile.tensorrt_orin()` | `TensorrtExecutionProvider` | Symmetric INT8 | 32-element tile alignment, FMHA sparse break-even 65%, no dynamic quant, ONNX `If` admitted, bounded static `scan` unrolled |
| `TargetBackendProfile.tensorrt_thor()` | `TensorrtExecutionProvider` | INT8 + FP8 | 64-element tile alignment, `FP8_E4M3_QDQ` & `BF16` matmul admitted, no dynamic quant, bounded static `scan` unrolled |
| `TargetBackendProfile.qnn_htp()` | `QnnExecutionProvider` | Asymmetric UINT8 | 32-element tile alignment, static QDQ only, ONNX `If` not admitted, bounded static `scan` unrolled |
| `TargetBackendProfile.openvino_cpu()` | `CPUExecutionProvider` | Dynamic + static | 8-element tile alignment, `INT8_DYNAMIC` admitted, ONNX `If` & `Scan` preserved, `FP32`/`FP16` compute |
| `resolve_profile(None)` | `CPUExecutionProvider` | Dynamic + static | `FP32`/`FP16` compute, portable QDQ export with host-ISA fusion audit (`int8_kernels=False`) |

## Capability Matrix

Export gating runs before `torch.onnx.export` and again on the produced ONNX graph before serialization:

| Profile | `conv_dtypes` | `matmul_dtypes` | `quant_format` | `int8_kernels` |
|---|---|---|---|---|
| `tensorrt_orin()` / `tensorrt_thor()` | `FP32`, `FP16` | `FP32`, `FP16`, `BF16` | `qdq` | `True` |
| `qnn_htp()` | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `True` |
| `openvino_cpu()` | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `True` |
| `resolve_profile(None)` | `FP32`, `FP16` | `FP32`, `FP16` | `qdq` | `False` |

- **ONNX `Conv` never carries `BF16`:** The ONNX schema admits only `float16`, `float`, and `double`, so BF16 `Conv`/`ConvTranspose` weights are rejected for every profile.
- **`BF16` Linear/MatMul is gated per provider:** Accepted only on profiles that declare `torch.bfloat16` in `matmul_dtypes` (`tensorrt_orin()`, `tensorrt_thor()`).
- **Per-consumer Q/DQ:** Shared quantized activations emit one Q/DQ pair per consumer edge so runtimes can fuse each op into `QLinearConv`/`QLinearMatMul`/`QGemm`.

## Precision Schemes (`QuantScheme`)

| Scheme | Weights | Activations | Notes |
|---|---|---|---|
| `QuantScheme.FP32` | 4 B | 4 B | Reference floating-point path |
| `QuantScheme.FP16` / `BF16` | 2 B | Boundary dtype | Half-precision compute modules |
| `QuantScheme.FP8_E4M3_QDQ` | 1 B | 1 B | Calibrated E4M3 weights and activations |
| `QuantScheme.INT8_STATIC_QDQ` | 1 B | 1 B | Per-channel weight scales (AVX2 `vpmaddubsw`-safe), calibrated activation & output Q/DQ |
| `QuantScheme.INT8_DYNAMIC` | 1 B | Per-token dynamic | Rejected when activation outliers degrade dynamic SQNR |
| `QuantScheme.INT8_WEIGHT_ONLY` | 1 B | FP | Per-channel weight-only compression |
| `QuantScheme.INT4_GROUPWISE` | 0.5 B | FP | Group-wise nibble-packed weights |

Safety-critical module name patterns (such as `action_head`, `pose_head`, `steer`, `bbox_head`, and `depth_head`) are restricted to floating-point precision by default.
