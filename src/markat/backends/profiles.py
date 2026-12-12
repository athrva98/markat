# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Target backend profiles governing QDQ schemas, tile alignment, FMHA guards, and EP legality."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import torch

from markat.config import HardwareProfile, QuantScheme


class QDQDialect(str, Enum):
    """ONNX QuantizeLinear / DequantizeLinear schema expected by downstream EPs."""

    ORT_DYNAMIC_AND_STATIC = "ort_dynamic_and_static"
    TRT_STATIC_SYMMETRIC_INT8 = "trt_static_symmetric_int8"
    TRT_FP8_AND_INT8 = "trt_fp8_and_int8"
    QNN_STATIC_ASYMMETRIC = "qnn_static_asymmetric"


# Core ONNX ops universally accelerated on GPU/NPU Execution Providers without CPU fallback.
# ``If`` is deliberately absent: QNN HTP does not support ONNX ``If`` and a
# shared default would let a conditional graph pass the strict single-partition
# audit while silently falling back to the CPU.
_STANDARD_ACCELERATOR_ONNX_OPS: frozenset[str] = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Neg",
        "Sqrt",
        "Pow",
        "Exp",
        "Log",
        "Erf",
        "Sin",
        "Cos",
        "Abs",
        "Clip",
        "Relu",
        "Sigmoid",
        "Tanh",
        "Gelu",
        "LeakyRelu",
        "Softmax",
        "MatMul",
        "Gemm",
        "Conv",
        "ConvTranspose",
        "BatchNormalization",
        "LayerNormalization",
        "SimplifiedLayerNormalization",
        "InstanceNormalization",
        "GroupNormalization",
        "ReduceMean",
        "ReduceSum",
        "ReduceMax",
        "Reshape",
        "Transpose",
        "Flatten",
        "Squeeze",
        "Unsqueeze",
        "Concat",
        "Split",
        "Slice",
        "Gather",
        "Expand",
        "Pad",
        "Cast",
        "Constant",
        "ConstantOfShape",
        "Shape",
        "Where",
        "Equal",
        "Greater",
        "Less",
        "MaxPool",
        "AveragePool",
        "GlobalAveragePool",
        "Resize",
        "QuantizeLinear",
        "DequantizeLinear",
        "Attention",
        "Identity",
    }
)

# TensorRT and OpenVINO admit ONNX ``If``; QNN HTP keeps the base set above.
_STANDARD_ACCELERATOR_ONNX_OPS_WITH_IF: frozenset[str] = (
    _STANDARD_ACCELERATOR_ONNX_OPS | {"If"}
)

# Strict NVDLA (Orin Deep Learning Accelerator) legal vision-stem subset
_NVDLA_LEGAL_ONNX_OPS: frozenset[str] = frozenset(
    {
        "Conv",
        "ConvTranspose",
        "BatchNormalization",
        "Relu",
        "Sigmoid",
        "Tanh",
        "LeakyRelu",
        "Add",
        "Mul",
        "Sub",
        "Div",
        "Clip",
        "MaxPool",
        "AveragePool",
        "GlobalAveragePool",
        "Concat",
        "Split",
        "Reshape",
        "Transpose",
        "Flatten",
        "Pad",
        "QuantizeLinear",
        "DequantizeLinear",
        "Constant",
    }
)


@dataclass
class TargetBackendProfile:
    """Backend-specific compilation rules ensuring ONNX/EP lowering stays optimal and single-partition."""

    name: str
    ep_name: str
    qdq_dialect: QDQDialect
    tile_alignment: int = 1
    fmha_min_block_sparsity: float = 0.25
    allow_dynamic_quant: bool = True
    prefer_custom_sparse_plugin: bool = False
    enable_nvdla_stem_checks: bool = False
    #: Expand bounded static ``scan`` regions instead of emitting ONNX ``Scan``.
    #: Required by execution providers that forbid ``Loop``/``Scan``.
    unroll_fixed_scan: bool = False
    opset_version: int = 19
    hardware: HardwareProfile = field(default_factory=HardwareProfile)
    allowed_schemes: list[QuantScheme] = field(
        default_factory=lambda: [
            QuantScheme.FP32,
            QuantScheme.BF16,
            QuantScheme.INT8_STATIC_QDQ,
            QuantScheme.INT8_DYNAMIC,
            QuantScheme.INT8_WEIGHT_ONLY,
            QuantScheme.INT4_GROUPWISE,
        ]
    )
    supported_onnx_ops: frozenset[str] = _STANDARD_ACCELERATOR_ONNX_OPS
    nvdla_legal_ops: frozenset[str] = _NVDLA_LEGAL_ONNX_OPS
    #: ONNX element types the execution provider implements for ``Conv`` /
    #: ``ConvTranspose`` compute. ONNX itself admits only float16/float/double,
    #: so bfloat16 can never appear here.
    conv_dtypes: frozenset[torch.dtype] = frozenset({torch.float32})
    #: ONNX element types the execution provider implements for ``MatMul`` /
    #: ``Gemm`` compute. bfloat16 is listed only where the EP has a BF16 GEMM
    #: kernel; a bfloat16 Linear is refused everywhere else.
    matmul_dtypes: frozenset[torch.dtype] = frozenset({torch.float32})
    #: Quantized graph representation the provider consumes: explicit QDQ
    #: pairs, QOperator kernels (``QLinearConv``/``QGemm``), or both.
    quant_format: Literal["qdq", "qoperator", "both"] = "qdq"
    #: Whether the provider documents INT8 Conv/MatMul kernels. Exports stay in
    #: QDQ form regardless; the fusion audit reports whether they lowered.
    int8_kernels: bool = False

    @classmethod
    def tensorrt_orin(cls, enable_nvdla_stems: bool = False) -> TargetBackendProfile:
        """NVIDIA Jetson AGX Orin / DRIVE Orin (SM87 Ampere + optional 2x NVDLA)."""
        return cls(
            name="tensorrt_orin_sm87",
            ep_name="TensorrtExecutionProvider",
            qdq_dialect=QDQDialect.TRT_STATIC_SYMMETRIC_INT8,
            tile_alignment=32,
            # TensorRT fuses dense/causal FMHA in SRAM; only decompose if >=65% block sparse!
            fmha_min_block_sparsity=0.65,
            allow_dynamic_quant=False,
            prefer_custom_sparse_plugin=True,
            enable_nvdla_stem_checks=enable_nvdla_stems,
            unroll_fixed_scan=True,
            opset_version=19,
            supported_onnx_ops=_STANDARD_ACCELERATOR_ONNX_OPS_WITH_IF,
            hardware=HardwareProfile(
                name="nvidia_orin_sm87",
                peak_tflops_fp32=10.6,
                memory_bandwidth_gbps=204.8,
                kernel_launch_overhead_us=3.0,
            ),
            allowed_schemes=[
                QuantScheme.FP32,
                QuantScheme.FP16,
                QuantScheme.INT8_STATIC_QDQ,
            ],
            # Ampere SM87: FP16 and BF16 Tensor Core GEMM, FP16/FP32 Conv
            # (ONNX Conv forbids bfloat16). TensorRT imports QDQ only; it does
            # not accept ONNX QLinearConv/QLinearMatMul QOperator nodes.
            conv_dtypes=frozenset({torch.float32, torch.float16}),
            matmul_dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
            quant_format="qdq",
            int8_kernels=True,
        )

    @classmethod
    def tensorrt_thor(cls) -> TargetBackendProfile:
        """NVIDIA Jetson Thor / DRIVE Thor (SM100 Blackwell with native FP8 & INT8 TensorCores)."""
        return cls(
            name="tensorrt_thor_sm100",
            ep_name="TensorrtExecutionProvider",
            qdq_dialect=QDQDialect.TRT_FP8_AND_INT8,
            tile_alignment=64,
            fmha_min_block_sparsity=0.65,
            allow_dynamic_quant=False,
            prefer_custom_sparse_plugin=True,
            unroll_fixed_scan=True,
            opset_version=19,
            supported_onnx_ops=_STANDARD_ACCELERATOR_ONNX_OPS_WITH_IF,
            hardware=HardwareProfile(
                name="nvidia_thor_sm100",
                peak_tflops_fp32=45.0,
                memory_bandwidth_gbps=512.0,
                kernel_launch_overhead_us=2.5,
            ),
            allowed_schemes=[
                QuantScheme.FP32,
                QuantScheme.FP16,
                QuantScheme.BF16,
                QuantScheme.FP8_E4M3_QDQ,
                QuantScheme.INT8_STATIC_QDQ,
            ],
            # Blackwell SM100: FP16 and BF16 Tensor Core GEMM, FP16/FP32 Conv
            # (ONNX Conv forbids bfloat16). FP16 is admitted as a scheme
            # alongside BF16: it is the only reduced-precision scheme with an
            # end-to-end ORT-Python/CPU-EP path, so the planner can select
            # FP16 linears where BF16 cannot be verified on that stack.
            conv_dtypes=frozenset({torch.float32, torch.float16}),
            matmul_dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
            quant_format="qdq",
            int8_kernels=True,
        )

    @classmethod
    def qnn_htp(cls) -> TargetBackendProfile:
        """Qualcomm Hexagon Tensor Processor (Snapdragon Ride / Robotics RB5/RB6 via QNN EP)."""
        return cls(
            name="qualcomm_qnn_htp",
            ep_name="QnnExecutionProvider",
            qdq_dialect=QDQDialect.QNN_STATIC_ASYMMETRIC,
            tile_alignment=32,
            fmha_min_block_sparsity=0.50,
            # DynamicQuantizeLinear forces catastrophic CPU fallback on Hexagon HTP!
            allow_dynamic_quant=False,
            prefer_custom_sparse_plugin=False,
            unroll_fixed_scan=True,
            opset_version=19,
            hardware=HardwareProfile(
                name="qualcomm_htp",
                peak_tflops_fp32=6.0,
                memory_bandwidth_gbps=136.0,
                kernel_launch_overhead_us=2.0,
            ),
            allowed_schemes=[
                QuantScheme.FP32,
                QuantScheme.FP16,
                QuantScheme.INT8_STATIC_QDQ,
            ],
            # Hexagon HTP: FP16/FP32 float ops, no BF16; INT8 via QDQ lowering.
            conv_dtypes=frozenset({torch.float32, torch.float16}),
            matmul_dtypes=frozenset({torch.float32, torch.float16}),
            quant_format="qdq",
            int8_kernels=True,
        )

    @classmethod
    def openvino_cpu(cls) -> TargetBackendProfile:
        """x86 AVX-512 / AMX or ARM Neoverse robotics IPC via OpenVINO / ORT CPU EP."""
        return cls(
            name="openvino_or_ort_cpu",
            ep_name="CPUExecutionProvider",
            qdq_dialect=QDQDialect.ORT_DYNAMIC_AND_STATIC,
            tile_alignment=8,
            fmha_min_block_sparsity=0.25,
            allow_dynamic_quant=True,
            prefer_custom_sparse_plugin=False,
            opset_version=19,
            supported_onnx_ops=_STANDARD_ACCELERATOR_ONNX_OPS_WITH_IF,
            hardware=HardwareProfile.cpu_avx512(),
            allowed_schemes=[
                QuantScheme.FP32,
                QuantScheme.FP16,
                QuantScheme.INT8_STATIC_QDQ,
                QuantScheme.INT8_DYNAMIC,
            ],
            # OpenVINO / ORT CPU over plain AVX-512: FP32/FP16 GEMM and Conv.
            # BF16 GEMM needs AVX512_BF16/AMX, which this base CPU EP does not
            # declare (ORT CPU rejects a BF16 Gemm as NOT_IMPLEMENTED), so BF16
            # is deliberately absent. A future ``openvino_amx``/BF16 profile can
            # add it once it also declares the matching ISA.
            conv_dtypes=frozenset({torch.float32, torch.float16}),
            matmul_dtypes=frozenset({torch.float32, torch.float16}),
            quant_format="qdq",
            int8_kernels=True,
        )


#: Capability descriptor used whenever ``target_backend`` is ``None``.
#:
#: ``None`` means "generic ONNX Runtime CPU", not "anything goes": ORT CPU
#: implements FP32 and FP16 ``Conv``/``Gemm``/``MatMul``, has no BF16 ``Gemm``
#: kernel, and consumes QDQ graphs. INT8 fusion is host-ISA dependent
#: (VNNI/AMX), so it is not assumed: the fusion audit reports the real result
#: and ``require_fused_int8`` warns instead of enforcing fusion unless an EP
#: declares the kernels.
_GENERIC_ORT_CPU_PROFILE = TargetBackendProfile(
    name="generic_ort_cpu",
    ep_name="CPUExecutionProvider",
    qdq_dialect=QDQDialect.ORT_DYNAMIC_AND_STATIC,
    opset_version=19,
    supported_onnx_ops=_STANDARD_ACCELERATOR_ONNX_OPS_WITH_IF,
    conv_dtypes=frozenset({torch.float32, torch.float16}),
    matmul_dtypes=frozenset({torch.float32, torch.float16}),
    quant_format="qdq",
    int8_kernels=False,
    # INT4_GROUPWISE is declared (MKT-234): it is weight-only, dequantizes to
    # a plain FP32 Gemm over uint8 packed initializers, and the export dtype
    # gate already permits it on this QDQ-format profile. It stays an
    # explicit opt-in in QuantizationConfig's defaults only because its ONNX
    # lowering is defective today (MKT-235); declaring it here is what lets
    # SimplificationConfig's profile intersection honour an explicit INT4
    # request instead of silently pruning every INT4 candidate.
    allowed_schemes=[
        QuantScheme.FP32,
        QuantScheme.FP16,
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.INT8_DYNAMIC,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.INT4_GROUPWISE,
    ],
)


def resolve_profile(
    target_backend: TargetBackendProfile | None,
) -> TargetBackendProfile:
    """Return the declared profile, or the explicit generic ORT CPU descriptor.

    Every legality gate goes through this helper so ``target_backend=None`` is
    one code path with an explicit capability set instead of "no constraints".
    The generic descriptor is copied so a caller cannot mutate the shared
    module-level singleton.
    """
    if target_backend is None:
        # Deep copy (not just a shallow copy) so a caller mutating the mutable
        # ``allowed_schemes`` list cannot corrupt the shared singleton either.
        return copy.deepcopy(_GENERIC_ORT_CPU_PROFILE)
    return target_backend
