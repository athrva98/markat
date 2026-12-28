# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Target backend profiles governing QDQ schemas, tile alignment, FMHA guards, and EP legality."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Any, Literal

import torch
import yaml

from markat.config import HardwareProfile, QuantScheme

_TARGETS_DIR: Path = Path(__file__).resolve().parent / "targets"
_ALLOWED_DTYPE_NAMES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_VALID_PONNX_PRECISIONS: frozenset[str] = frozenset(
    {"fp16", "bf16", "int8_qdq", "int8_dynamic", "int8_static_qdq"}
)
_VALID_QDQ_SYMMETRIES: frozenset[str] = frozenset(
    {"symmetric_per_channel", "symmetric_weight_asymmetric_act", "asymmetric_static"}
)
_VALID_YAML_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "ep_name",
        "qdq_dialect",
        "tile_alignment",
        "fmha_min_block_sparsity",
        "allow_dynamic_quant",
        "prefer_custom_sparse_plugin",
        "unroll_fixed_scan",
        "opset_version",
        "quant_format",
        "qdq_symmetry",
        "int8_kernels",
        "conv_dtypes",
        "matmul_dtypes",
        "supports_fp64_trig",
        "ponnx_precision_candidates",
        "allowed_schemes",
        "hardware",
        "epilogue_producers",
        "epilogue_consumers",
        "epilogue_rebate_copies",
        "reformat_producers",
        "reformat_consumers",
        "reformat_edge_copies",
        "enable_nvdla_stem_checks",
        "max_peak_memory_bytes",
    }
)
_REQUIRED_YAML_KEYS: frozenset[str] = frozenset({"name", "ep_name", "qdq_dialect"})
_VALID_HARDWARE_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "peak_tflops_fp32",
        "memory_bandwidth_gbps",
        "kernel_launch_overhead_us",
    }
)


class QDQDialect(str, Enum):
    """ONNX QuantizeLinear / DequantizeLinear schema expected by downstream EPs."""

    #: Active: ORT CPU/CUDA/OpenVINO/TPU profiles supporting standard QDQ schemas.
    ORT_DYNAMIC_AND_STATIC = "ort_dynamic_and_static"
    #: Active: TensorRT GPU/Orin profiles requiring static symmetric INT8 QDQ.
    TRT_STATIC_SYMMETRIC_INT8 = "trt_static_symmetric_int8"
    #: Active: TensorRT Thor (SM100 Blackwell) profile supporting FP8 E4M3 and INT8 QDQ.
    TRT_FP8_AND_INT8 = "trt_fp8_and_int8"
    #: Active: Qualcomm QNN HTP profile requiring static asymmetric QDQ.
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

# E-graph epilogue-fusion declarations (MKT-1382). Op names are the e-graph
# canonical spellings (``matmul``/``conv2d`` producers; ``add``/``sub`` and
# activation consumers), not ONNX names. A producer/consumer pair is priced
# as fused only when every candidate of the producer class is a declared
# producer and the class has exactly one consumer owner class, so the
# rebate is exact for every selection the extractor can make (see
# ``pass_runner._make_enode_cost_fn``).
_EPILOGUE_PRODUCER_OPS: frozenset[str] = frozenset({"matmul", "conv2d"})
_EPILOGUE_CONSUMER_OPS: frozenset[str] = frozenset(
    {"add", "sub", "relu", "gelu", "silu", "sigmoid"}
)
#: Layout-materialiser e-nodes whose output a contraction must re-read in a
#: different layout (MKT-1382 reformat edges).
_REFORMAT_PRODUCER_OPS: frozenset[str] = frozenset(
    {"layout", "permute", "transpose", "contiguous", "clone"}
)
_REFORMAT_CONSUMER_OPS: frozenset[str] = frozenset({"matmul", "conv2d", "sdpa"})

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
    #: Whether the execution provider executes ``Cos``/``Sin`` in ``float64``.
    #: OpenVINO EP CPU rejects opset-7 ``Cos`` over ``DOUBLE`` inputs (e.g.
    #: sinusoidal positional embeddings in RT-DETR v2 / D-FINE); setting this
    #: to ``False`` gates the float32 downcast in ``export_ponnx()``.
    supports_fp64_trig: bool = True
    #: Quantized graph representation the provider consumes: explicit QDQ
    #: pairs, QOperator kernels (``QLinearConv``/``QGemm``), or both.
    quant_format: Literal["qdq", "qoperator", "both"] = "qdq"
    #: Whether the provider documents INT8 Conv/MatMul kernels. Exports stay in
    #: QDQ form regardless; the fusion audit reports whether they lowered.
    int8_kernels: bool = False
    #: E-graph producer ops (``matmul``/``conv2d`` spellings) the provider
    #: fuses into a consumer epilogue without materialising the intermediate
    #: (MKT-1382). Empty disables the epilogue rebate entirely.
    epilogue_producers: frozenset[str] = frozenset()
    #: E-graph consumer ops that can absorb a declared producer as their
    #: epilogue (bias/residual adds and pointwise activations).
    epilogue_consumers: frozenset[str] = frozenset()
    #: Intermediate-tensor copies (write + read = 2) rebated from the
    #: consumer e-node cost per eligible epilogue edge, in the same
    #: deterministic work units as every other cost term (MKT-107: a
    #: declared constant per profile, never a measured latency). ``0.0``
    #: disables the rebate.
    epilogue_rebate_copies: float = 0.0
    #: Layout-materialiser e-nodes (``layout``/``permute``/``transpose``/
    #: ``contiguous``/``clone``) that force a reformat copy when they feed a
    #: declared contraction consumer.
    reformat_producers: frozenset[str] = frozenset()
    reformat_consumers: frozenset[str] = frozenset()
    #: Tensor copies charged per eligible reformat edge (dense read + write
    #: = 2 on TensorRT, whose ``Reformat`` kernels are real copies;
    #: ``0.0`` keeps the legacy view-rate pricing on CPU EPs).
    reformat_edge_copies: float = 0.0
    #: Optional peak live activation memory budget (bytes) for e-graph DAG
    #: extraction (MKT-332). ``None`` leaves extraction unconstrained.
    max_peak_memory_bytes: float | None = None
    #: Default reduced-precision candidate menu emitted by ``export_ponnx()``
    #: when callers do not pass explicit ``precision_choices``.
    ponnx_precision_candidates: tuple[str, ...] = ("fp16",)
    #: Symmetry convention expected for static QDQ candidates on this EP.
    qdq_symmetry: str = "symmetric_per_channel"

    @classmethod
    def from_yaml(cls, target: str | Path) -> TargetBackendProfile:
        """Load a declarative target legality/candidate profile from a built-in name or YAML path."""
        data = load_target_capability_yaml(target)
        conv_dtypes = frozenset(_ALLOWED_DTYPE_NAMES[d] for d in data["conv_dtypes"])
        matmul_dtypes = frozenset(_ALLOWED_DTYPE_NAMES[d] for d in data["matmul_dtypes"])
        allowed_schemes = [QuantScheme(s) for s in data["allowed_schemes"]]
        ep_name = str(data["ep_name"])
        ops = (
            _STANDARD_ACCELERATOR_ONNX_OPS
            if ep_name == "QNNExecutionProvider"
            else _STANDARD_ACCELERATOR_ONNX_OPS_WITH_IF
        )
        hw_data = data["hardware"]
        return cls(
            name=str(data["name"]),
            ep_name=ep_name,
            qdq_dialect=QDQDialect(str(data["qdq_dialect"])),
            tile_alignment=int(data["tile_alignment"]),
            fmha_min_block_sparsity=float(data["fmha_min_block_sparsity"]),
            allow_dynamic_quant=bool(data["allow_dynamic_quant"]),
            prefer_custom_sparse_plugin=bool(data["prefer_custom_sparse_plugin"]),
            enable_nvdla_stem_checks=bool(data["enable_nvdla_stem_checks"]),
            unroll_fixed_scan=bool(data["unroll_fixed_scan"]),
            opset_version=int(data["opset_version"]),
            hardware=HardwareProfile(
                name=str(hw_data["name"]),
                peak_tflops_fp32=float(hw_data["peak_tflops_fp32"]),
                memory_bandwidth_gbps=float(hw_data["memory_bandwidth_gbps"]),
                kernel_launch_overhead_us=float(hw_data["kernel_launch_overhead_us"]),
            ),
            supported_onnx_ops=ops,
            allowed_schemes=allowed_schemes,
            conv_dtypes=conv_dtypes,
            matmul_dtypes=matmul_dtypes,
            supports_fp64_trig=bool(data["supports_fp64_trig"]),
            quant_format=data["quant_format"],
            int8_kernels=bool(data["int8_kernels"]),
            epilogue_producers=frozenset(data["epilogue_producers"]),
            epilogue_consumers=frozenset(data["epilogue_consumers"]),
            epilogue_rebate_copies=float(data["epilogue_rebate_copies"]),
            reformat_producers=frozenset(data["reformat_producers"]),
            reformat_consumers=frozenset(data["reformat_consumers"]),
            reformat_edge_copies=float(data["reformat_edge_copies"]),
            max_peak_memory_bytes=data["max_peak_memory_bytes"],
            ponnx_precision_candidates=tuple(data["ponnx_precision_candidates"]),
            qdq_symmetry=str(data["qdq_symmetry"]),
        )

    @classmethod
    def mlas_cpu(cls) -> TargetBackendProfile:
        """ORT MLAS CPU profile backed by ``targets/mlas_cpu.yaml``."""
        return cls.from_yaml("mlas_cpu")

    @classmethod
    def openvino_ep_cpu(cls) -> TargetBackendProfile:
        """OpenVINO EP CPU profile backed by ``targets/openvino_cpu.yaml``."""
        return cls.from_yaml("openvino_cpu")

    @classmethod
    def cuda_gpu(cls) -> TargetBackendProfile:
        """ORT CUDA EP GPU profile backed by ``targets/cuda_gpu.yaml``."""
        return cls.from_yaml("cuda_gpu")

    @classmethod
    def tensorrt_gpu(cls) -> TargetBackendProfile:
        """NVIDIA TensorRT EP GPU profile backed by ``targets/tensorrt_gpu.yaml``."""
        return cls.from_yaml("tensorrt_gpu")

    @classmethod
    def tpu_xla(cls) -> TargetBackendProfile:
        """TPU / XLA profile backed by ``targets/tpu_xla.yaml``."""
        return cls.from_yaml("tpu_xla")

    @classmethod
    def for_backend(cls, backend_or_ep: str) -> TargetBackendProfile:
        """Resolve a backend alias or ONNX Runtime EP name to its ``TargetBackendProfile``."""
        if not isinstance(backend_or_ep, str) or not backend_or_ep.strip():
            raise ValueError(f"Unknown backend or execution provider: {backend_or_ep!r}")
        key = backend_or_ep.strip().lower()
        if key in ("cpu", "mlas", "cpu_mlas", "cpuexecutionprovider"):
            return cls.mlas_cpu()
        if key in ("openvino", "cpu_openvino", "openvinoexecutionprovider"):
            return cls.openvino_ep_cpu()
        if key in ("cuda", "gpu_cuda", "cudaexecutionprovider"):
            return cls.cuda_gpu()
        if key in ("trt", "tensorrt", "gpu_trt", "tensorrtexecutionprovider"):
            return cls.tensorrt_gpu()
        if key in (
            "tpu",
            "xla",
            "jax",
            "tpu_xla",
            "jax_xla",
            "xlaexecutionprovider",
            "jaxxlaexecutionprovider",
        ):
            return cls.tpu_xla()
        if key in ("qnn", "qnnexecutionprovider"):
            return cls.qnn_htp()
        raise ValueError(
            f"Unknown backend or execution provider {backend_or_ep!r}; "
            "expected one of cpu/mlas, openvino, cuda, trt/tensorrt, tpu/xla, qnn"
        )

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
            # Myelin/Cask fuses MatMul/Conv epilogues in SRAM, and a layout
            # mix (e.g. an NCHW conv feeding an NLC linear) lowers to a real
            # Reformat copy kernel: charge the full read + write per edge.
            epilogue_producers=_EPILOGUE_PRODUCER_OPS,
            epilogue_consumers=_EPILOGUE_CONSUMER_OPS,
            epilogue_rebate_copies=2.0,
            reformat_producers=_REFORMAT_PRODUCER_OPS,
            reformat_consumers=_REFORMAT_CONSUMER_OPS,
            reformat_edge_copies=2.0,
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
            epilogue_producers=_EPILOGUE_PRODUCER_OPS,
            epilogue_consumers=_EPILOGUE_CONSUMER_OPS,
            epilogue_rebate_copies=2.0,
            reformat_producers=_REFORMAT_PRODUCER_OPS,
            reformat_consumers=_REFORMAT_CONSUMER_OPS,
            reformat_edge_copies=2.0,
        )

    @classmethod
    def qnn_htp(cls) -> TargetBackendProfile:
        """Qualcomm Hexagon Tensor Processor profile backed by ``targets/qnn_htp.yaml``."""
        return cls.from_yaml("qnn_htp")

    @classmethod
    def openvino_cpu(cls) -> TargetBackendProfile:
        """OpenVINO EP CPU profile backed by ``targets/openvino_cpu.yaml``."""
        return cls.from_yaml("openvino_cpu")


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
    # ORT CPU fuses MatMul + 1D Bias Add into Gemm and Conv + Bias +
    # {Relu, Clip} epilogues without materialising the intermediate; the
    # rebate is the intermediate write + read the unfused form pays.
    # Layout views keep the legacy view-rate pricing (no reformat charge).
    epilogue_producers=_EPILOGUE_PRODUCER_OPS,
    epilogue_consumers=_EPILOGUE_CONSUMER_OPS,
    epilogue_rebate_copies=2.0,
    reformat_producers=_REFORMAT_PRODUCER_OPS,
    reformat_consumers=_REFORMAT_CONSUMER_OPS,
    reformat_edge_copies=0.0,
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


def list_builtin_target_yamls() -> tuple[str, ...]:
    """Return sorted stems of bundled declarative target capability YAML files."""
    if not _TARGETS_DIR.is_dir():
        return ()
    return tuple(sorted(p.stem for p in _TARGETS_DIR.glob("*.yaml")))


def _require_bool(loaded: dict[str, Any], key: str, default: bool, path: Path) -> bool:
    if key not in loaded:
        return default
    val = loaded[key]
    if not isinstance(val, bool):
        raise ValueError(f"Field {key!r} must be a bool in {path}, got {val!r}")
    return val


def _require_int(
    loaded: dict[str, Any], key: str, default: int, path: Path, *, min_value: int | None = None
) -> int:
    if key not in loaded:
        return default
    val = loaded[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Field {key!r} must be an int in {path}, got {val!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"Field {key!r} must be >= {min_value} in {path}, got {val!r}")
    return val


def _require_float(
    loaded: dict[str, Any],
    key: str,
    default: float,
    path: Path,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if key not in loaded:
        return default
    val = loaded[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Field {key!r} must be a float in {path}, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Field {key!r} must be finite in {path}, got {val!r}")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"Field {key!r} must be > 0 in {path}, got {val!r}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"Field {key!r} must be >= {min_value} in {path}, got {val!r}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"Field {key!r} must be <= {max_value} in {path}, got {val!r}")
    return fval


def _require_str_list(
    loaded: dict[str, Any],
    key: str,
    default: list[str],
    path: Path,
    *,
    allow_empty: bool = True,
) -> list[str]:
    if key not in loaded:
        return list(default)
    val = loaded[key]
    if not isinstance(val, list) or not all(isinstance(item, str) and item.strip() for item in val):
        raise ValueError(f"Field {key!r} must be a list of non-empty strings in {path}, got {val!r}")
    if not allow_empty and not val:
        raise ValueError(f"Field {key!r} must be a non-empty list in {path}")
    return list(val)


def _validate_hardware_dict(loaded: dict[str, Any], path: Path) -> dict[str, Any]:
    if "hardware" not in loaded:
        return {
            "name": "generic_accelerator",
            "peak_tflops_fp32": 20.0,
            "memory_bandwidth_gbps": 600.0,
            "kernel_launch_overhead_us": 3.5,
        }
    raw = loaded["hardware"]
    if not isinstance(raw, dict):
        raise ValueError(f"Field 'hardware' must be a mapping in {path}, got {raw!r}")
    unknown_hw = sorted(set(raw.keys()) - _VALID_HARDWARE_KEYS)
    if unknown_hw:
        raise ValueError(f"Unknown hardware key(s) in {path}: {unknown_hw}")
    hw_name = raw.get("name", "generic_accelerator")
    if not isinstance(hw_name, str) or not hw_name.strip():
        raise ValueError(f"Field 'hardware.name' must be a non-empty string in {path}, got {hw_name!r}")
    return {
        "name": hw_name,
        "peak_tflops_fp32": _require_float(
            raw, "peak_tflops_fp32", 20.0, path, strictly_positive=True
        ),
        "memory_bandwidth_gbps": _require_float(
            raw, "memory_bandwidth_gbps", 600.0, path, strictly_positive=True
        ),
        "kernel_launch_overhead_us": _require_float(
            raw, "kernel_launch_overhead_us", 3.5, path, min_value=0.0
        ),
    }


def load_target_capability_yaml(target: str | Path) -> dict[str, Any]:
    """Load and strictly validate a declarative target capability YAML descriptor."""
    raw_target = Path(target)
    if raw_target.suffix.lower() in (".yaml", ".yml") or raw_target.is_file():
        path = raw_target
    else:
        path = _TARGETS_DIR / f"{target}.yaml"
    if not path.is_file():
        raise FileNotFoundError(
            f"Unknown target capability profile {target!r}; "
            f"expected a YAML path or one of {list_builtin_target_yamls()}"
        )
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Target capability YAML {path} must define a mapping at top level")

    unknown = sorted(set(loaded.keys()) - _VALID_YAML_KEYS)
    if unknown:
        raise ValueError(f"Unknown key(s) in {path}: {unknown}")
    missing = sorted(_REQUIRED_YAML_KEYS - set(loaded.keys()))
    if missing:
        raise ValueError(f"Missing required key(s) in {path}: {missing}")

    name = loaded["name"]
    ep_name = loaded["ep_name"]
    qdq_dialect = loaded["qdq_dialect"]
    for req_key, req_val in (("name", name), ("ep_name", ep_name), ("qdq_dialect", qdq_dialect)):
        if not isinstance(req_val, str) or not req_val.strip():
            raise ValueError(f"Field {req_key!r} must be a non-empty string in {path}, got {req_val!r}")

    # Validate enums, scalar types, ranges, and element lists strictly.
    QDQDialect(qdq_dialect)
    quant_format = loaded.get("quant_format", "qdq")
    if not isinstance(quant_format, str) or quant_format not in ("qdq", "qoperator", "both"):
        raise ValueError(f"Invalid quant_format {quant_format!r} in {path}")
    qdq_symmetry = loaded.get("qdq_symmetry", "symmetric_per_channel")
    if not isinstance(qdq_symmetry, str) or qdq_symmetry not in _VALID_QDQ_SYMMETRIES:
        raise ValueError(f"Invalid qdq_symmetry {qdq_symmetry!r} in {path}")

    conv_dtypes = _require_str_list(loaded, "conv_dtypes", ["float32"], path, allow_empty=False)
    matmul_dtypes = _require_str_list(loaded, "matmul_dtypes", ["float32"], path, allow_empty=False)
    for dtype_name in (*conv_dtypes, *matmul_dtypes):
        if dtype_name not in _ALLOWED_DTYPE_NAMES:
            raise ValueError(f"Invalid dtype {dtype_name!r} in {path}")
    if "bfloat16" in conv_dtypes:
        raise ValueError(f"ONNX Conv does not admit bfloat16 in {path}")

    allowed_schemes = _require_str_list(
        loaded, "allowed_schemes", ["fp32"], path, allow_empty=False
    )
    for scheme in allowed_schemes:
        QuantScheme(scheme)

    tile_alignment = _require_int(loaded, "tile_alignment", 1, path, min_value=1)
    fmha_min_block_sparsity = _require_float(
        loaded, "fmha_min_block_sparsity", 0.25, path, min_value=0.0, max_value=1.0
    )
    allow_dynamic_quant = _require_bool(
        loaded, "allow_dynamic_quant", "int8_dynamic" in allowed_schemes, path
    )
    prefer_custom_sparse_plugin = _require_bool(loaded, "prefer_custom_sparse_plugin", False, path)
    enable_nvdla_stem_checks = _require_bool(loaded, "enable_nvdla_stem_checks", False, path)
    unroll_fixed_scan = _require_bool(loaded, "unroll_fixed_scan", False, path)
    opset_version = _require_int(loaded, "opset_version", 19, path, min_value=7)
    int8_kernels = _require_bool(loaded, "int8_kernels", False, path)

    ponnx_to_scheme = {
        "fp16": "fp16",
        "bf16": "bf16",
        "int8_dynamic": "int8_dynamic",
        "int8_static_qdq": "int8_static_qdq",
        "int8_qdq": "int8_weight_only",
    }
    if "ponnx_precision_candidates" in loaded:
        ponnx_precs = _require_str_list(
            loaded, "ponnx_precision_candidates", [], path, allow_empty=True
        )
        seen_precs: set[str] = set()
        for prec in ponnx_precs:
            if prec not in _VALID_PONNX_PRECISIONS:
                raise ValueError(f"Invalid ponnx precision candidate {prec!r} in {path}")
            if prec in seen_precs:
                raise ValueError(f"Duplicate ponnx precision candidate {prec!r} in {path}")
            seen_precs.add(prec)
    else:
        ponnx_precs = []
        for prec in ("fp16", "bf16", "int8_qdq", "int8_dynamic", "int8_static_qdq"):
            if ponnx_to_scheme[prec] not in allowed_schemes:
                continue
            if prec == "fp16" and "float16" not in matmul_dtypes and "float16" not in conv_dtypes:
                continue
            if prec == "bf16" and "bfloat16" not in matmul_dtypes:
                continue
            if prec in ("int8_qdq", "int8_dynamic", "int8_static_qdq") and not int8_kernels:
                continue
            if prec == "int8_dynamic" and not allow_dynamic_quant:
                continue
            ponnx_precs.append(prec)

    supports_fp64_trig = _require_bool(loaded, "supports_fp64_trig", True, path)
    hardware = _validate_hardware_dict(loaded, path)
    epilogue_producers = _require_str_list(loaded, "epilogue_producers", [], path)
    epilogue_consumers = _require_str_list(loaded, "epilogue_consumers", [], path)
    epilogue_rebate_copies = _require_float(
        loaded, "epilogue_rebate_copies", 0.0, path, min_value=0.0
    )
    reformat_producers = _require_str_list(loaded, "reformat_producers", [], path)
    reformat_consumers = _require_str_list(loaded, "reformat_consumers", [], path)
    reformat_edge_copies = _require_float(
        loaded, "reformat_edge_copies", 0.0, path, min_value=0.0
    )
    max_peak_memory_bytes: float | None = None
    if loaded.get("max_peak_memory_bytes") is not None:
        max_peak_memory_bytes = _require_float(
            loaded, "max_peak_memory_bytes", 0.0, path, strictly_positive=True
        )

    # Cross-field consistency checks enforced unconditionally across explicit and derived fields.
    if (
        qdq_dialect
        in (
            QDQDialect.TRT_STATIC_SYMMETRIC_INT8.value,
            QDQDialect.TRT_FP8_AND_INT8.value,
        )
        and qdq_symmetry != "symmetric_per_channel"
    ):
        raise ValueError(
            f"Inconsistent YAML {path}: qdq_dialect={qdq_dialect!r} requires "
            f"qdq_symmetry='symmetric_per_channel', got {qdq_symmetry!r}"
        )
    if (
        qdq_dialect == QDQDialect.QNN_STATIC_ASYMMETRIC.value
        and qdq_symmetry != "asymmetric_static"
    ):
        raise ValueError(
            f"Inconsistent YAML {path}: qdq_dialect={qdq_dialect!r} requires "
            f"qdq_symmetry='asymmetric_static', got {qdq_symmetry!r}"
        )
    if quant_format in ("qoperator", "both") and not int8_kernels:
        raise ValueError(
            f"Inconsistent YAML {path}: quant_format={quant_format!r} requires int8_kernels=True"
        )
    if quant_format == "qoperator" and any(
        p in ponnx_precs for p in ("int8_qdq", "int8_static_qdq")
    ):
        raise ValueError(
            f"Inconsistent YAML {path}: quant_format='qoperator' conflicts with QDQ precision "
            "candidates in ponnx_precision_candidates"
        )
    if not int8_kernels and (
        any(
            s in allowed_schemes for s in ("int8_static_qdq", "int8_dynamic", "int8_weight_only")
        )
        or any(p in ponnx_precs for p in ("int8_qdq", "int8_dynamic", "int8_static_qdq"))
    ):
        raise ValueError(
            f"Inconsistent YAML {path}: int8_kernels=False conflicts with INT8 scheme or precision candidate"
        )
    if "fp16" in ponnx_precs and "float16" not in matmul_dtypes and "float16" not in conv_dtypes:
        raise ValueError(
            f"Inconsistent YAML {path}: 'fp16' in ponnx_precision_candidates requires 'float16' in matmul_dtypes or conv_dtypes"
        )
    if "bf16" in ponnx_precs and "bfloat16" not in matmul_dtypes:
        raise ValueError(
            f"Inconsistent YAML {path}: 'bf16' in ponnx_precision_candidates requires 'bfloat16' in matmul_dtypes"
        )
    for prec in ponnx_precs:
        req_scheme = ponnx_to_scheme[prec]
        if req_scheme not in allowed_schemes:
            raise ValueError(
                f"Inconsistent YAML {path}: {prec!r} in ponnx_precision_candidates "
                f"requires {req_scheme!r} in allowed_schemes"
            )
    if "fp16" in allowed_schemes and "float16" not in matmul_dtypes and "float16" not in conv_dtypes:
        raise ValueError(
            f"Inconsistent YAML {path}: 'fp16' in allowed_schemes requires 'float16' in matmul_dtypes or conv_dtypes"
        )
    if "bf16" in allowed_schemes and "bfloat16" not in matmul_dtypes:
        raise ValueError(
            f"Inconsistent YAML {path}: 'bf16' in allowed_schemes requires 'bfloat16' in matmul_dtypes"
        )
    if allow_dynamic_quant and "int8_dynamic" not in allowed_schemes:
        raise ValueError(
            f"Inconsistent YAML {path}: allow_dynamic_quant=True requires 'int8_dynamic' in allowed_schemes"
        )
    if not allow_dynamic_quant and (
        "int8_dynamic" in allowed_schemes or "int8_dynamic" in ponnx_precs
    ):
        raise ValueError(
            f"Inconsistent YAML {path}: allow_dynamic_quant=False conflicts with int8_dynamic"
        )

    return {
        "name": name,
        "ep_name": ep_name,
        "qdq_dialect": qdq_dialect,
        "tile_alignment": tile_alignment,
        "fmha_min_block_sparsity": fmha_min_block_sparsity,
        "allow_dynamic_quant": allow_dynamic_quant,
        "prefer_custom_sparse_plugin": prefer_custom_sparse_plugin,
        "enable_nvdla_stem_checks": enable_nvdla_stem_checks,
        "unroll_fixed_scan": unroll_fixed_scan,
        "opset_version": opset_version,
        "quant_format": quant_format,
        "qdq_symmetry": qdq_symmetry,
        "int8_kernels": int8_kernels,
        "conv_dtypes": conv_dtypes,
        "matmul_dtypes": matmul_dtypes,
        "supports_fp64_trig": supports_fp64_trig,
        "ponnx_precision_candidates": ponnx_precs,
        "allowed_schemes": allowed_schemes,
        "hardware": hardware,
        "epilogue_producers": epilogue_producers,
        "epilogue_consumers": epilogue_consumers,
        "epilogue_rebate_copies": epilogue_rebate_copies,
        "reformat_producers": reformat_producers,
        "reformat_consumers": reformat_consumers,
        "reformat_edge_copies": reformat_edge_copies,
        "max_peak_memory_bytes": max_peak_memory_bytes,
    }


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
