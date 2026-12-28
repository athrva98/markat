# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Target backend profiles governing QDQ schemas, tile alignment, FMHA guards, and EP legality."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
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
    }
)
_REQUIRED_YAML_KEYS: frozenset[str] = frozenset({"name", "ep_name", "qdq_dialect"})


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
            if ep_name == "QnnExecutionProvider"
            else _STANDARD_ACCELERATOR_ONNX_OPS_WITH_IF
        )
        return cls(
            name=str(data["name"]),
            ep_name=ep_name,
            qdq_dialect=QDQDialect(str(data["qdq_dialect"])),
            tile_alignment=int(data["tile_alignment"]),
            fmha_min_block_sparsity=float(data["fmha_min_block_sparsity"]),
            allow_dynamic_quant=bool(data["allow_dynamic_quant"]),
            prefer_custom_sparse_plugin=bool(data["prefer_custom_sparse_plugin"]),
            unroll_fixed_scan=bool(data["unroll_fixed_scan"]),
            opset_version=int(data["opset_version"]),
            supported_onnx_ops=ops,
            allowed_schemes=allowed_schemes,
            conv_dtypes=conv_dtypes,
            matmul_dtypes=matmul_dtypes,
            supports_fp64_trig=bool(data["supports_fp64_trig"]),
            quant_format=data["quant_format"],
            int8_kernels=bool(data["int8_kernels"]),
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
            # HTP fuses Conv/Bias/activation epilogues natively; no separate
            # reformat edge charge is declared (layout views stay at the
            # legacy view rate).
            epilogue_producers=_EPILOGUE_PRODUCER_OPS,
            epilogue_consumers=_EPILOGUE_CONSUMER_OPS,
            epilogue_rebate_copies=2.0,
            reformat_producers=_REFORMAT_PRODUCER_OPS,
            reformat_consumers=_REFORMAT_CONSUMER_OPS,
            reformat_edge_copies=0.0,
            ponnx_precision_candidates=("fp16", "int8_static_qdq"),
            qdq_symmetry="asymmetric_static",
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
            supports_fp64_trig=False,
            quant_format="qdq",
            int8_kernels=True,
            # ORT/OpenVINO fuse MatMul+Bias into Gemm and Conv+Bias+activation
            # epilogues; layout views keep the legacy view-rate pricing.
            epilogue_producers=_EPILOGUE_PRODUCER_OPS,
            epilogue_consumers=_EPILOGUE_CONSUMER_OPS,
            epilogue_rebate_copies=2.0,
            reformat_producers=_REFORMAT_PRODUCER_OPS,
            reformat_consumers=_REFORMAT_CONSUMER_OPS,
            reformat_edge_copies=0.0,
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

    # Validate enums and element lists strictly.
    QDQDialect(str(loaded["qdq_dialect"]))
    quant_format = str(loaded.get("quant_format", "qdq"))
    if quant_format not in ("qdq", "qoperator", "both"):
        raise ValueError(f"Invalid quant_format {quant_format!r} in {path}")
    qdq_symmetry = str(loaded.get("qdq_symmetry", "symmetric_per_channel"))
    if qdq_symmetry not in _VALID_QDQ_SYMMETRIES:
        raise ValueError(f"Invalid qdq_symmetry {qdq_symmetry!r} in {path}")

    conv_dtypes = list(loaded.get("conv_dtypes", ["float32"]))
    matmul_dtypes = list(loaded.get("matmul_dtypes", ["float32"]))
    for dtype_name in (*conv_dtypes, *matmul_dtypes):
        if dtype_name not in _ALLOWED_DTYPE_NAMES:
            raise ValueError(f"Invalid dtype {dtype_name!r} in {path}")
    if "bfloat16" in conv_dtypes:
        raise ValueError(f"ONNX Conv does not admit bfloat16 in {path}")

    ponnx_precs = list(loaded.get("ponnx_precision_candidates", ["fp16"]))
    for prec in ponnx_precs:
        if prec not in _VALID_PONNX_PRECISIONS:
            raise ValueError(f"Invalid ponnx precision candidate {prec!r} in {path}")

    allowed_schemes = list(loaded.get("allowed_schemes", ["fp32"]))
    for scheme in allowed_schemes:
        QuantScheme(str(scheme))

    return {
        "name": str(loaded["name"]),
        "ep_name": str(loaded["ep_name"]),
        "qdq_dialect": str(loaded["qdq_dialect"]),
        "tile_alignment": int(loaded.get("tile_alignment", 1)),
        "fmha_min_block_sparsity": float(loaded.get("fmha_min_block_sparsity", 0.25)),
        "allow_dynamic_quant": bool(loaded.get("allow_dynamic_quant", True)),
        "prefer_custom_sparse_plugin": bool(loaded.get("prefer_custom_sparse_plugin", False)),
        "unroll_fixed_scan": bool(loaded.get("unroll_fixed_scan", False)),
        "opset_version": int(loaded.get("opset_version", 19)),
        "quant_format": quant_format,
        "qdq_symmetry": qdq_symmetry,
        "int8_kernels": bool(loaded.get("int8_kernels", False)),
        "conv_dtypes": conv_dtypes,
        "matmul_dtypes": matmul_dtypes,
        "supports_fp64_trig": bool(loaded.get("supports_fp64_trig", True)),
        "ponnx_precision_candidates": ponnx_precs,
        "allowed_schemes": allowed_schemes,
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
