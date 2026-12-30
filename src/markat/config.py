# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Configuration models for the Markat PyTorch-to-ONNX/QDQ simplifier."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal
import warnings

if TYPE_CHECKING:
    from markat.backends.profiles import TargetBackendProfile

_LEGACY_MODE_DEPRECATION_MSG = (
    "unified_egraph_mode=False is deprecated and will be removed in a future release; "
    "use unified_egraph_mode=True (.ponnx) pipeline."
)


def warn_legacy_pass_deprecated(pass_name: str, *, stacklevel: int = 3) -> None:
    """Emit a DeprecationWarning for direct external calls to legacy pass functions."""
    warnings.warn(
        f"{pass_name}() is deprecated and will be removed in a future release; "
        "use the default unified_egraph_mode=True (.ponnx) pipeline via MarkatSimplifier.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


class QuantScheme(str, Enum):
    """Supported per-operator precision and QDQ quantization schemes."""

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8_STATIC_QDQ = "int8_static_qdq"
    FP8_E4M3_QDQ = "fp8_e4m3_qdq"
    INT8_DYNAMIC = "int8_dynamic"
    INT8_WEIGHT_ONLY = "int8_weight_only"
    INT4_GROUPWISE = "int4_groupwise"

    @property
    def bits_per_weight(self) -> float:
        return {
            QuantScheme.FP32: 32.0,
            QuantScheme.FP16: 16.0,
            QuantScheme.BF16: 16.0,
            QuantScheme.INT8_STATIC_QDQ: 8.0,
            QuantScheme.FP8_E4M3_QDQ: 8.0,
            QuantScheme.INT8_DYNAMIC: 8.0,
            QuantScheme.INT8_WEIGHT_ONLY: 8.25,
            QuantScheme.INT4_GROUPWISE: 4.5,
        }[self]


@dataclass
class HardwareProfile:
    """Declared target hardware parameters retained for profiles and benchmarks.

    These figures do not enter any cost estimate: Markat reports deterministic
    work units (FLOPs and bytes) and measures runtime performance separately.
    """

    name: str = "generic_accelerator"
    peak_tflops_fp32: float = 20.0
    memory_bandwidth_gbps: float = 600.0
    kernel_launch_overhead_us: float = 3.5

    @classmethod
    def cpu_avx512(cls) -> HardwareProfile:
        return cls(
            name="cpu_avx512",
            peak_tflops_fp32=1.2,
            memory_bandwidth_gbps=80.0,
            kernel_launch_overhead_us=1.5,
        )

    @classmethod
    def gpu_tensorcore(cls) -> HardwareProfile:
        return cls(
            name="gpu_tensorcore",
            peak_tflops_fp32=35.0,
            memory_bandwidth_gbps=1000.0,
            kernel_launch_overhead_us=4.0,
        )


@dataclass
class RoboticsConfig:
    """Settings for Robotics, Multi-Camera AV, and DiT/Flow-Matching graph passes."""

    enabled: bool = True
    enable_multistream_batching: bool = True
    enable_adaln_modulation_fusion: bool = True


@dataclass
class AlgebraicConfig:
    """Settings for algebraic passes and local equality saturation."""

    enabled: bool = True
    enable_egraph: bool = True
    # MKT-1385 slice 1: benchmark-gated raise from 8 iterations / 2_500 nodes
    # to 16 / 25_000. The gate is the deterministic Rust-engine benchmark
    # fixture (tests/test_egraph_rs_benchmark.py): 600 double-negation towers
    # among 10_000 e-nodes must saturate with exactly the double_neg rule
    # triggered and exactly 10_000 e-nodes at these production defaults --
    # a workload the old cap declined unread. Per-island saturation
    # (MKT-1376) bounds the blast radius: each island is capped and declines
    # individually at this limit, and the CERES scheduler engages under
    # node-budget pressure to spend the envelope on shrinking rules first.
    egraph_max_iterations: int = 16
    egraph_node_limit: int = 25_000
    enable_affine_folding: bool = True
    enable_constant_folding: bool = True
    enable_horizontal_fusion: bool = True
    enable_cse: bool = True
    #: Saturate one representative per repeated block template and instantiate
    #: the recipe across the stack (MKT-204). Disabling it keeps the historical
    #: whole-graph saturation, which is correct but costs O(L) per block.
    enable_block_templates: bool = True
    #: Optional peak live activation memory budget (bytes) for e-graph DAG
    #: extraction (MKT-332). ``None`` (the default) leaves extraction
    #: unconstrained.
    egraph_max_peak_memory_bytes: float | None = None
    #: Run unified single-e-graph orchestration (ingest -> stratified
    #: Tier 1 -> Tier 2 saturation -> extraction -> splice) without
    #: destructive external passes between ingest and extraction (MKT-1806).
    unified_egraph_mode: bool = True
    _legacy_mode_warned: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.unified_egraph_mode and not self._legacy_mode_warned:
            self._legacy_mode_warned = True
            warnings.warn(
                _LEGACY_MODE_DEPRECATION_MSG,
                DeprecationWarning,
                stacklevel=2,
            )


@dataclass
class StructuralConfig:
    """Settings for attention and structured-weight specialization."""

    enabled: bool = True
    specialize_attention: bool = True
    block_size_q: int = 32
    block_size_kv: int = 32
    min_block_sparsity: float = 0.25
    prefer_flex_attention: bool = False
    enable_low_rank_svd: bool = True
    svd_max_rel_error: float = 1e-3
    svd_min_flop_saving_ratio: float = 0.25
    rank_alignment: int = 1
    enable_block_diagonal_linear: bool = True
    zero_threshold: float = 1e-7


_DEFAULT_CANDIDATE_SCHEMES: tuple[QuantScheme, ...] = (
    QuantScheme.FP32,
    QuantScheme.BF16,
    QuantScheme.INT8_STATIC_QDQ,
    QuantScheme.INT8_DYNAMIC,
    QuantScheme.INT8_WEIGHT_ONLY,
)

_UNSET_CANDIDATE_SCHEMES: Any = object()


@dataclass
class QuantizationConfig:
    """Settings for SmoothQuant/Hadamard outlier algebra and kinematic-safe quantization.

    ``candidate_schemes`` lists the schemes a user is willing to consider. When
    omitted, ``SimplificationConfig`` with an explicit ``target_backend`` adopts
    ``target_backend.allowed_schemes``. When explicitly supplied by the caller,
    it is strictly intersected with the resolved target profile's
    ``allowed_schemes`` (a scheme the target cannot legally export is dropped
    rather than planned).
    """

    enabled: bool = True
    # INT4_GROUPWISE is deliberately not a default candidate (MKT-234): its
    # ONNX lowering is defective today (MKT-235), so the default pipeline
    # must not emit INT4 artifacts unasked. Explicit INT4 requests are
    # honoured -- the generic profile declares the scheme, so the profile
    # intersection in SimplificationConfig preserves them.
    candidate_schemes: list[QuantScheme] = field(
        default=_UNSET_CANDIDATE_SCHEMES
    )
    _candidate_schemes_explicit: bool = field(
        default=False, init=False, repr=False, compare=False
    )
    min_sqnr_db: float = 26.0
    max_relative_l2_error: float = 0.05
    int4_group_size: int = 64
    min_weight_elements: int = 256
    quantize_conv2d: bool = True
    enable_smoothquant: bool = True
    smoothquant_alpha: float = 0.5
    # MKT-303: grid-searched AWQ activation-aware scaling (opt-in; the search
    # runs only when a group strictly beats unscaled quantization on calibration).
    enable_awq_scaling: bool = False
    awq_grid_points: int = 20
    enable_hadamard_rotation: bool = False
    # MKT-302: Hessian-compensated (GPTQ) weight rounding onto the selected
    # scheme's grid, using the calibration profiler's per-layer Hessian.
    # Opt-in; when off, weights round-to-nearest exactly as before.
    enable_gptq: bool = False
    gptq_damp_percent: float = 0.01
    gptq_block_size: int = 128
    gptq_act_order: bool = False
    enable_residual_rotation: bool = False  # MKT-301: Sylvester Walsh-Hadamard residual-stream conjugation
    # MKT-301 slice 2: where a stream nonlinearity blocks weight folding, insert
    # (FWHT, FWHT) counter-rotation pairs, gated on a measured static-INT8 SQNR
    # gain (dB) exceeding the threshold on the calibration batches.
    enable_residual_fwht_insertion: bool = False
    residual_fwht_min_sqnr_gain_db: float = 3.0
    # Kinematic / control / 3D-geometry regression heads protected from low-bit quantization jitter
    protected_module_patterns: list[str] = field(
        default_factory=lambda: [
            "action_head",
            "pose_head",
            "steer",
            "control_head",
            "bbox_head",
            "depth_head",
            "trajectory_head",
        ]
    )
    protected_allowed_schemes: list[QuantScheme] = field(
        default_factory=lambda: [QuantScheme.FP32, QuantScheme.FP16, QuantScheme.BF16]
    )
    output_channel_weights: list[float] | None = None
    # MKT-305: dual-mode planner. The default quality mode preserves the
    # legacy byte-savings-under-distortion-budget decisions exactly.
    # Latency mode instead minimizes total distortion subject to the
    # deterministic roofline cap ``max_latency_ms`` (declared
    # HardwareProfile peaks convert cost-model FLOPs/bytes to ms; see
    # ``quantization/planner.py`` ``_roofline_latency_ms``).
    planner_mode: str = "meet_quality_maximize_speed"
    max_latency_ms: float | None = None
    # MKT-305: "legacy" keeps the historical single-draw sensitivity amp
    # (default decisions unchanged); "hutchinson" prices layers with the
    # K-probe trace estimator stored in ``task_jacobian_trace``.
    sensitivity_estimator: str = "legacy"
    verify_end_to_end: bool = True
    #: MKT-1394: skip guardrail ladder rungs whose maximum per-graph dB boost
    #: is strictly smaller than the measured bundle SQNR gap (monotonic,
    #: bounded to never skip FP32/terminal rungs).
    adaptive_guardrail_ladder: bool = True
    #: MKT-1372: opt-in upfront energy-additive ``+10 * log10(G)`` dB rung-0
    #: per-subgraph target floor uplift across ``G`` error-carrying hoisted
    #: graphs. Defaults to ``False`` to preserve MKT-1378/1394 baseline
    #: guardrail behavior and avoid unguarded regression on ill-conditioned
    #: matched rollouts.
    energy_additive_budget_split: bool = False

    def __post_init__(self) -> None:
        if self.candidate_schemes is _UNSET_CANDIDATE_SCHEMES:
            self.candidate_schemes = list(_DEFAULT_CANDIDATE_SCHEMES)
            self._candidate_schemes_explicit = False
        else:
            self.candidate_schemes = list(self.candidate_schemes)
            self._candidate_schemes_explicit = True


@dataclass
class SimplificationConfig:
    """Top-level configuration for `markat.simplify`."""

    frontend: Literal["auto", "fx", "export"] = "auto"
    robotics: RoboticsConfig = field(default_factory=RoboticsConfig)
    algebraic: AlgebraicConfig = field(default_factory=AlgebraicConfig)
    structural: StructuralConfig = field(default_factory=StructuralConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    hardware: HardwareProfile = field(default_factory=HardwareProfile)
    target_backend: TargetBackendProfile | None = None
    verify_numerics: bool = True
    #: MKT-1341: when True, per-phase wall-clock seconds are recorded in the
    #: report's cost attribution. Default False keeps reports fully
    #: deterministic; recorded wall time is visibility only, never gated on.
    record_phase_wall_time: bool = False
    #: Mirror of ``AlgebraicConfig.unified_egraph_mode`` (MKT-1806).
    unified_egraph_mode: bool = True
    #: Optional online cost surrogate for compile-time cost scoring (MKT-1827).
    cost_surrogate: Any | None = None

    def __post_init__(self) -> None:
        # Copy nested configs so resolving backend constraints never mutates caller instances.
        self.robotics = copy.copy(self.robotics)
        self.algebraic = copy.copy(self.algebraic)
        self.structural = copy.copy(self.structural)
        self.quantization = copy.copy(self.quantization)
        self.quantization.candidate_schemes = list(self.quantization.candidate_schemes)
        self.quantization.protected_module_patterns = list(
            self.quantization.protected_module_patterns
        )
        self.quantization.protected_allowed_schemes = list(
            self.quantization.protected_allowed_schemes
        )
        if self.quantization.output_channel_weights is not None:
            self.quantization.output_channel_weights = list(
                self.quantization.output_channel_weights
            )

        if not self.unified_egraph_mode:
            self.algebraic.unified_egraph_mode = False
            if not self.algebraic._legacy_mode_warned:
                self.algebraic._legacy_mode_warned = True
                warnings.warn(
                    _LEGACY_MODE_DEPRECATION_MSG,
                    DeprecationWarning,
                    stacklevel=2,
                )
        elif not self.algebraic.unified_egraph_mode:
            self.unified_egraph_mode = False
        if self.target_backend is not None:
            tb = self.target_backend
            self.hardware = copy.copy(tb.hardware)
            self.structural.rank_alignment = max(self.structural.rank_alignment, tb.tile_alignment)
            self.structural.min_block_sparsity = max(
                self.structural.min_block_sparsity, tb.fmha_min_block_sparsity
            )
            if (
                not self.quantization._candidate_schemes_explicit
                and tuple(self.quantization.candidate_schemes) == _DEFAULT_CANDIDATE_SCHEMES
            ):
                self.quantization.candidate_schemes = list(tb.allowed_schemes)
            else:
                allowed = set(tb.allowed_schemes)
                intersected = [
                    scheme for scheme in self.quantization.candidate_schemes if scheme in allowed
                ]
                if not intersected:
                    raise ValueError(
                        f"No requested candidate_schemes {self.quantization.candidate_schemes!r} "
                        f"are permitted by target backend {tb.name!r} "
                        f"(allowed: {tb.allowed_schemes!r})"
                    )
                self.quantization.candidate_schemes = intersected
            if (
                self.algebraic.egraph_max_peak_memory_bytes is None
                and tb.max_peak_memory_bytes is not None
            ):
                self.algebraic.egraph_max_peak_memory_bytes = tb.max_peak_memory_bytes
            return
        # With no explicit target the pipeline resolves to generic ONNX Runtime
        # CPU. Intersect rather than replace so the default pipeline can never
        # plan a scheme (for example BF16) that the same default export refuses.
        from markat.backends.profiles import resolve_profile

        default_profile = resolve_profile(None)
        allowed = set(default_profile.allowed_schemes)
        intersected = [
            scheme for scheme in self.quantization.candidate_schemes if scheme in allowed
        ]
        if not intersected:
            raise ValueError(
                f"No requested candidate_schemes {self.quantization.candidate_schemes!r} "
                f"are permitted by default profile {default_profile.name!r} "
                f"(allowed: {default_profile.allowed_schemes!r})"
            )
        self.quantization.candidate_schemes = intersected
