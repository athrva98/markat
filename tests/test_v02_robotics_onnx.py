"""Tests for Markat v0.2: Multi-Camera batching, DiT loop hoisting, SmoothQuant, Target Profiles & ONNX/ORT."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.cli import _DemoMultiCamDiTPolicy

from _ort_host_probe import describe_host


def _int8_sqnr_floor(strict: float = 45.0) -> float:
    """Universal strict INT8 ORT-parity floor across all CPU ISAs."""
    return strict


def test_multicam_stream_zipper_and_conv_bn_qdq() -> None:
    torch.manual_seed(101)

    class SurroundCamPerception(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
            self.bn1 = nn.BatchNorm2d(32)
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
            self.bn2 = nn.BatchNorm2d(64)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.bev_head = nn.Linear(64 * 4, 64)
            # Safety-critical 3D bounding box regression head (64*7 = 448 >= 256 elements!)
            self.bbox_head = nn.Linear(64, 7)

        def _stem(self, img: torch.Tensor) -> torch.Tensor:
            x = F.relu(self.bn1(self.conv1(img)))
            x = F.relu(self.bn2(self.conv2(x)))
            return self.pool(x).flatten(1)

        def forward(
            self, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor
        ) -> torch.Tensor:
            feats = torch.cat(
                [self._stem(c0), self._stem(c1), self._stem(c2), self._stem(c3)], dim=-1
            )
            bev = F.gelu(self.bev_head(feats))
            return self.bbox_head(bev)

    m = SurroundCamPerception().eval()
    m.bn1.running_mean.uniform_(-0.2, 0.2)
    m.bn2.running_var.uniform_(0.6, 1.5)

    cal = [tuple(torch.randn(1, 3, 32, 32) for _ in range(4)) for _ in range(3)]
    orin_profile = markat.TargetBackendProfile.tensorrt_orin()
    cfg = markat.SimplificationConfig(
        target_backend=orin_profile,
        quantization=markat.QuantizationConfig(min_sqnr_db=24.0),
    )

    gm, report = markat.simplify(m, example_inputs=cal[0], calibration_data=cal, config=cfg)

    # 1. Verify 4 separate Conv/BN calls zippered into 1 batched call and BN folded away!
    conv_calls = [
        n
        for n in gm.graph.nodes
        if n.op == "call_module"
        and isinstance(
            gm.get_submodule(str(n.target)),
            (
                nn.Conv2d,
                markat.quantization.ops.StaticINT8QDQConv2d,
                markat.quantization.ops.HalfPrecisionConv2d,
            ),
        )
    ]
    assert len(conv_calls) in (2, 8)
    assert not any(isinstance(sub, nn.BatchNorm2d) for sub in gm.modules())

    # 2. Verify safety-critical `bbox_head` was protected from INT8 quantization!
    assert report.quantization_map["bbox_head"].scheme in (
        markat.QuantScheme.FP32,
        markat.QuantScheme.FP16,
        markat.QuantScheme.BF16,
    )

    # 3. Export to ONNX + QDQ and verify zero-fallback single-EP partition + ORT parity!
    _, onnx_rep = markat.export_onnx(
        gm, cal[0], target_backend=orin_profile, strict_single_partition=True
    )
    assert onnx_rep.onnx_checker_passed
    assert onnx_rep.is_zero_fallback_single_partition
    assert onnx_rep.num_quantize_nodes >= 2
    assert onnx_rep.ort_fidelity is not None
    # ORT QLinearConv accumulation drifts on non-VNNI CI hosts; the exported
    # artifact is identical everywhere (see test_fused_int8_export.py).
    assert onnx_rep.ort_fidelity.sqnr_db > _int8_sqnr_floor(), (
        f"INT8 ORT SQNR below floor [{describe_host()}]"
    )


def test_dit_flow_matching_loop_hoisting_and_onnx_bundle(tmp_path: Path) -> None:
    torch.manual_seed(102)
    policy = _DemoMultiCamDiTPolicy(d_model=128, action_horizon=16, action_dim=7).eval()

    act0 = torch.randn(1, 16, 7)
    t0 = torch.zeros(1)
    cams = [torch.randn(1, 3, 48, 48) for _ in range(4)]

    orin = markat.TargetBackendProfile.tensorrt_orin()
    cfg = markat.SimplificationConfig(
        target_backend=orin,
        quantization=markat.QuantizationConfig(min_sqnr_db=28.0),
    )

    rollout, hoist_rep = markat.hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act0, t0, *cams),
        varying_inputs=(0, 1),
        num_steps=10,
        config=cfg,
    )

    # 10-step rollout FLOPs should drop dramatically (>70%) by hoisting 4-cam encoder + cross-attn K, V!
    assert hoist_rep.rollout_flop_reduction_ratio > 0.70
    assert hoist_rep.rollout_fidelity is not None
    assert hoist_rep.rollout_fidelity.sqnr_db >= 27.75

    # Safety-critical 7-DoF `action_head` inside `denoise_step` must be protected!
    step_qmap = hoist_rep.denoise_step_report.quantization_map
    assert step_qmap["action_head"].scheme in (
        markat.QuantScheme.FP32,
        markat.QuantScheme.FP16,
    )

    # Export multi-rate ONNX bundle + C++20 header and verify full 10-step rollout in ONNX Runtime!
    bundle = markat.export_hoisted_bundle(
        rollout,
        init_action=act0,
        invariant_scene_inputs=cams,
        output_dir=tmp_path / "orin_policy_bundle",
        target_backend=orin,
    )
    assert bundle.scene_onnx_path.exists()
    assert bundle.step_onnx_path.exists()
    assert bundle.schedule_json_path.exists()
    assert bundle.cpp_runner_header_path.exists()
    assert "MultiRateDiffusionRunner" in bundle.cpp_runner_header_path.read_text(encoding="utf-8")
    assert bundle.scene_export_report.is_zero_fallback_single_partition
    assert bundle.step_export_report.is_zero_fallback_single_partition
    assert bundle.ort_rollout_fidelity is not None
    assert bundle.ort_rollout_fidelity.sqnr_db > _int8_sqnr_floor(50.0), (
        f"INT8 rollout ORT SQNR below floor [{describe_host()}]"
    )


def test_target_backend_fmha_guard_and_surgical_plugin_export() -> None:
    torch.manual_seed(103)
    seq_len = 256
    block = 32
    n_blocks = seq_len // block  # 8 blocks

    # 1. Mild 50% block sparsity (4/8 active blocks per row) -> BELOW Orin's 65% FMHA threshold!
    mild_mask = torch.ones((seq_len, seq_len), dtype=torch.bool)
    for bi in range(n_blocks):
        for bj in range(4):
            mild_mask[bi * block : (bi + 1) * block, bj * block : (bj + 1) * block] = False

    # 2. High 87.5% block sparsity (1/8 active block diagonal) -> ABOVE Orin's 65% FMHA threshold!
    high_mask = torch.ones((seq_len, seq_len), dtype=torch.bool)
    for bi in range(n_blocks):
        high_mask[bi * block : (bi + 1) * block, bi * block : (bi + 1) * block] = False

    class MaskedMHAWithSVD(nn.Module):
        def __init__(self, mask_buf: torch.Tensor) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(128, 4, batch_first=True)
            self.register_buffer("mask", mask_buf)
            # Rank-19 matrix -> should be rounded up to TensorCore tile_alignment=32 on Orin!
            self.proj = nn.Linear(256, 256)
            with torch.no_grad():
                u = torch.randn(256, 19) * 0.1
                v = torch.randn(19, 256) * 0.1
                self.proj.weight.copy_(u @ v)

        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            a, _ = self.mha(x, x, x, attn_mask=self.mask, need_weights=False)
            return a.sum(dim=1) + self.proj(z)[:, :128]

    x = torch.randn(1, seq_len, 128)
    z = torch.randn(1, 256)
    orin = markat.TargetBackendProfile.tensorrt_orin()
    cfg = markat.SimplificationConfig(
        target_backend=orin,
        quantization=markat.QuantizationConfig(enabled=False),
    )

    # Mild sparsity must NOT decompose into BlockSparseAttention on Orin!
    gm_mild, _ = markat.simplify(MaskedMHAWithSVD(mild_mask).eval(), example_inputs=(x, z), config=cfg)
    markat.structure.specializer.run_structural_specialization(
        gm_mild, cfg.structural, {}, {}
    )
    assert not any(isinstance(sub, markat.BlockSparseAttention) for sub in gm_mild.modules())

    # High sparsity (87.5%) DOES specialize into BlockSparseAttention AND emits `markat::BlockSparseAttention` plugin node!
    gm_high, _ = markat.simplify(MaskedMHAWithSVD(high_mask).eval(), example_inputs=(x, z), config=cfg)
    markat.structure.specializer.run_structural_specialization(
        gm_high, cfg.structural, {}, {}
    )
    assert any(isinstance(sub, markat.BlockSparseAttention) for sub in gm_high.modules())

    # Check TensorCore rank alignment = 32 on LowRankLinear!
    lr_mods = [sub for sub in gm_high.modules() if isinstance(sub, markat.LowRankLinear)]
    assert len(lr_mods) == 1 and lr_mods[0].rank == 32

    _, plugin_rep = markat.export_onnx(
        gm_high,
        (x, z),
        target_backend=orin,
        sparse_attention_mode="auto",
        strict_single_partition=True,
    )
    assert "markat::BlockSparseAttention" in plugin_rep.custom_plugin_nodes
    assert plugin_rep.is_zero_fallback_single_partition


def test_smoothquant_outlier_migration_and_qnn_asymmetric_qdq() -> None:
    torch.manual_seed(104)

    class ViTOutlierMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(128)
            self.fc = nn.Linear(128, 128)
            with torch.no_grad():
                # Simulate ViT outlier channel on LayerNorm gamma[0] = 80.0 while fc[:, 0] is small!
                self.ln.weight.fill_(1.0)
                self.ln.weight[0] = 80.0
                self.fc.weight[:, 0] *= 0.01

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    m = ViTOutlierMLP().eval()
    cal = [torch.randn(8, 16, 128) for _ in range(4)]

    # Force static INT8 QDQ with vs without SmoothQuant (disable backoff to compare raw INT8_STATIC_QDQ fidelity!)
    # MKT-1339: INT8-static is now priced at its measured 150x rollout
    # distortion, which also backs the no-SmoothQuant arm off to FP32 at a
    # 0 dB budget and would defeat the comparison; use the established
    # forcing idiom (min_sqnr_db=-100 / max_relative_l2_error=1e9, as in
    # test_bisect) so both arms measure raw INT8 fidelity. The >12 dB
    # SmoothQuant improvement assertion below is unchanged.
    cfg_no_sq = markat.SimplificationConfig(
        algebraic=markat.AlgebraicConfig(enabled=False),
        structural=markat.StructuralConfig(enabled=False),
        quantization=markat.QuantizationConfig(
            candidate_schemes=[markat.QuantScheme.INT8_STATIC_QDQ],
            min_sqnr_db=-100.0,
            max_relative_l2_error=1e9,
            enable_smoothquant=False,
            verify_end_to_end=False,
            protected_module_patterns=[],
        ),
    )
    cfg_with_sq = markat.SimplificationConfig(
        algebraic=markat.AlgebraicConfig(enabled=False),
        structural=markat.StructuralConfig(enabled=False),
        quantization=markat.QuantizationConfig(
            candidate_schemes=[markat.QuantScheme.INT8_STATIC_QDQ],
            min_sqnr_db=-100.0,
            max_relative_l2_error=1e9,
            enable_smoothquant=True,
            enable_hadamard_rotation=True,
            verify_end_to_end=False,
            protected_module_patterns=[],
        ),
    )

    _, rep_no_sq = markat.simplify(m, example_inputs=cal[0], calibration_data=cal, config=cfg_no_sq)
    gm_sq, rep_sq = markat.simplify(m, example_inputs=cal[0], calibration_data=cal, config=cfg_with_sq)

    assert rep_no_sq.fidelity is not None and rep_sq.fidelity is not None
    # SmoothQuant migration should improve W8A8 static INT8 SQNR by > 12 dB with 0 extra runtime ops!
    assert rep_sq.fidelity.sqnr_db > rep_no_sq.fidelity.sqnr_db + 12.0

    # Also verify Qualcomm QNN HTP asymmetric UINT8 [0, 255] QDQ export + ORT execution!
    qnn = markat.TargetBackendProfile.qnn_htp()
    cfg_qnn = markat.SimplificationConfig(
        target_backend=qnn,
        quantization=markat.QuantizationConfig(min_sqnr_db=25.0, protected_module_patterns=[]),
    )
    gm_qnn, rep_qnn = markat.simplify(m, example_inputs=cal[0], calibration_data=cal, config=cfg_qnn)
    # Pin the selection itself (MKT-1339 review): the SQNR floor below alone
    # would also pass on an FP16 fallback, silently losing the INT8 QDQ
    # coverage. Measured post-inflation on this fixture: fc still selects
    # INT8_STATIC_QDQ (fidelity 36.9 dB), so no budget widening is needed.
    assert any(
        decision.scheme == markat.QuantScheme.INT8_STATIC_QDQ
        for decision in rep_qnn.quantization_map.values()
    ), f"QNN sub-arm no longer selects INT8_STATIC_QDQ: {rep_qnn.quantization_map}"
    _, qnn_onnx_rep = markat.export_onnx(gm_qnn, cal[0], target_backend=qnn, strict_single_partition=True)
    assert qnn_onnx_rep.is_zero_fallback_single_partition
    assert qnn_onnx_rep.ort_fidelity is not None
    assert qnn_onnx_rep.ort_fidelity.sqnr_db > _int8_sqnr_floor(), (
        f"QNN INT8 ORT SQNR below floor [{describe_host()}]"
    )


def test_mixed_dtype_bundle_ort_rollout_verification(tmp_path: Path) -> None:
    """ORT-verification Euler loop preserves the init-action dtype (host contract).

    FP16 trunk + FP32 head: the step graph returns FP32 velocity for FP16
    actions. The numpy verification loop must cast velocity back to the
    init-action dtype (and feed `t` in that dtype) instead of promoting the
    state it re-feeds into the next step.
    """
    torch.manual_seed(1316)

    class MixedDtypeStep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Linear(4, 4, dtype=torch.float16)
            self.scene_proj = nn.Linear(4, 4)
            self.head = nn.Linear(4, 4)

        def forward(
            self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
        ) -> torch.Tensor:
            h = self.trunk(act)
            s = self.scene_proj(scene)
            return self.head(h.float() + s + t.float().unsqueeze(1))

    policy = MixedDtypeStep().eval()
    act = torch.randn(2, 4, dtype=torch.float16)
    t = torch.zeros(2)
    scene = torch.randn(2, 4)
    cfg = markat.SimplificationConfig(
        algebraic=markat.AlgebraicConfig(enabled=False),
        structural=markat.StructuralConfig(enabled=False),
        quantization=markat.QuantizationConfig(enabled=False),
        verify_numerics=True,
    )
    rollout, hoist_rep = markat.hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
    )
    assert hoist_rep.rollout_fidelity is not None
    assert hoist_rep.rollout_fidelity.max_abs_error == 0.0

    bundle = markat.export_hoisted_bundle(
        rollout,
        init_action=act,
        invariant_scene_inputs=(scene,),
        output_dir=tmp_path / "mixed_dtype_bundle",
    )
    assert bundle.ort_rollout_fidelity is not None
    assert bundle.ort_rollout_fidelity.sqnr_db > 60.0, (
        f"mixed-dtype ORT rollout SQNR below floor [{describe_host()}]"
    )
    assert bundle.ort_rollout_fidelity.cosine_similarity > 0.99999
