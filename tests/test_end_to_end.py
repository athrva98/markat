"""End-to-end integration tests across torch.fx, torch.export, TorchScript, and zero-input static mode."""

from __future__ import annotations

import torch
import torch.nn as nn

import markat
from markat.cli import _DemoUnoptimizedBlock


def test_full_transformer_simplification_pipeline() -> None:
    torch.manual_seed(40)
    model = _DemoUnoptimizedBlock(seq_len=256, d_model=128, n_heads=4).eval()
    cal = [torch.randn(2, 256, 128) for _ in range(3)]

    cfg = markat.SimplificationConfig(
        unified_egraph_mode=False,
        quantization=markat.QuantizationConfig(min_sqnr_db=28.0),
    )
    gm, report = markat.simplify(model, example_inputs=cal[0], calibration_data=cal, config=cfg)

    assert report.fidelity is not None
    assert report.fidelity.sqnr_db >= 27.75
    assert report.fidelity.cosine_similarity > 0.998
    assert report.flop_reduction_ratio > 0.30
    assert report.memory_compression_ratio > 2.5
    assert len(report.structural_discoveries) >= 2
    assert "Markat Simplification Report" in report.summary()

    # Ensure resulting FX GraphModule runs cleanly on unseen batch sizes
    x_new = torch.randn(4, 256, 128)
    with torch.no_grad():
        out = gm(x_new)
    assert out.shape == (4, 256, 128)


def test_torch_export_frontend() -> None:
    torch.manual_seed(41)

    class ExportableBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(64, 64)
            self.l2 = nn.Linear(64, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x.transpose(1, 2).transpose(1, 2)))

    m = ExportableBlock().eval()
    x = torch.randn(2, 16, 64)
    ep = torch.export.export(m, (x,))

    gm, report = markat.simplify(ep, example_inputs=(x,))
    assert report.fidelity is not None
    assert report.fidelity.sqnr_db > 25.0
    with torch.no_grad():
        out = gm(x)
    assert out.shape == (2, 16, 64)


def test_torchscript_frontend_with_and_without_inputs() -> None:
    torch.manual_seed(42)

    class ScriptableNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(64, 64) * 0.1)
            self.w2 = nn.Parameter(torch.randn(64, 64) * 0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.matmul(torch.matmul(x, self.w1), self.w2)
            return torch.relu(y)

    m = ScriptableNet().eval()
    scripted = torch.jit.script(m)
    x = torch.randn(4, 16, 64)

    # 1. Static TorchScript translation WITHOUT example_inputs!
    cfg_no_quant = markat.SimplificationConfig(
        quantization=markat.QuantizationConfig(enabled=False)
    )
    gm_static, _ = markat.simplify(scripted, example_inputs=None, config=cfg_no_quant)
    with torch.no_grad():
        assert torch.allclose(scripted(x), gm_static(x), atol=1e-4)

    # 2. TorchScript with example_inputs + full pipeline
    gm_dyn, rep_dyn = markat.simplify(scripted, example_inputs=x)
    assert rep_dyn.fidelity is not None
    assert rep_dyn.fidelity.sqnr_db >= 25.5


def test_zero_data_static_mode_simplification() -> None:
    torch.manual_seed(43)
    model = _DemoUnoptimizedBlock(seq_len=128, d_model=128, n_heads=4).eval()

    # Run completely statically (`example_inputs=None`, `calibration_data=None`)!
    gm, report = markat.simplify(model)

    x_test = torch.randn(2, 128, 128)
    with torch.no_grad():
        ref = model(x_test)
        out = gm(x_test)

    fid = markat.FidelityMetrics.compute(ref, out)
    assert fid.cosine_similarity > 0.99
    assert report.after.parameter_bytes < report.before.parameter_bytes
