# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-301 slice 1: residual-stream rotation property, identification, and invariance-gate tests.

The invariance gate is the ticket's acceptance criterion: the transformed model's
FP32 outputs must stay exactly invariant (``max_abs_error < 1e-4``) across a
multi-block transformer pre-quantization, and any fusion that breaks the math
must fail loudly naming the component and the measured max-abs. The mutation
test fuses with a deliberately non-orthogonal matrix and proves the gate bites.
"""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat.quantization.rotations as rotations
from markat.config import QuantScheme, QuantizationConfig
from markat.quantization.planner import run_mixed_precision_quantization
from markat.quantization.rotations import (
    apply_residual_stream_rotations,
    build_sylvester_hadamard,
    rotate_residual_streams,
)

INVARIENCE_TOLERANCE = 1e-4


# ---------------------------------------------------------------------------
# Fixtures: explicit-projection transformer blocks (attention + MLP residual)
# ---------------------------------------------------------------------------


class _GateBlock(nn.Module):
    def __init__(self, dim: int, heads: int, norm: type[nn.Module], fused_qkv: bool = False) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = norm(dim)
        self.qkv = nn.Linear(dim, dim * 3) if fused_qkv else None
        if not fused_qkv:
            self.q = nn.Linear(dim, dim)
            self.k = nn.Linear(dim, dim)
            self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = norm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        if self.qkv is not None:
            q_part, k_part, v_part = self.qkv(h).chunk(3, dim=-1)
            q, k, v = self._heads(q_part), self._heads(k_part), self._heads(v_part)
        else:
            q, k, v = self._heads(self.q(h)), self._heads(self.k(h)), self._heads(self.v(h))
        att = torch.matmul(F.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1), v)
        x = x + self.out(att.transpose(1, 2).flatten(2))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _GateNet(nn.Module):
    """Embedding -> blocks -> final norm -> head: the MKT-301 component shape."""

    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 3, norm: type[nn.Module] = nn.LayerNorm,
                 fused_qkv: bool = False) -> None:
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList([_GateBlock(dim, heads, norm, fused_qkv) for _ in range(blocks)])
        self.norm = norm(dim)
        self.head = nn.Linear(dim, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


def _assert_stream_invariance(reference: torch.Tensor, output: torch.Tensor, component: str) -> None:
    """THE GATE: FP32 outputs must be exactly invariant; failures name the component and the max-abs."""
    max_abs = float((reference - output).abs().max())
    assert max_abs < INVARIENCE_TOLERANCE, (
        f"residual-stream rotation broke FP32 invariance of component {component!r}: "
        f"max_abs_error={max_abs:.6e} >= {INVARIENCE_TOLERANCE:.1e}"
    )


def _traced(net: nn.Module) -> fx.GraphModule:
    net.eval()
    return fx.symbolic_trace(net)


# ---------------------------------------------------------------------------
# Property tests: the Sylvester/Paley Walsh-Hadamard construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 4, 8, 16, 32, 64, 128])
def test_hadamard_is_orthonormal_symmetric_and_proper(dim: int) -> None:
    q = build_sylvester_hadamard(dim)
    assert q is not None and q.shape == (dim, dim)
    eye = torch.eye(dim, dtype=q.dtype)
    assert torch.allclose(q.t() @ q, eye, atol=1e-5), dim
    assert torch.allclose(q @ q.t(), eye, atol=1e-5), dim
    q64 = build_sylvester_hadamard(dim, dtype=torch.float64)
    assert abs(torch.linalg.det(q64).item() - 1.0) < 1e-9, dim  # proper rotation
    if dim >= 4:
        assert torch.allclose(q, q.t(), atol=1e-6), dim  # Sylvester symmetry


@pytest.mark.parametrize("dim", [0, 1, 3, 5, 6, 7, 12, 20, 24, 100])
def test_hadamard_rejects_non_power_of_two(dim: int) -> None:
    assert build_sylvester_hadamard(dim) is None


def test_hadamard_honors_device_and_dtype() -> None:
    q = build_sylvester_hadamard(8, dtype=torch.float64)
    assert q.dtype == torch.float64 and torch.allclose(q.t() @ q, torch.eye(8, dtype=torch.float64), atol=1e-12)


# ---------------------------------------------------------------------------
# Identification: counters, norm kinds, and named skips
# ---------------------------------------------------------------------------


def test_identifies_and_conjugates_layernorm_component_exactly() -> None:
    torch.manual_seed(7)
    net = _GateNet()
    x = torch.randn(2, 16, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert skips == []
    assert len(components) == 1
    record = components[0]
    assert record["anchor"] == "norm"
    assert record["stream_dim"] == 32
    assert record["blocks"] == 6  # 3 blocks x (attention + MLP residual adds)
    assert record["layernorm_fusions"] == 7  # 6 block norms + the final norm
    assert record["fused_linears"] == 19  # 12 branch inputs + 6 writers + 1 head
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, record["anchor"])


def test_identifies_rmsnorm_component_without_mean_centering() -> None:
    torch.manual_seed(8)
    net = _GateNet(norm=nn.RMSNorm)
    x = torch.randn(2, 16, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    assert components[0]["layernorm_fusions"] == 0  # no LayerNorm mean-centering to fuse
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])


def test_all_rmsnorm_and_all_layernorm_stay_exact_across_seeds() -> None:
    for norm, seed in ((nn.LayerNorm, 11), (nn.LayerNorm, 12), (nn.RMSNorm, 13)):
        torch.manual_seed(seed)
        net = _GateNet(norm=norm, blocks=4)
        x = torch.randn(3, 8, 8)
        gm = _traced(net)
        with torch.no_grad():
            reference = gm(x)
        components, skips = rotate_residual_streams(gm)
        assert skips == [] and len(components) == 1, (norm, seed)
        with torch.no_grad():
            output = gm(x)
        _assert_stream_invariance(reference, output, f"{norm.__name__}-seed{seed}")


def test_fused_qkv_projection_is_conjugated_exactly() -> None:
    torch.manual_seed(9)
    net = _GateNet(fused_qkv=True)
    x = torch.randn(2, 16, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    assert components[0]["fused_linears"] == 13  # 2 branch inputs per block (fused q/k/v + fc1) + 6 writers + 1 head
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])


def test_non_power_of_two_stream_dim_skips_by_name() -> None:
    torch.manual_seed(10)
    net = _GateNet(dim=12, heads=3)
    gm = _traced(net)
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert skips == [("norm", "stream_dim_not_power_of_two")]


def test_mixed_norm_kinds_skip_by_name() -> None:
    torch.manual_seed(10)
    net = _GateNet()
    block = net.blocks[1]
    block.ln2 = nn.RMSNorm(32)  # one RMSNorm among LayerNorms: scale/gain mix the matcher must reject
    gm = _traced(net)
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_norm_kind_mix") in skips


def test_missing_out_projection_skips_by_name() -> None:
    class ValueOnlyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(16)
            self.v = nn.Linear(16, 16)
            self.scale = 16**-0.5

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.v(self.ln(x)) * self.scale  # attention collapsed to one projection: no out-proj writer
            return x + q

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = ValueOnlyBlock()
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = self.block(self.embed(x))
            return self.head(self.norm(t))

    gm = _traced(Net().eval())
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_branch_structure") in skips


def test_positional_parameter_add_skips_by_name() -> None:
    from corpus.builders import CORPUS

    torch.manual_seed(14)
    gm = _traced(CORPUS["attention_vit_mha_stack"].build())  # patch -> transpose + pos -> blocks
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_branch_structure") in skips  # the positional add is not a fusable source


def test_branch_internal_norm_of_wrong_width_skips_by_name() -> None:
    class InnerNormBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(16)
            self.fc1 = nn.Linear(16, 16)
            self.inner = nn.LayerNorm(16)  # a second norm inside the branch
            self.inner2 = nn.LayerNorm(16)
            self.fc2 = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(self.ln1(x))
            h = self.inner(h) * self.inner2(h)
            return x + self.fc2(h)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = InnerNormBlock()
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.norm(self.block(self.embed(x))))

    gm = _traced(Net().eval())
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_norm_kind_mix") in skips


def test_branch_internal_non_linear_module_skips_by_name() -> None:
    class ConvMiddleBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(16)
            self.fc1 = nn.Linear(16, 32)
            self.conv = nn.Conv2d(8, 8, 3, padding=1)  # a non-Linear module inside the branch
            self.fc2 = nn.Linear(32, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(self.ln1(x)).reshape(-1, 8, 4)
            h = self.conv(h).reshape(-1, 16)
            return x + self.fc2(h)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = ConvMiddleBlock()
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.norm(self.block(self.embed(x))))

    gm = _traced(Net().eval())
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_branch_structure") in skips


def test_norm_with_non_linear_consumer_skips_by_name() -> None:
    class LeakyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(16)
            self.q = nn.Linear(16, 16)
            self.k = nn.Linear(16, 16)
            self.v = nn.Linear(16, 16)
            self.out = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln1(x)
            h.reshape(-1)  # a non-Linear consumer of the norm value the fold cannot cover
            return x + self.out(self.q(h) + self.k(h) + self.v(h))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = LeakyBlock()
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.norm(self.block(self.embed(x))))

    gm = _traced(Net().eval())
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("block.ln1", "unsupported_stream_consumer") in skips


def test_stream_source_placeholder_skips_by_name() -> None:
    class TokenStream(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(16)
            self.fc1 = nn.Linear(16, 16)
            self.norm_out = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            t = tokens + self.fc1(self.norm_in(tokens))
            return self.head(self.norm_out(t))

    gm = _traced(TokenStream().eval())
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm_out", "unsupported_stream_source") in skips


def test_writer_with_wrong_out_features_skips_by_name() -> None:
    class NarrowWriter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(16)
            self.fc = nn.Linear(16, 8)  # writes an 8-wide value into a 16-wide stream: invalid writer

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc(self.ln(x))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = NarrowWriter()
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.norm(self.block(self.embed(x))))

    gm = _traced(Net().eval())
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("block.fc", "unsupported_branch_structure") in skips


def test_embedding_source_with_bias_less_head_folds_exactly() -> None:
    """Embedding-bound stream and a bias-less head Linear: the Embedding and no-bias fold paths run."""
    torch.manual_seed(30)
    net = _GateNet(blocks=2)
    net.embed = nn.Embedding(50, 32)
    net.head = nn.Linear(32, 6, bias=False)
    net = net.eval()
    idx = torch.randint(0, 50, (2, 16))
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(idx)
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    assert components[0]["fused_linears"] == 13  # 12 branch inputs + 6 writers + 1 head
    with torch.no_grad():
        output = gm(idx)
    _assert_stream_invariance(reference, output, components[0]["anchor"])
    assert net.head.bias is None  # the bias-less head fold path exercised


def test_embedding_source_with_two_bias_less_heads_folds_exactly_multi_head() -> None:
    """Two head Linears sharing the final norm: both fold, the graph keeps both output paths."""

    class _TwoHeadNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(50, 32)
            self.blocks = nn.ModuleList([_GateBlock(32, 4, nn.LayerNorm) for _ in range(2)])
            self.norm = nn.LayerNorm(32)
            self.head = nn.Linear(32, 6, bias=False)
            self.head_b = nn.Linear(32, 6, bias=False)

        def forward(self, x_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            tokens = self.embed(x_idx)
            for block in self.blocks:
                tokens = block(tokens)
            mean = self.norm(tokens).mean(dim=1)
            return self.head(mean), self.head_b(mean)

    torch.manual_seed(31)
    net = _TwoHeadNet().eval()
    idx = torch.randint(0, 50, (2, 16))
    gm = _traced(net)
    with torch.no_grad():
        reference_a, reference_b = gm(idx)
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    assert components[0]["fused_linears"] == 14  # 12 branch inputs + 6 writers + 2 heads
    with torch.no_grad():
        out_a, out_b = gm(idx)
    _assert_stream_invariance(reference_a, out_a, components[0]["anchor"])
    _assert_stream_invariance(reference_b, out_b, components[0]["anchor"])


def test_patch_embed_with_positional_add_and_mlp_blocks_skips_by_name() -> None:
    """Conv patch-embed + positional add + MLP-only residual blocks: the walk names the conv writer."""

    class PatchMLPBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim * 2)
            self.fc2 = nn.Linear(dim * 2, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(F.gelu(self.fc1(self.ln(x))))

    class PatchPosNet(nn.Module):
        def __init__(self, dim: int = 32, blocks: int = 2) -> None:
            super().__init__()
            self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
            self.pos = nn.Parameter(torch.zeros(1, 16, dim))
            self.blocks = nn.ModuleList([PatchMLPBlock(dim) for _ in range(blocks)])
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, 6)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            tokens = self.patch(x).flatten(2).transpose(1, 2) + self.pos
            for block in self.blocks:
                tokens = block(tokens)
            return self.head(self.norm(tokens).mean(dim=1))

    torch.manual_seed(32)
    gm = _traced(PatchPosNet().eval())
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_branch_structure") in skips


def test_apply_on_a_model_without_components_emits_nothing() -> None:
    from corpus.builders import CORPUS

    torch.manual_seed(31)
    gm = _traced(CORPUS["attention_bert_manual_mha"].build())  # no final norm: no anchored component
    events = apply_residual_stream_rotations(gm)
    assert events == []


def test_model_without_final_norm_yields_no_components() -> None:
    from corpus.builders import CORPUS

    torch.manual_seed(15)
    gm = _traced(CORPUS["attention_bert_manual_mha"].build())  # blocks feed the head directly
    components, skips = rotate_residual_streams(gm)
    assert components == [] and skips == []


def test_head_chain_folds_only_the_norm_adjacent_linear() -> None:
    class Chained(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = _GateBlock(16, 2, nn.LayerNorm)
            self.norm = nn.LayerNorm(16)
            self.proj = nn.Linear(16, 16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = self.block(self.embed(x))
            return self.head(self.proj(self.norm(t)))

    torch.manual_seed(16)
    net = Chained().eval()
    x = torch.randn(2, 8, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)
        head_before = net.head.weight.detach().clone()
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    assert components[0]["fused_linears"] == 7  # 3 inputs + writer + embed + proj; NOT the chained head
    assert torch.equal(net.head.weight.detach(), head_before)  # the chained head consumes proj's output
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])


# ---------------------------------------------------------------------------
# THE INVARIANCE GATE and the failing-first mutation
# ---------------------------------------------------------------------------


def test_invariance_gate_passes_on_the_honest_fusion() -> None:
    torch.manual_seed(21)
    net = _GateNet(blocks=4)
    x = torch.randn(2, 16, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert skips == []
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])


def test_mutation_non_orthogonal_q_fails_the_named_gate(monkeypatch) -> None:
    """Failing-first: fusing a NON-orthogonal matrix must fail the gate loudly."""
    torch.manual_seed(22)
    net = _GateNet(blocks=3)
    x = torch.randn(2, 16, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)

    def non_orthogonal(dim: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32):
        generator = torch.Generator().manual_seed(999)
        matrix = torch.randn(dim, dim, generator=generator)
        return (matrix / matrix.norm()).to(dtype)  # scaled random: Q^T Q != I

    monkeypatch.setattr(rotations, "build_sylvester_hadamard", non_orthogonal)
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and components[0]["anchor"] == "norm"  # the mutation still "fused"
    with torch.no_grad():
        output = gm(x)
    with pytest.raises(AssertionError) as excinfo:
        _assert_stream_invariance(reference, output, components[0]["anchor"])
    message = str(excinfo.value)
    assert "component 'norm'" in message
    assert "max_abs_error=" in message
    # and the mutated fusion is not merely rounding-level wrong: the gate names a real break
    max_abs = float((reference - output).abs().max())
    assert max_abs > 1e-2


def test_mutation_orthogonal_but_not_hadamard_stays_exact(monkeypatch) -> None:
    """A different orthonormal Q is equally exact: the gate's source is orthogonality, not the spelling."""
    torch.manual_seed(23)
    net = _GateNet(blocks=2)
    x = torch.randn(2, 16, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)

    def random_orthogonal(dim: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32):
        generator = torch.Generator().manual_seed(321)
        a = torch.randn(dim, dim, generator=generator, dtype=torch.float64)
        q, r = torch.linalg.qr(a)
        return (q * torch.sign(torch.diagonal(r))).to(dtype)  # Haar-like orthonormal

    monkeypatch.setattr(rotations, "build_sylvester_hadamard", random_orthogonal)
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and components[0]["anchor"] == "norm"
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])


# ---------------------------------------------------------------------------
# Pre-pass wiring (opt-in flag on QuantizationConfig)
# ---------------------------------------------------------------------------


def _planner_events(net: nn.Module, x: torch.Tensor, **flag: bool) -> list:
    gm = _traced(net)
    config = QuantizationConfig(
        candidate_schemes=[QuantScheme.FP32], verify_end_to_end=False, **flag
    )
    return run_mixed_precision_quantization(gm, config)


def test_planner_flag_is_opt_in_and_emits_the_rotation_event() -> None:
    torch.manual_seed(24)
    net = _GateNet(blocks=2).eval()
    x = torch.randn(2, 16, 8)
    assert QuantizationConfig().enable_residual_rotation is False  # opt-in default
    assert [e.rule_name for e in _planner_events(net, x)] == []
    events = _planner_events(net, x, enable_residual_rotation=True)
    assert [e.rule_name for e in events] == ["residual_stream_rotation"]
    assert events[0].phase == "outlier_smoothing"
    assert "0 inserted operators" in events[0].description


def test_pre_pass_honors_skip_rewrites() -> None:
    torch.manual_seed(25)
    net = _GateNet(blocks=1).eval()
    gm = _traced(net)
    locked = "outlier_smoothing:residual_stream_rotation:0"
    assert apply_residual_stream_rotations(gm, skip_rewrites={locked}) == []
    events = apply_residual_stream_rotations(gm)
    assert len(events) == 1 and events[0].rewrite_id.startswith("outlier_smoothing:residual_stream_rotation:")


def test_no_inserted_operators_and_no_new_graph_nodes() -> None:
    torch.manual_seed(26)
    net = _GateNet(blocks=2).eval()
    x = torch.randn(2, 16, 8)
    gm = _traced(net)
    before = len(list(gm.graph.nodes))
    modules_before = {name: type(mod) for name, mod in gm.named_modules()}
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    assert len(list(gm.graph.nodes)) == before  # zero graph surgery: weights only
    modules_after = {name: type(mod) for name, mod in gm.named_modules()}
    swapped = {
        name
        for name, kind in modules_before.items()
        if kind in (nn.LayerNorm, nn.RMSNorm) and modules_after.get(name) is not kind
    }
    assert len(swapped) == components[0]["layernorm_fusions"]  # every swap is a counted fusion


def test_final_norm_aux_consumer_skips_and_outputs_unchanged() -> None:
    """BLOCKING-1 regression: an unfolded consumer of the final norm must reject the anchor.

    The aux branch reads the norm's raw (post-swap, Q^T-space) values when the
    component fuses, so the anchor must be rejected by name and every model
    output must stay byte-identical to the un-rotated model.
    """
    torch.manual_seed(40)

    class AuxOnNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = _GateBlock(16, 2, nn.LayerNorm)
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m = self.norm(self.block(self.embed(x)))
            aux = torch.cat([m, m], dim=-1)  # aux consumer of the final norm, emitted before the head
            return self.head(m), aux

    net = AuxOnNorm().eval()
    x = torch.randn(2, 8, 8)
    gm = _traced(net)
    with torch.no_grad():
        ref_main, ref_aux = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_stream_consumer") in skips
    with torch.no_grad():
        out_main, out_aux = gm(x)
    assert torch.equal(out_main, ref_main)
    assert torch.equal(out_aux, ref_aux)


def test_intermediate_stream_aux_consumer_skips_and_outputs_unchanged() -> None:
    """BLOCKING-2 regression: a third consumer of an intermediate stream node must reject the anchor.

    Multi-exit models (Swin stage outputs, DETR aux heads) read intermediate
    residual-stream nodes; those read Q^T-space values once the component
    fuses, so any extra consumer must reject the anchor by name.
    """
    torch.manual_seed(41)

    class AuxOnStream(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.blocks = nn.ModuleList([_GateBlock(16, 2, nn.LayerNorm) for _ in range(2)])
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)
            self.aux = nn.Linear(16, 3)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            t = self.embed(x)
            t = self.blocks[0](t)
            aux = self.aux(t)  # third consumer of the intermediate stream node
            t = self.blocks[1](t)
            return self.head(self.norm(t)), aux

    net = AuxOnStream().eval()
    x = torch.randn(2, 8, 8)
    gm = _traced(net)
    with torch.no_grad():
        ref_main, ref_aux = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_stream_consumer") in skips
    with torch.no_grad():
        out_main, out_aux = gm(x)
    assert torch.equal(out_main, ref_main)
    assert torch.equal(out_aux, ref_aux)


def test_tied_weights_skip_by_name() -> None:
    """GPT-2-style tying (lm_head.weight is wte.weight) would fold one storage twice: skip by name."""
    torch.manual_seed(50)
    net = _GateNet(dim=16, heads=2, blocks=1)
    net.embed = nn.Embedding(50, 16)
    net.head = nn.Linear(16, 50, bias=False)
    net.head.weight = net.embed.weight  # one Parameter object, two fold roles
    net = net.eval()
    idx = torch.randint(0, 50, (2, 8))
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(idx)
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "tied_weights_unsupported") in skips
    with torch.no_grad():
        output = gm(idx)
    assert torch.equal(reference, output)  # untouched: no partial fold


def test_branch_bfs_without_inputs_names_the_skip() -> None:
    """A writer call with no inputs exhausts the BFS without a norm: named skip, no assertion."""
    gm = fx.GraphModule(nn.Module(), fx.Graph())
    gm.fc = nn.Linear(4, 4)
    node = gm.graph.call_module("fc", args=())
    gm.graph.output(node)
    gm.recompile()
    norm, inputs, reason = rotations._branch_norm_and_inputs(node, {"fc": gm.fc}, 4)
    assert (norm, inputs, reason) == (None, [], "unsupported_branch_structure")


def test_anchored_heads_never_returns_mid_graph_norms() -> None:
    """Only the final norm anchors; no branch-input Linear is ever a head (non-blocking (e))."""
    torch.manual_seed(60)
    net = _GateNet(blocks=3)
    gm = _traced(net)
    modules = dict(gm.named_modules())
    anchors, rejected = rotations._anchored_heads(gm, modules)
    assert rejected == []
    assert [(a.name, [str(h.target) for h in heads]) for a, heads in anchors] == [("norm", ["head"])]
    # heads ∩ branch-inputs == ∅: a mid-graph norm is never an anchor and a branch
    # input Linear is never collected as a head (q/k/v/fc1 live under blocks.*)
    head_names = {h for _, heads in anchors for h in map(str, (h.target for h in heads))}
    assert all(not name.startswith("blocks.") for name in head_names)


def test_raw_output_edge_from_final_norm_skips() -> None:
    """BLOCKING regression: a raw norm-value edge straight to a graph output must reject the anchor.

    The returned features read the norm's raw post-swap (Q^T-space) values once
    the component fuses, so both the flatten-spelled and identity-spelled raw
    edges must reject the anchor by name and leave every output byte-identical.
    """
    for spelled, raw in ((lambda z: z.flatten(1), "flatten"), (lambda z: z, "identity")):

        class RawEdgeNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Linear(8, 16)
                self.block = _GateBlock(16, 2, nn.LayerNorm)
                self.norm = nn.LayerNorm(16)
                self.head = nn.Linear(16, 4)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                z = self.norm(self.block(self.embed(x)))
                return spelled(z), self.head(z)

        torch.manual_seed(70)
        net = RawEdgeNet().eval()
        x = torch.randn(2, 8, 8)
        gm = _traced(net)
        with torch.no_grad():
            ref_features, ref_logits = gm(x)
        components, skips = rotate_residual_streams(gm)
        assert components == [], raw
        assert ("norm", "unsupported_stream_consumer") in skips, raw
        with torch.no_grad():
            out_features, out_logits = gm(x)
        assert torch.equal(out_features, ref_features), raw
        assert torch.equal(out_logits, ref_logits), raw


def test_shared_head_module_at_two_call_sites_skips() -> None:
    """BLOCKING regression: one head module applied at two call sites folds its weight twice."""
    torch.manual_seed(71)

    class SharedHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = _GateBlock(16, 2, nn.LayerNorm)
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m = self.norm(self.block(self.embed(x)))
            return self.head(m), self.head(m)  # one module, two call sites

    net = SharedHead().eval()
    x = torch.randn(2, 8, 8)
    gm = _traced(net)
    with torch.no_grad():
        ref_a, ref_b = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "tied_weights_unsupported") in skips
    with torch.no_grad():
        out_a, out_b = gm(x)
    assert torch.equal(out_a, ref_a)
    assert torch.equal(out_b, ref_b)


def test_minimal_residual_branch_dual_role_folds_exactly() -> None:
    """The minimal branch x + fc(ln1(x)): fc is the block's reader AND writer.

    The dual role composes exactly (Q^T P W diag(gamma) Q), so the component
    must fuse — not no-op as a tied_weights_unsupported skip.
    """
    torch.manual_seed(80)

    class MinimalBranch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.ln1 = nn.LayerNorm(16)
            self.fc = nn.Linear(16, 16)
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = self.embed(x)
            t = t + self.fc(self.ln1(t))
            return self.head(self.norm(t))

    net = MinimalBranch().eval()
    x = torch.randn(2, 8, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    assert components[0]["fused_linears"] == 3  # fc (reader+writer) + head + embed
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])
    assert torch.allclose(reference, output, atol=1e-6)


def test_shared_fc_spanning_two_blocks_skips_by_name() -> None:
    """Negative control on the dual-role shape: one fc shared by two blocks still rejects."""
    torch.manual_seed(81)

    class TwoBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.ln1 = nn.LayerNorm(16)
            self.ln2 = nn.LayerNorm(16)
            self.fc = nn.Linear(16, 16)
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            t = self.embed(x)
            t = t + self.fc(self.ln1(t))
            t = t + self.fc(self.ln2(t))
            return self.head(self.norm(t))

    net = TwoBlock().eval()
    x = torch.randn(2, 8, 8)
    gm = _traced(net)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "tied_weights_unsupported") in skips
    with torch.no_grad():
        output = gm(x)
    assert torch.equal(reference, output)  # untouched: no partial fold
