# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-301 slice 2: FastWalshHadamard operator and nonlinearity-boundary insertion.

Slice 1 conjugates residual streams by folding the Sylvester Walsh-Hadamard
matrix into weights, which only works while every op between Linears is
linear; a stream nonlinearity (an intervening ``F.gelu``/``F.silu`` between
residual blocks) made slice 1 skip the whole component. Slice 2 adds:

- the explicit O(D log D) butterfly operator (``markat.fwht``), registered in
  the canonical op registry, exportable to pure-ATen ONNX and executable by
  ONNX Runtime;
- insertion logic: where a stream nonlinearity blocks static absorption, the
  pass inserts an ``(FWHT, FWHT)`` counter-rotation pair around it so the
  nonlinearity sees the original basis and the folded consumers keep the
  rotated one. ``FWHT`` is symmetric orthonormal, hence exactly self-inverse:
  the inserted pair is value-transparent pre-quantization;
- a measured cost gate: pairs are inserted only when the component's
  static-INT8 (W8A8) end-to-end SQNR improves by more than a configurable
  threshold (default 3 dB), measured on a fixed calibration batch — never a
  wall-clock estimate.

Both mutations are failing-first: forcing a non-self-inverse transform must
fail the invariance gate loudly, and forcing insertion when the measured SQNR
gain is below the threshold must be refused by the gate.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import markat.fwht as fwht_module
from markat.config import QuantScheme, QuantizationConfig
from markat.quantization.planner import run_mixed_precision_quantization
from markat.quantization.rotations import (
    build_sylvester_hadamard,
    rotate_residual_streams,
)

INVARIENCE_TOLERANCE = 1e-4

#: The gate's default threshold; the insertion decision must be identical to
#: the recorded one at this threshold.
DEFAULT_GATE_DB = 3.0


# ---------------------------------------------------------------------------
# Fixtures: a transformer whose residual stream crosses F.gelu between blocks
# ---------------------------------------------------------------------------


class _NonlinearBlock(nn.Module):
    """Explicit-projection attention + MLP block (slice-1 shape internally)."""

    def __init__(self, dim: int, heads: int, norm: type[nn.Module] = nn.RMSNorm) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = norm(dim)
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
        q, k, v = self._heads(self.q(h)), self._heads(self.k(h)), self._heads(self.v(h))
        att = torch.matmul(F.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1), v)
        x = x + self.out(att.transpose(1, 2).flatten(2))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _NonlinearStreamNet(nn.Module):
    """Embedding -> [block -> stream activation]* -> final norm -> head.

    The stream activation between blocks is what prevented static absorption:
    slice 1 skipped this whole shape. ``heavy=True`` plants per-channel
    outliers (the shape the Hadamard conjugation exists to spread) so the
    measured static-INT8 SQNR gain clears the gate threshold with margin.
    """

    def __init__(
        self,
        dim: int = 32,
        heads: int = 4,
        blocks: int = 3,
        act: str = "gelu",
        heavy: bool = False,
        norm: type[nn.Module] = nn.RMSNorm,
    ) -> None:
        super().__init__()
        self.act = act
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList(_NonlinearBlock(dim, heads, norm) for _ in range(blocks))
        self.norm = norm(dim)
        self.head = nn.Linear(dim, 6)
        if heavy:
            with torch.no_grad():
                # Embedding-row outliers (writer-output activation outliers: the
                # per-tensor output grid of the folded embed is relieved by sqrt(D))
                # plus a moderate RMSNorm gain outlier (x3: the realistic scale —
                # gains fold into reader weights; per-channel weight grids keep the
                # tax small while the activation grids are rescued). Measured
                # static-INT8 end-to-end gain: 7.0-7.6 dB across seeds.
                rows = [0, dim // 2] if dim < 12 else [3, 11]
                self.embed.weight[rows[0]] *= 100.0
                self.embed.weight[rows[1]] *= 70.0
                for block in self.blocks:
                    block.ln1.weight[rows[0]] *= 3.0
                self.norm.weight[rows[0]] *= 3.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
            if self.act == "gelu":
                tokens = F.gelu(tokens)
            else:
                tokens = F.silu(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


def _assert_stream_invariance(reference: torch.Tensor, output: torch.Tensor, component: str) -> None:
    """THE GATE: FP32 outputs must be exactly invariant (same gate as slice 1)."""
    max_abs = float((reference - output).abs().max())
    assert max_abs < INVARIENCE_TOLERANCE, (
        f"FWHT insertion broke FP32 invariance of component {component!r}: "
        f"max_abs_error={max_abs:.6e} >= {INVARIENCE_TOLERANCE:.1e}"
    )


def _traced(net: nn.Module) -> fx.GraphModule:
    net.eval()
    return fx.symbolic_trace(net)


def _batches(x: torch.Tensor) -> list[tuple[torch.Tensor, ...]]:
    return [(x,), (x * 0.5 + 0.25,)]


def _fwht_submodules(gm: fx.GraphModule) -> list[str]:
    from markat.fwht import FastWalshHadamard

    return [name for name, mod in gm.named_modules() if type(mod) is FastWalshHadamard]


# ---------------------------------------------------------------------------
# The operator: butterfly correctness, self-inverse, FLOP accounting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [4, 8, 16, 32, 64, 128])
def test_fwht_matches_the_sylvester_matrix_and_is_self_inverse(dim: int) -> None:
    q = build_sylvester_hadamard(dim)
    assert q is not None
    x = torch.randn(3, 7, dim, generator=torch.Generator().manual_seed(dim))
    assert torch.allclose(fwht_module.fast_fwht(x), (x.reshape(-1, dim) @ q.t()).reshape(x.shape), atol=1e-5), dim
    assert torch.allclose(fwht_module.fast_fwht(fwht_module.fast_fwht(x)), x, atol=1e-6), dim


def test_fwht_is_self_inverse_for_the_base_case_too() -> None:
    """dim==2's pure Sylvester matrix is symmetric; only the det-adjusted fold variant differs."""
    x = torch.randn(5, 2, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(fwht_module.fast_fwht(fwht_module.fast_fwht(x)), x, atol=1e-6)


def test_fwht_rejects_non_power_of_two_and_tiny_dims() -> None:
    with pytest.raises(ValueError, match="power-of-two"):
        fwht_module.fast_fwht(torch.randn(3, 12))
    with pytest.raises(ValueError, match="power-of-two"):
        fwht_module.fast_fwht(torch.randn(2, 1))
    with pytest.raises(ValueError, match="power-of-two"):
        fwht_module.FastWalshHadamard(12)
    with pytest.raises(ValueError, match="dim == 2"):  # not slice 1's fold matrix
        fwht_module.FastWalshHadamard(2)


def test_fwht_module_matches_function_and_honors_layout() -> None:
    from markat.fwht import FastWalshHadamard

    module = FastWalshHadamard(16)
    x = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(9))
    assert torch.allclose(module(x), fwht_module.fast_fwht(x), atol=0.0)
    assert module.extra_repr() == "dim=16"
    assert module._markat_is_leaf is True
    # non-contiguous input (transposed leading dims) stays exact
    transposed = x.transpose(0, 1)
    assert torch.allclose(module(transposed), fwht_module.fast_fwht(transposed.contiguous()), atol=1e-6)


def test_fwht_flop_accounting_is_d_log_d_adds_per_token() -> None:
    from markat.fwht import FastWalshHadamard

    module = FastWalshHadamard(32)
    assert module.estimate_flops([(2, 5, 32)]) == pytest.approx(2 * 5 * 32 * math.log2(32))
    assert module.estimate_flops([(32,)]) == pytest.approx(32 * math.log2(32))
    assert module.estimate_flops([]) == 0.0


def test_fwht_registry_descriptor_and_cost_model_pricing() -> None:
    from markat.cost_model import RooflineCostModel
    from markat.fwht import FastWalshHadamard
    from markat.frontend.metadata import propagate_metadata
    from markat.ir import OP_REGISTRY, lookup_op

    descriptor = OP_REGISTRY["fwht"]
    assert descriptor.module_targets == (FastWalshHadamard,)
    assert descriptor.liftable is False  # composite ATen chain: no e-graph lowering
    assert descriptor.layout_only is False  # it CHANGES element values
    assert descriptor.flops_fn is not None
    assert descriptor.flops_fn([(2, 3, 16)]) == pytest.approx(2 * 3 * 16 * math.log2(16))
    assert descriptor.flops_fn([(2, 3, 12)]) == 0.0  # non-power-of-two: no valid estimate
    assert descriptor.flops_fn([]) == 0.0
    assert descriptor.flops_fn([None]) == 0.0

    class _FwhtOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fwht = FastWalshHadamard(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fwht(x)

    # symbolic_trace inlines this leaf's composite forward, so the call_module
    # spelling is exercised on a hand-built graph with declared shape metadata.
    gm = fx.GraphModule(nn.Module(), fx.Graph())
    gm.fwht = FastWalshHadamard(8)
    x = gm.graph.placeholder("x")
    with gm.graph.inserting_after(x):
        node = gm.graph.call_module("fwht", args=(x,))
    gm.graph.output(node)
    gm.recompile()
    node.meta["markat_shape"] = (1, 8)
    x.meta["markat_shape"] = (1, 8)
    modules = dict(gm.named_modules())
    assert lookup_op(node, modules) is descriptor
    flops, _mem = RooflineCostModel().estimate_node_cost(node, modules)
    assert flops == pytest.approx(1 * 8 * math.log2(8))


# ---------------------------------------------------------------------------
# Insertion: identification upgrade, exactness, gate refusals
# ---------------------------------------------------------------------------


def test_stream_nonlinearity_skips_without_insertion() -> None:
    """Slice-1 behavior is preserved verbatim when the flag is off."""
    torch.manual_seed(301)
    gm = _traced(_NonlinearStreamNet(heavy=True))
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(gm)
    assert components == []
    assert ("norm", "unsupported_stream_source") in skips
    assert _fwht_submodules(gm) == []
    with torch.no_grad():
        assert torch.equal(gm(x), reference)  # untouched: no partial fold


def test_insertion_on_outlier_heavy_net_is_value_exact_and_measured() -> None:
    torch.manual_seed(302)
    net = _NonlinearStreamNet(heavy=True)
    gm = _traced(net)
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert skips == [], skips
    assert len(components) == 1
    record = components[0]
    assert record["stream_dim"] == 32
    assert record["blocks"] == 6  # 3 blocks x (attention + MLP residual adds)
    assert record["inserted_fwht"] == 6  # one (FWHT, FWHT) pair per stream gelu
    assert len(_fwht_submodules(gm)) == 6
    assert record["sqnr_with_db"] - record["sqnr_without_db"] > DEFAULT_GATE_DB
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, record["anchor"])


def test_insertion_without_calibration_batches_refuses_by_name() -> None:
    torch.manual_seed(303)
    gm = _traced(_NonlinearStreamNet(heavy=True))
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(gm, enable_fwht_insertion=True)
    assert components == []
    assert ("norm", "fwht_gate_unmeasured") in skips
    assert _fwht_submodules(gm) == []
    with torch.no_grad():
        assert torch.equal(gm(x), reference)


def test_gate_refuses_when_measured_sqnr_gain_is_small() -> None:
    """An outlier-light stream gains too little static-INT8 SQNR: no insertion."""
    torch.manual_seed(311)
    gm = _traced(_NonlinearStreamNet(heavy=False))
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "fwht_gain_below_threshold") in skips
    assert _fwht_submodules(gm) == []
    with torch.no_grad():
        assert torch.equal(gm(x), reference)


def test_cost_gate_mutation_forcing_insertion_below_threshold() -> None:
    """Failing-first: bypassing the gate must insert, proving the gate refuses.

    The refusal half asserts the gate is what withholds the pairs on an
    outlier-light stream; the mutation half (gate forced to approve) asserts
    the same test can detect insertion when it happens.
    """
    import markat.quantization.rotations as rotations

    torch.manual_seed(311)
    net = _NonlinearStreamNet(heavy=False)
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)

    gm = _traced(net)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "fwht_gain_below_threshold") in skips
    assert _fwht_submodules(gm) == []

    def forced(*_args: object, **_kwargs: object) -> tuple[bool, float, float]:
        return True, float("-inf"), float("-inf")

    mutated = _traced(net)
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(rotations, "_fwht_insertion_gate", forced)
        components, skips = rotate_residual_streams(
            mutated,
            enable_fwht_insertion=True,
            fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
            calibration_batches=_batches(x),
        )
    assert skips == [] and len(components) == 1
    assert components[0]["inserted_fwht"] == 6
    assert len(_fwht_submodules(mutated)) == 6


def test_invariance_mutation_broken_pair_fails_the_named_gate() -> None:
    """Failing-first: a non-self-inverse FWHT pair must fail the invariance gate.

    The measured cost gate itself refuses a broken pair (its gain measurement
    collapses), so the mutation also forces the gate to isolate the invariance
    assertion: even with insertion approved, the transformed model's outputs
    must stay exact, and this mutation makes them not.
    """
    import markat.quantization.rotations as rotations

    torch.manual_seed(302)
    net = _NonlinearStreamNet(heavy=True)
    gm = _traced(net)
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)
    with torch.no_grad():
        reference = gm(x)

    original = fwht_module._fwht_with_dim

    def unnormalized(x: torch.Tensor, dim: int) -> torch.Tensor:  # pair becomes D * I, not I
        return original(x, dim) * float(dim) ** 0.5

    def forced(*_args: object, **_kwargs: object) -> tuple[bool, float, float]:
        return True, float("-inf"), float("-inf")

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(fwht_module, "_fwht_with_dim", unnormalized)
        patcher.setattr(rotations, "_fwht_insertion_gate", forced)
        components, skips = rotate_residual_streams(
            gm,
            enable_fwht_insertion=True,
            fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
            calibration_batches=_batches(x),
        )
        assert skips == [] and components[0]["inserted_fwht"] == 6  # the mutation still "inserted"
        with torch.no_grad():
            output = gm(x)
    with pytest.raises(AssertionError) as excinfo:
        _assert_stream_invariance(reference, output, components[0]["anchor"])
    message = str(excinfo.value)
    assert "component 'norm'" in message
    assert "max_abs_error=" in message
    assert float((reference - output).abs().max()) > 1e-2  # a real break, not rounding


# ---------------------------------------------------------------------------
# Power-of-two dim handling and guard rails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [16, 32])
def test_insertion_is_exact_across_power_of_two_dims(dim: int) -> None:
    torch.manual_seed(307)
    net = _NonlinearStreamNet(dim=dim, heads=1, blocks=2, heavy=True)
    gm = _traced(net)
    torch.manual_seed(2)
    x = torch.randn(2, 8, 8)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert skips == [], skips
    assert components[0]["inserted_fwht"] == 4  # 2 boundaries x 2 ops
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])


@pytest.mark.parametrize("dim", [4, 8])
def test_forced_insertion_is_exact_on_small_power_of_two_dims(dim: int) -> None:
    """The pair's exactness is threshold-independent; tiny streams gain too little
    static-INT8 SQNR for the default gate, so exactness is asserted on forced runs."""
    torch.manual_seed(307)
    net = _NonlinearStreamNet(dim=dim, heads=1, blocks=2, heavy=True)
    gm = _traced(net)
    torch.manual_seed(2)
    x = torch.randn(2, 8, 8)
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(
        gm, enable_fwht_insertion=True, calibration_batches=_batches(x), _force_insertion=True
    )
    assert skips == [] and components[0]["inserted_fwht"] == 4
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])


def test_non_power_of_two_stream_dim_still_skips_by_name() -> None:
    torch.manual_seed(308)
    gm = _traced(_NonlinearStreamNet(dim=12, heads=3))
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(torch.randn(2, 8, 8)),
    )
    assert components == []
    assert ("norm", "stream_dim_not_power_of_two") in skips


def test_dim_two_stream_boundaries_skip_by_name() -> None:
    """dim==2's det-adjusted fold matrix is not the symmetric FWHT matrix: refuse insertion."""
    torch.manual_seed(309)
    gm = _traced(_NonlinearStreamNet(dim=2, heads=1, blocks=2, heavy=True))
    x = torch.randn(2, 8, 8, generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "fwht_dim_unsupported") in skips
    with torch.no_grad():
        assert torch.equal(gm(x), reference)


def test_mid_stream_output_consumer_skips() -> None:
    """A raw edge from a BETWEEN-blocks nonlinearity to a model output rejects the anchor."""

    class MidAuxNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.blocks = nn.ModuleList([_NonlinearBlock(16, 2) for _ in range(2)])
            self.norm = nn.RMSNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            tokens = self.embed(x)
            tokens = self.blocks[0](tokens)
            activated = F.gelu(tokens)
            tokens = self.blocks[1](activated)
            return self.head(self.norm(tokens).mean(dim=1)), activated  # raw output edge

    torch.manual_seed(321)
    gm = _traced(MidAuxNet().eval())
    torch.manual_seed(2)
    x = torch.randn(2, 8, 8)
    with torch.no_grad():
        ref_main, ref_aux = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "unsupported_stream_consumer") in skips
    with torch.no_grad():
        out_main, out_aux = gm(x)
    assert torch.equal(out_main, ref_main) and torch.equal(out_aux, ref_aux)


def test_nested_stream_activation_with_inner_output_edge_skips() -> None:
    """A raw output edge from a nonlinearity INSIDE an absorbed run (nested spelling)
    must also reject the anchor via the in-loop absorb guard."""

    class NestedAuxNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.blocks = nn.ModuleList([_NonlinearBlock(16, 2) for _ in range(2)])
            self.norm = nn.RMSNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            tokens = self.embed(x)
            tokens = self.blocks[0](tokens)
            inner = F.gelu(tokens)
            outer = F.gelu(inner)  # the stream value the next block reads
            tokens = self.blocks[1](outer)
            return self.head(self.norm(tokens).mean(dim=1)), inner  # raw inner edge

    torch.manual_seed(322)
    gm = _traced(NestedAuxNet().eval())
    torch.manual_seed(2)
    x = torch.randn(2, 8, 8)
    with torch.no_grad():
        ref_main, ref_aux = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "unsupported_stream_consumer") in skips
    with torch.no_grad():
        out_main, out_aux = gm(x)
    assert torch.equal(out_main, ref_main) and torch.equal(out_aux, ref_aux)


def test_insert_fwht_pairs_raises_on_non_node_boundary() -> None:
    """The defensive raise stands without ``-O`` (asserts would be stripped): a non-node
    stream boundary can never be wrapped, and identification should never produce one."""
    import markat.quantization.rotations as rotations
    from markat.fwht import FastWalshHadamard

    gm = fx.GraphModule(nn.Module(), fx.Graph())
    gm.fwht = FastWalshHadamard(8)
    bad = gm.graph.call_function(F.gelu, args=(None,))  # args[0] is not an fx.Node
    gm.recompile()
    with pytest.raises(RuntimeError, match="non-node stream boundary"):
        rotations._insert_fwht_pairs(gm, "norm", [bad], 8)


def test_aux_linear_tap_on_absorbed_nonlinearity_refuses() -> None:
    """Round-1 BLOCKING regression: a MID-GRAPH tap on an ABSORBED stream nonlinearity
    (an aux Linear whose result is a second graph output) must refuse the component.

    The tap reads original-basis values; silently redirecting it to the
    post-rotation output corrupts it while the main output stays exact, so any
    consumer outside the stream boundary must reject the anchor by name and
    leave every output byte-identical.
    """

    class AuxTapOnFinalGelu(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.blocks = nn.ModuleList([_NonlinearBlock(16, 2) for _ in range(2)])
            self.norm = nn.RMSNorm(16)
            self.head = nn.Linear(16, 4)
            self.aux = nn.Linear(16, 3)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            tokens = self.embed(x)
            tokens = self.blocks[0](tokens)
            tokens = F.gelu(tokens)
            tokens = self.blocks[1](tokens)
            activated = F.gelu(tokens)  # final stream gelu: absorbed at the top of the walk
            features = self.norm(activated).mean(dim=1)
            return self.head(features), self.aux(activated)  # aux tap on the absorbed gelu

    torch.manual_seed(402)
    gm = _traced(AuxTapOnFinalGelu().eval())
    torch.manual_seed(2)
    x = torch.randn(2, 8, 8)
    with torch.no_grad():
        ref_main, ref_aux = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == [], components
    assert ("norm", "unsupported_stream_consumer") in skips
    assert _fwht_submodules(gm) == []
    with torch.no_grad():
        out_main, out_aux = gm(x)
    assert torch.equal(out_main, ref_main)
    assert torch.equal(out_aux, ref_aux)  # byte-identical: no silent rotation of the tap


def test_gate_refuses_when_the_model_has_no_primary_tensor_output(monkeypatch) -> None:
    """A model whose outputs yield no primary tensor cannot be measured: refuse by name."""
    import markat.quantization.rotations as rotations

    torch.manual_seed(302)
    gm = _traced(_NonlinearStreamNet(blocks=1, heavy=True))
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)
    with torch.no_grad():
        reference = gm(x)

    monkeypatch.setattr(rotations, "_extract_primary_tensor", lambda *_a, **_k: None)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "fwht_gain_below_threshold") in skips  # unmeasurable: measured gain is -inf
    with torch.no_grad():
        assert torch.equal(gm(x), reference)


def test_gate_refuses_when_only_the_rotated_arm_is_unmeasurable(monkeypatch) -> None:
    """The with-rotation arm failing to produce a primary output measures as -inf: refuse."""
    import markat.quantization.rotations as rotations

    torch.manual_seed(302)
    gm = _traced(_NonlinearStreamNet(blocks=1, heavy=True))
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)

    real = rotations._extract_primary_tensor
    calls = {"n": 0}

    def none_on_rotated_arm(*args: object, **kwargs: object):
        calls["n"] += 1
        if calls["n"] > 4:  # reference pass (2 batches) + without-rotation arm (2 batches) done
            return None
        return real(*args, **kwargs)

    monkeypatch.setattr(rotations, "_extract_primary_tensor", none_on_rotated_arm)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "fwht_gain_below_threshold") in skips


def test_layernorm_component_with_boundaries_skips_by_name() -> None:
    """LayerNorm components fold the mean-centering projection P into the writers; an
    inserted FWHT pair undoes the rotation but not the projection, so the nonlinearity
    would see the stream shifted by the accumulated mean-part. Refusal is by name."""
    torch.manual_seed(317)
    gm = _traced(_NonlinearStreamNet(norm=nn.LayerNorm, heavy=True))
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(17))
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "fwht_mean_centering_blocks_insertion") in skips
    assert _fwht_submodules(gm) == []
    with torch.no_grad():
        assert torch.equal(gm(x), reference)


def test_silu_stream_nonlinearity_inserts_exactly() -> None:
    torch.manual_seed(310)
    net = _NonlinearStreamNet(act="silu", heavy=True)
    gm = _traced(net)
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert skips == [] and components[0]["inserted_fwht"] == 6
    with torch.no_grad():
        output = gm(x)
    _assert_stream_invariance(reference, output, components[0]["anchor"])


def test_graph_output_consumer_of_stream_nonlinearity_skips() -> None:
    """A raw stream-activation edge to a model output cannot be counter-rotated."""

    class AuxOnGelu(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = _NonlinearBlock(16, 2)
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            tokens = self.embed(x)
            tokens = self.block(tokens)
            activated = F.gelu(tokens)
            return self.head(self.norm(activated)), activated  # raw output edge

    torch.manual_seed(311)
    gm = _traced(AuxOnGelu().eval())
    x = torch.randn(2, 8, 8, generator=torch.Generator().manual_seed(10))
    with torch.no_grad():
        ref_main, ref_aux = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "unsupported_stream_consumer") in skips
    with torch.no_grad():
        out_main, out_aux = gm(x)
    assert torch.equal(out_main, ref_main) and torch.equal(out_aux, ref_aux)


def test_module_spelled_stream_activation_still_skips() -> None:
    """Deliberate slice limit: only functional spellings are matched on the stream."""

    class ModuleGeluNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 16)
            self.block = _NonlinearBlock(16, 2)
            self.act = nn.GELU()
            self.norm = nn.LayerNorm(16)
            self.head = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            tokens = self.embed(x)
            tokens = self.block(tokens)
            tokens = self.act(tokens)  # module spelling: not matched this slice
            return self.head(self.norm(tokens))

    torch.manual_seed(312)
    gm = _traced(ModuleGeluNet().eval())
    components, skips = rotate_residual_streams(gm, enable_fwht_insertion=True)
    assert components == []
    assert ("norm", "unsupported_stream_source") in skips


def test_component_without_boundaries_stays_zero_insertion() -> None:
    """The pure slice-1 shape is untouched by the insertion flag (backward compat)."""
    from tests.test_rotations import _GateNet  # type: ignore[import-not-found]

    torch.manual_seed(313)
    gm = _traced(_GateNet(blocks=2))
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(11))
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert skips == [] and len(components) == 1
    assert components[0]["inserted_fwht"] == 0
    assert "sqnr_with_db" not in components[0]  # gate never ran: nothing to insert


# ---------------------------------------------------------------------------
# Planner wiring
# ---------------------------------------------------------------------------


def _planner_events(net: nn.Module, x: torch.Tensor, **flags: object) -> list:
    from markat.config import QuantScheme as _QS

    gm = _traced(net)
    config = QuantizationConfig(
        candidate_schemes=[_QS.FP32],
        verify_end_to_end=False,
        enable_residual_rotation=True,
        **flags,
    )
    return run_mixed_precision_quantization(gm, config, verification_batches=[(x,)])


def test_planner_flag_is_opt_in_and_emits_the_insertion_event() -> None:
    torch.manual_seed(314)
    net = _NonlinearStreamNet(heavy=True)
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)
    assert QuantizationConfig().enable_residual_fwht_insertion is False  # opt-in default
    assert QuantizationConfig().residual_fwht_min_sqnr_gain_db == pytest.approx(DEFAULT_GATE_DB)
    events = _planner_events(net, x, enable_residual_fwht_insertion=True)
    assert [e.rule_name for e in events] == ["residual_stream_rotation"]
    assert "6 inserted FastWalshHadamard ops" in events[0].description
    assert "dB" in events[0].description


def test_planner_without_insertion_flag_emits_zero_inserted_operators() -> None:
    torch.manual_seed(315)
    net = _NonlinearStreamNet()
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(13))
    events = _planner_events(net, x)  # insertion flag off: stream gelu skips the component
    assert events == []


# ---------------------------------------------------------------------------
# Export + ONNX Runtime execution of the inserted-op graph
# ---------------------------------------------------------------------------


def test_inserted_graph_exports_pure_aten_and_runs_on_ort() -> None:
    from markat.exporter.onnx_export import export_onnx

    torch.manual_seed(302)
    gm = _traced(_NonlinearStreamNet(heavy=True))
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert skips == [] and components[0]["inserted_fwht"] == 6

    proto, report = export_onnx(gm, x, verify_ort=True)
    assert report.onnx_checker_passed is True
    domains = {node.domain for node in proto.graph.node}
    assert domains <= {""}  # pure ATen: no custom domain anywhere
    assert report.ort_fidelity is not None
    assert report.ort_fidelity.sqnr_db > 20.0
