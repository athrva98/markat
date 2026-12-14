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
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import markat.fwht as fwht_module
from markat.config import QuantScheme, QuantizationConfig
from markat.quantization.planner import run_mixed_precision_quantization
from markat.quantization.rotations import (
    _fwht_insertion_gate,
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


def _gate_run(heavy: bool):
    """One direct gate measurement on a fresh traced net; returns decision + outputs."""
    torch.manual_seed(311)
    gm = _traced(_NonlinearStreamNet(heavy=heavy))
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference = gm(x)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    with torch.no_grad():
        output = gm(x)
    return components, skips, _fwht_submodules(gm), reference, output


def test_gate_decision_invariant_to_ambient_rng_and_threads() -> None:
    """The gate decision must not move with ambient RNG consumption or thread count.

    Regression (gate determinism): burning global RNG state and running under
    ``torch.set_num_threads(1)`` vs ``(8)`` must yield the identical decision
    (refuse on the outlier-light net, approve on the outlier-heavy net) and
    the identical inserted-operator count. The gate samples nothing from the
    global RNG (its profiler perturbation is seeded), and its float64
    measurement is thread-count stable.

    Cross-run output bit-identity is deliberately NOT asserted: float32 GEMM
    reduction order varies with thread count / CPU dispatch (measured: folds
    bit-identical, forward outputs move ~1e-7 across kernels), and bit-identity
    across thread counts is not an ATen guarantee. Each arm's output is instead
    checked against its own fresh same-thread reference below.
    """
    original_threads = torch.get_num_threads()
    try:
        for heavy, expected_inserted in ((False, 0), (True, 6)):
            base_components, base_skips, base_fwht, _reference, _base_output = _gate_run(heavy)
            assert len(base_fwht) == expected_inserted
            for threads in (1, 8):
                # Ambient-state burn: global torch RNG, stdlib RNG, and a thread-count change.
                torch.randn(100_000)
                for _ in range(1000):
                    random.random()
                torch.set_num_threads(threads)
                components, skips, fwht, _ref, output = _gate_run(heavy)
                assert skips == base_skips, (heavy, threads)
                assert len(fwht) == len(base_fwht) == expected_inserted, (heavy, threads)
                assert len(components) == len(base_components), (heavy, threads)
                if base_components:
                    assert components[0]["inserted_fwht"] == base_components[0]["inserted_fwht"]
                    assert components[0]["sqnr_without_db"] == pytest.approx(
                        base_components[0]["sqnr_without_db"], abs=1e-6
                    )
                    assert components[0]["sqnr_with_db"] == pytest.approx(
                        base_components[0]["sqnr_with_db"], abs=1e-6
                    )
                # No cross-run output bit-equality here (see docstring): the
                # per-arm checks below compare against this arm's OWN fresh
                # reference, computed under the same thread count.
                if heavy:
                    _assert_stream_invariance(_ref, output, components[0]["anchor"])
                else:
                    assert torch.equal(output, _ref)  # refused: graph untouched
    finally:
        torch.set_num_threads(original_threads)


#: Subprocess probe for the CPU-dispatch invariance test: runs the production
#: pipeline arm of the slice-3 outlier-light control (the measurement whose
#: float32 statistic sat within host noise of the gate threshold) and prints
#: the gate's measured gain. ``MARKAT_EGRAPH=python`` pins the engine; the
#: acceptance config disables the e-graph in both arms regardless.
_GATE_DISPATCH_PROBE = """
import os, sys
os.environ["MARKAT_EGRAPH"] = "python"
root = os.getcwd()
sys.path.insert(0, os.path.join(root, "src"))
sys.path.insert(0, os.path.join(root, "tests"))
import importlib.util
spec = importlib.util.spec_from_file_location(
    "acc", os.path.join(root, "tests", "test_rotation_acceptance.py")
)
acc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acc)
import torch
import markat
from markat.config import QuantScheme
from markat.quantization import rotations as R

orig = R._fwht_insertion_gate


def wrapped(gm, comp, thr, batches):
    r = orig(gm, comp, thr, batches)
    print("GATE_APPROVED=%s GAIN=%.6f" % (r[0], r[2] - r[1]), flush=True)
    return r


R._fwht_insertion_gate = wrapped
torch.manual_seed(acc.SEED_LIGHT_WEIGHTS)
model = acc._LightNonlinearStreamNet().eval()
inputs = (torch.randn((2, 16, 8), generator=acc._generator(acc.SEED_LIGHT_INPUTS)),)
cfg = acc._simplify_config(QuantScheme.INT8_STATIC_QDQ, rotation=True, fwht_insertion=True)
_gm, rep = markat.simplify(model, example_inputs=inputs, config=cfg)
events = sum(1 for e in rep.rewrites if e.rule_name == "residual_stream_rotation")
print("ROTATION_EVENTS=%d" % events, flush=True)
"""


def _dispatch_probe_gain(capability: str | None) -> tuple[bool, float, int]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    if capability is None:
        env.pop("ATEN_CPU_CAPABILITY", None)
    else:
        env["ATEN_CPU_CAPABILITY"] = capability
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-c", _GATE_DISPATCH_PROBE],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    approved = gain = events = None
    for line in proc.stdout.splitlines():
        if line.startswith("GATE_APPROVED="):
            approved = "True" in line
            gain = float(line.rsplit("GAIN=", 1)[1])
        elif line.startswith("ROTATION_EVENTS="):
            events = int(line.rsplit("=", 1)[1])
    assert approved is not None and gain is not None and events is not None, proc.stdout[-2000:]
    return approved, gain, events


def test_gate_gain_is_cpu_dispatch_invariant() -> None:
    """The measured gate gain must not move across CPU kernel dispatches.

    Regression (MKT-301 slice-3 CI flip): the float32 gate statistic moved by
    1.48 dB between AVX2 and scalar (``ATEN_CPU_CAPABILITY=default``) dispatch
    on the outlier-light pipeline fixture — quantizer tie-flips amplify
    kernel-level rounding differences — flipping the decision across hosts
    near the 3 dB threshold. The float64 gate moves by <1e-3 dB under the same
    switch. Each arm runs in a fresh subprocess because the CPU capability is
    process-level dispatch state; on hosts where the env var is unsupported
    (e.g. ARM) both arms trivially agree.
    """
    approved_native, gain_native, events_native = _dispatch_probe_gain(None)
    approved_scalar, gain_scalar, events_scalar = _dispatch_probe_gain("default")
    assert abs(gain_native - gain_scalar) < 0.05, (
        f"gate gain moved across CPU dispatch: native {gain_native:.4f} dB vs "
        f"scalar {gain_scalar:.4f} dB (float32 statistic measured 1.48 dB here)"
    )
    assert approved_native == approved_scalar
    assert events_native == events_scalar == 0  # outlier-light control: refused everywhere


def test_gate_exact_match_arm_caps_at_120db() -> None:
    """An arm reproducing the reference exactly caps at 120 dB (FidelityMetrics parity).

    The fabricated component names only the final norm, which has no INT8
    lowering, so the without-rotation arm quantizes nothing and its output is
    the reference itself: the gate must report the exact-match cap instead of
    dividing by a zero noise power, and must refuse (gain vs the cap).
    """
    torch.manual_seed(311)
    gm = _traced(_NonlinearStreamNet(heavy=False))
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(2))
    comp = {"emb": "norm", "heads": [], "blocks": []}
    approved, without_db, _with_db = _fwht_insertion_gate(gm, comp, DEFAULT_GATE_DB, _batches(x))
    assert without_db == 120.0
    assert approved is False


class _ZeroRefNet(nn.Module):
    """Two identical heads whose difference is exactly zero in FP32/FP64.

    Pins the gate's zero-reference cap: the FP reference power is exactly 0
    while the quantized arm differs, so the arm SQNR must be the 0 dB cap.
    The scalar ``scale`` argument also pins non-tensor batch passthrough in
    the gate's float64 batch conversion.
    """

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, 4)
        self.head2 = nn.Linear(dim, 4)
        with torch.no_grad():
            self.head2.weight.copy_(self.head.weight)
            self.head2.bias.copy_(self.head.bias)

    def forward(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        encoded = self.embed(x)
        return (self.head(encoded) - self.head2(encoded)) * scale


def test_gate_zero_reference_arm_returns_zero_db() -> None:
    torch.manual_seed(312)
    gm = _traced(_ZeroRefNet())
    x = torch.randn(2, 8, generator=torch.Generator().manual_seed(4))
    comp = {"emb": "head", "heads": [], "blocks": []}
    approved, without_db, with_db = _fwht_insertion_gate(gm, comp, DEFAULT_GATE_DB, [(x, 2.0)])
    assert without_db == 0.0
    assert with_db == 0.0
    assert approved is False


def test_gate_tiny_reference_arm_returns_zero_db() -> None:
    """A nonzero reference at/below FidelityMetrics' 1e-12 norm floor caps at 0 dB.

    The heads differ by a 1e-14 bias delta (applied in float64, where it is
    representable), so the reference power is nonzero but its norm is below
    the 1e-12 floor FidelityMetrics uses — the squared form of that floor is
    what the gate's cap must apply, not an exact-zero test. The quantized arm
    still differs from the reference by ordinary quantization error, so this
    exercises the reference-power cap branch, not the exact-match cap.
    """
    torch.manual_seed(312)
    gm = _traced(_ZeroRefNet()).double()
    with torch.no_grad():
        gm.head2.bias.add_(1e-14)
    x = torch.randn(2, 8, generator=torch.Generator().manual_seed(4))
    comp = {"emb": "head", "heads": [], "blocks": []}
    approved, without_db, with_db = _fwht_insertion_gate(gm, comp, DEFAULT_GATE_DB, [(x, 2.0)])
    assert without_db == 0.0
    assert with_db == 0.0
    assert approved is False


def test_gate_unmeasurable_probe_refuses_by_name() -> None:
    """A probe that cannot evaluate (here: calibration shape mismatch) refuses.

    The gate's float64 arms raise on the mismatched batch; the refusal must
    surface as the named skip with the graph untouched — never as an
    exception escaping ``rotate_residual_streams`` and never as insertion.
    """
    torch.manual_seed(302)
    gm = _traced(_NonlinearStreamNet(heavy=True))
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference = gm(x)
    bad_batch = (torch.randn(2, 16, 7, generator=torch.Generator().manual_seed(5)),)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=[bad_batch],
    )
    assert components == []
    assert ("norm", "fwht_gain_below_threshold") in skips
    assert _fwht_submodules(gm) == []
    with torch.no_grad():
        assert torch.equal(gm(x), reference)


class _TokenNestedNet(nn.Module):
    """Embedding-lookup net consuming long indices nested in dict/list batch containers.

    Pins the gate's float64 batch conversion: integral (token indices) and bool
    tensors must pass through untouched — only floating/complex tensors are
    promoted — and nested containers must recurse. Doubling the indices makes
    the lookup fail and the gate refuse forever on a supported source family.
    """

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(11, dim)
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, 5)

    def forward(self, payload: dict) -> torch.Tensor:
        idx = payload["idx"]
        scale = payload["aux"][0]
        mask = payload["mask"]
        return self.head(self.norm(self.embed(idx))) * scale * mask.float()


class _TokenNet(nn.Module):
    """Same lookup shape with the indices as a plain top-level batch argument."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(11, dim)
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, 5)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.embed(idx)))


def test_gate_preserves_integral_indices_in_nested_batches() -> None:
    """Token-index calibration batches must reach a finite gate measurement.

    The plain ``(idx,)`` arm is the failing-first pin: promoting the long
    indices to float64 breaks the embedding lookup, the blanket probe
    fallback swallows it, and the gate refuses with -inf/-inf forever. The
    nested arm pins container recursion (dict/list) with the same semantics.
    """
    torch.manual_seed(313)
    comp = {"emb": "head", "heads": [], "blocks": []}
    idx = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    approved, without_db, with_db = _fwht_insertion_gate(
        _traced(_TokenNet()), comp, DEFAULT_GATE_DB, [(idx,)]
    )
    assert math.isfinite(without_db), without_db
    assert math.isfinite(with_db), with_db
    assert approved == (with_db - without_db > DEFAULT_GATE_DB)

    payload = {
        "idx": idx,
        "aux": [torch.tensor(2.0)],
        "mask": torch.ones(2, 4, 1, dtype=torch.bool),
    }
    approved, without_db, with_db = _fwht_insertion_gate(
        _traced(_TokenNestedNet()), comp, DEFAULT_GATE_DB, [(payload,)]
    )
    assert math.isfinite(without_db), without_db
    assert math.isfinite(with_db), with_db
    assert approved == (with_db - without_db > DEFAULT_GATE_DB)


class _PlainStreamNet(nn.Module):
    """The slice-1 foldable shape (no stream nonlinearity) over existing blocks."""

    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 2) -> None:
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList(_NonlinearBlock(dim, heads) for _ in range(blocks))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


class _PlainLayerNormStreamNet(nn.Module):
    """``_PlainStreamNet`` with LayerNorms, so the writer fold carries the
    mean-centering Householder projection (the ``ln`` branch of ``write``)."""

    def __init__(self, dim: int = 32, heads: int = 4, blocks: int = 2) -> None:
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList(_NonlinearBlock(dim, heads, norm=nn.LayerNorm) for _ in range(blocks))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


class _CpuBf16MatmulRecorder(TorchDispatchMode):
    """Records matmul-family dispatches carrying a CPU bfloat16 operand (MKT-1310).

    The passthrough runs every op for real; only the record is added, so a
    positive ``matmul_count`` proves the capture was live (the fold
    contractions really dispatched) while ``bf16_cpu_matmuls`` staying empty
    proves no raw BF16 GEMM was issued on the CPU path.
    """

    _MATMUL_OPS = frozenset(
        {"aten::mm", "aten::matmul", "aten::mv", "aten::bmm", "aten::addmm", "aten::addmv", "aten::baddbmm"}
    )

    def __init__(self) -> None:
        super().__init__()
        self.matmul_count = 0
        self.bf16_cpu_matmuls: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        if name in self._MATMUL_OPS:
            self.matmul_count += 1

            def _is_bf16_cpu(value: object) -> bool:
                if isinstance(value, torch.Tensor):
                    return value.dtype is torch.bfloat16 and value.device.type == "cpu"
                return isinstance(value, (list, tuple)) and any(_is_bf16_cpu(v) for v in value)

            if any(_is_bf16_cpu(a) for a in args) or any(_is_bf16_cpu(v) for v in (kwargs or {}).values()):
                self.bf16_cpu_matmuls.append(name)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_writer_fold_floors_at_float32(dtype: torch.dtype) -> None:
    """Writer folds on half-precision models compute in float32, then cast.

    The writer matrix carries the embedder-param dtype, so without the
    float32 floor a uniform fp16/bf16 model's writer folds would compute in
    half precision — unlike the reader path, which floors through ``_gain``.
    Expected weights are the matrix product in float32 over the exactly
    upcast half operands, cast back — bit-for-bit. Dim 512 is load-bearing:
    at small widths the CPU half GEMMs happen to reproduce the
    float32-then-cast result exactly, while at width 512 their accumulation
    order diverges in dozens of entries per matrix (measured), which is
    what makes this pin able to fail at all.
    """
    dim = 512
    torch.manual_seed(317)
    net = _PlainStreamNet(dim=dim, heads=8, blocks=1).eval()
    writers_before = {
        path: net.get_submodule(path).weight.detach().clone()
        for path in ("embed", "blocks.0.out", "blocks.0.fc2")
    }
    gm = _traced(net.to(dtype))
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    # ``write`` for an all-RMSNorm component is ``eye @ Q^T`` with ``Q`` built in
    # the parameter dtype (a contiguous product, not a transposed view — GEMM
    # summation order is layout-sensitive, so the expected product must use the
    # same layout to be bit-comparable); in float32 that is the upcast transpose.
    write_f32 = build_sylvester_hadamard(dim, dtype=dtype).t().contiguous().float()
    for path, before in writers_before.items():
        expected = (write_f32 @ before.to(dtype).float()).to(dtype)
        assert torch.equal(gm.get_submodule(path).weight, expected), path


def test_bf16_layernorm_writer_fold_matches_fp32_compute_then_round() -> None:
    """MKT-1310: CPU BF16 Householder writes compute in FP32, then round to BF16.

    PR #225's windows leg crashed with ``0xc000001d`` (illegal instruction) on
    the raw BF16 ``q.t() @ ones`` / ``(...) @ q.t()`` in
    ``rotate_residual_streams`` — the sibling path PR #113's CPU BF16
    emulation did not cover (it lives only in ``quantization/ops.py``). This
    dev host has BF16 ISA, so the crash does not reproduce here; the pin is
    behavioral, at dim 512 on a LayerNorm component. Measured on the dev
    host: the native BF16 write's first row is exactly zero (its BF16
    intermediate ``u0*u0/dim`` rounds to 1.0, so ``eye - uu^T/dim`` zeroes
    the row), while the FP32-compute-then-round write's first row is
    ``bf16(9.417533874511719e-06)`` throughout (512 entries differ, and the
    folded writers differ in their full first row). Both values are built
    from exact power-of-two scalings of the BF16-rounded ``1/sqrt(512)``,
    so the reference is kernel-order independent, while the equality
    itself is same-process (production and reference dispatch the identical
    FP32 GEMM shapes). Pre-fix this failed on every writer's first row.
    """
    dim = 512
    torch.manual_seed(317)
    net = _PlainLayerNormStreamNet(dim=dim, heads=8, blocks=1).eval()
    writers_before = {
        path: net.get_submodule(path).weight.detach().clone()
        for path in ("embed", "blocks.0.out", "blocks.0.fc2")
    }
    gm = _traced(net.to(torch.bfloat16))
    components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    # FP32-compute-then-round reference: operands are the exact BF16 values
    # of Q (its ``.float()`` upcast), ones and eye (1.0/0.0 are exact in
    # BF16), the Householder product runs in FP32, and only the finished
    # write rounds back to BF16 — mirroring ``_emulate_bf16_on_cpu`` in ops.
    q32 = build_sylvester_hadamard(dim, dtype=torch.bfloat16).float()
    u32 = q32.t() @ torch.ones(dim)
    eye32 = torch.eye(dim)
    write32 = ((eye32 - torch.outer(u32, u32) / dim) @ q32.t()).to(torch.bfloat16).float()
    assert float(write32[0, 0]) == pytest.approx(9.417533874511719e-06)  # the distinguishing row
    assert torch.count_nonzero(write32[0]) == dim
    for path, before in writers_before.items():
        expected = (write32 @ before.to(torch.bfloat16).float()).to(torch.bfloat16)
        assert torch.equal(gm.get_submodule(path).weight, expected), path


def test_bf16_cpu_rotation_issues_no_bf16_matmul() -> None:
    """MKT-1310 dispatch pin: rotating a CPU BF16 model issues no BF16 GEMM.

    The reference-equality pin above is value-based and only distinguishes
    at dim 512 on the LN projection row; this pin is dtype-based and
    host-independent: a ``TorchDispatchMode`` recorder wraps the rotation
    and fails if any matmul-family op carries a CPU BF16 operand — the
    exact dispatch that issued BF16-ISA instructions on the crashing host.
    ``matmul_count > 0`` keeps the capture non-vacuous (the FP32 fold
    contractions still dispatch). Pre-fix the recorder captured the raw
    BF16 ``u`` and ``write`` products.
    """
    dim = 512
    torch.manual_seed(317)
    gm = _traced(_PlainLayerNormStreamNet(dim=dim, heads=8, blocks=1).eval().to(torch.bfloat16))
    recorder = _CpuBf16MatmulRecorder()
    with recorder:
        components, skips = rotate_residual_streams(gm)
    assert skips == [] and len(components) == 1
    assert recorder.matmul_count > 0
    assert recorder.bf16_cpu_matmuls == [], recorder.bf16_cpu_matmuls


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


def test_gate_refuses_when_the_model_has_no_output_tensor(monkeypatch) -> None:
    """A model whose outputs yield no output tensor cannot be measured: refuse by name."""
    import markat.quantization.rotations as rotations

    torch.manual_seed(302)
    gm = _traced(_NonlinearStreamNet(blocks=1, heavy=True))
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)
    with torch.no_grad():
        reference = gm(x)

    monkeypatch.setattr(rotations, "_output_reference_tensor", lambda *_a, **_k: None)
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
    """The with-rotation arm failing to produce an output reference measures as -inf: refuse."""
    import markat.quantization.rotations as rotations

    torch.manual_seed(302)
    gm = _traced(_NonlinearStreamNet(blocks=1, heavy=True))
    torch.manual_seed(2)
    x = torch.randn(2, 16, 8)

    real = rotations._output_reference_tensor
    calls = {"n": 0}

    def none_on_rotated_arm(*args: object, **kwargs: object):
        calls["n"] += 1
        if calls["n"] > 4:  # reference pass (2 batches) + without-rotation arm (2 batches) done
            return None
        return real(*args, **kwargs)

    monkeypatch.setattr(rotations, "_output_reference_tensor", none_on_rotated_arm)
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert components == []
    assert ("norm", "fwht_gain_below_threshold") in skips


# ---------------------------------------------------------------------------
# MKT-1375: the insertion gate must measure EVERY graph output
# ---------------------------------------------------------------------------


class _MultiOutputStreamNet(nn.Module):
    """Heavy-outlier stream net returning two heads off the final norm.

    ``second_head="uniform_row"`` plants the adversarial later output: row 0
    of head2 is uniformly 1.0 (the all-ones direction a Hadamard fold
    concentrates into a single rotated channel), the remaining rows scaled
    by 0.01. Folding head2 therefore inflates the per-tensor INT8 weight
    grid for the small rows: measured on this fixture (seed below) the
    rotation gains +9.59 dB on output 0 but -5.62 dB on output 1, so an
    all-output (concatenated) measurement declines while a primary-only
    measurement accepts. ``second_head="random"`` is the happy control
    (both outputs gain: +9.59 dB / +11.77 dB measured).
    """

    def __init__(self, dim: int = 32, second_head: str = "uniform_row") -> None:
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList(_NonlinearBlock(dim, 4) for _ in range(3))
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, 6)
        self.head2 = nn.Linear(dim, 6)
        with torch.no_grad():
            rows = [3, 11]
            self.embed.weight[rows[0]] *= 100.0
            self.embed.weight[rows[1]] *= 70.0
            for block in self.blocks:
                block.ln1.weight[rows[0]] *= 3.0
            self.norm.weight[rows[0]] *= 3.0
            if second_head == "uniform_row":
                self.head2.weight.mul_(0.01)
                self.head2.weight[0, :] = 1.0
            elif second_head != "random":
                raise ValueError(second_head)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.embed(x)
        for block in self.blocks:
            tokens = F.gelu(block(tokens))
        features = self.norm(tokens).mean(dim=1)
        return self.head(features), self.head2(features)


def _multi_output_batches() -> list[tuple[torch.Tensor, ...]]:
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(2))
    return _batches(x)


def test_gate_declines_when_rotation_degrades_a_later_output() -> None:
    """MKT-1375 failing-first: output 0 gains, a later output loses: decline.

    Pre-fix the gate measured only the primary output and ACCEPTED this
    fixture (approved, +9.59 dB primary gain, 6 FWHT ops inserted) while
    output 1 lost -5.62 dB. Post-fix the all-output concatenated gain is
    negative, so insertion is refused by name and the graph is untouched.
    """
    torch.manual_seed(303)
    gm = _traced(_MultiOutputStreamNet(second_head="uniform_row"))
    batches = _multi_output_batches()
    with torch.no_grad():
        ref_main, ref_second = gm(batches[0][0])

    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=batches,
    )
    assert components == []
    assert ("norm", "fwht_gain_below_threshold") in skips
    assert _fwht_submodules(gm) == []
    with torch.no_grad():
        out_main, out_second = gm(batches[0][0])
    assert torch.equal(out_main, ref_main)
    assert torch.equal(out_second, ref_second)  # byte-identical: no silent insertion


def test_gate_accepts_when_all_outputs_gain() -> None:
    """Happy multi-output control: both heads gain, insertion is approved."""
    torch.manual_seed(303)
    gm = _traced(_MultiOutputStreamNet(second_head="random"))
    batches = _multi_output_batches()
    with torch.no_grad():
        ref_main, ref_second = gm(batches[0][0])

    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=batches,
    )
    assert skips == [], skips
    assert len(components) == 1
    assert components[0]["inserted_fwht"] == 6
    assert components[0]["sqnr_with_db"] - components[0]["sqnr_without_db"] > DEFAULT_GATE_DB
    with torch.no_grad():
        out_main, out_second = gm(batches[0][0])
    _assert_stream_invariance(ref_main, out_main, components[0]["anchor"])
    _assert_stream_invariance(ref_second, out_second, components[0]["anchor"])


def test_all_output_reference_single_output_is_byte_identical() -> None:
    """Single-output flattening must equal the legacy primary flattening exactly."""
    from markat.quantization.rotations import _output_reference_tensor

    t = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    ref = _output_reference_tensor(t)
    assert ref is not None
    assert torch.equal(ref, t.reshape(2, -1))  # same batch rows, same element order
    assert torch.equal(ref.reshape(-1), t.double().reshape(-1).float().reshape(-1))
    scalar = _output_reference_tensor(torch.tensor(9.0))
    assert scalar is not None and scalar.shape == (1, 1)
    assert float(scalar[0, 0]) == 9.0
    assert _output_reference_tensor((None, 42)) is None


def test_all_output_reference_scalar_and_dtype_mix() -> None:
    """Scalar outputs broadcast on the batch dim; mixed dtypes concatenate."""
    from markat.quantization.rotations import _extract_output_tensors, _output_reference_tensor

    t1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    t2 = torch.arange(6, dtype=torch.int64).reshape(2, 3)
    mask = torch.tensor([True, False])
    assert _extract_output_tensors((t1, None, (t2, mask))) == [t1, t2, mask]
    assert _extract_output_tensors({"a": t1, "b": {"c": t2}}) == [t1, t2]
    dict_ref = _output_reference_tensor({"a": t1, "b": {"c": t2}})
    assert dict_ref is not None and dict_ref.shape == (2, 6)
    assert torch.equal(dict_ref[:, :3].float(), t1)
    assert torch.equal(dict_ref[:, 3:].float(), t2.float())
    ref = _output_reference_tensor((t1, torch.tensor(9.0), t2, mask))
    assert ref is not None
    assert ref.shape == (2, 8)  # 3 (float) + 1 (scalar broadcast) + 3 (int) + 1 (bool)
    assert torch.equal(ref[:, :3].float(), t1)
    assert torch.equal(ref[:, 3], torch.full((2,), 9.0))
    assert torch.equal(ref[:, 4:7].float(), t2.float())
    assert torch.equal(ref[:, 7].float(), mask.float())


class _MixedOutputNet(nn.Module):
    """Gate-level boundary net: float, integer-index, and scalar outputs."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y = self.lin(x)
        return y, y.argmax(dim=1), y.sum()


def test_gate_measures_scalar_and_dtype_mixed_outputs() -> None:
    """A (float, int64, scalar) output triple must reach a finite gate measurement."""
    torch.manual_seed(314)
    gm = _traced(_MixedOutputNet())
    x = torch.randn(2, 8, generator=torch.Generator().manual_seed(4))
    comp = {"emb": "lin", "heads": [], "blocks": []}
    approved, without_db, with_db = _fwht_insertion_gate(gm, comp, DEFAULT_GATE_DB, [(x,)])
    assert math.isfinite(without_db), without_db
    assert math.isfinite(with_db), with_db
    assert approved == (with_db - without_db > DEFAULT_GATE_DB)


def test_gate_declines_on_output_shape_mismatch(monkeypatch) -> None:
    """An arm whose output shapes/count differ from the reference declines (-inf).

    Never a silent zip/flatten comparison of misaligned outputs.
    """
    import markat.quantization.rotations as rotations

    torch.manual_seed(303)
    gm = _traced(_MultiOutputStreamNet(second_head="random"))
    modules = dict(gm.named_modules())
    anchors, _rejected = rotations._anchored_heads(gm, modules)
    anchor, heads = anchors[0]
    comp = rotations._identify_component(gm, anchor, modules, heads, accept_nonlinear=True)
    assert isinstance(comp, dict), comp

    real_signature = rotations._output_signature
    calls = {"n": 0}
    mode = {"arm": "with"}  # which arm's signature to corrupt

    def mismatched_on_arms(out):
        calls["n"] += 1
        signature = real_signature(out)
        # reference pass is the first 2 calls (2 batches); calls 3-4 are the
        # without arm, calls 5-6 the with arm
        if (mode["arm"] == "without" and 2 < calls["n"] <= 4) or (
            mode["arm"] == "with" and calls["n"] > 4
        ):
            return signature + ((999,),)
        return signature

    monkeypatch.setattr(rotations, "_output_signature", mismatched_on_arms)
    approved, without_db, with_db = _fwht_insertion_gate(
        gm, comp, DEFAULT_GATE_DB, _multi_output_batches()
    )
    assert approved is False
    assert math.isfinite(without_db), without_db
    assert with_db == float("-inf")

    # A mismatched WITHOUT arm must also decline: -inf there would otherwise
    # manufacture infinite gain and approve blind.
    mode["arm"] = "without"
    calls["n"] = 0
    approved, without_db, with_db = _fwht_insertion_gate(
        gm, comp, DEFAULT_GATE_DB, _multi_output_batches()
    )
    assert approved is False
    assert without_db == float("-inf")
    assert math.isfinite(with_db), with_db


def test_single_output_gate_numbers_unchanged() -> None:
    """Pin: the heavy single-output fixture's gate numbers are pre-MKT-1375 values.

    Measured before the fix on this fixture (seed 302): without
    27.00228416340641 dB, with 36.17808338182472 dB. Tolerance matches the
    CPU-dispatch bound already pinned by ``test_gate_gain_is_cpu_dispatch_invariant``
    (the float64 statistic moves <0.05 dB across kernel dispatches).
    """
    torch.manual_seed(302)
    gm = _traced(_NonlinearStreamNet(heavy=True))
    x = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(2))
    components, skips = rotate_residual_streams(
        gm,
        enable_fwht_insertion=True,
        fwht_min_sqnr_gain_db=DEFAULT_GATE_DB,
        calibration_batches=_batches(x),
    )
    assert skips == [] and len(components) == 1
    assert components[0]["sqnr_without_db"] == pytest.approx(27.00228416340641, abs=0.05)
    assert components[0]["sqnr_with_db"] == pytest.approx(36.17808338182472, abs=0.05)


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
