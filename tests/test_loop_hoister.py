"""Tests for diffusion loop hoisting, the dual-rate rollout wrapper, and cross-attention expansion."""

from __future__ import annotations

import json
import operator
from pathlib import Path

import onnx
import pytest
import sympy
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

import markat
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.report import FidelityMetrics
from markat.exporter.onnx_export import export_hoisted_bundle
from markat.robotics.loop_hoister import (
    HoistedDiffusionRollout,
    LoopHoistReport,
    _alias_source_nodes,
    _clone_referenced_state_into_module,
    _constant_tensor_key,
    _declared_dims_by_symbol,
    _dedupe_identical_constant_cuts,
    _dedupe_identical_expression_cuts,
    _expression_structural_key,
    _expand_cross_attention_for_hoisting,
    _expand_mutation_through_scene_views,
    _inherited_cache_shapes,
    _is_input_independent_constant,
    _mutated_cache_indices,
    _node_target_name,
    _promote_constant_cuts_to_step_initializers,
    _scene_tainted_nodes,
    _subgraph_dynamic_shapes,
    hoist_loop_invariant_conditioning,
)


class _Step(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
    ) -> torch.Tensor:
        return self.proj(x) + cache + t.unsqueeze(1)


class _TinyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
        self.head = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        return self.head(act + self.scene(scene) + t.unsqueeze(1))


def _rollout() -> HoistedDiffusionRollout:
    torch.manual_seed(100)
    scene = fx.symbolic_trace(nn.Linear(4, 4).eval())
    step = fx.symbolic_trace(_Step().eval())
    return HoistedDiffusionRollout(
        scene_encoder=scene,
        denoise_step=step,
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=3,
    ).eval()


def test_rollout_wrapper_entry_points() -> None:
    rollout = _rollout()
    # A user-constructed rollout has no promoted constants: encode_scene
    # carries the full scene output tuple exactly as before (MKT-1328).
    assert rollout.promoted_constant_tensors == ()
    x = torch.randn(2, 4)
    t = torch.randn(2)
    c = torch.randn(2, 4)

    with torch.no_grad():
        encoded = rollout.encode_scene(c)
        assert isinstance(encoded, tuple) and len(encoded) == 1
        assert torch.allclose(encoded[0], rollout.scene_encoder(c))
        step_out = rollout.step_with_cache(x, t, scene_cache=encoded)
        single = rollout.forward_single_step(x, t, c)
        rolled = rollout.rollout_euler(x, c, num_steps=2)
        forward_out = rollout.forward(x, c)
        default_rolled = rollout.rollout_euler(x, c)

    assert step_out.shape == x.shape
    assert torch.allclose(step_out, single)
    assert rolled.shape == x.shape
    assert torch.allclose(forward_out, default_rolled)


def test_loop_hoist_report_summary_and_zero_ratio() -> None:
    report = LoopHoistReport(
        num_steps=4,
        hoisted_call_ops=2,
        step_call_ops=5,
        unhoisted_rollout_flops=0.0,
        hoisted_rollout_flops=0.0,
    )
    assert report.rollout_flop_reduction_ratio == 0.0
    assert "K=4" in report.summary()

    report.rollout_fidelity = FidelityMetrics(
        max_abs_error=0.1,
        mean_abs_error=0.01,
        relative_l2_error=0.02,
        cosine_similarity=0.999,
        sqnr_db=40.0,
    )
    report.unhoisted_rollout_flops = 100.0
    report.hoisted_rollout_flops = 25.0
    assert report.rollout_flop_reduction_ratio == 0.75
    assert "Rollout Fidelity" in report.summary()


class _CrossAttention(nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(32, 4, batch_first=kwargs.pop("batch_first", True), **kwargs)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out, _ = self.mha(q, k, v, need_weights=False)
        return out


def _trace_mha(model: nn.Module, *shapes: tuple[int, ...]) -> tuple[fx.GraphModule, list[fx.Node]]:
    gm = fx.symbolic_trace(model)
    sample = tuple(torch.randn(*shape) for shape in shapes)
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(gm, sample)
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    return gm, placeholders


def test_cross_attention_expansion_creates_separate_projections() -> None:
    gm, placeholders = _trace_mha(
        _CrossAttention(), (2, 8, 32), (2, 8, 32), (2, 8, 32)
    )
    _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
    for name in ("_cross_q_0", "_cross_k_0", "_cross_v_0", "_cross_out_0"):
        assert hasattr(gm, name)


def test_cross_attention_expansion_skips_unsupported_variants() -> None:
    q = torch.randn(2, 8, 32)

    # Self-attention: K/V are also step-varying.
    gm, placeholders = _trace_mha(_CrossAttention(), q.shape, q.shape, q.shape)
    _expand_cross_attention_for_hoisting(gm, set(placeholders))
    assert not hasattr(gm, "_cross_q_0")

    # add_zero_attn and non-batch-first variants.
    for model in (_CrossAttention(add_zero_attn=True), _CrossAttention(batch_first=False)):
        shapes = ((8, 2, 32),) * 3 if not model.mha.batch_first else ((2, 8, 32),) * 3
        gm, placeholders = _trace_mha(model, *shapes)
        _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
        assert not hasattr(gm, "_cross_q_0")

    # Explicit attention mask prevents the split.
    class Masked(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(32, 4, batch_first=True)

        def forward(
            self, qq: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            out, _ = self.mha(qq, kk, vv, attn_mask=mask, need_weights=False)
            return out

    gm, placeholders = _trace_mha(
        Masked(), (2, 8, 32), (2, 8, 32), (2, 8, 32), (8, 8)
    )
    _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
    assert not hasattr(gm, "_cross_q_0")

    # Consuming attention weights blocks the rewrite.
    class Weighted(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(32, 4, batch_first=True)

        def forward(self, qq: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
            out, weights = self.mha(qq, kk, vv)
            return out + weights.mean()

    gm, placeholders = _trace_mha(
        Weighted(), (2, 8, 32), (2, 8, 32), (2, 8, 32)
    )
    _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
    assert not hasattr(gm, "_cross_q_0")


def test_cross_attention_expansion_avoids_name_collisions() -> None:
    gm, placeholders = _trace_mha(
        _CrossAttention(), (2, 8, 32), (2, 8, 32), (2, 8, 32)
    )
    gm.add_submodule("_cross_q_0", nn.Identity())
    gm.add_submodule("_cross_k_0", nn.Identity())
    _expand_cross_attention_for_hoisting(gm, {placeholders[0]})
    assert hasattr(gm, "_cross_q_1")
    assert hasattr(gm, "_cross_k_1")


def test_clone_referenced_state_handles_nested_modules_and_attrs() -> None:
    class Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class Outer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = Inner()
            self.scale = nn.Parameter(torch.randn(4))
            self.register_buffer("offset", torch.randn(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x) * self.scale + self.offset

    src = fx.symbolic_trace(Outer().eval())
    sub = fx.Graph()
    x = sub.placeholder("x")
    call = sub.call_module("block.proj", (x,))
    weight = sub.get_attr("block.proj.weight")
    scale = sub.get_attr("scale")
    offset = sub.get_attr("offset")
    sub.output((call, weight, scale, offset))

    cloned = _clone_referenced_state_into_module(src, sub)
    with torch.no_grad():
        out, w, s, o = cloned(torch.randn(2, 4))
    assert out.shape == (2, 4)
    assert w.shape == (4, 4) and s.shape == (4,) and o.shape == (4,)
    assert isinstance(cloned.block.proj.weight, nn.Parameter)
    assert isinstance(cloned.scale, nn.Parameter)
    assert "offset" in cloned._buffers


def _hoist_dynamic_batch(
    config: SimplificationConfig | None = None,
) -> tuple[HoistedDiffusionRollout, LoopHoistReport]:
    """Hoist `_TinyPolicy` with a declared ``batch`` axis on every input.

    The default config disables every pass so the test isolates declaration
    threading; callers that check the full pipeline pass their own config.
    """
    torch.manual_seed(102)
    policy = _TinyPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.zeros(2)
    scene = torch.randn(2, 4)
    batch = Dim("batch", min=1, max=8)
    cfg = config or SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=False,
    )
    return hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
        dynamic_shapes={"act": {0: batch}, "t": {0: batch}, "scene": {0: batch}},
    )


def _placeholder_shapes(module: fx.GraphModule) -> dict[str, tuple]:
    return {
        node.name: node.meta["markat_shape"]
        for node in module.graph.nodes
        if node.op == "placeholder"
    }


def test_hoist_threads_dynamic_shapes_through_both_subgraphs() -> None:
    """A declared batch axis stays symbolic in the hoisted scene and step graphs.

    The hoister splits one step graph into two and simplifies each; the
    ``dynamic_shapes`` declaration must reach both so the emitted artifacts are
    not pinned to the example batch extent, and pricing must resolve the symbol
    at its declared typical binding.
    """
    rollout, report = _hoist_dynamic_batch()

    symbol = sympy.Symbol("batch", integer=True, positive=True)
    declared = {
        "scene_encoder": (rollout.scene_encoder, {"scene"}),
        "denoise_step": (rollout.denoise_step, {"act", "t"}),
    }
    for module, names in declared.values():
        shapes = _placeholder_shapes(module)
        for name in names:
            assert shapes[name][0] == symbol, name
        assert module.meta["markat_dim_bounds"]["batch"] == (1, 2, 8)

    # A cache input is invariant across steps but not across the batch: it is
    # computed from the declared scene input, so it inherits that symbol on the
    # batch axis while its feature axis stays concrete.
    cached = next(
        node
        for node in rollout.denoise_step.graph.nodes
        if node.name.startswith("cached_scene_")
    )
    assert cached.meta["markat_shape"] == (symbol, 4)
    assert cached.meta["markat_dynamic_dims"] == {0: "batch"}

    # Pricing saw the symbols (typical binding 2) instead of dropping them.
    assert 0.0 < report.hoisted_rollout_flops < report.unhoisted_rollout_flops

    # The symbolic artifacts still execute at a batch extent never seen during
    # hoisting, proving the declaration was not reduced to a constant.
    with torch.no_grad():
        out = rollout.rollout_euler(torch.randn(5, 4), torch.randn(5, 4), num_steps=2)
    assert out.shape == (5, 4)


def test_export_frontend_keeps_declared_batch_symbolic_in_both_subgraphs() -> None:
    """The export frontend receives a declaration covering every placeholder.

    ``torch.export`` rejects a ``dynamic_shapes`` dict whose top-level keys are
    not exactly the call's argument names, so the previously name-filtered
    per-subgraph declaration raised on the export frontend; the default
    frontend never ran export and hid the bug. Each subgraph now gets every
    placeholder (undeclared ones as ``None``), and the cache inputs inherit the
    symbol of the invariant value they replace, which keeps the action batch
    symbolic instead of specialising it to the cache's example extent.
    """
    rollout, report = _hoist_dynamic_batch(SimplificationConfig(frontend="export"))

    symbol = sympy.Symbol("batch", integer=True, positive=True)
    assert _placeholder_shapes(rollout.scene_encoder)["scene"][0] == symbol
    step_shapes = _placeholder_shapes(rollout.denoise_step)
    for name in ("act", "t", "cached_scene_0"):
        assert step_shapes[name][0] == symbol, name
    for module in (rollout.scene_encoder, rollout.denoise_step):
        assert module.meta["markat_dim_bounds"]["batch"] == (1, 2, 8)

    # Both artifacts reject/execute independently of the hoisting example extent.
    with torch.no_grad():
        out = rollout.rollout_euler(torch.randn(5, 4), torch.randn(5, 4), num_steps=2)
    assert out.shape == (5, 4)
    assert report.hoisted_rollout_flops < report.unhoisted_rollout_flops


@pytest.mark.parametrize("frontend", ["auto", "export"])
def test_all_passes_preserve_declared_dynamic_shapes(frontend: str) -> None:
    """The full default pipeline (egraph, structural, quantization) keeps the symbol.

    Passes that rewrite module calls must not replace the declared placeholder
    metadata or pin the axis; the artifacts stay resizable after every pass.
    """
    rollout, _ = _hoist_dynamic_batch(SimplificationConfig(frontend=frontend))

    symbol = sympy.Symbol("batch", integer=True, positive=True)
    assert _placeholder_shapes(rollout.scene_encoder)["scene"][0] == symbol
    step_shapes = _placeholder_shapes(rollout.denoise_step)
    assert step_shapes["act"][0] == symbol
    assert step_shapes["t"][0] == symbol
    with torch.no_grad():
        out = rollout.rollout_euler(torch.randn(5, 4), torch.randn(5, 4), num_steps=2)
    assert out.shape == (5, 4)


def test_subgraph_dynamic_shapes_covers_every_placeholder() -> None:
    """The declaration handed to a subgraph spans all of its argument names.

    ``torch.export`` requires the top-level keys to match the call's arguments
    exactly, so an undeclared placeholder must appear with a ``None`` value
    rather than be omitted.
    """
    batch = Dim("batch", min=1, max=8)
    declaration = {"act": {0: batch}, "scene": {0: batch}}

    assert _subgraph_dynamic_shapes(declaration, ("act", "t")) == {
        "act": {0: batch},
        "t": None,
    }
    # Nothing declared for the subgraph: keep the historical no-declaration path.
    assert _subgraph_dynamic_shapes(declaration, ("cached_scene_0",)) is None
    # A dict-of-mappings declaration whose only entry is undeclared.
    assert _subgraph_dynamic_shapes({"act": None}, ("act",)) is None
    # An inherited entry fills a placeholder the declaration does not mention.
    inherited = {"cached_scene_0": {0: batch}}
    assert _subgraph_dynamic_shapes(
        declaration, ("cached_scene_0",), inherited
    ) == {"cached_scene_0": {0: batch}}
    # Non-Mapping forms cannot be re-keyed onto a subgraph.
    assert _subgraph_dynamic_shapes(None, ("act",)) is None
    assert _subgraph_dynamic_shapes([{0: batch}], ("act",)) is None


def test_declared_dims_by_symbol_skips_undeclared_and_static_axes() -> None:
    batch = Dim("batch", min=1, max=8)
    assert _declared_dims_by_symbol({"act": {0: batch, 1: 4}, "scene": None}) == {
        "batch": batch
    }
    assert _declared_dims_by_symbol(None) == {}
    assert _declared_dims_by_symbol([{0: batch}]) == {}


def test_inherited_cache_shapes_only_carry_declared_symbols() -> None:
    graph = fx.Graph()
    node = graph.placeholder("v")
    batch = Dim("batch", min=1, max=8)
    symbol = sympy.Symbol("batch", integer=True, positive=True)

    # No shape metadata, then a concrete shape: nothing to inherit.
    assert _inherited_cache_shapes([node], {"batch": batch}) == {}
    node.meta["markat_shape"] = (2, 4)
    assert _inherited_cache_shapes([node], {"batch": batch}) == {}

    node.meta["markat_shape"] = (symbol, 4)
    assert _inherited_cache_shapes([node], {"batch": batch}) == {
        "cached_scene_0": {0: batch}
    }
    # A symbol with no declaration in the caller's dict is not invented.
    assert _inherited_cache_shapes([node], {}) == {}


class _MixedDtypeStep(nn.Module):
    """FP16 trunk under an FP32 head: velocity comes back FP32 from FP16 actions.

    Pre-fix, the internal Euler accumulations promoted the state to FP32 after
    step 1 and fed it into the FP16 trunk on step 2, dying with
    ``RuntimeError: mat1 and mat2 must have the same dtype``.
    """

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


def _mixed_dtype_fixture() -> tuple[_MixedDtypeStep, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(1316)
    model = _MixedDtypeStep().eval()
    act = torch.randn(2, 4, dtype=torch.float16)
    t = torch.zeros(2)
    scene = torch.randn(2, 4)
    return model, act, t, scene


def _passes_disabled_cfg(*, verify_numerics: bool) -> SimplificationConfig:
    return SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=verify_numerics,
    )


def _host_contract_reference(
    step_fn, init_action: torch.Tensor, scene: torch.Tensor, num_steps: int
) -> torch.Tensor:
    """Manual host-contract Euler loop: cast velocity to init dtype each step."""
    dt = 1.0 / max(num_steps, 1)
    x = init_action.clone()
    for k in range(num_steps):
        t_k = torch.full((x.shape[0],), float(k) * dt, dtype=x.dtype, device=x.device)
        vel = step_fn(x, t_k, scene)
        x = x + dt * vel.to(dtype=init_action.dtype)
    return x


def test_hoist_mixed_dtype_step_completes_with_exact_fidelity() -> None:
    """Hoisting a mixed-dtype step model must not crash and stays exact.

    The fidelity reference rollout and the hoisted rollout both evaluate the
    joint model under the host contract (velocity cast to the init-action
    dtype each step), so fidelity must be exact, not merely close.
    """
    model, act, t, scene = _mixed_dtype_fixture()
    probe = model(act, t, scene)
    assert probe.dtype == torch.float32  # FP32 head promotes the velocity

    rollout, report = hoist_loop_invariant_conditioning(
        model,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_passes_disabled_cfg(verify_numerics=True),
    )

    assert report.rollout_fidelity is not None
    assert report.rollout_fidelity.max_abs_error == 0.0
    assert abs(report.rollout_fidelity.cosine_similarity - 1.0) < 1e-6

    with torch.no_grad():
        out = rollout.rollout_euler(act.clone(), scene, num_steps=3)
    expected = _host_contract_reference(model, act, scene, num_steps=3)
    assert out.dtype == torch.float16
    assert torch.equal(out, expected)


@pytest.mark.parametrize("num_steps", [1, 3])
def test_rollout_euler_mixed_dtype_matches_host_contract_loop(num_steps: int) -> None:
    """`rollout_euler` casts velocity to the init dtype, matching a manual loop exactly."""

    class _Scene(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, scene: torch.Tensor) -> torch.Tensor:
            return self.proj(scene)

    class _StepFn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Linear(4, 4, dtype=torch.float16)
            self.head = nn.Linear(4, 4)

        def forward(
            self, x: torch.Tensor, t: torch.Tensor, cache: torch.Tensor
        ) -> torch.Tensor:
            return self.head(self.trunk(x).float() + cache + t.float().unsqueeze(1))

    torch.manual_seed(1317)
    rollout = HoistedDiffusionRollout(
        scene_encoder=fx.symbolic_trace(_Scene().eval()),
        denoise_step=fx.symbolic_trace(_StepFn().eval()),
        varying_indices=(0, 1),
        invariant_indices=(2,),
        num_steps=num_steps,
    ).eval()
    act = torch.randn(2, 4, dtype=torch.float16)
    scene = torch.randn(2, 4)

    def _joint(x: torch.Tensor, t_k: torch.Tensor, _scene: torch.Tensor) -> torch.Tensor:
        cache = rollout.encode_scene(scene)
        return rollout.denoise_step(x, t_k, *cache)

    with torch.no_grad():
        out = rollout.rollout_euler(act.clone(), scene, num_steps=num_steps)
    expected = _host_contract_reference(_joint, act, scene, num_steps=num_steps)
    assert out.dtype == torch.float16
    assert torch.equal(out, expected)


def test_rollout_euler_homogeneous_fp32_matches_uncast_semantics() -> None:
    """Homogeneous dtypes: the host-contract cast is a no-op, trajectory unchanged."""
    rollout = _rollout()
    x0 = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    num_steps = 3
    dt = 1.0 / num_steps

    with torch.no_grad():
        cache = rollout.encode_scene(scene)
        x = x0.clone()
        for k in range(num_steps):
            t_k = torch.full((x.shape[0],), float(k) * dt, dtype=x.dtype)
            vel = rollout.denoise_step(x, t_k, *cache)
            assert vel.dtype == x.dtype
            x = x + dt * vel  # pre-cast semantics
        out = rollout.rollout_euler(x0.clone(), scene, num_steps=num_steps)

    assert out.dtype == torch.float32
    assert torch.equal(out, x)


def test_hoist_without_numerical_verification() -> None:
    torch.manual_seed(101)
    policy = _TinyPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.zeros(2)
    scene = torch.randn(2, 4)
    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=False,
    )
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
    )
    assert report.rollout_fidelity is None
    assert "K=3" in report.summary()
    with torch.no_grad():
        out = rollout.rollout_euler(act, scene, num_steps=3)
    assert out.shape == act.shape


class _DuplicateConstantPolicy(nn.Module):
    """Two blocks carry the same rope-like table under different buffers.

    Under the export frontend both ``cos`` computations survive ingestion as
    cuts (the FX tracer would eagerly fold buffer arithmetic into step-side
    constants instead), and scene simplification folds each into its own
    buffer -- the duplicate boundary tensors this slice collapses. A distinct
    ``sin`` table and a scene-derived feature must survive untouched.
    """

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)
        freqs = torch.tensor([0.1, 0.2, 0.3, 0.4])
        self.register_buffer("freqs_a", freqs.clone())
        self.register_buffer("freqs_b", freqs.clone())
        self.register_buffer("freqs_c", torch.tensor([0.5, 0.6, 0.7, 0.8]))

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        cos_a = torch.cos(self.freqs_a)
        cos_b = torch.cos(self.freqs_b)
        sin_c = torch.sin(self.freqs_c)
        scene_feat = self.scene(scene)
        return act + cos_a + cos_b + sin_c + scene_feat + t.unsqueeze(1)


class _CoincidentScenePolicy(nn.Module):
    """Two scene-derived cuts that coincide (both zero) on a zero example."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        return act + scene * 0.0 + scene.clone() + t.unsqueeze(1)


class _MutatedConstantPolicy(nn.Module):
    """Mutates one copy of a duplicated constant table inside the step."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)
        freqs = torch.tensor([0.1, 0.2, 0.3, 0.4])
        self.register_buffer("freqs_a", freqs.clone())
        self.register_buffer("freqs_b", freqs.clone())

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        cos_a = torch.cos(self.freqs_a)
        cos_b = torch.cos(self.freqs_b)
        scene_feat = self.scene(scene)
        x = act + cos_a + scene_feat
        cos_a.add_(t[0])
        return x + cos_a + cos_b


def _constant_cut_config(*, folded: bool) -> SimplificationConfig:
    return SimplificationConfig(
        frontend="export",
        algebraic=AlgebraicConfig(
            enabled=folded, enable_egraph=False, enable_horizontal_fusion=False
        ),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=False,
    )


def _joint_rollout(
    policy: nn.Module, act: torch.Tensor, scene: torch.Tensor, num_steps: int
) -> torch.Tensor:
    x = act.clone()
    dt = 1.0 / num_steps
    with torch.no_grad():
        for k in range(num_steps):
            t_k = torch.full((x.shape[0],), k * dt, dtype=x.dtype)
            x = x + dt * policy(x, t_k, scene)
    return x


def _hoist_duplicate_constants(folded: bool) -> tuple[
    HoistedDiffusionRollout, LoopHoistReport, _DuplicateConstantPolicy, torch.Tensor, torch.Tensor
]:
    torch.manual_seed(1322)
    policy = _DuplicateConstantPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=folded),
    )
    return rollout, report, policy, act, scene


@pytest.mark.parametrize("folded", [True, False])
def test_hoist_dedupes_identical_constant_cuts_across_boundary(folded: bool) -> None:
    rollout, report, policy, act, scene = _hoist_duplicate_constants(folded)

    # Pre-fix boundary carried all 4 cuts across. Dedupe collapses the
    # identical cos pair (4 -> 3), then promotion moves both surviving
    # input-independent constants (cos survivor + sin) to step initializers
    # (3 -> 1): only the scene-derived feature still crosses (MKT-1328).
    assert report.boundary_cache_tensors_before == 4
    assert report.boundary_cache_tensors_after == 1
    assert report.boundary_dedupe is not None
    assert report.boundary_dedupe.phase == "boundary_dedupe"
    assert report.boundary_dedupe.rule_name == "identical_constant_cut"
    assert report.boundary_dedupe.nodes_before == 4
    assert report.boundary_dedupe.nodes_after == 3
    assert report.boundary_dedupe.bytes_delta == -16.0
    assert "4 -> 3" in report.boundary_dedupe.description
    assert report.boundary_promotion is not None
    assert report.boundary_promotion.phase == "boundary_promotion"
    assert report.boundary_promotion.rule_name == "constant_cut_to_step_initializer"
    assert report.boundary_promotion.nodes_before == 3
    assert report.boundary_promotion.nodes_after == 1
    assert report.boundary_promotion.bytes_delta == -32.0
    assert report.boundary_promoted_count == 2
    assert "4 -> 1" in report.summary()
    assert "promoted" in report.summary()

    with torch.no_grad():
        cache = rollout.encode_scene(scene)
        other_scene = torch.randn(2, 4)
        other_cache = rollout.encode_scene(other_scene)
    assert len(cache) == 1
    cos_table = torch.cos(policy.freqs_a)
    sin_table = torch.sin(policy.freqs_c)
    # Neither constant crosses any more, under either scene input.
    assert sum(1 for tensor in cache if torch.equal(tensor, cos_table)) == 0
    assert sum(1 for tensor in cache if torch.equal(tensor, sin_table)) == 0
    assert sum(1 for tensor in other_cache if torch.equal(tensor, cos_table)) == 0
    scene_feats = [tensor for tensor in cache if tensor.shape == scene.shape]
    assert len(scene_feats) == 1
    with torch.no_grad():
        assert torch.equal(scene_feats[0], policy.scene(scene))
        other_feats = [tensor for tensor in other_cache if tensor.shape == scene.shape]
        assert len(other_feats) == 1
        assert torch.equal(other_feats[0], policy.scene(other_scene))
        assert not torch.equal(scene_feats[0], other_feats[0])

    # Promoted constants live as buffers on the step module, named after the
    # surviving cache placeholders, and the step graph reads them via get_attr.
    assert rollout.promoted_constant_tensors == ("cached_scene_0", "cached_scene_2")
    step_buffers = dict(rollout.denoise_step.named_buffers())
    assert torch.equal(step_buffers["cached_scene_0"], cos_table)
    assert torch.equal(step_buffers["cached_scene_2"], sin_table)
    get_attr_targets = {
        str(node.target)
        for node in rollout.denoise_step.graph.nodes
        if node.op == "get_attr"
    }
    assert {"cached_scene_0", "cached_scene_2"} <= get_attr_targets
    # The scene encoder no longer computes or carries the constants.
    scene_output = [n for n in rollout.scene_encoder.graph.nodes if n.op == "output"][0]
    assert len(scene_output.args[0]) == 1
    scene_buffer_names = {name for name, _ in rollout.scene_encoder.named_buffers()}

    step_placeholders = [
        node.name for node in rollout.denoise_step.graph.nodes if node.op == "placeholder"
    ]
    assert step_placeholders == ["act", "t", "cached_scene_3"]
    assert "cached_scene_1" not in step_placeholders

    with torch.no_grad():
        assert torch.equal(
            rollout.rollout_euler(act.clone(), scene, num_steps=3),
            _joint_rollout(policy, act, scene, 3),
        )
        assert torch.equal(
            rollout.rollout_euler(act.clone(), other_scene, num_steps=3),
            _joint_rollout(policy, act, other_scene, 3),
        )
        single = rollout.forward_single_step(act.clone(), torch.zeros(2), scene.clone())
        # step_with_cache keeps its signature: the cache tuple now carries
        # only the crossed tensor, and the step reads its constants itself.
        via_cache = rollout.step_with_cache(
            act.clone(), torch.zeros(2), scene_cache=rollout.encode_scene(scene)
        )
    with torch.no_grad():
        joint_single = policy(act.clone(), torch.zeros(2), scene.clone())
    assert torch.equal(single, joint_single)
    assert torch.equal(via_cache, joint_single)
    if folded:
        assert "_folded_const_0" not in scene_buffer_names
        assert "_folded_const_2" not in scene_buffer_names
    else:
        assert "freqs_a" not in scene_buffer_names
        assert "freqs_c" not in scene_buffer_names


def test_hoist_dedupe_is_reflected_in_exported_schedule(tmp_path: Path) -> None:
    rollout, report, _policy, act, scene = _hoist_duplicate_constants(folded=True)
    bundle = export_hoisted_bundle(
        rollout, act.clone(), [scene], output_dir=tmp_path / "bundle"
    )
    schedule = json.loads(bundle.schedule_json_path.read_text(encoding="utf-8"))

    # The exporter derives the cache list from the (deduped + promoted)
    # graphs, so the schedule, runner count, and calibrated QDQ count all
    # shrink together: only the scene-derived feature crosses (MKT-1328).
    assert report.boundary_cache_tensors_before == 4
    assert report.boundary_cache_tensors_after == 1
    assert report.boundary_promotion is not None
    assert len(schedule["scene_cache_tensors"]) == 1
    step_inputs = [entry["step_input"] for entry in schedule["scene_cache_tensors"]]
    assert step_inputs == ["cached_scene_3"]
    shapes = [entry["shape"] for entry in schedule["scene_cache_tensors"]]
    assert shapes == [list(tensor.shape) for tensor in rollout.encode_scene(scene)]
    promoted = schedule["promoted_constant_tensors"]
    assert [entry["step_initializer"] for entry in promoted] == [
        "cached_scene_0",
        "cached_scene_2",
    ]
    assert [entry["shape"] for entry in promoted] == [[4], [4]]
    assert all(entry["source"] == "step_initializer" for entry in promoted)
    header = bundle.cpp_runner_header_path.read_text(encoding="utf-8")
    assert "kNumSceneCacheBuffers = 1" in header
    assert bundle.ort_rollout_fidelity is not None
    assert bundle.ort_rollout_fidelity.sqnr_db >= 40.0

    # Promoted constants are step initializers, not session inputs: the ORT
    # verification loop feeds by session-input position, so they vanish from
    # the step inputs automatically while the scene emits one output.
    scene_proto = onnx.load(str(bundle.scene_onnx_path))
    step_proto = onnx.load(str(bundle.step_onnx_path))
    assert len(scene_proto.graph.output) == 1
    assert [value.name for value in step_proto.graph.input] == [
        "act",
        "t",
        "cached_scene_3",
    ]
    initializer_names = {init.name for init in step_proto.graph.initializer}
    assert {"cached_scene_0", "cached_scene_2"} <= initializer_names


def test_hoist_does_not_dedupe_input_dependent_cuts_with_equal_example_values() -> None:
    torch.manual_seed(1322)
    policy = _CoincidentScenePolicy().eval()
    act = torch.randn(2, 4)
    zero_scene = torch.zeros(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), zero_scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=True),
    )

    # Both cuts are the zero tensor on the example, but each is computed from
    # the scene input, so example equality proves nothing: no dedupe.
    assert report.boundary_cache_tensors_before == 2
    assert report.boundary_cache_tensors_after == 2
    assert report.boundary_dedupe is None
    with torch.no_grad():
        cache = rollout.encode_scene(zero_scene)
        assert len(cache) == 2
        assert all(torch.equal(tensor, torch.zeros(2, 4)) for tensor in cache)
        rollout_out = rollout.rollout_euler(act.clone(), zero_scene, num_steps=3)
    assert torch.equal(rollout_out, _joint_rollout(policy, act, zero_scene, 3))

    nonzero_scene = torch.randn(2, 4)
    with torch.no_grad():
        cache = rollout.encode_scene(nonzero_scene)
        rollout_out = rollout.rollout_euler(act.clone(), nonzero_scene, num_steps=3)
    assert sorted(bool(torch.all(tensor == 0)) for tensor in cache) == [False, True]
    assert torch.equal(rollout_out, _joint_rollout(policy, act, nonzero_scene, 3))


def test_hoist_does_not_dedupe_constant_cut_mutated_in_step() -> None:
    torch.manual_seed(1322)
    policy = _MutatedConstantPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.full((2,), 0.25)
    scene = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=True),
    )

    # Boundary count is the observable here: a step graph that mutates a
    # cache tensor in place must keep its own copy, because collapsing the
    # pair would let the mutation leak into the survivor's other use. (A
    # mutating step graph's rollout parity is already outside hoist
    # semantics -- simplification executes the step graph -- so no numeric
    # parity is asserted for this fixture.)
    assert report.boundary_cache_tensors_before == 3
    # MKT-1328 mutation guard: the mutated cos_a copy (cached_scene_0) is NOT
    # promoted -- a step initializer mutated in place would persist across
    # all K steps -- while its unmutated identical sibling cos_b promotes.
    assert report.boundary_cache_tensors_after == 2
    assert report.boundary_dedupe is None
    assert report.boundary_promotion is not None
    assert report.boundary_promotion.nodes_before == 3
    assert report.boundary_promotion.nodes_after == 2
    assert rollout.promoted_constant_tensors == ("cached_scene_2",)
    with torch.no_grad():
        cache = rollout.encode_scene(scene)
    assert len(cache) == 2
    # Exactly one crossed tensor has the constant table's shape: the mutated
    # copy. Its example value is not asserted -- step simplification executes
    # the mutating step graph on the folded buffer (pre-existing semantics
    # noted above), so the pin is the placeholder/topology, not the value.
    assert sum(1 for tensor in cache if tensor.shape == (4,)) == 1
    step_placeholders = [
        node.name for node in rollout.denoise_step.graph.nodes if node.op == "placeholder"
    ]
    assert step_placeholders == ["act", "t", "cached_scene_0", "cached_scene_1"]
    assert "cached_scene_0" not in dict(rollout.denoise_step.named_buffers())
    mutated = _mutated_cache_indices(
        rollout.denoise_step, varying_count=2, cache_count=len(cache)
    )
    assert mutated == {0}
    assert len(mutated) == 1


class _DuplicateExpressionPolicy(nn.Module):
    """Two identical input-dependent rope tables from one shared input."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor, pos: torch.Tensor
    ) -> torch.Tensor:
        return (
            act
            + torch.cos(pos * 0.1)
            + torch.cos(pos * 0.1)
            + torch.sin(pos * 0.1)
            + self.scene(scene)
            + t.unsqueeze(1)
        )


class _SharedFreqExpressionPolicy(nn.Module):
    """Rope tables over one shared buffer, plus duplicated ones-like masks."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)
        self.register_buffer("freqs", torch.tensor([0.1, 0.2, 0.3, 0.4]))

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor, pos: torch.Tensor
    ) -> torch.Tensor:
        return (
            act
            + torch.cos(pos * self.freqs)
            + torch.cos(pos * self.freqs)
            + torch.sin(pos * self.freqs)
            + torch.ones_like(pos)
            + torch.ones_like(pos)
            + self.scene(scene)
            + t.unsqueeze(1)
        )


class _DuplicateMaskPolicy(nn.Module):
    """Masks built twice from the same shared input."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor, pos: torch.Tensor
    ) -> torch.Tensor:
        return (
            act
            + torch.ones_like(pos)
            + torch.ones_like(pos)
            + (pos >= 0).float()
            + (pos >= 0).float()
            + self.scene(scene)
            + t.unsqueeze(1)
        )


class _CombinedBoundaryPolicy(nn.Module):
    """One byte-identical constant pair and one identical expression pair."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)
        freqs = torch.tensor([0.1, 0.2, 0.3, 0.4])
        self.register_buffer("freqs_a", freqs.clone())
        self.register_buffer("freqs_b", freqs.clone())

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor, pos: torch.Tensor
    ) -> torch.Tensor:
        return (
            act
            + torch.cos(self.freqs_a)
            + torch.cos(self.freqs_b)
            + torch.cos(pos * 0.1)
            + torch.cos(pos * 0.1)
            + torch.sin(pos * 0.2)
            + self.scene(scene)
            + t.unsqueeze(1)
        )


class _MutatedExpressionPolicy(nn.Module):
    """Mutates one copy of a duplicated input-dependent table in the step."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor, pos: torch.Tensor
    ) -> torch.Tensor:
        cos_a = torch.cos(pos * 0.1)
        cos_b = torch.cos(pos * 0.1)
        scene_feat = self.scene(scene)
        x = act + cos_a + cos_b + scene_feat
        cos_a.add_(t[0])
        return x + cos_a + cos_b + t.unsqueeze(1)


class _RandExpressionPolicy(nn.Module):
    """Two structurally identical but impure random producers."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor, pos: torch.Tensor
    ) -> torch.Tensor:
        return (
            act
            + torch.rand_like(pos)
            + torch.rand_like(pos)
            + self.scene(scene)
            + t.unsqueeze(1)
        )


class _DistinctPositionPolicy(nn.Module):
    """Identical trees over two different position placeholders."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)

    def forward(
        self,
        act: torch.Tensor,
        t: torch.Tensor,
        scene: torch.Tensor,
        pos: torch.Tensor,
        pos_other: torch.Tensor,
    ) -> torch.Tensor:
        return (
            act
            + torch.cos(pos * 0.1)
            + torch.cos(pos_other * 0.1)
            + self.scene(scene)
            + t.unsqueeze(1)
        )


def _joint_rollout_inputs(
    policy: nn.Module,
    act: torch.Tensor,
    invariant_inputs: tuple[torch.Tensor, ...],
    num_steps: int,
) -> torch.Tensor:
    x = act.clone()
    dt = 1.0 / num_steps
    with torch.no_grad():
        for k in range(num_steps):
            t_k = torch.full((x.shape[0],), k * dt, dtype=x.dtype)
            x = x + dt * policy(x, t_k, *invariant_inputs)
    return x


@pytest.mark.parametrize("folded", [True, False])
def test_hoist_dedupes_identical_expression_cuts_across_boundary(folded: bool) -> None:
    torch.manual_seed(1334)
    policy = _DuplicateExpressionPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    pos = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene, pos),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=folded),
    )

    # MKT-1334 census form (a): with folding on, scene CSE merges the two
    # cos producers to one node, but the pre-simplify cut-set still puts two
    # boundary tensors in the step graph; with folding off the producers
    # stay distinct identical trees. MKT-1322 declines both (input-dependent),
    # structural dedupe collapses the pair (4 -> 3) and nothing promotes.
    assert report.boundary_cache_tensors_before == 4
    assert report.boundary_cache_tensors_after == 3
    assert report.boundary_dedupe is not None
    assert report.boundary_dedupe.phase == "boundary_dedupe"
    assert report.boundary_dedupe.rule_name == "identical_expression_cut"
    assert report.boundary_dedupe.nodes_before == 4
    assert report.boundary_dedupe.nodes_after == 3
    assert report.boundary_dedupe.bytes_delta == -32.0
    assert "4 -> 3" in report.boundary_dedupe.description
    assert "identical constants/expressions deduped" in report.summary()
    assert report.boundary_promotion is None
    assert rollout.promoted_constant_tensors == ()

    step_placeholders = [
        node.name for node in rollout.denoise_step.graph.nodes if node.op == "placeholder"
    ]
    assert step_placeholders == ["act", "t", "cached_scene_0", "cached_scene_2", "cached_scene_3"]

    for scene_in, pos_in in ((scene, pos), (torch.randn(2, 4), pos * 2 + 0.3)):
        with torch.no_grad():
            cache = rollout.encode_scene(scene_in, pos_in)
            assert len(cache) == 3
            assert sum(1 for tensor in cache if torch.equal(tensor, torch.cos(pos_in * 0.1))) == 1
            assert sum(1 for tensor in cache if torch.equal(tensor, torch.sin(pos_in * 0.1))) == 1
            assert torch.equal(
                rollout.rollout_euler(act.clone(), scene_in, pos_in, num_steps=3),
                _joint_rollout_inputs(policy, act, (scene_in, pos_in), 3),
            )
            joint_single = policy(act.clone(), torch.zeros(2), scene_in.clone(), pos_in.clone())
            single = rollout.forward_single_step(
                act.clone(), torch.zeros(2), scene_in.clone(), pos_in.clone()
            )
            via_cache = rollout.step_with_cache(
                act.clone(), torch.zeros(2), scene_cache=rollout.encode_scene(scene_in, pos_in)
            )
        assert torch.equal(single, joint_single)
        assert torch.equal(via_cache, joint_single)


@pytest.mark.parametrize("folded", [True, False])
def test_hoist_dedupes_shared_buffer_rope_and_mask_expressions(folded: bool) -> None:
    torch.manual_seed(1334)
    policy = _SharedFreqExpressionPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    pos = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene, pos),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=folded),
    )

    # One shared ``freqs`` buffer (get_attr keyed by name) and shared-input
    # ones-like masks: both duplicated pairs collapse (6 -> 4).
    assert report.boundary_cache_tensors_before == 6
    assert report.boundary_cache_tensors_after == 4
    assert report.boundary_dedupe is not None
    assert report.boundary_dedupe.rule_name == "identical_expression_cut"
    assert report.boundary_dedupe.nodes_before == 6
    assert report.boundary_dedupe.nodes_after == 4
    assert report.boundary_dedupe.bytes_delta == -64.0
    assert report.boundary_promotion is None

    for scene_in, pos_in in ((scene, pos), (torch.randn(2, 4), pos * 3 - 0.2)):
        with torch.no_grad():
            cache = rollout.encode_scene(scene_in, pos_in)
            assert len(cache) == 4
            cos_table = torch.cos(pos_in * policy.freqs)
            assert sum(1 for tensor in cache if torch.equal(tensor, cos_table)) == 1
            assert sum(1 for tensor in cache if torch.equal(tensor, torch.ones_like(pos_in))) == 1
            assert torch.equal(
                rollout.rollout_euler(act.clone(), scene_in, pos_in, num_steps=3),
                _joint_rollout_inputs(policy, act, (scene_in, pos_in), 3),
            )


@pytest.mark.parametrize("folded", [True, False])
def test_hoist_dedupes_duplicate_mask_expressions(folded: bool) -> None:
    torch.manual_seed(1334)
    policy = _DuplicateMaskPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    pos = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene, pos),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=folded),
    )

    # Census form (c): ones-like and comparison-cast masks, each built twice
    # from the same shared input, collapse pairwise (5 -> 3).
    assert report.boundary_cache_tensors_before == 5
    assert report.boundary_cache_tensors_after == 3
    assert report.boundary_dedupe is not None
    assert report.boundary_dedupe.rule_name == "identical_expression_cut"
    assert report.boundary_dedupe.nodes_before == 5
    assert report.boundary_dedupe.nodes_after == 3
    assert report.boundary_dedupe.bytes_delta == -64.0

    for scene_in, pos_in in ((scene, pos), (torch.randn(2, 4), -pos - 0.1)):
        with torch.no_grad():
            cache = rollout.encode_scene(scene_in, pos_in)
            assert len(cache) == 3
            assert sum(1 for tensor in cache if torch.equal(tensor, torch.ones_like(pos_in))) == 1
            mask = (pos_in >= 0).float()
            assert sum(1 for tensor in cache if torch.equal(tensor, mask)) == 1
            assert torch.equal(
                rollout.rollout_euler(act.clone(), scene_in, pos_in, num_steps=3),
                _joint_rollout_inputs(policy, act, (scene_in, pos_in), 3),
            )


@pytest.mark.parametrize("folded", [True, False])
def test_hoist_dedupes_constant_and_expression_cuts_together(folded: bool) -> None:
    torch.manual_seed(1334)
    policy = _CombinedBoundaryPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    pos = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene, pos),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=folded),
    )

    # Constant dedupe first (6 -> 5), structural dedupe on the survivors
    # (5 -> 4), recorded as one combined boundary_dedupe event; promotion
    # then moves the surviving constant out (4 -> 3).
    assert report.boundary_cache_tensors_before == 6
    assert report.boundary_cache_tensors_after == 3
    assert report.boundary_dedupe is not None
    assert report.boundary_dedupe.rule_name == "identical_constant_and_expression_cut"
    assert report.boundary_dedupe.nodes_before == 6
    assert report.boundary_dedupe.nodes_after == 4
    assert report.boundary_dedupe.bytes_delta == -48.0
    assert "1 byte-identical constant" in report.boundary_dedupe.description
    assert "1 structurally identical expression" in report.boundary_dedupe.description
    assert "6 -> 4" in report.boundary_dedupe.description
    assert report.boundary_promotion is not None
    assert report.boundary_promotion.nodes_before == 4
    assert report.boundary_promotion.nodes_after == 3
    assert rollout.promoted_constant_tensors == ("cached_scene_0",)
    with torch.no_grad():
        assert torch.equal(
            dict(rollout.denoise_step.named_buffers())["cached_scene_0"],
            torch.cos(policy.freqs_a),
        )

    for scene_in, pos_in in ((scene, pos), (torch.randn(2, 4), pos * 2 + 0.3)):
        with torch.no_grad():
            cache = rollout.encode_scene(scene_in, pos_in)
            assert len(cache) == 3
            assert sum(1 for tensor in cache if torch.equal(tensor, torch.cos(pos_in * 0.1))) == 1
            assert torch.equal(
                rollout.rollout_euler(act.clone(), scene_in, pos_in, num_steps=3),
                _joint_rollout_inputs(policy, act, (scene_in, pos_in), 3),
            )


@pytest.mark.parametrize("folded", [True, False])
def test_hoist_does_not_dedupe_expression_cut_mutated_in_step(folded: bool) -> None:
    torch.manual_seed(1334)
    policy = _MutatedExpressionPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.full((2,), 0.25)
    scene = torch.randn(2, 4)
    pos = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene, pos),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=folded),
    )

    # The mutated copy keeps its own boundary tensor (no numeric parity is
    # asserted for a mutating step graph -- same semantics note as the
    # constant-mutation fixture above).
    assert report.boundary_cache_tensors_before == 3
    assert report.boundary_cache_tensors_after == 3
    assert report.boundary_dedupe is None
    assert report.boundary_promotion is None
    assert rollout.promoted_constant_tensors == ()
    with torch.no_grad():
        cache = rollout.encode_scene(scene, pos)
    assert len(cache) == 3
    step_placeholders = [
        node.name for node in rollout.denoise_step.graph.nodes if node.op == "placeholder"
    ]
    assert step_placeholders[:2] == ["act", "t"]
    assert len(step_placeholders) == 5
    mutated = _mutated_cache_indices(
        rollout.denoise_step, varying_count=2, cache_count=len(cache)
    )
    assert len(mutated) == 1


def test_hoist_does_not_dedupe_rand_expression_cuts() -> None:
    torch.manual_seed(1334)
    policy = _RandExpressionPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    pos = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene, pos),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=True),
    )

    # ``rand_like`` is outside the purity whitelist: identical-looking trees
    # stay separate boundary tensors (and no rollout parity is asserted --
    # a random producer has no joint value to preserve across the split).
    assert report.boundary_cache_tensors_before == 3
    assert report.boundary_cache_tensors_after == 3
    assert report.boundary_dedupe is None
    assert report.boundary_promotion is None
    with torch.no_grad():
        assert len(rollout.encode_scene(scene, pos)) == 3


def test_hoist_does_not_dedupe_expression_cuts_on_distinct_position_inputs() -> None:
    torch.manual_seed(1334)
    policy = _DistinctPositionPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    pos = torch.randn(2, 4)
    pos_other = pos + 1.0
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene, pos, pos_other),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=True),
    )

    # Placeholder identity is part of the key: same shape and same op tree
    # over different position inputs never merges.
    assert report.boundary_cache_tensors_before == 3
    assert report.boundary_cache_tensors_after == 3
    assert report.boundary_dedupe is None
    assert report.boundary_promotion is None

    for scene_in, pos_in, other_in in (
        (scene, pos, pos_other),
        (torch.randn(2, 4), pos * 2, pos_other - 0.5),
    ):
        with torch.no_grad():
            cache = rollout.encode_scene(scene_in, pos_in, other_in)
            assert len(cache) == 3
            assert sum(1 for tensor in cache if torch.equal(tensor, torch.cos(pos_in * 0.1))) == 1
            assert (
                sum(1 for tensor in cache if torch.equal(tensor, torch.cos(other_in * 0.1))) == 1
            )
            assert torch.equal(
                rollout.rollout_euler(act.clone(), scene_in, pos_in, other_in, num_steps=3),
                _joint_rollout_inputs(policy, act, (scene_in, pos_in, other_in), 3),
            )


def test_expression_structural_key_identity_and_disqualifiers() -> None:
    root = nn.Module()
    freqs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    root.register_buffer("freqs", freqs.clone())
    root.register_buffer("freqs_other", freqs.clone())
    root.add_module("proj", nn.Linear(4, 4).eval())
    def _helper_fn(value: torch.Tensor) -> torch.Tensor:
        return value

    root.helper = _helper_fn

    graph = fx.Graph()
    pos = graph.placeholder("pos")
    other_pos = graph.placeholder("other_pos")
    freqs_a = graph.get_attr("freqs")
    freqs_b = graph.get_attr("freqs")
    freqs_other = graph.get_attr("freqs_other")
    cos_a = graph.call_function(torch.cos, (graph.call_function(torch.mul, (pos, freqs_a)),))
    cos_b = graph.call_function(torch.cos, (graph.call_function(torch.mul, (pos, freqs_b)),))
    cos_other_buffer = graph.call_function(
        torch.cos, (graph.call_function(torch.mul, (pos, freqs_other)),)
    )
    cos_other_pos = graph.call_function(
        torch.cos, (graph.call_function(torch.mul, (other_pos, freqs_a)),)
    )
    mul_scalar = graph.call_function(torch.mul, (pos, 0.1))
    mul_scalar_dup = graph.call_function(torch.mul, (pos, 0.1))
    mul_neg_zero = graph.call_function(torch.mul, (pos, -0.0))
    mul_pos_zero = graph.call_function(torch.mul, (pos, 0.0))
    rand_node = graph.call_function(torch.rand_like, (pos,))
    module_node = graph.call_module("proj", (pos,))
    relu_inplace = graph.call_function(F.relu, (pos,), {"inplace": True})
    add_inplace = graph.call_function(torch.Tensor.add_, (pos, 1.0))
    module_attr = graph.get_attr("proj")
    callable_attr = graph.get_attr("helper")
    slice_a = graph.call_function(operator.getitem, (pos, slice(0, 2)))
    slice_b = graph.call_function(operator.getitem, (pos, slice(0, 2)))
    ellipsis_a = graph.call_function(operator.getitem, (pos, (Ellipsis, 0)))
    ellipsis_b = graph.call_function(operator.getitem, (pos, (Ellipsis, 0)))
    tensor_arg = graph.call_function(torch.add, (pos, torch.tensor([0.1, 0.2, 0.3, 0.4])))
    tensor_arg_dup = graph.call_function(
        torch.add, (pos, torch.tensor([0.1, 0.2, 0.3, 0.4]))
    )
    sparse_arg = graph.call_function(torch.add, (pos, torch.tensor([0.1]).to_sparse()))
    sym_a = graph.call_function(
        torch.ops.aten.mul.Scalar, (pos, sympy.Symbol("s"))
    )
    sym_b = graph.call_function(
        torch.ops.aten.mul.Scalar, (pos, sympy.Symbol("s"))
    )
    ones_dtype = graph.call_function(torch.ones, ((2,),), {"dtype": torch.float32})
    ones_dtype_dup = graph.call_function(torch.ones, ((2,),), {"dtype": torch.float32})
    ones_device = graph.call_function(
        torch.ones, ((2,),), {"device": torch.device("cpu")}
    )
    ones_device_dup = graph.call_function(
        torch.ones, ((2,),), {"device": torch.device("cpu")}
    )
    chain = pos
    for _ in range(300):
        chain = graph.call_function(torch.mul, (chain, 1.0))
    outputs = (
        cos_a,
        cos_b,
        cos_other_buffer,
        cos_other_pos,
        mul_scalar,
        mul_scalar_dup,
        mul_neg_zero,
        mul_pos_zero,
        rand_node,
        module_node,
        relu_inplace,
        add_inplace,
        module_attr,
        callable_attr,
        slice_a,
        slice_b,
        ellipsis_a,
        ellipsis_b,
        tensor_arg,
        tensor_arg_dup,
        sparse_arg,
        sym_a,
        sym_b,
        ones_dtype,
        ones_dtype_dup,
        ones_device,
        ones_device_dup,
        chain,
    )
    graph.output(outputs)
    gm = fx.GraphModule(root, graph)
    # A missing get_attr target cannot be present at GraphModule
    # construction; insert it afterwards to exercise the decline path.
    output_node = [node for node in gm.graph.nodes if node.op == "output"][0]
    with gm.graph.inserting_before(output_node):
        missing_attr = gm.graph.create_node("get_attr", "does_not_exist", (), {})

    key_a = _expression_structural_key(gm, cos_a)
    assert key_a is not None
    # Same placeholder node + same get_attr target name (distinct nodes).
    assert _expression_structural_key(gm, cos_b) == key_a
    assert _expression_structural_key(gm, mul_scalar_dup) == _expression_structural_key(
        gm, mul_scalar
    )
    # Distinct buffer name / distinct placeholder: different keys.
    assert _expression_structural_key(gm, cos_other_buffer) != key_a
    assert _expression_structural_key(gm, cos_other_pos) != key_a
    # -0.0 stays apart from +0.0.
    assert _expression_structural_key(gm, mul_neg_zero) != _expression_structural_key(
        gm, mul_pos_zero
    )
    # Container/scalar argument spellings key by value.
    assert _expression_structural_key(gm, slice_a) == _expression_structural_key(gm, slice_b)
    assert _expression_structural_key(gm, ellipsis_a) == _expression_structural_key(
        gm, ellipsis_b
    )
    assert _expression_structural_key(gm, tensor_arg) == _expression_structural_key(
        gm, tensor_arg_dup
    )
    assert _expression_structural_key(gm, sym_a) == _expression_structural_key(gm, sym_b)
    assert _expression_structural_key(gm, ones_dtype) == _expression_structural_key(
        gm, ones_dtype_dup
    )
    assert _expression_structural_key(gm, ones_device) == _expression_structural_key(
        gm, ones_device_dup
    )
    # Disqualifiers: impure, call_module, inplace, module/callable/missing
    # get_attr, unmaterializable tensor argument, over-large tree.
    for node in (
        rand_node,
        module_node,
        relu_inplace,
        add_inplace,
        module_attr,
        callable_attr,
        sparse_arg,
        chain,
    ):
        assert _expression_structural_key(gm, node) is None
    assert _expression_structural_key(gm, missing_attr) is None


def test_expression_structural_key_method_foreign_leaf_and_opaque_args() -> None:
    # ``call_method`` producers (``pos.cos()``) key by their method-name
    # spelling: two method trees on the same placeholder are identical,
    # and the method spelling stays distinct from the ``torch.cos``
    # function spelling of the same math.
    graph = fx.Graph()
    pos = graph.placeholder("pos")
    method_a = graph.call_method("cos", (pos,))
    method_b = graph.call_method("cos", (pos,))
    function_a = graph.call_function(torch.cos, (pos,))
    graph.output((method_a, method_b, function_a))
    gm = fx.GraphModule(nn.Module(), graph)
    method_key = _expression_structural_key(gm, method_a)
    assert method_key is not None
    assert _expression_structural_key(gm, method_b) == method_key
    function_key = _expression_structural_key(gm, function_a)
    assert function_key is not None
    assert function_key != method_key

    # A node argument that is never keyed -- here a placeholder from a
    # foreign graph, standing in for any non-topological leaf -- declines
    # the whole tree, while the well-ordered twin expression keys equal.
    order_graph = fx.Graph()
    order_pos = order_graph.placeholder("pos")
    mul_a = order_graph.call_function(torch.mul, (order_pos, 0.1))
    cos_a = order_graph.call_function(torch.cos, (mul_a,))
    mul_twin = order_graph.call_function(torch.mul, (order_pos, 0.1))
    cos_twin = order_graph.call_function(torch.cos, (mul_twin,))
    order_graph.output((cos_a, cos_twin))
    order_gm = fx.GraphModule(nn.Module(), order_graph)
    foreign = fx.Graph().placeholder("foreign")
    output_node = [node for node in order_gm.graph.nodes if node.op == "output"][0]
    with order_gm.graph.inserting_before(output_node):
        foreign_mul = order_gm.graph.create_node(
            "call_function", torch.mul, (foreign, 0.1), {}
        )
        foreign_cos = order_gm.graph.create_node(
            "call_function", torch.cos, (foreign_mul,), {}
        )
    assert _expression_structural_key(order_gm, cos_a) is not None
    assert _expression_structural_key(order_gm, cos_twin) == _expression_structural_key(
        order_gm, cos_a
    )
    assert _expression_structural_key(order_gm, foreign_cos) is None

    # String arguments key by value and opaque scalar arguments (here a
    # complex scalar, which is neither float nor int) key by
    # type-and-repr: equal spellings merge, different spellings do not.
    args_graph = fx.Graph()
    args_pos = args_graph.placeholder("pos")
    str_a = args_graph.call_function(torch.add, (args_pos, "mask"))
    str_b = args_graph.call_function(torch.add, (args_pos, "mask"))
    str_other = args_graph.call_function(torch.add, (args_pos, "other"))
    cplx_a = args_graph.call_function(torch.mul, (args_pos, 1 + 2j))
    cplx_b = args_graph.call_function(torch.mul, (args_pos, 1 + 2j))
    cplx_other = args_graph.call_function(torch.mul, (args_pos, 3 + 4j))
    args_graph.output((str_a, str_b, str_other, cplx_a, cplx_b, cplx_other))
    args_gm = fx.GraphModule(nn.Module(), args_graph)
    str_key = _expression_structural_key(args_gm, str_a)
    assert str_key is not None
    assert _expression_structural_key(args_gm, str_b) == str_key
    assert _expression_structural_key(args_gm, str_other) != str_key
    cplx_key = _expression_structural_key(args_gm, cplx_a)
    assert cplx_key is not None
    assert _expression_structural_key(args_gm, cplx_b) == cplx_key
    assert _expression_structural_key(args_gm, cplx_other) != cplx_key


def test_dedupe_expression_cuts_respects_step_and_scene_mutation() -> None:
    def build(*, mutate_step: bool, mutate_scene: bool):
        scene_graph = fx.Graph()
        scene_pos = scene_graph.placeholder("pos")
        mul_a = scene_graph.call_function(torch.mul, (scene_pos, 0.1))
        cos_a = scene_graph.call_function(torch.cos, (mul_a,))
        if mutate_scene:
            scene_graph.call_function(torch.Tensor.add_, (cos_a, 1.0))
        mul_b = scene_graph.call_function(torch.mul, (scene_pos, 0.1))
        cos_b = scene_graph.call_function(torch.cos, (mul_b,))
        scene_graph.output((cos_a, cos_b))
        scene_gm = fx.GraphModule(nn.Module(), scene_graph)

        step_graph = fx.Graph()
        act = step_graph.placeholder("act")
        cached_a = step_graph.placeholder("cached_scene_0")
        cached_b = step_graph.placeholder("cached_scene_1")
        summed = step_graph.call_function(torch.add, (act, cached_a))
        summed = step_graph.call_function(torch.add, (summed, cached_b))
        if mutate_step:
            step_graph.call_function(torch.Tensor.add_, (cached_a, 1.0))
        step_graph.output((summed,))
        step_gm = fx.GraphModule(nn.Module(), step_graph)

        values = torch.cos(torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10)
        return scene_gm, step_gm, (values, values.clone())

    scene_gm, step_gm, cache = build(mutate_step=False, mutate_scene=False)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0,)
    assert event is not None
    assert event.rule_name == "identical_expression_cut"
    assert event.nodes_before == 2
    assert event.nodes_after == 1
    assert event.bytes_delta == -32.0

    scene_gm, step_gm, cache = build(mutate_step=True, mutate_scene=False)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 1)
    assert event is None

    scene_gm, step_gm, cache = build(mutate_step=False, mutate_scene=True)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 1)
    assert event is None


def test_alias_source_nodes_walk_and_scene_taint_through_inplace_module() -> None:
    root = nn.Module()
    root.register_buffer("table", torch.tensor([0.1, 0.2]))
    root.add_module("ident", nn.Identity())
    root.add_module("proj", nn.Linear(4, 4))
    graph = fx.Graph()
    pos = graph.placeholder("pos")
    table = graph.get_attr("table")
    viewed = graph.call_function(torch.movedim, (pos, 0, 1))
    left = graph.call_function(torch.movedim, (viewed, 0, 1))
    right = graph.call_function(torch.movedim, (viewed, 0, 1))
    diamond = graph.call_function(torch.ops.aten.expand_as.default, (left, right))
    ident_node = graph.call_module("ident", (pos,))
    proj_node = graph.call_module("proj", (pos,))
    graph.output((diamond, ident_node, proj_node))
    gm = fx.GraphModule(root, graph)
    modules = dict(gm.named_modules())

    # Leaves terminate the walk: a placeholder or get_attr source is its
    # own sole alias source.
    assert _alias_source_nodes(pos, modules) == {pos}
    assert _alias_source_nodes(table, modules) == {table}
    # A single alias-preserving view passes through to its input.
    assert _alias_source_nodes(viewed, modules) == {viewed, pos}
    # Diamond: both branches reach the shared view; the second visit is a
    # no-op and the source set is exactly the shared ancestor chain.
    assert _alias_source_nodes(diamond, modules) == {diamond, left, right, viewed, pos}
    # An Identity module is transparent to the walk; any other module
    # breaks it (its output does not share storage by construction here).
    assert _alias_source_nodes(ident_node, modules) == {ident_node, pos}
    assert _alias_source_nodes(proj_node, modules) == {proj_node}

    # Scene taint: an in-place module taints its input and every alias
    # source behind it, while a pure module taints nothing and an opaque
    # (non-pure-type) module taints its input leaf.
    class _OpaqueModule(nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value

    taint_root = nn.Module()
    taint_root.add_module("relu_inplace", nn.ReLU(inplace=True))
    taint_root.add_module("relu_pure", nn.ReLU(inplace=False))
    taint_root.add_module("opaque", _OpaqueModule())
    taint_graph = fx.Graph()
    taint_pos = taint_graph.placeholder("pos")
    taint_view = taint_graph.call_function(torch.movedim, (taint_pos, 0, 1))
    inplace_out = taint_graph.call_module("relu_inplace", (taint_view,))
    pure_out = taint_graph.call_module("relu_pure", (taint_pos,))
    opaque_out = taint_graph.call_module("opaque", (taint_pos,))
    taint_graph.output((inplace_out, pure_out, opaque_out))
    taint_gm = fx.GraphModule(taint_root, taint_graph)
    tainted = _scene_tainted_nodes(taint_gm)
    assert tainted == {taint_view, taint_pos}
    assert inplace_out not in tainted
    assert pure_out not in tainted
    assert opaque_out not in tainted


def test_constant_tensor_key_distinguishes_dtype_and_shape_but_not_layout() -> None:
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert _constant_tensor_key(values) == _constant_tensor_key(values.clone())
    # A storage-offset slice carries the same logical bytes as its contiguous copy.
    sliced = torch.tensor([9.0, 1.0, 2.0, 3.0, 4.0])[1:].reshape(2, 2)
    assert _constant_tensor_key(sliced) == _constant_tensor_key(values)
    assert _constant_tensor_key(values.double()) != _constant_tensor_key(values)
    assert _constant_tensor_key(values.reshape(4)) != _constant_tensor_key(values)
    assert _constant_tensor_key(values.to_sparse()) is None
    assert _constant_tensor_key(3) is None  # type: ignore[arg-type]


def test_is_input_independent_constant_classifies_scene_producers() -> None:
    root = nn.Module()
    root.register_buffer("table", torch.tensor([0.1, 0.2]))
    graph = fx.Graph()
    scene_in = graph.placeholder("scene")
    table = graph.get_attr("table")
    folded = graph.call_function(torch.cos, (table,))
    from_scene = graph.call_function(torch.cos, (scene_in,))
    random_table = graph.call_function(torch.rand, (2,))
    graph.output((folded, from_scene, random_table))
    gm = fx.GraphModule(root, graph)

    assert _is_input_independent_constant(gm, table)
    assert _is_input_independent_constant(gm, folded)
    assert not _is_input_independent_constant(gm, scene_in)
    assert not _is_input_independent_constant(gm, from_scene)
    assert not _is_input_independent_constant(gm, random_table)

    linear_graph = fx.Graph()
    table2 = linear_graph.get_attr("table")
    linear_output = linear_graph.call_module("proj", (table2,))
    linear_graph.output((linear_output,))
    root.add_module("proj", nn.Linear(2, 2))
    linear_gm = fx.GraphModule(root, linear_graph)
    # A module call is not provably constant here even on a constant input:
    # module state/randomness is opaque to the graph.
    assert not _is_input_independent_constant(linear_gm, linear_output)


def test_mutated_cache_indices_follows_views_but_not_clones() -> None:
    graph = fx.Graph()
    graph.placeholder("act")
    cached_a = graph.placeholder("cached_scene_0")
    cached_b = graph.placeholder("cached_scene_1")
    viewed = graph.call_function(torch.reshape, (cached_a, (-1,)))
    graph.call_function(torch.Tensor.add_, (viewed, 1.0))
    cloned = graph.call_function(torch.clone, (cached_b,))
    graph.call_function(torch.Tensor.add_, (cloned, 1.0))
    graph.output((viewed, cloned))
    gm = fx.GraphModule(nn.Module(), graph)
    assert _mutated_cache_indices(gm, varying_count=1, cache_count=2) == {0}

    inplace_graph = fx.Graph()
    inplace_graph.placeholder("act")
    cached = inplace_graph.placeholder("cached_scene_0")
    relu_out = inplace_graph.call_module("relu", (cached,))
    inplace_graph.output((relu_out,))
    root = nn.Module()
    root.add_module("relu", nn.ReLU(inplace=True))
    inplace_gm = fx.GraphModule(root, inplace_graph)
    assert _mutated_cache_indices(inplace_gm, varying_count=1, cache_count=1) == {0}

    # A placeholder-count mismatch taints everything rather than guessing.
    assert _mutated_cache_indices(gm, varying_count=5, cache_count=2) == {0, 1}
    # ATen overloads name the operator in ``str``, not ``__name__``.
    assert _node_target_name(torch.ops.aten.add_.Tensor) == "add_"
    assert _node_target_name(torch.ops.aten.cos.default) == "cos"
    assert _node_target_name(torch.ops.aten.unbind.int) == "unbind"
    assert _node_target_name(torch.ops.aten.movedim.int) == "movedim"
    assert _node_target_name(torch.ops.aten._conj.default) == "_conj"


def test_mutated_cache_indices_follows_unbind_movedim_and_tuple_views() -> None:
    # Reviewer traces (MKT-1322 round 1): mutating through
    # ``cache.unbind(0)[0]`` (aten.unbind.int -> getitem -> aten.add_) and
    # ``cache.movedim(0, 1)`` (aten.movedim.int) must taint the cache copy,
    # as must the other tuple-producing views (chunk) and broadcast/conj.
    graph = fx.Graph()
    graph.placeholder("act")
    cached = [graph.placeholder(f"cached_scene_{idx}") for idx in range(5)]

    unbound = graph.call_function(torch.ops.aten.unbind.int, (cached[0], 0))
    row = graph.call_function(operator.getitem, (unbound, 0))
    graph.call_function(torch.Tensor.add_, (row, 1.0))

    moved = graph.call_function(torch.ops.aten.movedim.int, (cached[1], 0, 1))
    reshaped = graph.call_function(torch.reshape, (moved, (-1,)))
    graph.call_function(torch.Tensor.add_, (reshaped, 1.0))

    chunked = graph.call_function(torch.ops.aten.chunk.default, (cached[2], 2, 0))
    first_chunk = graph.call_function(operator.getitem, (chunked, 0))
    graph.call_function(torch.Tensor.add_, (first_chunk, 1.0))

    broadcast = graph.call_function(
        torch.ops.aten.broadcast_to.default, (cached[3], (2, 4))
    )
    graph.call_function(torch.Tensor.add_, (broadcast, 1.0))

    conjugated = graph.call_function(torch.ops.aten._conj.default, (cached[4],))
    graph.call_function(torch.Tensor.add_, (conjugated, 1.0))

    graph.output((row, reshaped, first_chunk, broadcast, conjugated))
    gm = fx.GraphModule(nn.Module(), graph)
    assert _mutated_cache_indices(gm, varying_count=1, cache_count=5) == {0, 1, 2, 3, 4}


def test_mutated_cache_indices_detects_out_writes_and_opaque_modules() -> None:
    class _OpaqueMutator(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.add_(1.0)
            return x

    graph = fx.Graph()
    act = graph.placeholder("act")
    cached = [graph.placeholder(f"cached_scene_{idx}") for idx in range(4)]

    # out= keyword on both the torch and exported aten.add.out spellings.
    graph.call_function(torch.add, (act, act), {"out": cached[0]})
    graph.call_function(torch.ops.aten.add.out, (act, act), {"out": cached[1]})
    # An opaque module may mutate any tensor argument it receives.
    graph.call_module("opaque", (cached[2],))
    # A known-pure Linear neither mutates its input nor aliases its output.
    linear_out = graph.call_module("head", (cached[3],))
    graph.call_function(torch.Tensor.add_, (linear_out, 1.0))
    graph.output((linear_out,))

    root = nn.Module()
    root.add_module("opaque", _OpaqueMutator())
    root.add_module("head", nn.Linear(4, 4))
    gm = fx.GraphModule(root, graph)
    assert _mutated_cache_indices(gm, varying_count=1, cache_count=4) == {0, 1, 2}


def test_dedupe_does_not_merge_base_of_mutated_scene_view() -> None:
    # The movedim cut is a scene-side view of the cos_a cut: the step graph
    # mutates only the moved placeholder, but that storage is the cos_a
    # tensor returned in the same encoding, so cos_a must not merge with
    # its identical copy cos_b.
    root = nn.Module()
    freqs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    root.register_buffer("freqs_a", freqs.clone())
    root.register_buffer("freqs_b", freqs.clone())
    scene_graph = fx.Graph()
    cos_a = scene_graph.call_function(
        torch.cos, (scene_graph.get_attr("freqs_a"),)
    )
    cos_b = scene_graph.call_function(
        torch.cos, (scene_graph.get_attr("freqs_b"),)
    )
    moved = scene_graph.call_function(torch.ops.aten.movedim.int, (cos_a, 0, 0))
    scene_graph.output((cos_a, cos_b, moved))
    scene_gm = fx.GraphModule(root, scene_graph)

    step_graph = fx.Graph()
    step_graph.placeholder("act")
    base = step_graph.placeholder("cached_scene_0")
    duplicate = step_graph.placeholder("cached_scene_1")
    moved_ph = step_graph.placeholder("cached_scene_2")
    step_graph.call_function(torch.Tensor.add_, (moved_ph, 1.0))
    step_graph.output((base, duplicate, moved_ph))
    step_gm = fx.GraphModule(nn.Module(), step_graph)

    table = torch.cos(freqs)
    cache = (table.clone(), table.clone(), table.clone())
    kept, event = _dedupe_identical_constant_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 1, 2)
    assert event is None


class _UnbindMutatedConstantPolicy(nn.Module):
    """Step mutates one row of a duplicated constant table via unbind."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)
        freqs = torch.tensor([0.1, 0.2, 0.3, 0.4])
        self.register_buffer("freqs_a", freqs.clone())
        self.register_buffer("freqs_b", freqs.clone())

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        cos_a = torch.cos(self.freqs_a)
        cos_b = torch.cos(self.freqs_b)
        scene_feat = self.scene(scene)
        row = cos_a.unbind(0)[0]
        row.add_(t[0])
        return act + cos_a + cos_b + row + scene_feat + t.unsqueeze(1)


class _MovedimMutatedConstantPolicy(nn.Module):
    """Step mutates a movedim view of a duplicated constant table."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)
        freqs = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        self.register_buffer("freqs_a", freqs.clone())
        self.register_buffer("freqs_b", freqs.clone())

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        cos_a = torch.cos(self.freqs_a)
        cos_b = torch.cos(self.freqs_b)
        scene_feat = self.scene(scene)
        moved = cos_a.movedim(0, 1)
        moved.add_(t[0])
        return act + cos_a + cos_b + moved.reshape(1, 4) + scene_feat + t.unsqueeze(1)


@pytest.mark.parametrize(
    "policy_cls", [_UnbindMutatedConstantPolicy, _MovedimMutatedConstantPolicy]
)
def test_hoist_does_not_dedupe_view_mutated_constant_cuts(
    policy_cls: type[nn.Module],
) -> None:
    torch.manual_seed(1322)
    policy = policy_cls().eval()
    act = torch.randn(2, 4)
    t = torch.full((2,), 0.25)
    scene = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=False),
    )

    # The mutated view (row/moved) and the cos_a base it aliases plus the
    # scene feature cross the boundary: nothing may collapse or promote
    # them, because the step mutation reaches the cos_a storage through the
    # view (scene-view alias class). The distinct cos_b copy is neither
    # mutated nor aliased, so only it promotes (MKT-1328). With folding
    # disabled the crossed scene producers are fresh tensors per encoding,
    # so the single-step output still matches the joint model exactly.
    assert report.boundary_cache_tensors_before == 4
    assert report.boundary_cache_tensors_after == 3
    assert report.boundary_dedupe is None
    assert report.boundary_promotion is not None
    assert report.boundary_promotion.nodes_before == 4
    assert report.boundary_promotion.nodes_after == 3
    assert rollout.promoted_constant_tensors == ("cached_scene_2",)
    step_buffers = dict(rollout.denoise_step.named_buffers())
    assert torch.equal(step_buffers["cached_scene_2"], torch.cos(policy.freqs_b))
    with torch.no_grad():
        crossed = rollout.encode_scene(scene)
    assert len(crossed) == 3
    mutated = _mutated_cache_indices(
        rollout.denoise_step, varying_count=2, cache_count=len(crossed)
    )
    assert len(mutated) == 1
    with torch.no_grad():
        hoisted_single = rollout.forward_single_step(
            act.clone(), t.clone(), scene.clone()
        )
        joint_single = policy(act.clone(), t.clone(), scene.clone())
    assert torch.equal(hoisted_single, joint_single)


class _OutMutatedConstantPolicy(nn.Module):
    """Step writes ``act + cos_b`` into the cos_a cache tensor via ``out=``."""

    def __init__(self) -> None:
        super().__init__()
        self.scene = nn.Linear(4, 4)
        freqs = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]])
        self.register_buffer("freqs_a", freqs.clone())
        self.register_buffer("freqs_b", freqs.clone())

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        cos_a = torch.cos(self.freqs_a)
        cos_b = torch.cos(self.freqs_b)
        scene_feat = self.scene(scene)
        torch.add(act, cos_b, out=cos_a)
        return cos_a + cos_b + scene_feat + t.unsqueeze(1)


def test_hoist_does_not_dedupe_out_written_constant_cut() -> None:
    torch.manual_seed(1322)
    policy = _OutMutatedConstantPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.full((2,), 0.25)
    scene = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=True),
    )
    assert report.boundary_cache_tensors_before == 3
    # The out=-written cos_a copy stays crossed (mutation guard); only the
    # read-only cos_b copy promotes (MKT-1328).
    assert report.boundary_cache_tensors_after == 2
    assert report.boundary_dedupe is None
    assert report.boundary_promotion is not None
    assert report.boundary_promotion.nodes_before == 3
    assert report.boundary_promotion.nodes_after == 2
    assert rollout.promoted_constant_tensors == ("cached_scene_0",)
    with torch.no_grad():
        crossed = rollout.encode_scene(scene)
    assert len(crossed) == 2
    mutated = _mutated_cache_indices(
        rollout.denoise_step, varying_count=2, cache_count=len(crossed)
    )
    assert mutated == {0}
    assert len(mutated) == 1


def test_dedupe_helper_skips_non_tensor_and_arity_mismatch() -> None:
    root = nn.Module()
    table = torch.tensor([1.0, 2.0])
    root.register_buffer("table_a", table.clone())
    root.register_buffer("table_b", table.clone())
    scene_graph = fx.Graph()
    a_node = scene_graph.get_attr("table_a")
    b_node = scene_graph.get_attr("table_b")
    scene_graph.output((a_node, 3, b_node))
    scene_gm = fx.GraphModule(root, scene_graph)

    step_graph = fx.Graph()
    step_graph.placeholder("act")
    cached = step_graph.placeholder("cached_scene_0")
    step_graph.placeholder("cached_scene_1")
    other = step_graph.placeholder("cached_scene_2")
    added = step_graph.call_function(operator.add, (cached, other))
    step_graph.output((added,))
    step_gm = fx.GraphModule(nn.Module(), step_graph)

    cache = (table.clone(), 3, table.clone())
    kept, event = _dedupe_identical_constant_cuts(
        scene_gm, step_gm, cache, varying_count=1  # type: ignore[arg-type]
    )
    # The integer cut is not a tensor: kept in place between the survivors.
    assert kept == (0, 1)
    assert event is not None
    assert event.nodes_before == 3
    assert event.nodes_after == 2
    with torch.no_grad():
        assert len(scene_gm()) == 2

    # Arity mismatch between cache list and scene outputs: structural no-op.
    scene_graph2 = fx.Graph()
    only = scene_graph2.get_attr("table_a")
    scene_graph2.output((only,))
    scene_gm2 = fx.GraphModule(root, scene_graph2)
    kept2, event2 = _dedupe_identical_constant_cuts(
        scene_gm2, step_gm, cache, varying_count=1  # type: ignore[arg-type]
    )
    assert kept2 == (0, 1, 2)
    assert event2 is None


def test_mutated_cache_indices_detects_setitem_and_functional_inplace_kwarg() -> None:
    # ``operator.setitem`` is an in-place spelling that does not end in
    # ``_`` (the ``_INPLACE_NODE_NAMES`` set): writing a varying value into
    # a cache tensor through it must taint that cache position.
    graph = fx.Graph()
    graph.placeholder("act")
    cached = graph.placeholder("cached_scene_0")
    graph.call_function(operator.setitem, (cached, 0, 1.0))
    graph.output((cached,))
    gm = fx.GraphModule(nn.Module(), graph)
    assert _mutated_cache_indices(gm, varying_count=1, cache_count=1) == {0}
    source = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    with torch.no_grad():
        written = source.clone()
        written[0] = 1.0
        assert torch.equal(gm(torch.zeros(1), source.clone())[0], written)

    # A pure read of the same cache tensor taints nothing.
    read_graph = fx.Graph()
    read_graph.placeholder("act")
    read_cached = read_graph.placeholder("cached_scene_0")
    row = read_graph.call_function(operator.getitem, (read_cached, 0))
    read_graph.output((row,))
    read_gm = fx.GraphModule(nn.Module(), read_graph)
    assert _mutated_cache_indices(read_gm, varying_count=1, cache_count=1) == set()

    # ``inplace=True`` as a keyword on a functional activation mutates its
    # input; the same call with ``inplace=False`` is pure.
    for inplace, expected in [(True, {0}), (False, set())]:
        act_graph = fx.Graph()
        act_graph.placeholder("act")
        act_cached = act_graph.placeholder("cached_scene_0")
        activated = act_graph.call_function(
            F.relu, (act_cached,), {"inplace": inplace}
        )
        act_graph.output((activated,))
        act_gm = fx.GraphModule(nn.Module(), act_graph)
        mutated = _mutated_cache_indices(act_gm, varying_count=1, cache_count=1)
        assert mutated == expected, inplace


def test_is_input_independent_constant_handles_diamonds_stale_and_module_attrs() -> None:
    root = nn.Module()
    root.register_buffer("table", torch.tensor([0.1, 0.2]))
    root.add_module("proj", nn.Linear(2, 2))

    # Diamond: both cos branches share the same get_attr producer, so the
    # backward walk reaches it twice; the second visit is a no-op and the
    # producer graph is still provably constant.
    graph = fx.Graph()
    table = graph.get_attr("table")
    left = graph.call_function(torch.cos, (table,))
    right = graph.call_function(torch.cos, (table,))
    total = graph.call_function(operator.add, (left, right))
    output = graph.output((total,))
    gm = fx.GraphModule(root, graph)
    assert _is_input_independent_constant(gm, total)
    assert _is_input_independent_constant(gm, left)

    # The output node itself is not a constant producer: it is the one op
    # that reaches the classifier's fallthrough.
    assert not _is_input_independent_constant(gm, output)

    # A get_attr resolving to a submodule (not a tensor buffer) is opaque
    # module state, never a provable constant.
    module_graph = fx.Graph()
    proj_node = module_graph.get_attr("proj")
    module_graph.output((proj_node,))
    module_gm = fx.GraphModule(root, module_graph)
    assert not _is_input_independent_constant(module_gm, proj_node)

    # A stale get_attr whose buffer was removed after graph construction
    # cannot be resolved, so its consumer is not a provable constant.
    stale_root = nn.Module()
    stale_root.register_buffer("gone", torch.tensor([0.1, 0.2]))
    stale_graph = fx.Graph()
    gone = stale_graph.get_attr("gone")
    stale_cos = stale_graph.call_function(torch.cos, (gone,))
    stale_graph.output((stale_cos,))
    stale_gm = fx.GraphModule(stale_root, stale_graph)
    assert _is_input_independent_constant(stale_gm, stale_cos)
    del stale_gm._buffers["gone"]
    assert not _is_input_independent_constant(stale_gm, stale_cos)
    assert not _is_input_independent_constant(stale_gm, gone)


def test_constant_tensor_key_none_for_unmaterializable_tensor_blocks_dedupe() -> None:
    # A tensor whose storage cannot be materialized (the lazy/distributed
    # shape of tensor that passes the sparse/quantized/meta guards but has
    # no readable bytes) has no byte key, so identical producers carrying
    # such tensors must never merge at the boundary.
    class _UnloadableTensor(torch.Tensor):
        @staticmethod
        def _make(values: torch.Tensor) -> _UnloadableTensor:
            return torch.Tensor._make_subclass(_UnloadableTensor, values, False)

        def detach(self) -> torch.Tensor:
            raise RuntimeError("storage cannot be materialized on this device")

    unloadable = _UnloadableTensor._make(torch.tensor([1.0, 2.0]))
    assert _constant_tensor_key(unloadable) is None
    assert _constant_tensor_key(torch.empty(2, device="meta")) is None

    root = nn.Module()
    table = torch.tensor([1.0, 2.0])
    root.register_buffer("table_a", table.clone())
    root.register_buffer("table_b", table.clone())
    scene_graph = fx.Graph()
    scene_graph.output(
        (scene_graph.get_attr("table_a"), scene_graph.get_attr("table_b"))
    )
    scene_gm = fx.GraphModule(root, scene_graph)

    step_graph = fx.Graph()
    step_graph.placeholder("act")
    cached_a = step_graph.placeholder("cached_scene_0")
    cached_b = step_graph.placeholder("cached_scene_1")
    step_graph.output((cached_a, cached_b))
    step_gm = fx.GraphModule(nn.Module(), step_graph)

    cache = (unloadable, _UnloadableTensor._make(torch.tensor([1.0, 2.0])))
    kept, event = _dedupe_identical_constant_cuts(scene_gm, step_gm, cache, varying_count=1)
    assert kept == (0, 1)
    assert event is None
    step_placeholders = [
        node.name for node in step_gm.graph.nodes if node.op == "placeholder"
    ]
    assert step_placeholders == ["act", "cached_scene_0", "cached_scene_1"]


def test_mutated_cache_indices_follows_identity_module_and_diamond_views() -> None:
    # Mutation through an ``nn.Identity`` module call on the cache tensor:
    # Identity returns its input storage, so the add_ taints the cache.
    root = nn.Module()
    root.add_module("ident", nn.Identity())
    graph = fx.Graph()
    graph.placeholder("act")
    cached = graph.placeholder("cached_scene_0")
    ident_out = graph.call_module("ident", (cached,))
    graph.call_function(torch.Tensor.add_, (ident_out, 1.0))
    graph.output((ident_out,))
    gm = fx.GraphModule(root, graph)
    assert _mutated_cache_indices(gm, varying_count=1, cache_count=1) == {0}
    source = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    with torch.no_grad():
        assert torch.equal(gm(torch.zeros(1), source.clone())[0], source + 1.0)

    # Diamond alias walk: expand_as consumes two movedim views of one
    # reshape of the cache tensor, so the shared reshape ancestor is
    # reached twice; the walk must terminate and still taint the cache.
    diamond_graph = fx.Graph()
    diamond_graph.placeholder("act")
    diamond_cached = diamond_graph.placeholder("cached_scene_0")
    viewed = diamond_graph.call_function(torch.reshape, (diamond_cached, (2, 4)))
    moved_a = diamond_graph.call_function(torch.movedim, (viewed, 0, 1))
    moved_b = diamond_graph.call_function(torch.movedim, (viewed, 0, 1))
    expanded = diamond_graph.call_function(
        torch.ops.aten.expand_as.default, (moved_a, moved_b)
    )
    diamond_graph.call_function(torch.Tensor.add_, (expanded, 1.0))
    diamond_graph.output((expanded,))
    diamond_gm = fx.GraphModule(nn.Module(), diamond_graph)
    assert _mutated_cache_indices(diamond_gm, varying_count=1, cache_count=1) == {0}
    with torch.no_grad():
        diamond_out = diamond_gm(torch.zeros(1), source.clone())[0]
    assert torch.equal(diamond_out, torch.movedim(source + 1.0, 0, 1))


def test_expand_mutation_through_scene_views_identity_and_diamond() -> None:
    # Identity-wrapped scene output: mutating either the base cos cut or
    # its Identity view taints the other, because both producers terminate
    # at the same cos node.
    root = nn.Module()
    root.register_buffer("table", torch.tensor([0.1, 0.2, 0.3, 0.4]))
    root.add_module("ident", nn.Identity())
    graph = fx.Graph()
    cos_node = graph.call_function(torch.cos, (graph.get_attr("table"),))
    ident_node = graph.call_module("ident", (cos_node,))
    graph.output((cos_node, ident_node))
    scene_gm = fx.GraphModule(root, graph)
    assert _expand_mutation_through_scene_views(scene_gm, [cos_node, ident_node], {1}) == {
        0,
        1,
    }
    assert _expand_mutation_through_scene_views(scene_gm, [cos_node, ident_node], {0}) == {
        0,
        1,
    }
    assert _expand_mutation_through_scene_views(scene_gm, [cos_node, ident_node], set()) == set()

    # Diamond scene producers: the expanded-view output reaches the shared
    # reshape ancestor twice during the terminal walk, and still shares
    # the scene-input terminal with the mutated sibling output.
    diamond_graph = fx.Graph()
    scene_in = diamond_graph.placeholder("scene")
    viewed = diamond_graph.call_function(torch.reshape, (scene_in, (2, 4)))
    moved_a = diamond_graph.call_function(torch.movedim, (viewed, 0, 1))
    moved_b = diamond_graph.call_function(torch.movedim, (viewed, 0, 1))
    diamond_node = diamond_graph.call_function(
        torch.ops.aten.expand_as.default, (moved_a, moved_b)
    )
    sibling = diamond_graph.call_function(torch.reshape, (scene_in, (2, 4)))
    diamond_graph.output((diamond_node, sibling))
    diamond_scene_gm = fx.GraphModule(nn.Module(), diamond_graph)
    expanded = _expand_mutation_through_scene_views(
        diamond_scene_gm, [diamond_node, sibling], {1}
    )
    assert expanded == {0, 1}


def test_dedupe_helper_single_node_output_and_structural_declines() -> None:
    root = nn.Module()
    root.register_buffer("table_a", torch.tensor([1.0, 2.0]))
    root.register_buffer("table_b", torch.tensor([3.0, 4.0]))

    def make_step(cache_count: int) -> fx.GraphModule:
        step_graph = fx.Graph()
        step_graph.placeholder("act")
        cached = [
            step_graph.placeholder(f"cached_scene_{idx}") for idx in range(cache_count)
        ]
        step_graph.output(tuple(cached))
        return fx.GraphModule(nn.Module(), step_graph)

    # Single unwrapped scene output (not a tuple): one cache tensor has
    # nothing to dedupe against, and the boundary is preserved exactly.
    single_graph = fx.Graph()
    only = single_graph.get_attr("table_a")
    single_graph.output(only)
    single_scene_gm = fx.GraphModule(root, single_graph)
    single_step_gm = make_step(1)
    kept, event = _dedupe_identical_constant_cuts(
        single_scene_gm, single_step_gm, (torch.tensor([1.0, 2.0]),), varying_count=1
    )
    assert kept == (0,)
    assert event is None
    assert [
        node.name for node in single_step_gm.graph.nodes if node.op == "placeholder"
    ] == ["act", "cached_scene_0"]

    # Output node carrying two bare args (no wrapping tuple) is a
    # structural shape the dedupe surgery does not rewrite.
    multi_graph = fx.Graph()
    node_a = multi_graph.get_attr("table_a")
    node_b = multi_graph.get_attr("table_b")
    multi_output = multi_graph.output((node_a, node_b))
    multi_output.args = (node_a, node_b)
    multi_scene_gm = fx.GraphModule(root, multi_graph)
    multi_step_gm = make_step(2)
    kept_multi, event_multi = _dedupe_identical_constant_cuts(
        multi_scene_gm,
        multi_step_gm,
        (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])),
        varying_count=1,
    )
    assert kept_multi == (0, 1)
    assert event_multi is None

    # Fresh arity mismatch: scene emits one cut but the boundary (step
    # placeholders and cache list) carries two. Nothing may be rewritten;
    # each sub-case uses fresh graphs so an earlier guard cannot mask it.
    arity_graph = fx.Graph()
    arity_graph.output((arity_graph.get_attr("table_a"),))
    arity_scene_gm = fx.GraphModule(root, arity_graph)
    arity_step_gm = make_step(2)
    kept_arity, event_arity = _dedupe_identical_constant_cuts(
        arity_scene_gm,
        arity_step_gm,
        (torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])),
        varying_count=1,
    )
    assert kept_arity == (0, 1)
    assert event_arity is None
    assert [
        node.name for node in arity_step_gm.graph.nodes if node.op == "placeholder"
    ] == ["act", "cached_scene_0", "cached_scene_1"]


def test_expression_dedupe_helper_output_shapes_and_arity_declines() -> None:
    def build(
        output_mode: str, step_cache_count: int, cache_count: int
    ) -> tuple[fx.GraphModule, fx.GraphModule, tuple, fx.Node, fx.Node]:
        scene_graph = fx.Graph()
        scene_pos = scene_graph.placeholder("pos")
        mul_a = scene_graph.call_function(torch.mul, (scene_pos, 0.1))
        cos_a = scene_graph.call_function(torch.cos, (mul_a,))
        mul_b = scene_graph.call_function(torch.mul, (scene_pos, 0.1))
        cos_b = scene_graph.call_function(torch.cos, (mul_b,))
        if output_mode == "unwrapped":
            output_node = scene_graph.output(cos_a)
        elif output_mode == "bare":
            output_node = scene_graph.output((cos_a, cos_b))
            output_node.args = (cos_a, cos_b)
        else:
            output_node = scene_graph.output((cos_a, cos_b))
        scene_gm = fx.GraphModule(nn.Module(), scene_graph)
        if output_mode == "no_output":
            scene_gm.graph.erase_node(output_node)

        step_graph = fx.Graph()
        step_graph.placeholder("act")
        cached = [
            step_graph.placeholder(f"cached_scene_{idx}")
            for idx in range(step_cache_count)
        ]
        step_graph.output(tuple(cached))
        step_gm = fx.GraphModule(nn.Module(), step_graph)

        values = torch.cos(torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10)
        cache = tuple(values.clone() for _ in range(cache_count))
        return scene_gm, step_gm, cache, cos_a, cos_b

    def output_args(scene_gm: fx.GraphModule) -> tuple:
        return [
            node for node in scene_gm.graph.nodes if node.op == "output"
        ][0].args

    # Step-placeholder count mismatch: the boundary surgery cannot run,
    # so both identical cuts stay crossed; the correct-shape twin on
    # fresh graphs dedupes them (2 -> 1).
    scene_gm, step_gm, cache, cos_a, cos_b = build("wrapped", 1, 2)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 1)
    assert event is None
    assert output_args(scene_gm) == ((cos_a, cos_b),)

    scene_gm, step_gm, cache, cos_a, cos_b = build("wrapped", 2, 2)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0,)
    assert event is not None
    assert event.rule_name == "identical_expression_cut"
    assert event.nodes_before == 2
    assert event.nodes_after == 1
    assert event.bytes_delta == -32.0

    # No scene output node at all: same structural decline, nothing moves.
    scene_gm, step_gm, cache, _cos_a, _cos_b = build("no_output", 2, 2)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 1)
    assert event is None
    assert [node for node in scene_gm.graph.nodes if node.op == "output"] == []

    # Single unwrapped scene output: one cut has nothing to dedupe
    # against, and the boundary is preserved exactly.
    scene_gm, step_gm, cache, cos_a, _cos_b = build("unwrapped", 1, 1)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0,)
    assert event is None
    assert output_args(scene_gm) == (cos_a,)
    assert [
        node.name for node in step_gm.graph.nodes if node.op == "placeholder"
    ] == ["act", "cached_scene_0"]

    # Bare multi-arg scene output (no wrapping tuple): structural
    # decline even though the two producers are identical expressions.
    scene_gm, step_gm, cache, cos_a, cos_b = build("bare", 2, 2)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 1)
    assert event is None
    assert output_args(scene_gm) == (cos_a, cos_b)

    # Arity mismatch isolated from the placeholder guard: the step graph
    # carries three cache placeholders for a three-tensor cache list,
    # but the scene emits only two cuts. Nothing is rewritten.
    scene_gm, step_gm, cache, cos_a, cos_b = build("wrapped", 3, 3)
    kept, event = _dedupe_identical_expression_cuts(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert kept == (0, 1, 2)
    assert event is None
    assert output_args(scene_gm) == ((cos_a, cos_b),)
    assert [
        node.name for node in step_gm.graph.nodes if node.op == "placeholder"
    ] == ["act", "cached_scene_0", "cached_scene_1", "cached_scene_2"]


def _promotion_fixture(
    *, mutated_first: bool = False
) -> tuple[fx.GraphModule, fx.GraphModule, tuple]:
    root = nn.Module()
    root.register_buffer("const_a", torch.tensor([1.0, 2.0]))
    root.register_buffer("const_b", torch.tensor([3.0, 4.0]))
    scene_graph = fx.Graph()
    scene_in = scene_graph.placeholder("scene")
    const_a = scene_graph.get_attr("const_a")
    const_b = scene_graph.get_attr("const_b")
    from_scene = scene_graph.call_function(torch.cos, (scene_in,))
    scene_graph.output((const_a, const_b, from_scene))
    scene_gm = fx.GraphModule(root, scene_graph)

    step_graph = fx.Graph()
    step_graph.placeholder("act")
    cached = [step_graph.placeholder(f"cached_scene_{idx}") for idx in range(3)]
    if mutated_first:
        step_graph.call_function(torch.Tensor.add_, (cached[0], 1.0))
    total = step_graph.call_function(operator.add, (cached[0], cached[1]))
    total = step_graph.call_function(operator.add, (total, cached[2]))
    step_graph.output((total,))
    step_gm = fx.GraphModule(nn.Module(), step_graph)

    cache = (
        torch.tensor([1.0, 2.0]),
        torch.tensor([3.0, 4.0]),
        torch.cos(torch.tensor([0.5, 0.6])),
    )
    return scene_gm, step_gm, cache


def test_promote_helper_registers_buffers_and_rewires_step() -> None:
    scene_gm, step_gm, cache = _promotion_fixture()
    crossed, event, promoted = _promote_constant_cuts_to_step_initializers(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert crossed == (2,)
    assert promoted == ("cached_scene_0", "cached_scene_1")
    assert event is not None
    assert event.phase == "boundary_promotion"
    assert event.rule_name == "constant_cut_to_step_initializer"
    assert event.nodes_before == 3
    assert event.nodes_after == 1
    assert event.bytes_delta == -16.0

    step_buffers = dict(step_gm.named_buffers())
    assert torch.equal(step_buffers["cached_scene_0"], cache[0])
    assert torch.equal(step_buffers["cached_scene_1"], cache[1])
    assert [
        node.name for node in step_gm.graph.nodes if node.op == "placeholder"
    ] == ["act", "cached_scene_2"]
    get_attr_targets = {
        str(node.target) for node in step_gm.graph.nodes if node.op == "get_attr"
    }
    assert get_attr_targets == {"cached_scene_0", "cached_scene_1"}

    # Scene-side buffers are dead-code eliminated together with their nodes.
    scene_output = [n for n in scene_gm.graph.nodes if n.op == "output"][0]
    assert len(scene_output.args[0]) == 1
    assert "const_a" not in dict(scene_gm.named_buffers())
    assert "const_b" not in dict(scene_gm.named_buffers())

    with torch.no_grad():
        expected = cache[0] + cache[1] + cache[2]
        assert torch.equal(step_gm(torch.zeros(1), cache[2])[0], expected)
        assert len(scene_gm(torch.tensor([0.5, 0.6]))) == 1


def test_promote_helper_skips_mutated_non_tensor_and_structural_mismatches() -> None:
    # Mutated first constant stays crossed; the unmutated sibling promotes.
    scene_gm, step_gm, cache = _promotion_fixture(mutated_first=True)
    crossed, event, promoted = _promote_constant_cuts_to_step_initializers(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert crossed == (0, 2)
    assert promoted == ("cached_scene_1",)
    assert event is not None
    assert "cached_scene_0" not in dict(step_gm.named_buffers())

    # Arity mismatch between the cache list and the step placeholders: no-op
    # returning every index of the cache list as passed.
    scene_gm2, step_gm2, cache2 = _promotion_fixture()
    crossed2, event2, promoted2 = _promote_constant_cuts_to_step_initializers(
        scene_gm2, step_gm2, cache2[:2], varying_count=1
    )
    assert crossed2 == (0, 1)
    assert event2 is None
    assert promoted2 == ()
    assert dict(step_gm2.named_buffers()) == {}

    # Non-tensor cut in the middle: kept crossed in place, tensors promote.
    root = nn.Module()
    root.register_buffer("const_a", torch.tensor([1.0, 2.0]))
    root.register_buffer("const_b", torch.tensor([3.0, 4.0]))
    scene_graph = fx.Graph()
    scene_graph.output(
        (scene_graph.get_attr("const_a"), 3, scene_graph.get_attr("const_b"))
    )
    scene_gm3 = fx.GraphModule(root, scene_graph)
    step_graph3 = fx.Graph()
    step_graph3.placeholder("act")
    cached3 = [step_graph3.placeholder(f"cached_scene_{idx}") for idx in range(3)]
    step_graph3.output((cached3[0], cached3[2]))
    step_gm3 = fx.GraphModule(nn.Module(), step_graph3)
    cache3 = (torch.tensor([1.0, 2.0]), 3, torch.tensor([3.0, 4.0]))
    crossed3, event3, promoted3 = _promote_constant_cuts_to_step_initializers(
        scene_gm3, step_gm3, cache3, varying_count=1  # type: ignore[arg-type]
    )
    assert crossed3 == (1,)
    assert promoted3 == ("cached_scene_0", "cached_scene_2")
    assert event3 is not None

    # Unused cache placeholder: the get_attr anchors on the output node and
    # the dead placeholder simply disappears with its promotion.
    unused_scene_gm, _unused_step_gm, unused_cache = _promotion_fixture()
    unused_graph = fx.Graph()
    unused_graph.placeholder("act")
    unused_graph.placeholder("cached_scene_0")
    used = unused_graph.placeholder("cached_scene_1")
    crossed_leaf = unused_graph.placeholder("cached_scene_2")
    unused_graph.output((used, crossed_leaf))
    unused_step_gm = fx.GraphModule(nn.Module(), unused_graph)
    crossed4, event4, promoted4 = _promote_constant_cuts_to_step_initializers(
        unused_scene_gm, unused_step_gm, unused_cache, varying_count=1
    )
    assert crossed4 == (2,)
    assert promoted4 == ("cached_scene_0", "cached_scene_1")
    assert event4 is not None
    assert [
        node.name for node in unused_step_gm.graph.nodes if node.op == "placeholder"
    ] == ["act", "cached_scene_2"]

    # Bare multi-arg scene output (no wrapping tuple): structural decline.
    bare_root = nn.Module()
    bare_root.register_buffer("const_a", torch.tensor([1.0, 2.0]))
    bare_root.register_buffer("const_b", torch.tensor([3.0, 4.0]))
    bare_graph = fx.Graph()
    bare_a = bare_graph.get_attr("const_a")
    bare_b = bare_graph.get_attr("const_b")
    bare_output = bare_graph.output((bare_a, bare_b))
    bare_output.args = (bare_a, bare_b)
    bare_scene_gm = fx.GraphModule(bare_root, bare_graph)
    bare_step_graph = fx.Graph()
    bare_step_graph.placeholder("act")
    bare_cached_a = bare_step_graph.placeholder("cached_scene_0")
    bare_cached_b = bare_step_graph.placeholder("cached_scene_1")
    bare_step_graph.output((bare_cached_a, bare_cached_b))
    bare_step_gm = fx.GraphModule(nn.Module(), bare_step_graph)
    crossed5, event5, promoted5 = _promote_constant_cuts_to_step_initializers(
        bare_scene_gm,
        bare_step_gm,
        (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])),
        varying_count=1,
    )
    assert crossed5 == (0, 1)
    assert event5 is None
    assert promoted5 == ()

    # Meta (unmaterializable) cache tensor: no byte key, so that cut is
    # never promoted even though its producer is a provable constant.
    meta_scene_gm, meta_step_gm, meta_cache = _promotion_fixture()
    meta_cache = (meta_cache[0], torch.empty(2, device="meta"), meta_cache[2])
    crossed6, event6, promoted6 = _promote_constant_cuts_to_step_initializers(
        meta_scene_gm, meta_step_gm, meta_cache, varying_count=1
    )
    assert crossed6 == (1, 2)
    assert promoted6 == ("cached_scene_0",)
    assert event6 is not None


def test_promote_helper_declines_when_crossed_would_be_empty() -> None:
    # Every cut is a constant: promoting all of them would leave the scene
    # encoder with no outputs (invalid ONNX), so the boundary is preserved.
    root = nn.Module()
    root.register_buffer("const_a", torch.tensor([1.0, 2.0]))
    root.register_buffer("const_b", torch.tensor([3.0, 4.0]))
    scene_graph = fx.Graph()
    scene_graph.output(
        (scene_graph.get_attr("const_a"), scene_graph.get_attr("const_b"))
    )
    scene_gm = fx.GraphModule(root, scene_graph)
    step_graph = fx.Graph()
    step_graph.placeholder("act")
    cached = [step_graph.placeholder(f"cached_scene_{idx}") for idx in range(2)]
    step_graph.output((cached[0], cached[1]))
    step_gm = fx.GraphModule(nn.Module(), step_graph)
    cache = (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
    crossed, event, promoted = _promote_constant_cuts_to_step_initializers(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert crossed == (0, 1)
    assert event is None
    assert promoted == ()
    assert dict(step_gm.named_buffers()) == {}


def test_promote_helper_unwrapped_and_arity_shapes_decline() -> None:
    # Single unwrapped scene output: the sole cut is a provable constant,
    # but promoting it would leave the scene encoder with no outputs, so
    # the boundary is preserved exactly and no buffer is registered.
    root = nn.Module()
    root.register_buffer("const_a", torch.tensor([1.0, 2.0]))
    scene_graph = fx.Graph()
    const_a = scene_graph.get_attr("const_a")
    scene_graph.output(const_a)
    scene_gm = fx.GraphModule(root, scene_graph)
    step_graph = fx.Graph()
    step_graph.placeholder("act")
    unwrapped_cached = step_graph.placeholder("cached_scene_0")
    step_graph.output((unwrapped_cached,))
    step_gm = fx.GraphModule(nn.Module(), step_graph)
    crossed, event, promoted = _promote_constant_cuts_to_step_initializers(
        scene_gm, step_gm, (torch.tensor([1.0, 2.0]),), varying_count=1
    )
    assert crossed == (0,)
    assert event is None
    assert promoted == ()
    assert dict(step_gm.named_buffers()) == {}
    output_node = [node for node in scene_gm.graph.nodes if node.op == "output"][0]
    assert output_node.args == (const_a,)

    # Arity mismatch isolated from the placeholder guard: the step graph
    # carries two cache placeholders for a two-tensor cache list (so the
    # placeholder guard passes), but the scene emits three cuts. No
    # buffer is registered and nothing moves.
    scene_gm2, _fixture_step_gm, cache2 = _promotion_fixture()
    step_graph2 = fx.Graph()
    step_graph2.placeholder("act")
    cached2 = [
        step_graph2.placeholder(f"cached_scene_{idx}") for idx in range(2)
    ]
    step_graph2.output(tuple(cached2))
    step_gm2 = fx.GraphModule(nn.Module(), step_graph2)
    scene_outputs_before = [
        node for node in scene_gm2.graph.nodes if node.op == "output"
    ][0].args
    crossed2, event2, promoted2 = _promote_constant_cuts_to_step_initializers(
        scene_gm2, step_gm2, cache2[:2], varying_count=1
    )
    assert crossed2 == (0, 1)
    assert event2 is None
    assert promoted2 == ()
    assert dict(step_gm2.named_buffers()) == {}
    assert [
        node for node in scene_gm2.graph.nodes if node.op == "output"
    ][0].args == scene_outputs_before


def test_promote_helper_uniquifies_buffer_name_on_collision() -> None:
    scene_gm, step_gm, cache = _promotion_fixture()
    # A live step buffer already owns the survivor placeholder name.
    existing = torch.tensor([9.0, 9.0])
    step_gm.register_buffer("cached_scene_0", existing.clone())
    output_first = [n for n in step_gm.graph.nodes if n.op == "output"][0]
    with step_gm.graph.inserting_before(output_first):
        live = step_gm.graph.get_attr("cached_scene_0")
    output_node = [n for n in step_gm.graph.nodes if n.op == "output"][0]
    with step_gm.graph.inserting_before(output_node):
        step_gm.graph.call_function(operator.add, (output_node.args[0], live))
    # Rewire the last add into the output so the live buffer stays referenced.
    adds = [n for n in step_gm.graph.nodes if n.op == "call_function"]
    output_node.args = (adds[-1],)
    step_gm.recompile()

    crossed, event, promoted = _promote_constant_cuts_to_step_initializers(
        scene_gm, step_gm, cache, varying_count=1
    )
    assert crossed == (2,)
    assert promoted == ("cached_scene_0_promoted", "cached_scene_1")
    assert event is not None
    step_buffers = dict(step_gm.named_buffers())
    assert torch.equal(step_buffers["cached_scene_0"], existing)
    assert torch.equal(step_buffers["cached_scene_0_promoted"], cache[0])


def test_hoist_without_promotion_candidates_schedule_is_byte_identical(
    tmp_path: Path,
) -> None:
    # Backward-compat pin (MKT-1328): a bundle with no promotion candidates
    # serializes exactly as before the promoted field existed.
    torch.manual_seed(101)
    policy = _TinyPolicy().eval()
    act = torch.randn(2, 4)
    t = torch.zeros(2)
    scene = torch.randn(2, 4)
    cfg = SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=False),
        quantization=QuantizationConfig(enabled=False),
        verify_numerics=False,
    )
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, t, scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=cfg,
    )
    assert report.boundary_promotion is None
    assert report.boundary_promoted_count == 0
    assert rollout.promoted_constant_tensors == ()
    bundle = export_hoisted_bundle(
        rollout, act.clone(), [scene], output_dir=tmp_path / "tiny"
    )
    schedule_text = bundle.schedule_json_path.read_text(encoding="utf-8")
    assert "promoted_constant_tensors" not in schedule_text
    import markat

    expected = (
        '{\n'
        f'  "markat_version": "{markat.__version__}",\n'
        '  "target_backend": "generic_onnx",\n'
        '  "num_steps": 3,\n'
        '  "dt": 0.3333333333333333,\n'
        '  "convention": "noise_at_zero",\n'
        '  "t_start": 0.0,\n'
        '  "t_end": 1.0,\n'
        '  "scene_encoder_onnx": "scene_encoder.onnx",\n'
        '  "denoise_step_onnx": "denoise_step.onnx",\n'
        '  "scene_inputs": [\n'
        '    "scene"\n'
        '  ],\n'
        '  "scene_cache_tensors": [\n'
        '    {\n'
        '      "scene_output": "linear_1",\n'
        '      "step_input": "cached_scene_0",\n'
        '      "shape": [\n'
        '        2,\n'
        '        4\n'
        '      ]\n'
        '    }\n'
        '  ],\n'
        '  "step_varying_inputs": [\n'
        '    "act",\n'
        '    "t"\n'
        '  ],\n'
        '  "step_output": "linear"\n'
        '}'
    )
    assert schedule_text == expected


class _OnlyDuplicateConstantPolicy(nn.Module):
    """Nothing crosses except one duplicated constant table."""

    def __init__(self) -> None:
        super().__init__()
        freqs = torch.tensor([0.1, 0.2, 0.3, 0.4])
        self.register_buffer("freqs_a", freqs.clone())
        self.register_buffer("freqs_b", freqs.clone())

    def forward(
        self, act: torch.Tensor, t: torch.Tensor, scene: torch.Tensor
    ) -> torch.Tensor:
        return act + torch.cos(self.freqs_a) + torch.cos(self.freqs_b) + t.unsqueeze(1)


def test_hoist_dedupe_without_promotion_when_crossed_would_be_empty() -> None:
    # Dedupe collapses the pair, but promoting the survivor would leave the
    # scene encoder with no outputs, so promotion declines and the single
    # constant still crosses (MKT-1328 empty-crossed guard at hoist level).
    torch.manual_seed(1328)
    policy = _OnlyDuplicateConstantPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=True),
    )
    assert report.boundary_cache_tensors_before == 2
    assert report.boundary_cache_tensors_after == 1
    assert report.boundary_dedupe is not None
    assert report.boundary_dedupe.nodes_before == 2
    assert report.boundary_dedupe.nodes_after == 1
    assert report.boundary_promotion is None
    assert report.boundary_promoted_count == 0
    assert rollout.promoted_constant_tensors == ()
    with torch.no_grad():
        cache = rollout.encode_scene(scene)
        assert len(cache) == 1
        assert torch.equal(cache[0], torch.cos(policy.freqs_a))
        assert torch.equal(
            rollout.rollout_euler(act.clone(), scene, num_steps=3),
            _joint_rollout(policy, act, scene, 3),
        )


def test_hoist_promotion_preserves_declared_dynamic_batch_on_crossed_cache() -> None:
    # With a declared batch axis, promotion rewires the step placeholders
    # and re-propagates metadata: the surviving crossed cache input keeps
    # its inherited batch symbol (MKT-1328 metadata re-propagation).
    torch.manual_seed(1322)
    policy = _DuplicateConstantPolicy().eval()
    act = torch.randn(2, 4)
    scene = torch.randn(2, 4)
    batch = Dim("batch", min=1, max=8)
    rollout, report = hoist_loop_invariant_conditioning(
        policy,
        example_step_inputs=(act, torch.zeros(2), scene),
        varying_inputs=(0, 1),
        num_steps=3,
        config=_constant_cut_config(folded=True),
        dynamic_shapes={"act": {0: batch}, "t": {0: batch}, "scene": {0: batch}},
    )
    assert report.boundary_promotion is not None
    assert rollout.promoted_constant_tensors == ("cached_scene_0", "cached_scene_2")
    symbol = sympy.Symbol("batch", integer=True, positive=True)
    step_shapes = _placeholder_shapes(rollout.denoise_step)
    assert step_shapes["act"][0] == symbol
    assert step_shapes["t"][0] == symbol
    assert step_shapes["cached_scene_3"][0] == symbol
    with torch.no_grad():
        out = rollout.rollout_euler(torch.randn(5, 4), torch.randn(5, 4), num_steps=2)
    assert out.shape == (5, 4)


def test_export_rejects_promoted_name_without_step_buffer(tmp_path: Path) -> None:
    rollout = _rollout()
    rollout.promoted_constant_tensors = ("missing_promoted_buffer",)
    with pytest.raises(ValueError, match="promoted constant"):
        export_hoisted_bundle(
            rollout,
            torch.randn(2, 4),
            [torch.randn(2, 4)],
            output_dir=tmp_path / "bad_promoted",
        )
    # Validation fails before any artifact is written.
    assert not (tmp_path / "bad_promoted" / "markat_schedule.json").exists()


def test_export_tolerates_rollout_without_promoted_attribute(tmp_path: Path) -> None:
    # Backward compat: a rollout object predating the promoted field (no
    # attribute at all) exports exactly the legacy schedule shape.
    rollout = _rollout()
    del rollout.promoted_constant_tensors
    bundle = export_hoisted_bundle(
        rollout,
        torch.randn(2, 4),
        [torch.randn(2, 4)],
        output_dir=tmp_path / "legacy_rollout",
    )
    schedule = json.loads(bundle.schedule_json_path.read_text(encoding="utf-8"))
    assert "promoted_constant_tensors" not in schedule
    assert len(schedule["scene_cache_tensors"]) == 1
