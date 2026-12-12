"""Tests for diffusion loop hoisting, the dual-rate rollout wrapper, and cross-attention expansion."""

from __future__ import annotations

import pytest
import sympy
import torch
import torch.fx as fx
import torch.nn as nn
from torch.export import Dim

import markat
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.report import FidelityMetrics
from markat.robotics.loop_hoister import (
    HoistedDiffusionRollout,
    LoopHoistReport,
    _clone_referenced_state_into_module,
    _declared_dims_by_symbol,
    _expand_cross_attention_for_hoisting,
    _inherited_cache_shapes,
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
