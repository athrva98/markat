"""Acceptance and parity tests for ConvTranspose/BN, RMSNorm, and per-channel affine folding."""

from __future__ import annotations

import operator
from typing import Any

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

import markat
from markat.config import QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.passes.folding import fold_affine_norms


def _config() -> SimplificationConfig:
    return SimplificationConfig(
        unified_egraph_mode=False,
        quantization=QuantizationConfig(enabled=False),
        structural=StructuralConfig(
            enable_block_diagonal_linear=False,
            enable_low_rank_svd=False,
        ),
    )


def _assert_tree_close(actual: Any, expected: Any, atol: float = 1e-5) -> None:
    if isinstance(expected, (tuple, list)):
        assert isinstance(actual, (tuple, list))
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_tree_close(a, e, atol=atol)
        return
    assert isinstance(actual, torch.Tensor)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0.0)


def _simplify_and_check(model: nn.Module, x: torch.Tensor) -> tuple[fx.GraphModule, Any]:
    model = model.eval()
    with torch.no_grad():
        reference = model(x)
    simplified, report = markat.simplify(model, example_inputs=(x,), config=_config())
    with torch.no_grad():
        actual = simplified(x)
    _assert_tree_close(actual, reference)
    return simplified, report


def _fold_and_check(model: nn.Module, x: torch.Tensor) -> tuple[fx.GraphModule, list[Any]]:
    model = model.eval()
    with torch.no_grad():
        reference = model(x)
    gm = fx.symbolic_trace(model)
    events = fold_affine_norms(gm)
    with torch.no_grad():
        actual = gm(x)
    _assert_tree_close(actual, reference)
    return gm, events


def _rule_names(report: Any) -> list[str]:
    return [getattr(event, "rule_name", event) for event in report.rewrites]


def _randomize_bn(bn: nn.BatchNorm2d) -> None:
    """Give a BN non-unit affine and non-trivial running statistics."""
    with torch.no_grad():
        sign = torch.where(torch.rand_like(bn.weight) < 0.5, -1.0, 1.0)
        bn.weight.copy_(sign * torch.empty_like(bn.weight).uniform_(0.5, 1.5))
        bn.bias.uniform_(-1.0, 1.0)
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.25, 4.0)


def _randomize_batch_norms(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            _randomize_bn(module)


def _randomize_norm(norm: nn.Module) -> None:
    with torch.no_grad():
        norm.weight.normal_()
        if getattr(norm, "bias", None) is not None:
            norm.bias.normal_()


class _Bottleneck(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(16, 8, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(8)
        self.conv3 = nn.Conv2d(8, 32, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn1(self.conv1(x)))
        h = torch.relu(self.bn2(self.conv2(h)))
        return self.bn3(self.conv3(h))


def test_resnet_bottleneck_folds_all_conv_bn_pairs() -> None:
    torch.manual_seed(301)
    model = _Bottleneck()
    _randomize_batch_norms(model)
    originals = {
        name: getattr(model, name).weight.detach().clone() for name in ("conv1", "conv2", "conv3")
    }
    x = torch.randn(2, 16, 8, 8)
    simplified, report = _simplify_and_check(model, x)

    assert _rule_names(report).count("conv_bn_fusion") == 3
    assert not any(isinstance(module, nn.BatchNorm2d) for module in simplified.modules())
    for name in ("conv1", "conv2", "conv3"):
        folded = getattr(simplified, name)
        assert folded.bias is not None
        assert not torch.equal(folded.weight, originals[name])


class _ConvNeXtBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(8, 8, 7, padding=3, groups=8)
        self.norm = nn.LayerNorm(8)
        self.pointwise = nn.Linear(8, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = x.permute(0, 2, 3, 1)
        return self.pointwise(self.norm(x))


def test_convnext_block_absorbs_layernorm_into_linear() -> None:
    torch.manual_seed(302)
    model = _ConvNeXtBlock()
    _randomize_norm(model.norm)
    gamma = model.norm.weight.detach().clone()
    beta = model.norm.bias.detach().clone()
    original_weight = model.pointwise.weight.detach().clone()
    original_bias = model.pointwise.bias.detach().clone()
    x = torch.randn(2, 8, 8, 8)
    simplified, report = _simplify_and_check(model, x)

    assert _rule_names(report).count("layernorm_affine_absorption") == 1
    assert simplified.norm.elementwise_affine is False
    assert simplified.norm.weight is None
    assert simplified.pointwise.weight.shape == (32, 8)
    expected_weight = original_weight * gamma.unsqueeze(0)
    expected_bias = original_bias + torch.matmul(original_weight, beta)
    torch.testing.assert_close(simplified.pointwise.weight, expected_weight, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(simplified.pointwise.bias, expected_bias, atol=1e-5, rtol=0.0)
    assert not torch.equal(simplified.pointwise.weight, original_weight)


class _UNetUpsample(nn.Module):
    def __init__(self, bias: bool, groups: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            4,
            8,
            3,
            stride=2,
            padding=1,
            output_padding=1,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.up(x)))


def _expected_transposed_bn(
    weight: torch.Tensor, bias: torch.Tensor | None, bn: nn.BatchNorm2d, groups: int
) -> tuple[torch.Tensor, torch.Tensor]:
    gamma = bn.weight.detach() if bn.affine else torch.ones(bn.num_features)
    beta = bn.bias.detach() if bn.affine else torch.zeros(bn.num_features)
    scale = gamma / torch.sqrt(bn.running_var.detach() + bn.eps)
    if groups == 1:
        new_weight = weight * scale.reshape(1, weight.shape[1], 1, 1)
    else:
        per_group = weight.shape[1]
        in_per_group = weight.shape[0] // groups
        grouped = weight.reshape(groups, in_per_group, per_group, *weight.shape[2:])
        new_weight = (grouped * scale.reshape(groups, 1, per_group, 1, 1)).reshape_as(weight)
    base_bias = (
        bias if bias is not None else torch.zeros(bn.num_features, dtype=weight.dtype)
    )
    new_bias = (base_bias - bn.running_mean.detach()) * scale + beta
    return new_weight, new_bias


@pytest.mark.parametrize(("bias", "groups"), [(True, 1), (False, 1), (True, 2), (False, 2)])
def test_unet_convtranspose_bn_fold_and_parity(bias: bool, groups: int) -> None:
    torch.manual_seed(303)
    model = _UNetUpsample(bias, groups)
    _randomize_bn(model.bn)
    original_weight = model.up.weight.detach().clone()
    original_bias = None if model.up.bias is None else model.up.bias.detach().clone()
    x = torch.randn(2, 4, 8, 8)

    gm, events = _fold_and_check(model, x)
    assert [event.rule_name for event in events] == ["conv_transpose_bn_fusion"]
    assert not any(isinstance(module, nn.BatchNorm2d) for module in gm.modules())
    assert gm.up.bias is not None
    assert gm.up.groups == groups
    expected_weight, expected_bias = _expected_transposed_bn(
        original_weight, original_bias, model.bn, groups
    )
    torch.testing.assert_close(gm.up.weight, expected_weight, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(gm.up.bias, expected_bias, atol=1e-5, rtol=0.0)
    assert not torch.equal(gm.up.weight, original_weight)


class _QKVAttention(nn.Module):
    def __init__(self, eps: float | None = None) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(8, eps=eps)
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.k_proj = nn.Linear(8, 8, bias=True)
        self.v_proj = nn.Linear(8, 8, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm(x)
        return self.q_proj(h), self.k_proj(h), self.v_proj(h)


def test_llama_rmsnorm_affine_absorbed_into_qkv_linears() -> None:
    torch.manual_seed(304)
    model = _QKVAttention(eps=1e-6)
    _randomize_norm(model.norm)
    x = torch.randn(4, 8)
    gamma = model.norm.weight.detach().clone()
    assert not torch.allclose(gamma, torch.ones_like(gamma))

    gm, events = _fold_and_check(model, x)
    assert [event.rule_name for event in events] == ["rmsnorm_affine_absorption"]
    assert "3 downstream Linear" in events[0].description
    assert gm.norm.elementwise_affine is False
    assert gm.norm.eps == 1e-6
    # One event covers all three projections; no beta shift and no new bias.
    for name in ("q_proj", "k_proj", "v_proj"):
        folded = getattr(gm, name)
        original = getattr(model, name)
        assert torch.allclose(folded.weight, original.weight * gamma.unsqueeze(0))
        assert not torch.equal(folded.weight, original.weight)
        assert (folded.bias is None) == (original.bias is None)
        if original.bias is not None:
            assert torch.equal(folded.bias, original.bias)


class _RMSNormNonLinearConsumer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(8)
        self.proj = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(x)
        return self.proj(h), torch.sigmoid(h)


def test_rmsnorm_refuses_non_linear_consumer() -> None:
    torch.manual_seed(305)
    model = _RMSNormNonLinearConsumer()
    x = torch.randn(4, 8)
    simplified, report = _simplify_and_check(model, x)

    assert "rmsnorm_affine_absorption" not in _rule_names(report)
    assert simplified.norm.elementwise_affine is True


def test_rmsnorm_refuses_multi_called_linear() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(8)
            self.proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.norm(x)
            return self.proj(h), self.proj(h)

    torch.manual_seed(306)
    model = Model().eval()
    gm = fx.symbolic_trace(model)
    assert fold_affine_norms(gm) == []
    assert gm.norm.elementwise_affine is True


def test_rmsnorm_refuses_ineligible_modules() -> None:
    class MultiDim(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm((2, 8))
            self.proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(self.norm(x))

    class MismatchedFeature(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(8)
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(self.norm(x))

    class DtypeMismatch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(8)
            self.proj = nn.Linear(8, 8).double()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(self.norm(x))

    for model in (MultiDim(), MismatchedFeature(), DtypeMismatch()):
        gm = fx.symbolic_trace(model.eval())
        assert fold_affine_norms(gm) == []
        assert gm.norm.elementwise_affine is True

    # A manually removed weight is not a valid affine parameter set.
    class SingleLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(8)
            self.proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(self.norm(x))

    missing_weight = fx.symbolic_trace(SingleLinear().eval())
    missing_weight.norm.weight = None  # type: ignore[assignment]
    assert fold_affine_norms(missing_weight) == []

    # A wrong-length weight is rejected before any mutation.
    bad_shape = fx.symbolic_trace(SingleLinear().eval())
    bad_shape.norm.weight = nn.Parameter(torch.ones(4))
    assert fold_affine_norms(bad_shape) == []


def _chain(y: torch.Tensor, order: str, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    if order == "mul_add":
        return y * scale + shift
    return (y + shift) * scale


class _LinearAffine(nn.Module):
    def __init__(self, order: str, scale_shape: tuple[int, ...]) -> None:
        super().__init__()
        self.proj = nn.Linear(6, 8, bias=True)
        self.order = order
        self.register_buffer("scale", torch.randn(scale_shape))
        self.register_buffer("shift", torch.randn(scale_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _chain(self.proj(x), self.order, self.scale, self.shift)


@pytest.mark.parametrize("order", ["mul_add", "add_mul"])
@pytest.mark.parametrize("scale_shape", [(8,), (1, 8)])
def test_per_channel_linear_chains_fold_both_orders(order: str, scale_shape: tuple[int, ...]) -> None:
    torch.manual_seed(307)
    model = _LinearAffine(order, scale_shape)
    x = torch.randn(4, 6)
    simplified, report = _simplify_and_check(model, x)

    assert _rule_names(report).count("per_channel_affine_fold") == 1
    assert [node.op for node in simplified.graph.nodes] == ["placeholder", "call_module", "output"]
    assert simplified.proj.bias is not None


def test_per_channel_constant_left_operands_fold() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)
            self.register_buffer("scale", torch.randn(8))
            self.register_buffer("shift", torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Constant on the left of both ops exercises the reversed operand order.
            return self.shift + self.scale * self.proj(x)

    torch.manual_seed(313)
    gm, events = _fold_and_check(Model(), torch.randn(4, 6))
    assert [event.rule_name for event in events] == ["per_channel_affine_fold"]


def test_per_channel_refuses_scalar_operand() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)
            self.register_buffer("shift", torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x) * 2.0 + self.shift

    gm, events = _fold_and_check(Model(), torch.randn(4, 6))
    assert [e.rule_name for e in events] == ["per_channel_scale_fold"]


class _ConvAffine(nn.Module):
    def __init__(self, conv: nn.Module, order: str, scale_shape: tuple[int, ...]) -> None:
        super().__init__()
        self.conv = conv
        self.order = order
        self.register_buffer("scale", torch.randn(scale_shape))
        self.register_buffer("shift", torch.randn(scale_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _chain(self.conv(x), self.order, self.scale, self.shift)


@pytest.mark.parametrize("order", ["mul_add", "add_mul"])
def test_per_channel_conv2d_chains_fold_both_orders(order: str) -> None:
    torch.manual_seed(308)
    model = _ConvAffine(nn.Conv2d(4, 8, 3, padding=1, bias=False), order, (8, 1, 1))
    x = torch.randn(2, 4, 8, 8)
    simplified, report = _simplify_and_check(model, x)

    assert _rule_names(report).count("per_channel_affine_fold") == 1
    assert [node.op for node in simplified.graph.nodes] == ["placeholder", "call_module", "output"]
    assert simplified.conv.bias is not None


@pytest.mark.parametrize(
    ("conv", "shape", "scale_shape"),
    [
        (nn.Conv1d(4, 8, 3, padding=1), (2, 4, 8), (8, 1)),
        (nn.Conv3d(4, 8, 3, padding=1), (2, 4, 6, 6, 6), (8, 1, 1, 1)),
        (
            nn.ConvTranspose2d(4, 8, 3, stride=2, padding=1, output_padding=1, bias=False),
            (2, 4, 8, 8),
            (8, 1, 1),
        ),
        (
            nn.ConvTranspose2d(
                4, 8, 3, stride=2, padding=1, output_padding=1, groups=2, bias=False
            ),
            (2, 4, 8, 8),
            (8, 1, 1),
        ),
        # Leading-singleton forms broadcast exactly like the canonical
        # ``(C, 1, 1)`` against a fixed 4-D output.
        (nn.Conv2d(4, 8, 3, padding=1), (2, 4, 8, 8), (1, 8, 1, 1)),
        (
            nn.ConvTranspose2d(4, 8, 3, stride=2, padding=1, output_padding=1, bias=False),
            (2, 4, 8, 8),
            (1, 8, 1, 1),
        ),
    ],
)
def test_per_channel_conv_variants_fold(
    conv: nn.Module, shape: tuple[int, ...], scale_shape: tuple[int, ...]
) -> None:
    torch.manual_seed(309)
    model = _ConvAffine(conv, "add_mul", scale_shape)
    x = torch.randn(*shape)

    gm, events = _fold_and_check(model, x)
    assert [event.rule_name for event in events] == ["per_channel_affine_fold"]
    assert [node.op for node in gm.graph.nodes] == ["placeholder", "call_module", "output"]


def test_per_channel_linear_leading_singleton_folds_on_rank_three_output() -> None:
    """``(1, 1, O)`` folds only when the propagated output rank proves the broadcast is per-channel."""
    torch.manual_seed(316)
    model = _LinearAffine("mul_add", (1, 1, 8))
    x = torch.randn(2, 3, 6)
    simplified, report = _simplify_and_check(model, x)

    assert _rule_names(report).count("per_channel_affine_fold") == 1
    assert [node.op for node in simplified.graph.nodes] == ["placeholder", "call_module", "output"]
    assert simplified.proj.bias is not None


def test_per_channel_linear_leading_singleton_refused_without_rank_three_output() -> None:
    # A 2-D output broadcast with ``(1, 1, O)`` grows the rank to ``(1, N, O)``,
    # so the propagated rank-2 metadata must keep the form refused.
    torch.manual_seed(317)
    model = _LinearAffine("mul_add", (1, 1, 8))
    x = torch.randn(4, 6)
    simplified, report = _simplify_and_check(model, x)
    assert _rule_names(report).count("per_channel_affine_fold") == 0
    assert any(node.op == "call_function" for node in simplified.graph.nodes)

    # Without propagated shape metadata the output rank is unknown, so the
    # form is refused even though a 3-D input would broadcast correctly.
    gm, events = _fold_and_check(_LinearAffine("mul_add", (1, 1, 8)), torch.randn(2, 3, 6))
    assert events == []
    assert any(node.op == "call_function" for node in gm.graph.nodes)


def test_per_channel_refuses_multiple_consumers() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.register_buffer("scale", torch.randn(8, 1, 1))
            self.register_buffer("shift", torch.randn(8, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.conv(x)
            return _chain(y, "mul_add", self.scale, self.shift) + y

    torch.manual_seed(310)
    model = Model().eval()
    x = torch.randn(2, 4, 8, 8)
    gm, events = _fold_and_check(model, x)
    assert events == []
    assert any(node.op == "call_function" for node in gm.graph.nodes)


def test_per_channel_refuses_multiple_users_of_first_affine() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)
            self.register_buffer("scale", torch.randn(8))
            self.register_buffer("shift", torch.randn(8))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            scaled = self.proj(x) * self.scale
            return scaled + self.shift, scaled

    torch.manual_seed(311)
    model = Model().eval()
    x = torch.randn(4, 6)
    gm, events = _fold_and_check(model, x)
    assert events == []


def test_per_channel_refuses_runtime_constants() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)

        def forward(
            self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
        ) -> torch.Tensor:
            return self.proj(x) * scale + shift

    torch.manual_seed(312)
    model = Model().eval()
    x = torch.randn(4, 6)
    scale = torch.randn(8)
    shift = torch.randn(8)
    with torch.no_grad():
        reference = model(x, scale, shift)
    gm = fx.symbolic_trace(model)
    assert fold_affine_norms(gm) == []
    with torch.no_grad():
        _assert_tree_close(gm(x, scale, shift), reference)


def test_per_channel_refuses_ambiguous_broadcasts() -> None:
    class Conv1DLengthBroadcast(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(4, 8, 3, padding=1)
            self.register_buffer("scale", torch.randn(8))
            self.register_buffer("shift", torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x) * self.scale + self.shift

    class Conv2DSpatialBroadcast(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.register_buffer("scale", torch.randn(8, 1, 8))
            self.register_buffer("shift", torch.randn(8, 1, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x) * self.scale + self.shift

    class Conv2DWrongChannelCount(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.register_buffer("scale", torch.randn(7, 1, 1))
            self.register_buffer("shift", torch.randn(7, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x) * self.scale + self.shift

    class LinearWrongRank(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)
            self.register_buffer("scale", torch.randn(4, 8))
            self.register_buffer("shift", torch.randn(4, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x) * self.scale + self.shift

    cases = [
        (Conv1DLengthBroadcast(), torch.randn(2, 4, 8)),
        (Conv2DSpatialBroadcast(), torch.randn(2, 4, 8, 8)),
    ]
    for model, x in cases:
        gm, events = _fold_and_check(model.eval(), x)
        assert events == []

    # These shapes would fail at runtime; only the folding guard is exercised.
    for model in (Conv2DWrongChannelCount(), LinearWrongRank()):
        gm = fx.symbolic_trace(model.eval())
        assert fold_affine_norms(gm) == []


def test_per_channel_leading_singleton_forms_mismatched_are_refused() -> None:
    class ConvLeadingChannelAxis(nn.Module):
        # ``(C, 1, 1, 1)`` has the extra axis in the wrong place: the leading
        # axis must be a singleton, not the channel count.
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.register_buffer("scale", torch.randn(8, 1, 1, 1))
            self.register_buffer("shift", torch.randn(8, 1, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x) * self.scale + self.shift

    class ConvLeadingSingletonWrongNumel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.register_buffer("scale", torch.randn(1, 7, 1, 1))
            self.register_buffer("shift", torch.randn(1, 7, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x) * self.scale + self.shift

    # These shapes would fail at runtime; only the folding guard is exercised.
    for model in (ConvLeadingChannelAxis(), ConvLeadingSingletonWrongNumel()):
        gm = fx.symbolic_trace(model.eval())
        assert fold_affine_norms(gm) == []

    # With rank-3 output metadata present, ``(1, 2, O)`` is still refused: the
    # inner axis is not a singleton, so it would scale the token axis instead.
    torch.manual_seed(318)
    token_scaled = fx.symbolic_trace(_LinearAffine("mul_add", (1, 2, 8)).eval())
    proj_node = next(
        node for node in token_scaled.graph.nodes if node.op == "call_module"
    )
    proj_node.meta["markat_shape"] = (2, 3, 8)
    assert fold_affine_norms(token_scaled) == []
    assert any(node.op == "call_function" for node in token_scaled.graph.nodes)


def test_per_channel_refuses_dtype_mismatch_and_missing_attr() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)
            self.register_buffer("scale", torch.randn(8).double())
            self.register_buffer("shift", torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x) * self.scale + self.shift

    model = Model().eval()
    x = torch.randn(4, 6)
    gm = fx.symbolic_trace(model)
    assert fold_affine_norms(gm) == []
    with torch.no_grad():
        _assert_tree_close(gm(x), model(x))

    missing = fx.symbolic_trace(model)
    delattr(missing, "scale")
    assert fold_affine_norms(missing) == []


def test_per_channel_scalar_constant_refused() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)
            self.register_buffer("scale", torch.tensor(2.0))
            self.register_buffer("shift", torch.tensor(3.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x) * self.scale + self.shift

    model = Model().eval()
    gm, events = _fold_and_check(model, torch.randn(4, 6))
    assert events == []


@pytest.mark.parametrize("order", ["mul_add", "add_mul"])
def test_per_channel_method_form_chains_fold(order: str) -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)
            self.register_buffer("scale", torch.randn(8))
            self.register_buffer("shift", torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.proj(x)
            if order == "mul_add":
                return y.mul(self.scale).add(self.shift)
            return y.add(self.shift).mul(self.scale)

    torch.manual_seed(314)
    gm, events = _fold_and_check(Model(), torch.randn(4, 6))
    assert [event.rule_name for event in events] == ["per_channel_affine_fold"]


def test_per_channel_affine_with_kwargs_refused() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(6, 8)
            self.register_buffer("scale", torch.randn(8))
            self.register_buffer("shift", torch.randn(8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.add(self.proj(x) * self.scale, self.shift, alpha=2.0)

    gm, events = _fold_and_check(Model(), torch.randn(4, 6))
    assert events == []
    assert any(
        node.op == "call_function" and node.target is torch.add for node in gm.graph.nodes
    )


def test_per_channel_non_tensor_get_attr_refused() -> None:
    root = nn.Module()
    root.add_module("proj", nn.Linear(6, 8))
    root.register_buffer("shift", torch.randn(8))
    root.not_a_tensor = 5

    graph = fx.Graph()
    x = graph.placeholder("x")
    proj = graph.call_module("proj", (x,))
    scale = graph.get_attr("not_a_tensor")
    scaled = graph.call_function(operator.mul, (proj, scale))
    shift = graph.get_attr("shift")
    added = graph.call_function(operator.add, (scaled, shift))
    graph.output(added)
    gm = fx.GraphModule(root, graph)

    assert fold_affine_norms(gm) == []


class _ConvTransposeBN(nn.Module):
    def __init__(self, bn: nn.Module) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(4, 8, 3, stride=2, padding=1, output_padding=1)
        self.bn = bn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.up(x))


def test_convtranspose_bn_refuses_training_stats_and_mismatches() -> None:
    x = torch.randn(2, 4, 8, 8)

    training = _ConvTransposeBN(nn.BatchNorm2d(8)).train()
    gm = fx.symbolic_trace(training)
    assert fold_affine_norms(gm) == []

    no_stats = _ConvTransposeBN(nn.BatchNorm2d(8, track_running_stats=False)).eval()
    gm = fx.symbolic_trace(no_stats)
    assert fold_affine_norms(gm) == []

    wrong_features = _ConvTransposeBN(nn.BatchNorm2d(4)).eval()
    gm = fx.symbolic_trace(wrong_features)
    assert fold_affine_norms(gm) == []

    # Affine-free BN still has running statistics and folds.
    affine_free = _ConvTransposeBN(nn.BatchNorm2d(8, affine=False)).eval()
    gm, events = _fold_and_check(affine_free, x)
    assert [event.rule_name for event in events] == ["conv_transpose_bn_fusion"]

    double_bn = _ConvTransposeBN(nn.BatchNorm2d(8).double()).eval()
    gm = fx.symbolic_trace(double_bn)
    assert fold_affine_norms(gm) == []

    stats_dtype_bn = _ConvTransposeBN(nn.BatchNorm2d(8)).eval()
    stats_dtype_bn.bn.running_mean = stats_dtype_bn.bn.running_mean.double()
    stats_dtype_bn.bn.running_var = stats_dtype_bn.bn.running_var.double()
    gm = fx.symbolic_trace(stats_dtype_bn)
    assert fold_affine_norms(gm) == []

    stats_device_bn = _ConvTransposeBN(nn.BatchNorm2d(8)).eval()
    stats_device_bn.bn.running_mean = torch.zeros(8, device="meta")
    stats_device_bn.bn.running_var = torch.ones(8, device="meta")
    gm = fx.symbolic_trace(stats_device_bn)
    assert fold_affine_norms(gm) == []

    meta_bn = _ConvTransposeBN(nn.BatchNorm2d(8).to("meta")).eval()
    gm = fx.symbolic_trace(meta_bn)
    assert fold_affine_norms(gm) == []


def test_shared_conv_with_two_affine_chains_refused() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1)
            self.register_buffer("scale1", torch.randn(8, 1, 1))
            self.register_buffer("shift1", torch.randn(8, 1, 1))
            self.register_buffer("scale2", torch.randn(8, 1, 1))
            self.register_buffer("shift2", torch.randn(8, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            first = _chain(self.conv(x), "mul_add", self.scale1, self.shift1)
            second = _chain(self.conv(x), "add_mul", self.scale2, self.shift2)
            return first + second

    torch.manual_seed(315)
    gm, events = _fold_and_check(Model(), torch.randn(2, 4, 8, 8))
    assert events == []
    assert sum(
        1 for node in gm.graph.nodes if node.op == "call_module" and node.target == "conv"
    ) == 2


def test_shared_rmsnorm_with_two_linear_call_sites_refused() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(8)
            self.q_proj = nn.Linear(8, 8)
            self.k_proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.q_proj(self.norm(x)), self.k_proj(self.norm(x))

    torch.manual_seed(316)
    gm, events = _fold_and_check(Model(), torch.randn(4, 8))
    assert events == []
    assert gm.norm.elementwise_affine is True
    assert sum(
        1 for node in gm.graph.nodes if node.op == "call_module" and node.target == "norm"
    ) == 2


def test_shared_convtranspose_across_two_batch_norms_refused() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.ConvTranspose2d(
                4, 8, 3, stride=2, padding=1, output_padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(8)
            self.bn2 = nn.BatchNorm2d(8)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.bn1(self.up(x)), self.bn2(self.up(x))

    torch.manual_seed(317)
    gm, events = _fold_and_check(Model(), torch.randn(2, 4, 8, 8))
    assert events == []
    assert any(isinstance(module, nn.BatchNorm2d) for module in gm.modules())
    assert sum(
        1 for node in gm.graph.nodes if node.op == "call_module" and node.target == "up"
    ) == 2


def test_shared_conv_across_two_batch_norms_refused() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 8, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(8)
            self.bn2 = nn.BatchNorm2d(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn1(self.conv(x)) + self.bn2(self.conv(x))

    torch.manual_seed(321)
    gm, events = _fold_and_check(Model(), torch.randn(2, 4, 8, 8))
    assert events == []
    assert any(isinstance(module, nn.BatchNorm2d) for module in gm.modules())
    assert sum(
        1 for node in gm.graph.nodes if node.op == "call_module" and node.target == "conv"
    ) == 2


def test_shared_linear_across_two_batch_norms_refused() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8, bias=False)
            self.bn1 = nn.BatchNorm1d(8)
            self.bn2 = nn.BatchNorm1d(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn1(self.fc(x)) + self.bn2(self.fc(x))

    torch.manual_seed(322)
    gm, events = _fold_and_check(Model(), torch.randn(4, 8))
    assert events == []
    assert any(isinstance(module, nn.BatchNorm1d) for module in gm.modules())
    assert sum(
        1 for node in gm.graph.nodes if node.op == "call_module" and node.target == "fc"
    ) == 2


def test_observed_linear_weight_blocks_rmsnorm_absorption() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(8)
            self.q_proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.norm(x)
            return self.q_proj(h), self.q_proj.weight

    torch.manual_seed(318)
    gm, events = _fold_and_check(Model(), torch.randn(4, 8))
    assert events == []
    assert gm.norm.elementwise_affine is True
    assert any(
        node.op == "get_attr" and node.target == "q_proj.weight" for node in gm.graph.nodes
    )


def test_observed_rmsnorm_weight_does_not_raise_or_fold() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(8)
            self.q_proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.norm(x)
            return self.q_proj(h), self.norm.weight

    torch.manual_seed(319)
    gm, events = _fold_and_check(Model(), torch.randn(4, 8))
    assert events == []
    assert gm.norm.elementwise_affine is True
    assert any(
        node.op == "get_attr" and node.target == "norm.weight" for node in gm.graph.nodes
    )


def test_observed_layernorm_weight_does_not_raise_or_fold() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(8)
            self.proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.norm(x)
            return self.proj(h), self.norm.weight

    torch.manual_seed(320)
    gm, events = _fold_and_check(Model(), torch.randn(4, 8))
    assert events == []
    assert gm.norm.elementwise_affine is True
    assert any(
        node.op == "get_attr" and node.target == "norm.weight" for node in gm.graph.nodes
    )


class _ConvBnModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.conv(x)))


class _LinearBnModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(6, 8)
        self.bn = nn.BatchNorm1d(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn(self.fc(x)))


class _LayerNormLinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(16)
        self.fc = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.ln(x))


class _RMSNormLinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rms = nn.RMSNorm(16)
        self.fc = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.rms(x))


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: _UNetUpsample(True, 1),  # conv_transpose_bn_fusion
        lambda: _ConvBnModel(),  # conv_bn_fusion
        lambda: _LinearBnModel(),  # linear_bn_fusion
        lambda: _LayerNormLinearModel(),  # layernorm_affine_absorption
        lambda: _RMSNormLinearModel(),  # rmsnorm_affine_absorption
    ],
)
def test_folds_refused_on_meta_modules_without_lying_events(model_factory: Any) -> None:
    """Meta modules carry no storage: a fold's ``copy_`` is a metadata no-op.

    Folding would drop the norm node while the weight stays un-folded, giving
    wrong numerics once the module materializes (mmap/CoW weight store), so
    the pass must refuse — no rewrite events, graph untouched.
    """
    torch.manual_seed(313)
    gm = fx.symbolic_trace(model_factory().to("meta"))
    before = [(n.name, n.op, str(n.target)) for n in gm.graph.nodes]

    events = fold_affine_norms(gm)

    assert events == []
    assert [(n.name, n.op, str(n.target)) for n in gm.graph.nodes] == before
    assert any(t.is_meta for t in gm.parameters())


def test_per_channel_affine_fold_refused_on_meta_module() -> None:
    """The static per-channel Mul/Add fold refuses a meta Conv producer."""
    torch.manual_seed(314)
    conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
    gm = fx.symbolic_trace(_ConvAffine(conv, "mul_add", (4, 1, 1)).to("meta"))
    before = [(n.name, n.op, str(n.target)) for n in gm.graph.nodes]

    events = fold_affine_norms(gm)

    assert not any(event.rule_name == "per_channel_affine_fold" for event in events)
    assert [(n.name, n.op, str(n.target)) for n in gm.graph.nodes] == before
