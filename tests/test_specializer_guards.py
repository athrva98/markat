"""Guard-path tests for attention and structured-weight specialization."""

from __future__ import annotations

import math
import operator

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from markat.config import StructuralConfig
from markat.structure.ops import DecomposedFastAttention, LowRankLinear
from markat.structure.specializer import (
    _find_attention_candidate_nodes,
    _try_specialize_decomposed_baddbmm_attention,
    _try_specialize_functional_sdpa,
    _try_specialize_mha,
    _try_specialize_structured_weights,
    run_structural_specialization,
)


def _config() -> StructuralConfig:
    return StructuralConfig(
        enabled=True, block_size_q=16, block_size_kv=16, min_block_sparsity=0.25
    )


def _node(gm: fx.GraphModule, target) -> fx.Node:
    return next(n for n in gm.graph.nodes if n.op == "call_function" and n.target is target)


def _block_mask(seq: int = 32, block: int = 8) -> torch.Tensor:
    idx = torch.arange(seq) // block
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    return torch.where(keep, torch.zeros(seq, seq), torch.full((seq, seq), float("-inf")))


class _MHAShape(nn.Module):
    def __init__(self, mode: str, kdim: int | None = None, vdim: int | None = None, **kwargs) -> None:
        super().__init__()
        self.mode = mode
        self.mha = nn.MultiheadAttention(
            32,
            4,
            kdim=kdim,
            vdim=vdim,
            batch_first=True,
            **kwargs,
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None):
        if self.mode == "tuple":
            return self.mha(q, k, v)
        if self.mode == "tuple_noweights":
            return self.mha(q, k, v, need_weights=False)
        if self.mode == "mask":
            out, _ = self.mha(q, k, v, attn_mask=mask, need_weights=False)
            return out
        if self.mode == "kp":
            out, _ = self.mha(q, k, v, key_padding_mask=mask, need_weights=False)
            return out
        out, _ = self.mha(q, k, v, need_weights=False)
        return out


def test_mha_separate_qkv_without_bias() -> None:
    gm = fx.symbolic_trace(_MHAShape("plain", kdim=16, vdim=16, bias=False).eval())
    q = torch.randn(2, 8, 32)
    k = torch.randn(2, 8, 16)
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(gm, (q, k, k))
    events = _try_specialize_mha(gm, _config(), {}, {})
    assert any(isinstance(mod, DecomposedFastAttention) for mod in gm.modules())
    assert events


def test_mha_tuple_return_uses_return_tuple_mode() -> None:
    gm = fx.symbolic_trace(_MHAShape("tuple_noweights").eval())
    from markat.frontend.metadata import propagate_metadata

    x = torch.randn(2, 8, 32)
    propagate_metadata(gm, (x, x, x))
    events = _try_specialize_mha(gm, _config(), {}, {})
    assert events
    mod = next(m for m in gm.modules() if isinstance(m, DecomposedFastAttention))
    assert mod.return_tuple is True


def test_mha_skips_tuple_with_consumed_weights() -> None:
    gm = fx.symbolic_trace(_MHAShape("tuple").eval())
    from markat.frontend.metadata import propagate_metadata

    x = torch.randn(2, 8, 32)
    propagate_metadata(gm, (x, x, x))
    assert _try_specialize_mha(gm, _config(), {}, {}) == []


def test_mha_unresolved_and_invalid_observed_masks() -> None:
    gm = fx.symbolic_trace(_MHAShape("mask").eval())
    from markat.frontend.metadata import propagate_metadata

    x = torch.randn(2, 8, 32)
    mask = torch.zeros(8, 8)
    propagate_metadata(gm, (x, x, x, mask))
    node = next(n for n in gm.graph.nodes if n.op == "call_module")
    assert _try_specialize_mha(gm, _config(), {}, {}) == []

    varying = torch.zeros(2, 8, 8)
    varying[1].fill_(float("-inf"))
    assert _try_specialize_mha(gm, _config(), {node.name: varying}, {}) == []


def test_mha_with_key_padding_mask_is_skipped() -> None:
    gm = fx.symbolic_trace(_MHAShape("kp").eval())
    from markat.frontend.metadata import propagate_metadata

    x = torch.randn(2, 8, 32)
    propagate_metadata(gm, (x, x, x, torch.zeros(2, 8, dtype=torch.bool)))
    assert _try_specialize_mha(gm, _config(), {}, {}) == []


class _SDPA(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None):
        if self.mode == "two_args":
            return F.scaled_dot_product_attention(q, k)
        if self.mode == "no_mask":
            return F.scaled_dot_product_attention(q, k, v)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def test_functional_sdpa_guard_paths() -> None:
    seq = 32
    q = torch.randn(2, 4, seq, 8)
    from markat.frontend.metadata import propagate_metadata

    gm = None
    root = nn.Module()
    graph = fx.Graph()
    q_node = graph.placeholder("q")
    k_node = graph.placeholder("k")
    graph.call_function(F.scaled_dot_product_attention, (q_node, k_node))
    graph.output(graph.call_function(operator.add, (q_node, q_node)))
    gm = fx.GraphModule(root, graph)
    propagate_metadata(gm, (q, q))
    assert _try_specialize_functional_sdpa(gm, _config(), {}, {}) == []

    gm = fx.symbolic_trace(_SDPA("no_mask").eval())
    propagate_metadata(gm, (q, q, q))
    assert _try_specialize_functional_sdpa(gm, _config(), {}, {}) == []

    gm = fx.symbolic_trace(_SDPA("mask").eval())
    mask = torch.zeros(seq, seq)
    propagate_metadata(gm, (q, q, q, mask))
    node = _node(gm, F.scaled_dot_product_attention)
    assert _try_specialize_functional_sdpa(gm, _config(), {}, {}) == []

    varying = torch.zeros(2, seq, seq)
    varying[1].fill_(float("-inf"))
    assert _try_specialize_functional_sdpa(gm, _config(), {node.name: varying}, {}) == []


def test_functional_sdpa_block_sparse_name_collision() -> None:
    seq = 32
    gm = fx.symbolic_trace(_SDPA("mask").eval())
    from markat.frontend.metadata import propagate_metadata

    q = torch.randn(2, 4, seq, 8)
    mask = _block_mask(seq, 8)
    propagate_metadata(gm, (q, q, q, mask))
    node = _node(gm, F.scaled_dot_product_attention)
    gm.add_submodule("block_sparse_sdpa_0", nn.Identity())
    events = _try_specialize_functional_sdpa(gm, _config(), {node.name: mask}, {})
    assert events and any(event.rule_name == "sdpa_to_block_sparse" for event in events)
    assert hasattr(gm, "block_sparse_sdpa_1")


class _AtenAttention(nn.Module):
    def __init__(
        self,
        use_softmax: bool = True,
        softmax_dim: int = -1,
        use_baddbmm: bool = True,
        transpose_dims: tuple[int, int] = (-2, -1),
        mask_kind: str = "buffer",
    ) -> None:
        super().__init__()
        self.use_softmax = use_softmax
        self.softmax_dim = softmax_dim
        self.use_baddbmm = use_baddbmm
        self.transpose_dims = transpose_dims
        self.mask_kind = mask_kind
        self.register_buffer("mask", _block_mask(32, 8).repeat(8, 1, 1))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, runtime_mask: torch.Tensor | None = None):
        qf = (q * (1.0 / math.sqrt(8))).reshape(8, 32, 8)
        kf = k.reshape(8, 32, 8)
        vf = v.reshape(8, 32, 8)
        kt = torch.transpose(kf, *self.transpose_dims)
        mask = runtime_mask if self.mask_kind == "runtime" else self.mask
        scores = torch.baddbmm(mask, qf, kt) if self.use_baddbmm else torch.bmm(qf, kt)
        attn = torch.softmax(scores, self.softmax_dim) if self.use_softmax else torch.sigmoid(scores)
        return torch.bmm(attn, vf).reshape(2, 4, 32, 8)


def _aten_graph(**kwargs) -> tuple[fx.GraphModule, list[fx.Node]]:
    gm = fx.symbolic_trace(_AtenAttention(**kwargs).eval())
    from markat.frontend.metadata import propagate_metadata

    q = torch.randn(2, 4, 32, 8)
    if kwargs.get("mask_kind") == "runtime":
        propagate_metadata(gm, (q, q, q, _block_mask(32, 8).repeat(8, 1, 1)))
    else:
        propagate_metadata(gm, (q, q, q))
    return gm, list(gm.graph.nodes)


def test_aten_attention_guard_paths() -> None:
    # Outer bmm is not fed by a softmax.
    gm, _ = _aten_graph(use_softmax=False)
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []

    # Softmax is not over the last dimension.
    gm, _ = _aten_graph(softmax_dim=0)
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []

    # Scores come from a plain bmm, not baddbmm.
    gm, _ = _aten_graph(use_baddbmm=False)
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []

    # Transpose does not move the head/key axes.
    gm, _ = _aten_graph(transpose_dims=(0, 1))
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []

    # Unresolved runtime mask.
    gm, _ = _aten_graph(mask_kind="runtime")
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []


def test_aten_attention_invalid_observed_mask() -> None:
    gm, _ = _aten_graph(mask_kind="runtime")
    badd = next(
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and getattr(n.target, "__name__", "") == "baddbmm"
    )
    varying = torch.zeros(2, 32, 32)
    varying[1].fill_(float("-inf"))
    assert (
        _try_specialize_decomposed_baddbmm_attention(
            gm, _config(), {badd.name: varying}, {}
        )
        == []
    )


def test_structured_weight_guards_and_public_entrypoint() -> None:
    torch.manual_seed(170)
    events = []

    # Small layers are skipped.
    tiny = fx.symbolic_trace(nn.Sequential(nn.Linear(8, 8)))
    assert _try_specialize_structured_weights(tiny, _config(), {}) == []

    # All-zero weights cannot be factored.
    zero = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 16)))
    with torch.no_grad():
        zero.get_submodule("0").weight.zero_()
    cfg_zero = _config()
    cfg_zero.enable_block_diagonal_linear = False
    assert _try_specialize_structured_weights(zero, cfg_zero, {}) == []

    # Rank alignment larger than the matrix disables the low-rank rewrite.
    aligned = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 16)))
    with torch.no_grad():
        u = torch.randn(16, 1)
        v = torch.randn(1, 16)
        aligned.get_submodule("0").weight.copy_(u @ v)
    cfg = _config()
    cfg.rank_alignment = 64
    cfg.svd_max_rel_error = 0.5
    assert _try_specialize_structured_weights(aligned, cfg, {}) == []

    # Saving ratio below the threshold is rejected.
    full_rank = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 16)))
    cfg2 = _config()
    cfg2.svd_min_flop_saving_ratio = 0.99
    cfg2.svd_max_rel_error = 1e-3
    assert _try_specialize_structured_weights(full_rank, cfg2, {}) == []

    # Public entrypoint: disabled, and enabled with an attention rewrite.
    gm = fx.symbolic_trace(_MHAShape("plain").eval())
    from markat.frontend.metadata import propagate_metadata

    x = torch.randn(2, 8, 32)
    propagate_metadata(gm, (x, x, x))
    disabled = StructuralConfig(enabled=False)
    assert run_structural_specialization(gm, disabled, {}, {}) == []

    enabled = _config()
    discoveries: dict[str, str] = {}
    out_events = run_structural_specialization(gm, enabled, {}, discoveries)
    assert out_events and discoveries
    assert any(isinstance(mod, DecomposedFastAttention) for mod in gm.modules())


def test_mha_nonzero_tuple_index_keeps_tuple_return_mode() -> None:
    """A consumed non-weight tuple slot forces the replacement to return a tuple."""
    root = nn.Module()
    root.add_module("mha", nn.MultiheadAttention(32, 4, batch_first=True))
    graph = fx.Graph()
    q = graph.placeholder("q")
    mha = graph.call_module("mha", (q, q, q))
    # An index other than 0/1 still makes the caller tuple-shaped; index 2 is
    # used only as a wiring artifact here so no execution is required.
    extra = graph.call_function(operator.getitem, (mha, 2))
    out = graph.call_function(torch.relu, (extra,))
    graph.output(out)
    gm = fx.GraphModule(root, graph)

    events = _try_specialize_mha(gm, _config(), {}, {})
    assert events
    mod = gm.get_submodule("mha")
    assert isinstance(mod, DecomposedFastAttention) and mod.return_tuple is True


class _SharedMHATwice(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(32, 4, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.attn(x, x, x, need_weights=False)
        b, _ = self.attn(a, a, a, need_weights=False)
        return b


def test_mha_shared_module_candidate_snapshot_covers_every_site() -> None:
    """MKT-1367/MKT-1346: the shared candidate bucket holds both tied-module
    sites, and specializing from that snapshot converts both and executes
    to eager parity."""
    torch.manual_seed(1367)
    model = _SharedMHATwice().eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        ref = model(x)

    gm = fx.symbolic_trace(model)
    from markat.frontend.metadata import propagate_metadata

    propagate_metadata(gm, (x,))
    mha_nodes, _, _ = _find_attention_candidate_nodes(list(gm.graph.nodes))
    attn_nodes = [n for n in mha_nodes if str(n.target) == "attn"]
    assert len(attn_nodes) == 2

    events = _try_specialize_mha(gm, _config(), {}, {}, candidate_nodes=mha_nodes)
    assert [e.rule_name for e in events] == ["mha_to_fast_sdpa", "mha_to_fast_sdpa"]
    mod = gm.get_submodule("attn")
    assert isinstance(mod, DecomposedFastAttention)

    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    with torch.no_grad():
        assert torch.allclose(ref, gm(x), atol=1e-5)


def _baddbmm_guard_graph(
    *,
    badd_is_node: bool = True,
    kt_is_node: bool = True,
    kt_is_transpose: bool = True,
    v_is_node: bool = True,
) -> fx.GraphModule:
    root = nn.Module()
    graph = fx.Graph()
    mask = graph.placeholder("mask")
    q = graph.placeholder("q")
    k = graph.placeholder("k")
    v = graph.placeholder("v")
    if kt_is_node:
        if kt_is_transpose:
            kt: object = graph.call_function(torch.transpose, (k, -2, -1))
        else:
            kt = graph.call_function(torch.relu, (k,))
    else:
        kt = 3.0
    if badd_is_node:
        softmax_input: object = graph.call_function(torch.baddbmm, (mask, q, kt))
    else:
        # A non-call_function producer (a bare placeholder) breaks the pattern.
        softmax_input = q
    softmax = graph.call_function(torch.softmax, (softmax_input, -1))
    outer = graph.call_function(torch.bmm, (softmax, v if v_is_node else 3.0))
    graph.output(outer)
    return fx.GraphModule(root, graph)


def test_decomposed_attention_rejects_non_node_operands() -> None:
    """Every tensor operand in the decomposed attention pattern must be a node."""
    # Outer bmm's value operand is a constant.
    gm = _baddbmm_guard_graph(v_is_node=False)
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []

    # The softmax input is not a call_function node.
    gm = _baddbmm_guard_graph(badd_is_node=False)
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []

    # The baddbmm key operand is a constant, not a transpose node.
    gm = _baddbmm_guard_graph(kt_is_node=False)
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []

    # The key operand is a node but not a transpose of the head axes.
    gm = _baddbmm_guard_graph(kt_is_transpose=False)
    assert _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {}) == []


def test_decomposed_attention_block_sparse_name_collision() -> None:
    """A pre-existing replacement name makes the rewrite pick the next suffix."""
    torch.manual_seed(171)
    gm, _ = _aten_graph()
    gm.add_submodule("block_sparse_aten_attn_0", nn.Identity())
    events = _try_specialize_decomposed_baddbmm_attention(gm, _config(), {}, {})
    assert events
    assert hasattr(gm, "block_sparse_aten_attn_1")


def test_structured_weight_svd_failure_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing SVD decomposition leaves the layer unchanged instead of raising."""
    torch.manual_seed(172)
    model = fx.symbolic_trace(nn.Sequential(nn.Linear(16, 16)))
    config = _config()
    config.enable_block_diagonal_linear = False
    config.svd_max_rel_error = 0.5

    def _broken_svd(*args, **kwargs):
        raise RuntimeError("svd unavailable")

    monkeypatch.setattr(torch.linalg, "svd", _broken_svd)
    assert _try_specialize_structured_weights(model, config, {}) == []
