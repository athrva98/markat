"""Tests for structural specialization of `nn.MultiheadAttention` and `F.scaled_dot_product_attention`."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.config import AlgebraicConfig, QuantizationConfig, SimplificationConfig, StructuralConfig
from markat.structure.ops import BlockSparseAttention, DecomposedFastAttention


def _struct_only_config() -> SimplificationConfig:
    return SimplificationConfig(
        algebraic=AlgebraicConfig(enabled=False),
        structural=StructuralConfig(enabled=True, block_size_q=32, block_size_kv=32, min_block_sparsity=0.25),
        quantization=QuantizationConfig(enabled=False),
    )


def _device_params() -> list[str]:
    """Devices the buffer-device contract is parametrized over.

    Same dynamic-list pattern as the engine parametrization in
    ``test_block_templates.py``: the cuda param is appended only when a CUDA
    device exists. No skip markers -- on CPU-only CI the cpu param still pins
    the device-following contract, and on a CUDA host the cuda param
    reproduces the field runtime failure.
    """
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def test_mha_block_diagonal_mask_specializes_to_block_sparse() -> None:
    torch.manual_seed(10)
    seq_len = 256
    block = 32
    n_blocks = seq_len // block

    # Boolean MHA mask: True = masked out, False = attend!
    mask = torch.ones((seq_len, seq_len), dtype=torch.bool)
    for b in range(n_blocks):
        mask[b * block : (b + 1) * block, b * block : (b + 1) * block] = False

    class BlockDiagMHAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
            self.register_buffer("mask", mask)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Deliberately omit `need_weights=False` to verify dead-weight-tuple elimination too!
            out, _ = self.mha(x, x, x, attn_mask=self.mask)
            return out

    m = BlockDiagMHAModel().eval()
    x = torch.randn(2, seq_len, 128)
    gm, report = markat.simplify(m, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        ref = m(x)
        out = gm(x)

    assert torch.allclose(ref, out, atol=1e-5)
    bs_mods = [mod for mod in gm.modules() if isinstance(mod, BlockSparseAttention)]
    assert len(bs_mods) == 1
    assert bs_mods[0].is_pure_full_blocks is True
    assert bs_mods[0].k_max == 1
    assert not any(isinstance(mod, nn.MultiheadAttention) for mod in gm.modules())
    assert report.after.estimated_flops < report.before.estimated_flops


def _block_diagonal_mask(seq_len: int, block: int, dtype: str) -> torch.Tensor:
    idx = torch.arange(seq_len) // block
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    if dtype == "float":
        return torch.where(keep, torch.zeros(seq_len, seq_len), torch.full((seq_len, seq_len), float("-inf")))
    return ~keep  # bool MHA convention: True == masked out


@pytest.mark.parametrize("mask_dtype", ["float", "bool"])
@pytest.mark.parametrize("need_weights", [False, True])
def test_mha_block_sparse_mask_with_is_causal_is_left_untouched(mask_dtype: str, need_weights: bool) -> None:
    """MKT-1308: block-sparse mask + ``is_causal=True`` must not drop either side.

    Torch treats ``is_causal`` as a hint that ``attn_mask`` *is* the causal
    mask, and which operand actually governs the output depends on the mask
    dtype and ``need_weights`` (measured on torch 2.13: float mask with
    ``need_weights=False`` is causal-only, bool mask / ``need_weights=True``
    is mask-only). Neither a block-sparse-only nor a causal-only rewrite is
    therefore eager-equivalent for every legal call, so the specializer must
    decline and leave the ``nn.MultiheadAttention`` node untouched.
    """
    torch.manual_seed(1308)
    seq_len = 128
    mask = _block_diagonal_mask(seq_len, 32, mask_dtype)

    class ComboMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("mask", mask)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(
                x, x, x, attn_mask=self.mask, need_weights=need_weights, is_causal=True
            )
            return out

    model = ComboMHA().eval()
    x = torch.randn(2, seq_len, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)
    assert any(isinstance(mod, nn.MultiheadAttention) for mod in gm.modules())
    assert not any(isinstance(mod, BlockSparseAttention) for mod in gm.modules())
    assert not any(isinstance(mod, DecomposedFastAttention) for mod in gm.modules())
    assert "mha_to_block_sparse_attention" not in {e.rule_name for e in report.rewrites}
    assert "mha_to_causal_sdpa" not in {e.rule_name for e in report.rewrites}


def test_mha_causal_mask_with_is_causal_still_specializes_to_causal_sdpa() -> None:
    """MKT-1308: the documented hint usage (mask *is* causal) keeps the causal rewrite."""
    torch.manual_seed(1309)
    seq_len = 128
    causal_float = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)

    class CausalHintMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("mask", causal_float)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, attn_mask=self.mask, need_weights=False, is_causal=True)
            return out

    model = CausalHintMHA().eval()
    x = torch.randn(2, seq_len, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)
    fast_mods = [mod for mod in gm.modules() if isinstance(mod, DecomposedFastAttention)]
    assert len(fast_mods) == 1 and fast_mods[0].is_causal is True
    assert not any(isinstance(mod, BlockSparseAttention) for mod in gm.modules())
    assert "mha_to_causal_sdpa" in {e.rule_name for e in report.rewrites}


def test_mha_is_causal_only_without_mask_specializes_to_causal_sdpa() -> None:
    """MKT-1308 review: ``is_causal=True`` with no ``attn_mask`` keeps the causal rewrite.

    The decline gate applies only when a mask is actually present; the
    canonical is_causal-only call must still specialize to
    ``DecomposedFastAttention(is_causal=True)``. Parity is pinned against the
    same weights run with an explicit causal mask, which is the semantics
    ``is_causal=True`` requests (plain eager no-mask ``is_causal=True`` is
    unmasked via torch's native fastpath and never causal).
    """
    torch.manual_seed(1311)
    seq_len = 128

    class CausalOnlyMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, need_weights=False, is_causal=True)
            return out

    model = CausalOnlyMHA().eval()
    x = torch.randn(2, seq_len, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    fast_mods = [mod for mod in gm.modules() if isinstance(mod, DecomposedFastAttention)]
    assert len(fast_mods) == 1 and fast_mods[0].is_causal is True
    assert not any(isinstance(mod, BlockSparseAttention) for mod in gm.modules())
    assert "mha_to_causal_sdpa" in {e.rule_name for e in report.rewrites}
    causal_float = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
    with torch.no_grad():
        expected = model.mha(x, x, x, attn_mask=causal_float, need_weights=False)[0]
        assert torch.allclose(gm(x), expected, atol=1e-5)


def test_mha_block_sparse_mask_without_is_causal_still_specializes() -> None:
    """MKT-1308: block-sparse-only MHA (no ``is_causal``) keeps the block-sparse rewrite."""
    torch.manual_seed(1310)
    seq_len = 128
    mask = _block_diagonal_mask(seq_len, 32, "float")

    class BlockSparseOnlyMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("mask", mask)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, attn_mask=self.mask, need_weights=False)
            return out

    model = BlockSparseOnlyMHA().eval()
    x = torch.randn(2, seq_len, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)
    assert any(isinstance(mod, BlockSparseAttention) for mod in gm.modules())
    assert "mha_to_block_sparse_attention" in {e.rule_name for e in report.rewrites}


def test_mha_sliding_window_additive_float_mask() -> None:
    torch.manual_seed(11)
    seq_len = 192
    # Additive float mask with partial-tile sliding window (window radius = 20)
    idx = torch.arange(seq_len)
    dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
    float_mask = torch.where(dist <= 20, torch.zeros(seq_len, seq_len), torch.full((seq_len, seq_len), float("-inf")))

    class SlidingWindowMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("mask", float_mask)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, attn_mask=self.mask, need_weights=False)
            return out

    m = SlidingWindowMHA().eval()
    x = torch.randn(2, seq_len, 64)
    gm, _ = markat.simplify(m, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-5)
    assert any(isinstance(mod, BlockSparseAttention) for mod in gm.modules())


def test_mha_causal_mask_specializes_to_causal_sdpa() -> None:
    torch.manual_seed(12)
    seq_len = 128
    causal_float = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)

    class CausalMHAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("causal_mask", causal_float)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, attn_mask=self.causal_mask)
            return out

    m = CausalMHAModel().eval()
    x = torch.randn(2, seq_len, 64)
    gm, _ = markat.simplify(m, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(m(x), gm(x), atol=1e-5)

    fast_mods = [mod for mod in gm.modules() if isinstance(mod, DecomposedFastAttention)]
    assert len(fast_mods) == 1 and fast_mods[0].is_causal is True
    # Explicit SxS causal_mask buffer should be eliminated as dead code!
    assert "causal_mask" not in dict(gm.named_buffers())


def test_runtime_calibrated_mask_discovery_and_dynamic_seq_fallback() -> None:
    torch.manual_seed(13)

    class RuntimeConstructedMaskMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = x.shape[1]
            # Dynamically built block-2x2 diagonal mask depending on x.shape[1]
            idx = torch.arange(s, device=x.device)
            blk = idx // 32
            mask = blk.unsqueeze(1) != blk.unsqueeze(0)  # True = masked out
            out, _ = self.mha(x, x, x, attn_mask=mask)
            return out

    m = RuntimeConstructedMaskMHA().eval()
    cal = [torch.randn(2, 128, 64) for _ in range(3)]
    gm, _ = markat.simplify(
        m,
        example_inputs=cal[0],
        calibration_data=cal,
        config=SimplificationConfig(
            frontend="export",
            algebraic=AlgebraicConfig(enabled=False),
            quantization=QuantizationConfig(enabled=False),
        ),
    )

    with torch.no_grad():
        assert torch.allclose(m(cal[0]), gm(cal[0]), atol=1e-5)

    # Also test functional SDPA with block-sparse boolean mask (True = keep in SDPA!)
    s = 128
    idx = torch.arange(s)
    sdpa_keep_mask = (idx // 32).unsqueeze(1) == (idx // 32).unsqueeze(0)

    class FunctionalSDPAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mask", sdpa_keep_mask)

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)

    fm = FunctionalSDPAModel().eval()
    q = torch.randn(2, 4, s, 16)
    k = torch.randn(2, 4, s, 16)
    v = torch.randn(2, 4, s, 16)
    fgm, _ = markat.simplify(fm, example_inputs=(q, k, v), config=_struct_only_config())
    with torch.no_grad():
        assert torch.allclose(fm(q, k, v), fgm(q, k, v), atol=1e-5)
        # Verify dynamic sequence length fallback does not crash when S != 128
        q2 = torch.randn(2, 4, 64, 16)
        out_fallback = fgm(q2, q2, q2)
        assert out_fallback.shape == (2, 4, 64, 16)


# ---------------------------------------------------------------------------
# MKT-209: specialized buffers must follow the module's device
# ---------------------------------------------------------------------------


def _sliding_window_mask(seq_len: int = 192, window: int = 20) -> torch.Tensor:
    """Additive MHA mask (0 keep, -inf masked) with partial active tiles."""
    idx = torch.arange(seq_len)
    dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
    return torch.where(
        dist <= window, torch.zeros(seq_len, seq_len), torch.full((seq_len, seq_len), float("-inf"))
    )


@pytest.mark.parametrize("device", _device_params())
def test_specialized_block_sparse_buffers_follow_module_device(device: str) -> None:
    """MKT-209: specialize must place every created buffer on the module's device.

    The mask analysis materializes its block-CSR schedule on CPU; a
    BlockSparseAttention carved out of a GraphModule that already lives on
    another device (field runtime: CUDA) used to register those CPU tensors as
    buffers next to device-resident projections, so ShapeProp and ONNX
    constant folding crashed with a cuda-vs-cpu mismatch ("attn_bias is on
    cpu"). The cpu param pins the device-following contract on CPU-only CI.
    """
    torch.manual_seed(11)
    dev = torch.device(device)
    seq_len = 192

    class SlidingWindowMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("mask", _sliding_window_mask(seq_len))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, attn_mask=self.mask, need_weights=False)
            return out

    model = SlidingWindowMHA().eval().to(dev)
    x = torch.randn(2, seq_len, 64, device=dev)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    bs_mods = [mod for mod in gm.modules() if isinstance(mod, BlockSparseAttention)]
    assert len(bs_mods) == 1
    for mod in bs_mods:
        param_dev = mod.q_proj.weight.device
        assert param_dev.type == dev.type
        for name in ("kv_block_indices", "local_additive_mask"):
            buf = getattr(mod, name)
            assert buf is not None
            assert buf.device == param_dev
    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)


# ---------------------------------------------------------------------------
# MKT-1367: tied/shared nn.MultiheadAttention conversion
# ---------------------------------------------------------------------------


class _SharedMHAModel(nn.Module):
    """One `nn.MultiheadAttention` module called `calls` times per forward."""

    def __init__(self, calls: int, need_weights_kwarg: bool = False) -> None:
        super().__init__()
        self.calls = calls
        self.need_weights_kwarg = need_weights_kwarg
        self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        self.proj = nn.Linear(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.calls):
            inp = x + float(i)  # distinct input per call site
            if self.need_weights_kwarg:
                out, _ = self.attn(inp, inp, inp, need_weights=False)
            else:
                out, _ = self.attn(inp, inp, inp)
            x = out
        return self.proj(x)


@pytest.mark.parametrize("calls", [1, 2, 3])
@pytest.mark.parametrize("need_weights_kwarg", [False, True])
def test_mha_shared_module_every_call_site_converts(calls: int, need_weights_kwarg: bool) -> None:
    """MKT-1367: every site of a tied MHA must convert, not just the first.

    Pre-fix the conversion replaced the module object after the first site,
    so later sites failed the `isinstance(nn.MultiheadAttention)` re-check,
    kept their original MHA call (kwargs and `getitem[0]` consumer intact)
    against the `DecomposedFastAttention(return_tuple=False)` replacement,
    and corrupted every later output (or crashed simplify outright).
    """
    torch.manual_seed(1367)
    model = _SharedMHAModel(calls, need_weights_kwarg=need_weights_kwarg).eval()
    x = torch.randn(2, 16, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        ref = model(x)
        out = gm(x)
    assert out.shape == ref.shape
    assert torch.allclose(ref, out, atol=1e-5)
    fast_mods = [mod for mod in gm.modules() if isinstance(mod, DecomposedFastAttention)]
    assert len(fast_mods) == 1  # compatible sites share one replacement module
    assert not any(isinstance(mod, nn.MultiheadAttention) for mod in gm.modules())
    assert [e.rule_name for e in report.rewrites].count("mha_to_fast_sdpa") == calls


def test_mha_shared_module_differing_causal_sites_clone() -> None:
    """MKT-1367: an unmasked site and a causal-masked site of one tied module
    need incompatible replacements; each must keep its own masking."""
    torch.manual_seed(1368)
    seq_len = 16
    causal_float = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)

    class MixedMaskSharedMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("causal_mask", causal_float)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, _ = self.attn(x, x, x)
            b, _ = self.attn(a, a, a, attn_mask=self.causal_mask, need_weights=False)
            return b

    model = MixedMaskSharedMHA().eval()
    x = torch.randn(2, seq_len, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)
    fast_mods = [mod for mod in gm.modules() if isinstance(mod, DecomposedFastAttention)]
    assert len(fast_mods) == 2
    assert sorted(mod.is_causal for mod in fast_mods) == [False, True]
    assert not any(isinstance(mod, nn.MultiheadAttention) for mod in gm.modules())
    rules = {e.rule_name for e in report.rewrites}
    assert "mha_to_fast_sdpa" in rules and "mha_to_causal_sdpa" in rules


def test_mha_shared_module_tuple_and_index0_sites_unify_return_tuple() -> None:
    """MKT-1367: a whole-tuple site and an index0-only site of one tied
    module share one replacement configured to return a tuple."""
    torch.manual_seed(1369)

    class TupleMixSharedMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)

        def forward(self, x: torch.Tensor):
            a, _ = self.attn(x, x, x, need_weights=False)
            return self.attn(a, a, a, need_weights=False)

    model = TupleMixSharedMHA().eval()
    x = torch.randn(2, 16, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        ref_out, ref_weights = model(x)
        out, weights = gm(x)
    assert out.shape == ref_out.shape
    assert torch.allclose(ref_out, out, atol=1e-5)
    assert weights is None and ref_weights is None
    fast_mods = [mod for mod in gm.modules() if isinstance(mod, DecomposedFastAttention)]
    assert len(fast_mods) == 1 and fast_mods[0].return_tuple is True
    assert [e.rule_name for e in report.rewrites].count("mha_to_fast_sdpa") == 2


@pytest.mark.parametrize("decline_kind", ["weights", "key_padding"])
def test_mha_shared_module_declined_site_keeps_original_module(decline_kind: str) -> None:
    """MKT-1367: a site that cannot convert (consumed weights / key padding
    mask) keeps the original `nn.MultiheadAttention` while its sibling
    converts to a clone, and the decline is recorded -- never dropped."""
    torch.manual_seed(1370)

    class DecliningSharedMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("kp_mask", torch.zeros(2, 16, dtype=torch.bool))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if decline_kind == "weights":
                out, w = self.attn(x, x, x)
                a, _ = self.attn(out, out, out, need_weights=False)
                return a + w.mean()
            a, _ = self.attn(x, x, x, key_padding_mask=self.kp_mask, need_weights=False)
            b, _ = self.attn(a, a, a, need_weights=False)
            return b

    model = DecliningSharedMHA().eval()
    x = torch.randn(2, 16, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)
    # The declined site still calls the original module; the sibling site
    # converted to a separate clone at a fresh name.
    assert any(isinstance(mod, nn.MultiheadAttention) for mod in gm.modules())
    assert any(isinstance(mod, DecomposedFastAttention) for mod in gm.modules())
    rules = [e.rule_name for e in report.rewrites]
    assert rules.count("mha_specialization_declined") == 1
    assert rules.count("mha_to_fast_sdpa") == 1


def _block_diag_float_mask(seq_len: int, block: int) -> torch.Tensor:
    idx = torch.arange(seq_len) // block
    keep = idx.unsqueeze(1) == idx.unsqueeze(0)
    return torch.where(keep, torch.zeros(seq_len, seq_len), torch.full((seq_len, seq_len), float("-inf")))


@pytest.mark.parametrize("differing_masks", [False, True])
def test_mha_shared_module_block_sparse_sites(differing_masks: bool) -> None:
    """MKT-1367: block-sparse sites of one tied module share a replacement
    only when their mask schedules are identical; differing schedules clone."""
    torch.manual_seed(1371)
    seq_len = 128
    mask_a = _block_diag_float_mask(seq_len, 32)
    # Second schedule: 64-wide diagonal blocks -- a different tile schedule.
    mask_b = _block_diag_float_mask(seq_len, 64) if differing_masks else mask_a

    class BlockSparseSharedMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.register_buffer("mask_a", mask_a)
            self.register_buffer("mask_b", mask_b)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, _ = self.attn(x, x, x, attn_mask=self.mask_a, need_weights=False)
            b, _ = self.attn(a, a, a, attn_mask=self.mask_b, need_weights=False)
            return b

    model = BlockSparseSharedMHA().eval()
    x = torch.randn(2, seq_len, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)
    bs_mods = [mod for mod in gm.modules() if isinstance(mod, BlockSparseAttention)]
    assert len(bs_mods) == (2 if differing_masks else 1)
    assert not any(isinstance(mod, nn.MultiheadAttention) for mod in gm.modules())
    assert [e.rule_name for e in report.rewrites].count("mha_to_block_sparse_attention") == 2


def test_mha_shared_module_batch_first_false() -> None:
    """MKT-1367 reviewer pin: a tied seq-first (`batch_first=False`) MHA
    converts every site to one shared replacement with the layout propagated."""
    torch.manual_seed(1372)

    class SeqFirstSharedMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, _ = self.attn(x, x, x, need_weights=False)
            b, _ = self.attn(a, a, a, need_weights=False)
            return b

    model = SeqFirstSharedMHA().eval()
    x = torch.randn(16, 2, 64)  # [S, B, E]
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)
    fast_mods = [mod for mod in gm.modules() if isinstance(mod, DecomposedFastAttention)]
    assert len(fast_mods) == 1 and fast_mods[0].batch_first is False
    assert not any(isinstance(mod, nn.MultiheadAttention) for mod in gm.modules())
    assert [e.rule_name for e in report.rewrites].count("mha_to_fast_sdpa") == 2


def test_mha_shared_module_across_two_parent_modules() -> None:
    """MKT-1367 reviewer pin: one MHA object shared by two different parent
    modules converts once and serves both parents' call sites."""
    torch.manual_seed(1373)

    class AttnParent(nn.Module):
        def __init__(self, attn: nn.MultiheadAttention) -> None:
            super().__init__()
            self.attn = attn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, _ = self.attn(x, x, x, need_weights=False)
            return a

    class TwoParentSharedMHA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            shared = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.left = AttnParent(shared)
            self.right = AttnParent(shared)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.right(self.left(x))

    model = TwoParentSharedMHA().eval()
    x = torch.randn(2, 16, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())

    with torch.no_grad():
        assert torch.allclose(model(x), gm(x), atol=1e-5)
    fast_mods = [mod for mod in gm.modules() if isinstance(mod, DecomposedFastAttention)]
    assert len(fast_mods) == 1
    assert not any(isinstance(mod, nn.MultiheadAttention) for mod in gm.modules())
    assert [e.rule_name for e in report.rewrites].count("mha_to_fast_sdpa") == 2


def test_mha_shared_module_converted_graph_exports_to_onnx_and_ort_matches(tmp_path) -> None:
    """MKT-1367 reviewer pin (#286 pattern): the tied-converted graph exports
    to ONNX and ORT execution matches the eager module at the file's
    existing atol=1e-5 MHA parity precedent."""
    import onnxruntime as ort

    torch.manual_seed(1374)
    model = _SharedMHAModel(2).eval()
    x = torch.randn(2, 16, 64)
    gm, report = markat.simplify(model, example_inputs=x, config=_struct_only_config())
    assert [e.rule_name for e in report.rewrites].count("mha_to_fast_sdpa") == 2
    assert any(isinstance(mod, DecomposedFastAttention) for mod in gm.modules())

    out_path = str(tmp_path / "shared_mha.onnx")
    markat.export_onnx(gm, (x,), output_path=out_path, verify_ort=False)
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[i].name: x.numpy() for i in range(len(sess.get_inputs()))}
    ort_out = torch.from_numpy(sess.run(None, feed)[0])

    with torch.no_grad():
        ref = model(x)
    assert ort_out.shape == ref.shape
    assert torch.allclose(ref, ort_out, atol=1e-5)
