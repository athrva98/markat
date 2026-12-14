"""Failing-first repro for MKT-1368R / issue #316.

The SmolVLM patch-position chain (``modeling_smolvlm``) builds a Long
``position_ids`` tensor with ``torch.full(..., 0)``, derives Long ``pos_ids``
from two ``bucketize`` outputs combined as ``bucket_h * patches_per_side +
bucket_w``, and writes them with a bool-mask assignment::

    position_ids[patch_attention_mask.view(batch, -1)] = \\
        pos_ids[patch_attention_mask.view(batch, -1)]

Eagerly both sides are Long. Through the default pipeline (Thor profile,
e-graph on) the extracted graph instead crashes with::

    RuntimeError: Index put requires the source and destination dtypes
    match, got Long for the destination and Float for the source.

with every operand a folded constant
(``aten.index_put_.default(_folded_const_N, [...], _folded_const_M)``).
Disabling the algebraic phase or the e-graph makes the same module pass.

The load-bearing spelling is the *python-int* scalar in
``bucket_h * self.side``: the long-tensor-scalar spelling
(``bucket_h * self.side_t``) keeps both sides Long through the same
pipeline and matches eager exactly (the control test below). The
failing-first test is written as an ordinary parity test on purpose: it
must raise the RuntimeError above on the unfixed pipeline and pass once
the dtype corruption is fixed at its root.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from markat import simplify
from markat.backends.profiles import TargetBackendProfile
from markat.config import AlgebraicConfig, SimplificationConfig


class _PatchPositionIds(nn.Module):
    """Tiny stand-in for the SmolVLM patch-position chain (4x4 patch grid).

    ``side_tensor=False`` keeps the upstream spelling ``bucket_h * side``
    with a python-int scalar; ``True`` switches only that one multiply to
    an int64 tensor buffer (the dtype-matching control).
    """

    def __init__(self, side_tensor: bool = False) -> None:
        super().__init__()
        self.side = 4
        self.side_tensor = side_tensor
        self.pos_emb = nn.Embedding(16, 8)
        self.register_buffer(
            "boundaries", torch.arange(0.25, 1.0, 0.25, dtype=torch.float32)
        )
        self.register_buffer("patch_mask", torch.ones(1, 4, 4, dtype=torch.bool))
        self.register_buffer("side_t", torch.tensor(4, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        position_ids = torch.full((batch, 16), 0, device=x.device)
        mask = self.patch_mask.expand(batch, 4, 4)
        nb_h = mask[:, :, 0].sum(dim=1)
        nb_w = mask[:, 0, :].sum(dim=1)
        step_h = 1.0 / nb_h
        step_w = 1.0 / nb_w
        h_indices = torch.arange(4, device=x.device, dtype=torch.float32)
        w_indices = torch.arange(4, device=x.device, dtype=torch.float32)
        frac_h = torch.clamp(h_indices[None, :] * step_h[:, None], max=(1.0 - 1e-6))
        frac_w = torch.clamp(w_indices[None, :] * step_w[:, None], max=(1.0 - 1e-6))
        bucket_h = torch.bucketize(frac_h, self.boundaries, right=True)
        bucket_w = torch.bucketize(frac_w, self.boundaries, right=True)
        if self.side_tensor:
            scaled_h = bucket_h * self.side_t
        else:
            scaled_h = bucket_h * self.side
        pos_ids = (scaled_h[:, :, None] + bucket_w[:, None, :]).reshape(batch, -1)
        position_ids[mask.view(batch, -1)] = pos_ids[mask.view(batch, -1)]
        return x + self.pos_emb(position_ids)


def _thor_config(**overrides) -> SimplificationConfig:
    return SimplificationConfig(
        target_backend=TargetBackendProfile.tensorrt_thor(), **overrides
    )


def _run_parity(module: nn.Module, config: SimplificationConfig) -> None:
    torch.manual_seed(7)
    sample = torch.randn(1, 16, 8)
    module.eval()
    with torch.no_grad():
        reference = module(sample)
    gm, _report = simplify(module, example_inputs=(sample,), config=config)
    with torch.no_grad():
        output = gm(sample)
    assert output.dtype == reference.dtype
    assert output.shape == reference.shape
    assert torch.allclose(output, reference, atol=1e-5)


def test_patch_position_ids_survive_default_thor_pipeline() -> None:
    """Failing-first (MKT-1368R): python-int scalar on the Long chain.

    Pre-fix this raises ``RuntimeError: Index put requires the source and
    destination dtypes match, got Long for the destination and Float for
    the source`` inside ``simplify``; post-fix it must match eager.
    """
    _run_parity(_PatchPositionIds(side_tensor=False).eval(), _thor_config())


def test_long_tensor_scalar_spelling_keeps_dtype_and_matches_eager() -> None:
    """Control: only the scalar spelling differs; both sides stay Long."""
    _run_parity(_PatchPositionIds(side_tensor=True).eval(), _thor_config())


def test_patch_position_ids_survive_with_egraph_disabled() -> None:
    """Bisect pin: the same module with ``enable_egraph=False`` passes."""
    _run_parity(
        _PatchPositionIds(side_tensor=False).eval(),
        _thor_config(algebraic=AlgebraicConfig(enable_egraph=False)),
    )
