# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""MKT-236 regression: masked-attention rewrites must not raise the report cost.

The fixture is the explicit masked-attention spelling an external report
filed: a fused QKV projection split with ``chunk``, per-head scores, an
additive causal mask, ``softmax``, and a value matmul. Canonicalisation
rewrites ``chunk`` to ``split`` and the e-graph splices the resulting
``split`` + ``getitem`` selections back as static slices (``torch.narrow``).
Before the fix the spliced graph printed *higher* estimated memory traffic
and FLOPs than the graph it replaced (144,947 B -> 191,027 B and
338,944 -> 342,016 FLOPs on this fixture) while the e-graph guard reported a
cost *reduction* -- the guard priced the lifted selections as full copies
while the report priced the pre-splice chain as metadata views.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import markat
from markat.config import QuantizationConfig, SimplificationConfig
from markat.egraph import _rs_bridge


class _MaskedAttention(nn.Module):
    """Explicit masked attention: chunked QKV, additive mask, softmax."""

    def __init__(self, dim: int = 32, heads: int = 4, seq: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.dim = dim
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        additive = torch.triu(torch.full((seq, seq), float("-inf")), diagonal=1)
        self.register_buffer("attn_mask", additive)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        batch, seq, _ = x.shape
        q = q.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        weights = F.softmax(scores + self.attn_mask, dim=-1)
        context = torch.matmul(weights, v)
        return self.out(context.transpose(1, 2).reshape(batch, seq, self.dim))


_ENGINES = ["rust"] if _rs_bridge.rust_extension_available() else []


@pytest.mark.parametrize("engine", _ENGINES)
def test_masked_attention_simplify_never_raises_estimated_cost(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report cost is monotone across simplify on the masked-attention graph."""
    monkeypatch.setenv("MARKAT_EGRAPH", engine)
    monkeypatch.delenv("MARKAT_REQUIRE_RS", raising=False)

    torch.manual_seed(0)
    model = _MaskedAttention().eval()
    example = torch.randn(2, 16, 32)
    config = SimplificationConfig(
        unified_egraph_mode=False, quantization=QuantizationConfig(enabled=False)
    )
    simplified, report = markat.simplify(
        model,
        example_inputs=(example,),
        calibration_data=[(example,)],
        config=config,
    )

    # The fixture really exercises the reported path: chunk canonicalised to
    # split. MKT-1376: the split/getitem slice island triggers no rule on
    # its own (the slice over the Linear add-class has no cheaper form), so
    # per-island acceptance declines it instead of piggybacking on the
    # whole-graph gate that used to splice it as narrows. MKT-1388: the
    # mixed separator-adjacent cluster now merges and the joint extraction
    # splices the three chunk selections back as narrows (one joint event,
    # measured 23 -> 21 reachable calls); the contract below (reported
    # cost never rises) is unchanged.
    rule_names = {(event.phase, event.rule_name) for event in report.rewrites}
    assert ("canonicalize", "chunk_to_split") in rule_names
    narrows = [
        node
        for node in simplified.graph.nodes
        if node.op == "call_function" and node.target is torch.narrow
    ]
    assert len(narrows) == 3, [node.name for node in narrows]

    # The contract: a guarded rewrite never worsens the printed estimate.
    assert report.after.estimated_mem_bytes <= report.before.estimated_mem_bytes, (
        f"engine={engine}: estimated memory traffic rose "
        f"{report.before.estimated_mem_bytes:,.0f} -> "
        f"{report.after.estimated_mem_bytes:,.0f} B"
    )
    assert report.after.estimated_flops <= report.before.estimated_flops, (
        f"engine={engine}: estimated FLOPs rose "
        f"{report.before.estimated_flops:,.0f} -> "
        f"{report.after.estimated_flops:,.0f}"
    )

    with torch.no_grad():
        reference = model(example)
        actual = simplified(example)
    assert torch.allclose(reference, actual, atol=1e-5)
