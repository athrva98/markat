# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for tensor-sequence producer/consumer site boundaries."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from markat.egraph.choice_partitioner import partition_choice_sites
from markat.frontend.ingest import ingest_model
from markat.frontend.metadata import propagate_metadata
from markat.ponnx import export_ponnx


class _UnbindStackModule(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = torch.unbind(x, dim=1)
        return torch.stack(parts).sum(dim=0)


class _SplitStackModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(x)
        parts = torch.split(y, 2, dim=-1)
        return torch.stack(parts, dim=0)


class _ChunkCatKwargModule(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = torch.chunk(x, 2, dim=-1)
        return torch.cat(tensors=parts, dim=0)


class _FourierEmbeddingLike(nn.Module):
    def __init__(self, input_dim: int = 3, hidden_dim: int = 16, num_freq_bands: int = 8) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.freqs = nn.Embedding(input_dim, num_freq_bands)
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(num_freq_bands * 2 + 1, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(input_dim)
            ]
        )
        self.to_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, continuous_inputs: torch.Tensor) -> torch.Tensor:
        x = continuous_inputs.unsqueeze(-1) * self.freqs.weight * 2 * math.pi
        x = torch.cat([x.cos(), x.sin(), continuous_inputs.unsqueeze(-1)], dim=-1)
        embs = [self.mlps[i](x[:, i]) for i in range(self.input_dim)]
        return self.to_out(torch.stack(embs).sum(dim=0))


def _site_of(sites: list, node_name: str):
    for site in sites:
        if any(n.name == node_name for n in site.nodes):
            return site
    raise AssertionError(f"node {node_name!r} not found in any ChoiceSite")


def test_unbind_stack_not_split_across_sites() -> None:
    model = _UnbindStackModule().eval()
    gm = ingest_model(model, (torch.randn(4, 3, 4),))
    sites = partition_choice_sites(gm)
    unbind_site = _site_of(sites, "unbind")
    stack_site = _site_of(sites, "stack")
    assert unbind_site.site_id == stack_site.site_id
    assert "unbind" not in stack_site.input_names


def test_split_stack_not_split_across_sites() -> None:
    model = _SplitStackModule().eval()
    gm = ingest_model(model, (torch.randn(4, 4),))
    sites = partition_choice_sites(gm)
    split_site = _site_of(sites, "split")
    stack_site = _site_of(sites, "stack")
    assert split_site.site_id == stack_site.site_id
    assert "split" not in stack_site.input_names


def test_chunk_cat_kwarg_not_split_across_sites() -> None:
    model = _ChunkCatKwargModule().eval()
    gm = ingest_model(model, (torch.randn(4, 4),))
    sites = partition_choice_sites(gm)
    chunk_site = _site_of(sites, "chunk")
    cat_site = _site_of(sites, "cat")
    assert chunk_site.site_id == cat_site.site_id
    assert "chunk" not in cat_site.input_names


def test_export_ponnx_unbind_stack_without_val_or_tensor_meta(tmp_path: Path) -> None:
    """Reproduce missing val/tensor_meta on a sequence producer feeding torch.stack."""
    model = _UnbindStackModule().eval()
    inp = (torch.randn(4, 3, 4),)
    gm = ingest_model(model, inp)
    propagate_metadata(gm, inp)
    for node in gm.graph.nodes:
        node.meta.pop("val", None)
        node.meta.pop("tensor_meta", None)

    out_path = tmp_path / "unbind_stack.ponnx"
    proto, report = export_ponnx(gm, inp, output_path=out_path, enable_precision_choices=True)
    assert out_path.exists()
    assert report.validation_report is not None
    assert report.validation_report.valid
    assert len(proto.graph.node) >= 1


def test_fourier_embedding_like_list_stack_still_exports_cleanly(tmp_path: Path) -> None:
    """Literal Python list args to torch.stack([e0, e1, e2]) stay unmerged across branches."""
    model = _FourierEmbeddingLike().eval()
    inp = (torch.randn(8, 3),)
    gm = ingest_model(model, inp)
    sites = partition_choice_sites(gm)
    stack_site = _site_of(sites, "stack")
    # Branch MLP outputs remain boundary inputs when passed as a Python list literal.
    assert len(stack_site.input_names) == 3

    out_path = tmp_path / "fe.ponnx"
    proto, report = export_ponnx(model, inp, output_path=out_path, enable_precision_choices=True)
    assert out_path.exists()
    assert report.validation_report is not None
    assert report.validation_report.valid
    assert report.choice_site_count >= 1
    assert len(proto.graph.node) >= 1
