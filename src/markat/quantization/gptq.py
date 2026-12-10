# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Second-order Hessian-compensated weight rounding (GPTQ / LDLQ).

RTN minimizes weight error; a layer pays for output error
``tr((W - Q) H (W - Q)^T)`` with ``H = (2/N) X^T X``. GPTQ quantizes
columns sequentially, feeding each column's rounding error into the
unquantized columns scaled by the Cholesky factor of the damped inverse
Hessian. Opt-in (``QuantizationConfig.enable_gptq``); produces codes
directly on each scheme's existing grid, so scales are never re-derived
from compensated weights and act-order permutation (undone internally)
introduces no runtime gather.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from markat.config import QuantScheme

#: Relative diagonal damping: ``lambda = GPTQ_DAMP_PERCENT * mean(diag(H))``.
GPTQ_DAMP_PERCENT = 0.01
#: Columns per compensation block (errors cross blocks in one matmul).
GPTQ_BLOCK_SIZE = 128
_MAX_DAMP_ATTEMPTS = 9

#: Schemes with a fixed weight code grid GPTQ rounds onto.
GPTQ_SUPPORTED_SCHEMES = frozenset(
    {
        QuantScheme.INT8_STATIC_QDQ,
        QuantScheme.FP8_E4M3_QDQ,
        QuantScheme.INT8_WEIGHT_ONLY,
        QuantScheme.INT4_GROUPWISE,
    }
)


@dataclass(frozen=True)
class GptqResult:
    """Compensated dequantized weights plus the damping actually applied."""

    dequantized: torch.Tensor
    damping: float  # 0.0 on the RTN identity fallback
    escalated: bool  # base damping failed; escalated x10 or fell back


class HessianAccumulator:
    """Streaming float64 ``sum(X^T X)`` at O(C^2) memory, no tokens retained.

    ``hessian()`` returns ``(2/N) sum(X^T X)`` (scale is immaterial to
    GPTQ, which damps relative to the mean diagonal).
    """

    def __init__(self) -> None:
        self._sum: torch.Tensor | None = None
        self._tokens = 0

    @property
    def tokens(self) -> int:
        return self._tokens

    def add(self, x_flat: torch.Tensor) -> None:
        """Accumulate rows of an already-flattened ``[tokens, C]`` tensor."""
        xf = x_flat.detach().double()
        gram = xf.T @ xf
        self._sum = gram if self._sum is None else self._sum + gram
        self._tokens += int(xf.shape[0])

    def add_conv_patches(self, x: torch.Tensor, kernel_size, stride, padding, dilation) -> None:
        """Accumulate ``F.unfold`` patches of an ``[N, C, H, W]`` input."""
        patches = F.unfold(x, kernel_size, dilation=dilation, padding=padding, stride=stride)
        self.add(patches.permute(0, 2, 1).reshape(-1, patches.shape[1]))

    def hessian(self) -> torch.Tensor | None:
        """``(2/N) sum(X^T X)`` on CPU float64, or None before any rows."""
        if self._sum is None or self._tokens == 0:
            return None
        return (2.0 * self._sum / float(self._tokens)).cpu()


def _damped_inverse_cholesky(hessian: torch.Tensor, damp_percent: float) -> tuple[torch.Tensor, float, bool]:
    """Upper Cholesky factor of ``(H + lambda I)^-1``, lambda escalating x10.

    Hessians with no positive finite mean diagonal, or that survive no
    escalation, fall back to the identity factor (compensation = RTN).
    """
    n = hessian.shape[0]
    eye = torch.eye(n, device=hessian.device, dtype=hessian.dtype)
    mean_diag = float(torch.diag(hessian).mean()) if n else 0.0
    if not math.isfinite(mean_diag) or mean_diag <= 0.0 or not bool(torch.isfinite(hessian).all()):
        return eye, 0.0, True
    damp = damp_percent * mean_diag
    for attempt in range(_MAX_DAMP_ATTEMPTS):
        try:
            factor = torch.linalg.cholesky(torch.linalg.inv(hessian + damp * eye)).T
        except torch.linalg.LinAlgError:
            damp *= 10.0
            continue
        return factor.contiguous(), damp, attempt > 0
    return eye, 0.0, True


def gptq_quantize(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    quantize_column,
    *,
    damp_percent: float = GPTQ_DAMP_PERCENT,
    block_size: int = GPTQ_BLOCK_SIZE,
    act_order: bool = False,
) -> GptqResult:
    """Quantize ``weight[rows, cols]`` with Hessian error feedback.

    ``quantize_column(col, original_col_index) -> dequantized col`` owns
    the grid (per-row, per-group, or FP8). ``act_order`` quantizes in
    descending ``diag(H)`` order and permutes back before returning.
    """
    if weight.dim() != 2:
        raise ValueError(f"gptq_quantize expects a 2-D weight, got shape {tuple(weight.shape)}")
    n_cols = weight.shape[1]
    if tuple(hessian.shape) != (n_cols, n_cols):
        raise ValueError(f"Hessian shape {tuple(hessian.shape)} does not match weight columns {n_cols}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if not damp_percent > 0.0:
        raise ValueError(f"damp_percent must be positive, got {damp_percent}")
    if n_cols == 0:
        return GptqResult(dequantized=weight.detach().clone(), damping=0.0, escalated=False)

    w = weight.detach().to(dtype=torch.float64)
    h = hessian.detach().to(device=w.device, dtype=torch.float64)
    h = 0.5 * (h + h.T)
    if act_order:
        perm = torch.argsort(torch.diag(h), descending=True, stable=True)
    else:
        perm = torch.arange(n_cols, device=w.device)
    w_perm = w[:, perm]
    h_perm = h[perm][:, perm]
    factor, damping, escalated = _damped_inverse_cholesky(h_perm, damp_percent)

    q_perm = torch.empty_like(w_perm)
    for start in range(0, n_cols, block_size):
        end = min(start + block_size, n_cols)
        block = w_perm[:, start:end].clone()
        block_factor = factor[start:end, start:end]
        errors = torch.empty_like(block)
        for i in range(end - start):
            column = block[:, i]
            quantized = quantize_column(column, int(perm[start + i]))
            q_perm[:, start + i] = quantized
            error = (column - quantized) / block_factor[i, i]
            errors[:, i] = error
            if i + 1 < end - start:
                block[:, i + 1 :] -= error.unsqueeze(1) * block_factor[i, i + 1 :].unsqueeze(0)
        if end < n_cols:
            w_perm[:, end:] -= errors @ factor[start:end, end:]

    inverse_perm = torch.argsort(perm)
    dequantized = q_perm[:, inverse_perm].to(dtype=weight.dtype)
    return GptqResult(dequantized=dequantized, damping=damping, escalated=escalated)


def gptq_per_row_codes(
    weight, hessian, scales, qmin, qmax, *,
    damp_percent=GPTQ_DAMP_PERCENT, block_size=GPTQ_BLOCK_SIZE, act_order=False,
) -> torch.Tensor:
    """Int8 codes on frozen per-output-row scales (from the RTN weights)."""
    shape = weight.shape
    flat = weight.detach().reshape(shape[0], -1).float()
    row_scales = scales.detach().reshape(-1).float()
    if row_scales.numel() != flat.shape[0]:
        raise ValueError(f"scales has {row_scales.numel()} entries for {flat.shape[0]} rows")
    s = row_scales.double()

    def quantize_column(col: torch.Tensor, _index: int) -> torch.Tensor:
        return torch.clamp(torch.round(col / s), qmin, qmax) * s

    result = gptq_quantize(
        flat, hessian, quantize_column,
        damp_percent=damp_percent, block_size=block_size, act_order=act_order,
    )
    codes = torch.clamp(torch.round(result.dequantized / row_scales.unsqueeze(1)), qmin, qmax)
    return codes.to(torch.int8).reshape(shape)


def gptq_groupwise_codes(
    weight, hessian, group_size, *,
    damp_percent=GPTQ_DAMP_PERCENT, block_size=GPTQ_BLOCK_SIZE, act_order=False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Int4 codes ``[-8, 7]`` + per-row-group scales, groups over input dim.

    Returns ``(codes[out, in] int8, scales[out, num_groups] float32)``;
    the trailing partial group is zero-padded for scale purposes.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    w = weight.detach().float()
    out_features, in_features = w.shape
    effective = min(group_size, in_features)
    num_groups = math.ceil(in_features / effective)
    padded = F.pad(w, (0, num_groups * effective - in_features))
    grouped = padded.view(out_features, num_groups, effective)
    scales = (grouped.abs().amax(dim=2) / 7.0).clamp(min=1e-8)
    s64 = scales.double()

    def quantize_column(col: torch.Tensor, index: int) -> torch.Tensor:
        group_scales = s64[:, index // effective]
        return torch.clamp(torch.round(col / group_scales), -8, 7) * group_scales

    result = gptq_quantize(
        w, hessian, quantize_column,
        damp_percent=damp_percent, block_size=block_size, act_order=act_order,
    )
    lookup = scales.repeat_interleave(effective, dim=1)[:, :in_features]
    codes = torch.clamp(torch.round(result.dequantized / lookup), -8, 7).to(torch.int8)
    return codes, scales


def gptq_fp8_codes(
    weight, hessian, scale, *,
    damp_percent=GPTQ_DAMP_PERCENT, block_size=GPTQ_BLOCK_SIZE, act_order=False,
) -> torch.Tensor:
    """E4M3 codes on the scheme's single global scale, compensated columnwise."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be positive and finite, got {scale}")
    shape = weight.shape
    flat = weight.detach().reshape(shape[0], -1).float()

    def quantize_column(col: torch.Tensor, _index: int) -> torch.Tensor:
        codes = (col.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return codes.float().double() * scale

    result = gptq_quantize(
        flat, hessian, quantize_column,
        damp_percent=damp_percent, block_size=block_size, act_order=act_order,
    )
    codes = (result.dequantized / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.reshape(shape)


def hessian_for_module(mod: nn.Module, stats) -> torch.Tensor | None:
    """Profiler Hessian for ``mod`` if present and correctly shaped, else None.

    None (plain RTN) when stats/Hessian are absent, the module is neither
    Linear nor Conv2d, a grouped conv has no single unfolded Hessian, or
    the shape cannot match the unfolded weight width.
    """
    if stats is None or getattr(stats, "hessian", None) is None:
        return None
    hessian: torch.Tensor = stats.hessian
    if isinstance(mod, nn.Linear):
        expected = mod.in_features
    elif isinstance(mod, nn.Conv2d):
        if mod.groups != 1:
            return None
        expected = mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
    else:
        return None
    if tuple(hessian.shape) != (expected, expected):
        return None
    return hessian
