# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Fast Walsh-Hadamard transform (MKT-301 slice 2): the O(D log D) butterfly.

The explicit counterpart of slice 1's weight-folded conjugation: ``y = Q x``
along the last axis for the orthonormal Sylvester Walsh-Hadamard matrix ``Q``,
as ``log2(D)`` butterfly stages of add/subtract pairs — exactly ``D * log2(D)``
additions per token. ``Q`` is symmetric and orthonormal, hence exactly its own
inverse (``FWHT ∘ FWHT = I``; the *unnormalized* Hadamard ``H`` satisfies only
``H @ H = D * I``), so one module serves both members of a counter-rotation
pair and the pair is value-transparent up to float rounding. The butterfly
uses only ``reshape``/``add``/``sub``/``cat``/``mul``, so it traces to pure
ATen and exports to standard ONNX. Dependency-free (torch only) so the IR op
registry can import it from any import order without a cycle.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["FastWalshHadamard", "fast_fwht"]


def _fwht_with_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Orthonormal transform for a validated static ``dim``. Trace-safe: ``x.shape`` is
    never read for control flow or scaling — only as the closing reshape's target."""
    y = x.reshape(-1, dim)
    step = dim // 2
    while step:  # stage s pairs elements s apart in every 2s-block: (a, b) -> (a + b, a - b)
        chunks = y.reshape(-1, 2 * step)
        a, b = chunks[:, :step], chunks[:, step:]
        y = torch.cat((a + b, a - b), dim=1)
        step //= 2
    return (y * (1.0 / math.sqrt(dim))).reshape(x.shape)


def fast_fwht(x: torch.Tensor) -> torch.Tensor:
    """``y = Q x`` for a static power-of-two last axis ``>= 2``, else ``ValueError``."""
    dim = x.shape[-1]
    if not isinstance(dim, int) or dim < 2 or dim & (dim - 1) != 0:
        raise ValueError(f"fast_fwht requires a static power-of-two last axis >= 2, got {dim!r}")
    return _fwht_with_dim(x, dim)


class FastWalshHadamard(nn.Module):
    """Explicit ``y = Q x`` for a fixed stream width ``dim >= 4``.

    ``dim >= 4`` keeps the Sylvester matrix symmetric with det ``= +1`` — exactly
    the matrix slice 1's conjugation folds — and exactly self-inverse. ``dim == 2``
    is rejected outright: slice 1's fold matrix sign-adjusts that base case, so a
    direct caller must not silently get a different basis.
    """

    _markat_is_leaf = True

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim < 4 or dim & (dim - 1) != 0:
            raise ValueError(
                f"FastWalshHadamard requires a power-of-two dim >= 4 "
                f"(dim == 2 is not slice 1's fold matrix), got {dim!r}"
            )
        self.dim = dim

    def estimate_flops(self, in_shapes: list[tuple[int, ...]]) -> float:
        """``D * log2(D)`` adds per token — additions only, unlike the ``2 * ...`` matmul convention."""
        if not in_shapes:
            return 0.0
        return float(math.prod(in_shapes[0][:-1])) * self.dim * math.log2(self.dim)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _fwht_with_dim(x, self.dim)
