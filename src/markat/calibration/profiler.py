# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Forward-hook and FX-interpreter profiler collecting masks, Linear/Conv2d activations, and task-weighted sensitivities."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F


class ActivationCalibrator(Enum):
    """Selectable static activation clipping calibrators (MKT-304)."""

    MSE_GRID = "mse_grid"
    ENTROPY_KL = "entropy_kl"
    PERCENTILE = "percentile"


@dataclass(frozen=True)
class ActivationRange:
    """Calibrated activation range produced by :meth:`StreamingHistogram.finalize`."""

    lo: float
    hi: float
    amax: float
    calibrator: ActivationCalibrator
    asymmetric: bool = False
    count: int = 0
    mean: float = 0.0
    variance: float = 0.0
    min_value: float = 0.0
    max_value: float = 0.0


class StreamingHistogram:
    """Constant-memory streaming activation histogram (2,048 bins) + Welford tracker.

    Bin edges are *fixed* geometric edges, identical for every run and every
    chunking: magnitude bins span ``[2**-20, 2**20]`` with
    ``num_bins // 2`` bins per sign. A value's bin depends only on the value,
    so integer bin counts -- and every range derived from them -- are exactly
    chunking-invariant. Welford mean/variance combine per batch in float64;
    they carry the usual floating-point summation tolerance across chunkings.
    Min/max are tracked exactly. Non-finite values are excluded. State is one
    fixed-size count tensor plus precomputed edges/centres and a few scalars,
    so memory is constant in the number of calibration frames.
    """

    _LOG2_MIN = -20.0
    _LOG2_MAX = 20.0

    def __init__(self, num_bins: int = 2048) -> None:
        if num_bins < 2 or num_bins % 2 != 0:
            raise ValueError("num_bins must be a positive even integer")
        self.num_bins = num_bins
        bps = num_bins // 2
        self._per_sign = bps
        self._step = (self._LOG2_MAX - self._LOG2_MIN) / bps
        mag_edges = torch.exp2(
            torch.linspace(self._LOG2_MIN, self._LOG2_MAX, bps + 1, dtype=torch.float64)
        )
        # Positive magnitude borders: [0, E1, ..., E_bps] (E0 dropped).
        borders = torch.cat([torch.zeros(1, dtype=torch.float64), mag_edges[1:]])
        self._pos_borders = borders
        centers_pos = torch.cat(
            [borders[1:2] * 0.5, torch.sqrt(borders[1:-1] * borders[2:])]
        )
        self._centers = torch.cat([-centers_pos.flip(0), centers_pos])
        self._lo_edges = torch.cat([-borders[1:].flip(0), borders[:-1]])
        self._hi_edges = torch.cat([-borders[:-1].flip(0), borders[1:]])
        self.counts = torch.zeros(num_bins, dtype=torch.int64)
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._min = float("inf")
        self._max = float("-inf")
        self._min_abs = float("inf")

    @property
    def count(self) -> int:
        return self._count

    @property
    def mean(self) -> float:
        return self._mean if self._count else 0.0

    @property
    def variance(self) -> float:
        return self._m2 / self._count if self._count else 0.0

    @property
    def min_value(self) -> float:
        return self._min if self._count else 0.0

    @property
    def max_value(self) -> float:
        return self._max if self._count else 0.0

    @property
    def state_nbytes(self) -> int:
        """Bytes of histogram state; constant regardless of frames streamed."""
        return int(
            self.counts.nbytes + self._centers.nbytes + self._lo_edges.nbytes
            + self._hi_edges.nbytes + self._pos_borders.nbytes + 8 * 6
        )

    def update(self, values: torch.Tensor) -> None:
        """Fold one batch into the histogram and the Welford tracker."""
        if not isinstance(values, torch.Tensor):
            raise TypeError("values must be a torch.Tensor")
        x = values.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        x = x[torch.isfinite(x)]
        if x.numel() == 0:
            return
        n = int(x.numel())
        batch_mean = float(x.mean())
        batch_m2 = float((x - batch_mean).pow(2).sum())
        if self._count == 0:
            self._mean, self._m2 = batch_mean, batch_m2
        else:
            delta = batch_mean - self._mean
            total = self._count + n
            self._m2 += batch_m2 + delta * delta * self._count * n / total
            self._mean += delta * n / total
        self._count += n
        self._min = min(self._min, float(x.min()))
        self._max = max(self._max, float(x.max()))
        self._min_abs = min(self._min_abs, float(x.abs().min()))
        mag = x.abs()
        safe_mag = torch.where(mag > 0, mag, torch.ones_like(mag))
        k = torch.clamp(
            torch.floor((torch.log2(safe_mag) - self._LOG2_MIN) / self._step),
            0, self._per_sign - 1,
        ).to(torch.int64)
        signed_idx = torch.where(x < 0, self._per_sign - 1 - k, self._per_sign + k)
        self.counts += torch.bincount(signed_idx, minlength=self.num_bins)

    def _interp_quantiles(
        self, counts: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, qs: torch.Tensor
    ) -> torch.Tensor:
        total = float(counts.sum())
        pos = qs * (total - 1.0)
        cum = torch.cumsum(counts.to(torch.float64), dim=0)
        idx = torch.clamp(
            torch.searchsorted(cum, pos.contiguous(), right=True), max=counts.numel() - 1
        )
        before = cum[idx] - counts[idx].to(torch.float64)
        frac = (pos - before) / counts[idx].to(torch.float64)
        return lo[idx] + frac * (hi[idx] - lo[idx])

    def _signed_quantiles(self, qs: torch.Tensor) -> torch.Tensor:
        if self._count == 0:
            return torch.zeros_like(qs)
        out = self._interp_quantiles(self.counts, self._lo_edges, self._hi_edges, qs)
        return torch.where(
            qs <= 0.0, torch.full_like(out, self._min),
            torch.where(qs >= 1.0, torch.full_like(out, self._max), out),
        )

    @staticmethod
    def _validate_q(q: float) -> None:
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must lie in [0, 1]")

    def quantile(self, q: float) -> float:
        """Signed quantile from the streaming histogram (linear in-bin)."""
        self._validate_q(q)
        return float(self._signed_quantiles(torch.tensor([q], dtype=torch.float64))[0])

    def quantile_abs(self, q: float) -> float:
        """Magnitude quantile from the folded absolute-value histogram."""
        self._validate_q(q)
        if self._count == 0:
            return 0.0
        if q <= 0.0:
            return float(self._min_abs)
        if q >= 1.0:
            return float(max(abs(self._min), abs(self._max)))
        bps = self._per_sign
        abs_counts = self.counts[bps:] + self.counts[:bps].flip(0)
        out = self._interp_quantiles(
            abs_counts, self._pos_borders[:-1], self._pos_borders[1:],
            torch.tensor([q], dtype=torch.float64),
        )
        return float(out[0])

    def _centers_eff(self) -> torch.Tensor:
        centers = self._centers.clone()
        if self._min < float(self._lo_edges[0]):
            centers[0] = self._min
        if self._max > float(self._hi_edges[-1]):
            centers[-1] = self._max
        return centers

    def _mse_scores(self, los: torch.Tensor, his: torch.Tensor, asymmetric: bool) -> torch.Tensor:
        """E[(X-Q(X))^2] evaluated at geometric bin centers.

        Each bin contributes its center (geometric mean of its edges; bin
        ratio ``2^(40/per_sign)`` ≈ 1.027 for the default 2,048 bins), so
        within-bin variance is ignored. The induced clip bias is far below
        one quantization step at the optimum — measured SQNR impact is
        negligible (see the Laplace/SwiGLU acceptance deltas in tests).
        """
        weights = self.counts.to(torch.float64) / self._count
        centers = self._centers_eff().unsqueeze(1)
        if asymmetric:
            scale = (his - los) / 255.0
            safe = torch.where(scale > 0, scale, torch.ones_like(scale))
            zp = torch.clamp(torch.round(-los / safe), 0, 255)
            levels = torch.clamp(torch.round(centers / safe) + zp, 0, 255)
            deq = (levels - zp) * safe
        else:
            scale = his / 127.0
            levels = torch.clamp(torch.round(centers / scale), -128, 127)
            deq = levels * scale
        scores = weights @ (centers - deq).pow(2)
        return torch.where(scale > 0, scores, torch.full_like(scores, float("inf")))

    def _uniform_fine_bins(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Resample the geometric histogram onto uniform fine bins (TensorRT-style).

        KL divergence is evaluated on a linear-resolution histogram over the
        observed range, derived from the piecewise-uniform geometric density
        via its CDF. This keeps the KL objective comparable across candidate
        clips instead of favouring the geometric bins' tail geometry.
        """
        edges = torch.linspace(self._min, self._max, self.num_bins + 1, dtype=torch.float64)
        counts = self.counts.to(torch.float64)
        cum_before = torch.cumsum(counts, dim=0) - counts
        idx = torch.clamp(
            torch.searchsorted(self._hi_edges, edges.contiguous(), right=True),
            max=self.num_bins - 1,
        )
        width = self._hi_edges - self._lo_edges
        frac = torch.clamp((edges - self._lo_edges[idx]) / width[idx], 0.0, 1.0)
        cdf = (cum_before[idx] + frac * counts[idx]) / self._count
        cdf[0] = 0.0
        cdf[-1] = 1.0
        return (edges[:-1] + edges[1:]) * 0.5, torch.diff(cdf)

    def _kl_scores(self, los: torch.Tensor, his: torch.Tensor, asymmetric: bool) -> torch.Tensor:
        # Callers guarantee a positive scale: finalize() rejects the
        # degenerate min == max stream before dispatch, symmetric clips are
        # > 0 by construction, and asymmetric quantile candidates are
        # strictly ordered whenever min < max.
        centers, probs = self._uniform_fine_bins()
        scores: list[float] = []
        for lo_t, hi_t in zip(los.tolist(), his.tolist()):
            if asymmetric:
                scale, qmin, qmax = (hi_t - lo_t) / 255.0, 0, 255
                zp = min(255, max(0, round(-lo_t / scale)))
            else:
                scale, qmin, qmax, zp = hi_t / 127.0, -128, 127, 0
            levels = torch.clamp(torch.round(centers / scale) + zp, qmin, qmax)
            idx = (levels - qmin).to(torch.int64)
            nlev = qmax - qmin + 1
            qprob = torch.zeros(nlev, dtype=torch.float64)
            qprob.index_add_(0, idx, probs)
            group = torch.zeros(nlev, dtype=torch.float64)
            group.index_add_(0, idx, torch.ones_like(probs))
            qbin = qprob[idx] / group[idx]
            mask = probs > 0
            scores.append(float((probs[mask] * torch.log(probs[mask] / qbin[mask])).sum()))
        return torch.tensor(scores, dtype=torch.float64)

    def _search(self, calibrator: ActivationCalibrator, asymmetric: bool) -> tuple[float, float]:
        amax_obs = max(abs(self._min), abs(self._max))

        def ranges(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if asymmetric:
                tails = torch.pow(10.0, params)
                return self._signed_quantiles(tails), self._signed_quantiles(1.0 - tails)
            clips = amax_obs * torch.exp2(params)
            return -clips, clips

        if asymmetric:
            params = torch.linspace(-6.0, -0.60206, 120, dtype=torch.float64)
            los, his = ranges(params)
            los = torch.cat([los, torch.tensor([self._min], dtype=torch.float64)])
            his = torch.cat([his, torch.tensor([self._max], dtype=torch.float64)])
        else:
            params = torch.linspace(-16.0, 0.0, 160, dtype=torch.float64)
            los, his = ranges(params)
        score_fn = (
            self._mse_scores if calibrator is ActivationCalibrator.MSE_GRID else self._kl_scores
        )
        scores = score_fn(los, his, asymmetric)
        best = int(torch.argmin(scores))
        if not (asymmetric and best == params.numel()):
            lo_p = float(params[max(best - 1, 0)])
            hi_p = float(params[min(best + 1, params.numel() - 1)])
            ref = torch.linspace(lo_p, hi_p, 42, dtype=torch.float64)[1:-1]
            r_lo, r_hi = ranges(ref)
            r_scores = score_fn(r_lo, r_hi, asymmetric)
            r_best = int(torch.argmin(r_scores))
            if float(r_scores[r_best]) < float(scores[best]):
                return float(r_lo[r_best]), float(r_hi[r_best])
        return float(los[best]), float(his[best])

    def finalize(
        self,
        calibrator: ActivationCalibrator = ActivationCalibrator.PERCENTILE,
        asymmetric: bool = False,
        percentile: float = 0.9995,
    ) -> ActivationRange:
        """Produce the calibrated activation range from the streamed histogram.

        The default calibrator matches :class:`CalibrationProfiler`'s
        (``PERCENTILE``, the legacy-compatible grid); select ``MSE_GRID`` or
        ``ENTROPY_KL`` explicitly for optimized clips.
        """
        if not isinstance(calibrator, ActivationCalibrator):
            raise TypeError("calibrator must be an ActivationCalibrator")
        if not 0.0 < percentile < 1.0:
            raise ValueError("percentile must lie in (0, 1)")
        meta = dict(
            count=self._count, mean=self.mean, variance=self.variance,
            min_value=self.min_value, max_value=self.max_value,
        )
        amax_obs = max(abs(self._min), abs(self._max)) if self._count else 0.0
        if self._count == 0 or amax_obs == 0.0:
            return ActivationRange(0.0, 0.0, 0.0, calibrator, asymmetric, **meta)
        if self._min == self._max:
            # Degenerate single-atom stream: score-based searches are
            # ill-posed here (the uniform KL fine bins collapse to one
            # point, every candidate ties, and argmin would pick the
            # smallest grid clip — saturating the channel to one level).
            # The exact constant is the only correct range, for every
            # calibrator, symmetric or asymmetric.
            value = self._min
            lo, hi = (value, value) if asymmetric else (-abs(value), abs(value))
            return ActivationRange(lo, hi, float(abs(value)), calibrator, asymmetric, **meta)
        if calibrator is ActivationCalibrator.PERCENTILE:
            if asymmetric:
                tail = (1.0 - percentile) / 2.0
                lo, hi = self.quantile(tail), self.quantile(1.0 - tail)
            else:
                hi = self.quantile_abs(percentile)
                lo = -hi
        else:
            lo, hi = self._search(calibrator, asymmetric)
        amax = hi if not asymmetric else max(abs(lo), abs(hi))
        return ActivationRange(lo, hi, float(amax), calibrator, asymmetric, **meta)


def activation_range_from_tensor(
    values: torch.Tensor,
    calibrator: ActivationCalibrator,
    asymmetric: bool = False,
) -> ActivationRange:
    """One-shot helper: stream ``values`` through a fresh histogram and finalize."""
    hist = StreamingHistogram()
    hist.update(values)
    return hist.finalize(calibrator, asymmetric=asymmetric)


@dataclass
class LayerActivationStats:
    """Subsampled input/output activations and downstream sensitivity weight for a Linear or Conv2d layer."""

    sample_inputs: torch.Tensor
    output_energy: float
    amplification_factor: float = 1.0
    max_abs_activation: float = 0.0
    percentile_999_abs: float = 0.0
    min_activation: float = 0.0
    max_activation: float = 0.0
    outlier_ratio: float = 0.0
    # Observed output activations. ``out_sample_inputs`` holds the bounded
    # output sample tensor; the scalar fields record the same summary
    # statistics as the inputs so a static output Q/DQ grid can be calibrated
    # without clipping amplified layers. All default to "absent" so hand-built
    # stats objects keep the legacy mirror-of-input behaviour.
    out_sample_inputs: torch.Tensor | None = None
    out_max_abs_activation: float = 0.0
    out_min_activation: float = 0.0
    out_max_activation: float = 0.0
    out_percentile_999_abs: float = 0.0
    # Streaming-histogram calibrated ranges (MKT-304). Zero amax means
    # "absent" (hand-built stats), and quantizers fall back to the legacy
    # percentile/max grid. ``calibrated_*`` is the range for the symmetric
    # grid; ``calibrated_asym_*`` is the range for the asymmetric grid.
    calibrated_min_activation: float = 0.0
    calibrated_max_activation: float = 0.0
    calibrated_amax_activation: float = 0.0
    calibrated_asym_min_activation: float = 0.0
    calibrated_asym_max_activation: float = 0.0
    out_calibrated_min_activation: float = 0.0
    out_calibrated_max_activation: float = 0.0
    out_calibrated_amax_activation: float = 0.0
    out_calibrated_asym_min_activation: float = 0.0
    out_calibrated_asym_max_activation: float = 0.0
    activation_mean: float = 0.0
    activation_variance: float = 0.0
    calibrator: ActivationCalibrator = ActivationCalibrator.PERCENTILE
    # MKT-302: streaming float64 input Hessian (2/N) sum(X^T X) over every
    # calibration token (unfolded patches for Conv2d); None when the layer
    # type has no single unfolded Hessian (grouped Conv2d). ``hessian_tokens``
    # counts the rows accumulated. Hand-built stats default to absent.
    hessian: torch.Tensor | None = None
    hessian_tokens: int = 0
    # MKT-305: Hutchinson estimate of Omega = (1/d_h) Tr(J^T W_task J), where
    # d_h is the layer-output numel and W_task = diag(w^2) for the output
    # channel weights ``w`` (identity when unset). 0.0 means "not measured"
    # (hand-built stats, or the unit-amplification fallback fired).
    task_jacobian_trace: float = 0.0


@dataclass
class CalibrationProfile:
    """Aggregated runtime observations across calibration inputs."""

    invariant_masks: dict[str, torch.Tensor] = field(default_factory=dict)
    layer_stats: dict[str, LayerActivationStats] = field(default_factory=dict)
    reference_outputs: list[torch.Tensor] = field(default_factory=list)
    mean_output_energy: float = 1.0


class _MaskObservingInterpreter(fx.Interpreter):
    """FX Interpreter that records `attn_mask` tensors passed to MHA / SDPA / baddbmm nodes."""

    def __init__(self, gm: fx.GraphModule) -> None:
        super().__init__(gm)
        self.seen_masks: dict[str, list[torch.Tensor]] = {}

    def run_node(self, n: fx.Node) -> Any:
        args, kwargs = self.fetch_args_kwargs_from_env(n)
        if n.op == "call_module":
            submod = self.fetch_attr(str(n.target))
            if isinstance(submod, nn.MultiheadAttention):
                mask = args[5] if len(args) >= 6 else kwargs.get("attn_mask")
                if isinstance(mask, torch.Tensor):
                    self.seen_masks.setdefault(n.name, []).append(mask.detach().cpu().clone())
        elif n.op == "call_function" and n.target is F.scaled_dot_product_attention:
            mask = args[3] if len(args) >= 4 else kwargs.get("attn_mask")
            if isinstance(mask, torch.Tensor):
                self.seen_masks.setdefault(n.name, []).append(mask.detach().cpu().clone())
        elif n.op == "call_function" and "baddbmm" in getattr(n.target, "__name__", str(n.target)):
            if len(args) >= 3 and isinstance(args[0], torch.Tensor):
                self.seen_masks.setdefault(n.name, []).append(args[0].detach().cpu().clone())
        return super().run_node(n)


def _extract_primary_tensor(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            t = _extract_primary_tensor(item)
            if t is not None:
                return t
    if isinstance(out, dict):
        for item in out.values():
            t = _extract_primary_tensor(item)
            if t is not None:
                return t
    return None


def _extract_output_tensors(out: Any) -> list[torch.Tensor]:
    """Every tensor leaf of a graph output, depth-first in container order."""
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (tuple, list)):
        tensors: list[torch.Tensor] = []
        for item in out:
            tensors.extend(_extract_output_tensors(item))
        return tensors
    if isinstance(out, dict):
        tensors = []
        for item in out.values():
            tensors.extend(_extract_output_tensors(item))
        return tensors
    return []


def _output_reference_tensor(out: Any) -> torch.Tensor | None:
    """Per-batch flattened concatenation of every tensor output.

    Returns shape ``(batch, total_numel)`` when the outputs share a leading
    batch dim (scalar outputs broadcast on it), so existing consumers that
    average energy over ``shape[0]`` and flatten with ``reshape(-1)`` keep
    their exact single-output semantics. Outputs with disagreeing leading
    dims fall back to one flattened per-forward vector of shape ``(1, N)``.
    ``None`` when the output carries no tensor at all.
    """
    tensors = _extract_output_tensors(out)
    if not tensors:
        return None
    detached = [t.detach() for t in tensors]
    batch = next((t.shape[0] for t in detached if t.ndim >= 1), None)
    if batch is not None and all(
        t.ndim == 0 or t.shape[0] == batch for t in detached
    ):
        parts = [
            t.reshape(1, 1).expand(batch, 1)
            if t.ndim == 0
            else t.reshape(batch, -1)
            for t in detached
        ]
        return torch.cat(parts, dim=1)
    return torch.cat([t.reshape(-1) for t in detached]).unsqueeze(0)


def _sample_activation_stats(
    chunks: list[torch.Tensor],
) -> tuple[torch.Tensor | None, float, float, float, float]:
    """Concatenate captured samples and summarize their activation range.

    Returns ``(sample, max_abs, percentile_999_abs, min, max)``. An empty list
    yields ``(None, 0.0, 0.0, 0.0, 0.0)`` so a missing capture leaves the
    "no statistics" sentinel that callers fall back on.
    """
    if not chunks:
        return None, 0.0, 0.0, 0.0, 0.0
    # Exact summary of an already-materialized sample. CalibrationProfiler
    # uses it only for the legacy scalar compatibility fields
    # (``percentile_999_abs``/``max_abs_activation``/min/max), whose exact
    # values existing consumers and pinned acceptance measurements rely on;
    # the MKT-304 calibrated ranges stream every batch through
    # StreamingHistogram and are never limited to this capped sample.
    sample = torch.cat(chunks, dim=0)
    xf = sample.float()
    abs_x = xf.abs()
    max_abs = float(abs_x.max().item()) if abs_x.numel() > 0 else 0.0
    p999 = (
        float(torch.quantile(abs_x.reshape(-1)[:65536], 0.9995).item())
        if abs_x.numel() > 0
        else max_abs
    )
    min_v = float(xf.min().item()) if xf.numel() > 0 else 0.0
    max_v = float(xf.max().item()) if xf.numel() > 0 else 0.0
    return sample, max_abs, p999, min_v, max_v


def _rademacher_probes(
    shape: tuple[int, ...], num_probes: int, seed: int
) -> torch.Tensor:
    if num_probes < 1:
        raise ValueError("num_probes must be >= 1")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (num_probes, *shape), generator=gen)
    return (bits * 2 - 1).to(torch.float32)


def estimate_hutchinson_trace(
    jvp_fn: Any,
    input_shape: tuple[int, ...],
    *,
    num_probes: int = 8,
    seed: int = 1337,
    channel_weights: Any = None,
) -> float:
    """Hutchinson Rademacher estimate of ``Tr(J^T W J)`` for ``J = jvp_fn``.

    ``jvp_fn`` maps a shaped probe vector to the shaped directional
    derivative ``J v`` (the profiler supplies it by finite differences
    through the graph). ``W`` is ``diag(w^2)`` applied to the tangent's last
    dimension when ``channel_weights`` is given (``w = 1``, i.e. plain
    ``Tr(J^T J)``, otherwise); the profiler passes its existing
    ``output_channel_weights`` surface unchanged, so ``W`` weights the final
    task channels (steering, kinematic xyz/quaternion, obstacle distance,
    ...) exactly as the legacy sensitivity path did. For Rademacher probes
    the estimator is unbiased for PSD ``W`` and exact for diagonal ``J``.
    Probes come from a fresh ``Generator(seed)`` per call, so the estimate
    is deterministic under the caller's seeding discipline.
    """
    probes = _rademacher_probes(input_shape, num_probes, seed)
    weights = (
        None
        if channel_weights is None
        else torch.as_tensor(channel_weights, dtype=torch.float32)
    )
    total = 0.0
    for probe in probes:
        tangent = jvp_fn(probe)
        if weights is not None:
            if tangent.shape[-1] != weights.numel():
                raise ValueError("channel_weights length must match tangent last dim")
            tangent = tangent * weights.to(device=tangent.device, dtype=torch.float32)
        total += float(tangent.float().pow(2).sum().item())
    return total / num_probes


class CalibrationProfiler:
    """Collects runtime mask invariants and per-layer Linear/Conv2d activation sensitivity data.

    Activation ranges stream through :class:`StreamingHistogram` with the
    selected ``calibrator`` (default ``PERCENTILE``, the legacy-compatible
    grid; select ``MSE_GRID``/``ENTROPY_KL`` per model family to drive the
    static quantizer grids with optimized clips).

    Layer sensitivities use the legacy single-draw Gaussian perturbation
    by default (``sensitivity_estimator="legacy"``), preserving the
    historical ``amplification_factor`` decisions exactly. Select
    ``sensitivity_estimator="hutchinson"`` for the MKT-305 Hutchinson
    Rademacher estimator (``hutchinson_probes`` probes, default 8, seeded
    by ``hutchinson_seed``): seeded finite-difference perturbations of
    the layer output estimate ``Omega = (1/d_h) Tr(J^T W_task J)`` stored
    in ``task_jacobian_trace``, with
    ``amplification_factor = sqrt(Omega)``.
    """

    def __init__(
        self,
        max_tokens_per_layer: int = 512,
        max_conv_samples: int = 16,
        calibrator: ActivationCalibrator = ActivationCalibrator.PERCENTILE,
        num_bins: int = 2048,
        collect_hessian: bool = False,
        sensitivity_estimator: str = "legacy",
        hutchinson_probes: int = 8,
        hutchinson_seed: int = 1337,
    ) -> None:
        if not isinstance(calibrator, ActivationCalibrator):
            raise TypeError("calibrator must be an ActivationCalibrator")
        if sensitivity_estimator not in ("legacy", "hutchinson"):
            raise ValueError("sensitivity_estimator must be 'legacy' or 'hutchinson'")
        if hutchinson_probes < 1:
            raise ValueError("hutchinson_probes must be >= 1")
        self.max_tokens_per_layer = max_tokens_per_layer
        self.max_conv_samples = max_conv_samples
        self.calibrator = calibrator
        self.num_bins = num_bins
        self.sensitivity_estimator = sensitivity_estimator
        self.hutchinson_probes = hutchinson_probes
        self.hutchinson_seed = hutchinson_seed
        # Hessian accumulation is opt-in: a float64 gram costs O(C^2)
        # memory per layer, paid only when a consumer (GPTQ) asked for it.
        self.collect_hessian = collect_hessian

    def collect_masks(
        self, gm: fx.GraphModule, batches: list[tuple[Any, ...]]
    ) -> dict[str, torch.Tensor]:
        """Run batches through an FX interpreter to detect invariant runtime attention masks."""
        if not batches:
            return {}
        interp = _MaskObservingInterpreter(gm)
        with torch.no_grad():
            for batch in batches[:4]:
                try:
                    interp.run(*batch)
                except Exception:
                    return {}

        invariant: dict[str, torch.Tensor] = {}
        for node_name, masks in interp.seen_masks.items():
            if not masks:
                continue
            first = masks[0]
            if all(
                m.shape == first.shape
                and m.dtype == first.dtype
                and torch.equal(torch.isnan(m), torch.isnan(first))
                and torch.equal(
                    torch.nan_to_num(m, nan=0.0, neginf=-1e9, posinf=1e9),
                    torch.nan_to_num(first, nan=0.0, neginf=-1e9, posinf=1e9),
                )
                for m in masks[1:]
            ):
                invariant[node_name] = first
        return invariant

    def collect_layer_activations_and_sensitivity(
        self,
        gm: fx.GraphModule,
        batches: list[tuple[Any, ...]],
        output_channel_weights: list[float] | None = None,
    ) -> CalibrationProfile:
        """Capture sample activations for `nn.Linear` and `nn.Conv2d` submodules and estimate sensitivities."""
        profile = CalibrationProfile()
        if not batches:
            return profile

        from markat.quantization.gptq import HessianAccumulator

        captured_inputs: dict[str, list[torch.Tensor]] = {}
        captured_outputs: dict[str, list[torch.Tensor]] = {}
        # First observed output shape per layer (the first calibration
        # batch's shape, which the sensitivity probes below run on).
        captured_out_shapes: dict[str, torch.Size] = {}
        hessians: dict[str, HessianAccumulator] = {}
        captured_out_energy: dict[str, list[float]] = {}
        # Streaming histograms see *every* element of *every* batch and
        # produce the calibrated ranges (MKT-304). The capped sample tensors
        # are retained for downstream consumers that need real rows (planner
        # distortion evaluation, SmoothQuant per-channel scaling) and for
        # the exact legacy scalar fields (see _sample_activation_stats).
        in_hists: dict[str, StreamingHistogram] = {}
        out_hists: dict[str, StreamingHistogram] = {}
        hooks: list[Any] = []

        target_modules: dict[str, nn.Module] = {
            name: mod
            for name, mod in gm.named_modules()
            if type(mod) in (nn.Linear, nn.Conv2d)
        }

        def _make_hook(lname: str, is_conv: bool):
            def _hook(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                if not inp or not isinstance(inp[0], torch.Tensor):
                    return
                x = inp[0].detach()
                in_hist = in_hists.get(lname)
                if in_hist is None:
                    in_hist = in_hists[lname] = StreamingHistogram(self.num_bins)
                in_hist.update(x)
                # MKT-302: the Hessian accumulates EVERY calibration row
                # (not just the bounded samples below) in float64 at
                # O(C^2) memory. Grouped convs have no single unfolded
                # Hessian and record none.
                if self.collect_hessian and is_conv:
                    conv_mod = target_modules[lname]
                    assert isinstance(conv_mod, nn.Conv2d)
                    if conv_mod.groups == 1:
                        acc = hessians.setdefault(lname, HessianAccumulator())
                        acc.add_conv_patches(
                            x, conv_mod.kernel_size, conv_mod.stride,
                            conv_mod.padding, conv_mod.dilation,
                        )
                elif self.collect_hessian:
                    hessians.setdefault(lname, HessianAccumulator()).add(
                        x.reshape(-1, x.shape[-1])
                    )
                curr = captured_inputs.setdefault(lname, [])
                already = sum(t.shape[0] for t in curr)
                if is_conv:
                    if already < self.max_conv_samples:
                        take = min(x.shape[0], self.max_conv_samples - already)
                        curr.append(x[:take].cpu())
                else:
                    flat_x = x.reshape(-1, x.shape[-1])
                    if already < self.max_tokens_per_layer:
                        take = min(flat_x.shape[0], self.max_tokens_per_layer - already)
                        curr.append(flat_x[:take].cpu())

                if isinstance(out, torch.Tensor):
                    e = float(out.detach().float().pow(2).mean().item())
                    captured_out_energy.setdefault(lname, []).append(e)

                    y = out.detach()
                    captured_out_shapes.setdefault(lname, y.shape)
                    out_hist = out_hists.get(lname)
                    if out_hist is None:
                        out_hist = out_hists[lname] = StreamingHistogram(self.num_bins)
                    out_hist.update(y)
                    curr_out = captured_outputs.setdefault(lname, [])
                    already_out = sum(t.shape[0] for t in curr_out)
                    if is_conv:
                        if already_out < self.max_conv_samples:
                            take = min(y.shape[0], self.max_conv_samples - already_out)
                            curr_out.append(y[:take].cpu())
                    else:
                        flat_y = y.reshape(-1, y.shape[-1])
                        if already_out < self.max_tokens_per_layer:
                            take = min(flat_y.shape[0], self.max_tokens_per_layer - already_out)
                            curr_out.append(flat_y[:take].cpu())

            return _hook

        for name, mod in target_modules.items():
            hooks.append(mod.register_forward_hook(_make_hook(name, isinstance(mod, nn.Conv2d))))

        ref_outputs: list[torch.Tensor] = []
        out_energies: list[float] = []
        # MKT-1370: sensitivity and reference energy cover *every* tensor
        # output of the graph, not only the primary one. A layer feeding
        # only a later output otherwise measures zero downstream effect.
        base_out_tensors: list[torch.Tensor] | None = None
        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(batches):
                    raw_out = gm(*batch)
                    t_out = _output_reference_tensor(raw_out)
                    if t_out is not None:
                        if batch_idx == 0:
                            base_out_tensors = [
                                t.detach().clone()
                                for t in _extract_output_tensors(raw_out)
                            ]
                        ref_outputs.append(t_out.detach().clone())
                        out_energies.append(float(t_out.detach().float().pow(2).sum().item()))
        finally:
            for h in hooks:
                h.remove()

        profile.reference_outputs = ref_outputs
        profile.mean_output_energy = sum(out_energies) / max(len(out_energies), 1)

        first_batch = batches[0]
        chan_w_tensor: torch.Tensor | None = None
        if base_out_tensors is not None and output_channel_weights is not None:
            chan_w_tensor = torch.tensor(
                output_channel_weights,
                dtype=torch.float32,
                device=base_out_tensors[0].device,
            )

        for name, mod in target_modules.items():
            chunks = captured_inputs.get(name, [])
            if not chunks:
                continue
            sample_x, max_abs, p999, min_v, max_v = _sample_activation_stats(chunks)
            assert sample_x is not None
            in_hist = in_hists[name]
            in_range = in_hist.finalize(self.calibrator)
            in_range_asym = in_hist.finalize(self.calibrator, asymmetric=True)
            xf = sample_x.float()
            med_abs = float(xf.abs().median().item()) if xf.numel() > 0 else 1.0

            # nn.Linear/nn.Conv2d forwards always emit a tensor output, so a
            # hooked layer that captured inputs also captured outputs.
            out_chunks = captured_outputs[name]
            out_sample, out_max_abs, out_p999, out_min_v, out_max_v = _sample_activation_stats(out_chunks)
            out_hist = out_hists[name]
            out_range = out_hist.finalize(self.calibrator)
            out_range_asym = out_hist.finalize(self.calibrator, asymmetric=True)

            # Channel-wise outlier ratio for Linear [N, C], or overall max/median for Conv2d
            if isinstance(mod, nn.Linear) and xf.ndim == 2 and xf.shape[1] > 1:
                ch_max = xf.abs().amax(dim=0)
                outlier_ratio = float(ch_max.max().item()) / max(float(ch_max.median().item()), 1e-6)
            else:
                outlier_ratio = max_abs / max(med_abs, 1e-6)

            layer_e = sum(captured_out_energy.get(name, [1.0])) / max(
                len(captured_out_energy.get(name, [1.0])), 1
            )

            amp = 1.0
            task_trace = 0.0
            if base_out_tensors is not None and self.sensitivity_estimator == "hutchinson":
                # MKT-305: Hutchinson Rademacher trace estimator. Each probe
                # injects eps * v (v entries +-1) at this layer's output via
                # a forward hook and finite-differences the task output,
                # giving J v up to O(eps) downstream curvature -- the same
                # perturbation surface (and eps_scale) as the legacy
                # single-draw hook, averaged over ``hutchinson_probes``
                # seeded probes. Omega = Tr(J^T W J) / d_h with d_h the
                # layer-output numel, so amplification_factor = sqrt(Omega)
                # keeps the planner's distortion-gain semantics (an
                # isotropic layer error of summed square E propagates to
                # expected weighted task square E * Omega).
                holder: dict[str, Any] = {"probe": None, "eps": 0.0}
                out_shape = captured_out_shapes[name]

                def _perturb_hook(_m: nn.Module, _i: Any, o: torch.Tensor) -> torch.Tensor:
                    probe = holder["probe"]
                    eps_scale = max(float(o.detach().float().std().item()) * 1e-3, 1e-4)
                    holder["eps"] = eps_scale
                    delta = probe.to(device=o.device, dtype=torch.float32) * eps_scale
                    return o + delta.to(o.dtype)

                def _jvp(probe: torch.Tensor) -> torch.Tensor:
                    holder["probe"] = probe
                    holder["eps"] = 0.0
                    with torch.no_grad():
                        pert_raw = gm(*first_batch)
                    pert_tensors = _extract_output_tensors(pert_raw)
                    if (
                        len(pert_tensors) != len(base_out_tensors)
                        or float(holder["eps"]) <= 0.0
                    ):
                        raise RuntimeError("sensitivity hook did not fire for a probe")
                    eps = float(holder["eps"])
                    diffs = [
                        (p.float() - b.float()) / eps
                        for p, b in zip(pert_tensors, base_out_tensors)
                    ]
                    if len(diffs) == 1:
                        return diffs[0]
                    # Multi-output: weights apply per output segment whose
                    # last dim matches, inside the tangent (the estimator's
                    # own weighting keys on the flattened tangent instead).
                    if chan_w_tensor is not None:
                        diffs = [
                            d * chan_w_tensor
                            if d.ndim >= 1 and d.shape[-1] == chan_w_tensor.numel()
                            else d
                            for d in diffs
                        ]
                    return torch.cat([d.reshape(-1) for d in diffs])

                ph = mod.register_forward_hook(_perturb_hook)
                try:
                    with torch.no_grad():
                        single_weighted = (
                            len(base_out_tensors) == 1
                            and chan_w_tensor is not None
                            and base_out_tensors[0].ndim >= 1
                            and len(output_channel_weights or ())
                            == base_out_tensors[0].shape[-1]
                        )
                        trace = estimate_hutchinson_trace(
                            _jvp,
                            tuple(out_shape),
                            num_probes=self.hutchinson_probes,
                            seed=self.hutchinson_seed,
                            channel_weights=(
                                output_channel_weights if single_weighted else None
                            ),
                        )
                    task_trace = trace / max(math.prod(out_shape), 1)
                    amp = task_trace**0.5
                except Exception:
                    amp = 1.0
                    task_trace = 0.0
                finally:
                    ph.remove()
            elif base_out_tensors is not None:
                # Legacy single-draw estimator (default): one Gaussian
                # perturbation seeded 1337 per hook, exactly as pre-MKT-305,
                # so default amplification factors are unchanged.
                noise_norm_sq = 0.0

                def _perturb_hook(_m: nn.Module, _i: Any, o: torch.Tensor) -> torch.Tensor:
                    nonlocal noise_norm_sq
                    eps_scale = max(float(o.detach().float().std().item()) * 1e-3, 1e-4)
                    gen = torch.Generator(device="cpu").manual_seed(1337)
                    delta = (
                        torch.randn(o.shape, generator=gen, dtype=torch.float32).to(o.device)
                        * eps_scale
                    )
                    noise_norm_sq = float(delta.pow(2).sum().item())
                    return o + delta.to(o.dtype)

                ph = mod.register_forward_hook(_perturb_hook)
                try:
                    with torch.no_grad():
                        pert_raw = gm(*first_batch)
                    pert_tensors = _extract_output_tensors(pert_raw)
                    if (
                        len(pert_tensors) == len(base_out_tensors)
                        and noise_norm_sq > 0
                    ):
                        out_diff_sq = 0.0
                        for pert_t, base_t in zip(pert_tensors, base_out_tensors):
                            diff = pert_t.float() - base_t.float()
                            if (
                                chan_w_tensor is not None
                                and diff.ndim >= 1
                                and diff.shape[-1] == chan_w_tensor.numel()
                            ):
                                diff = diff * chan_w_tensor
                            out_diff_sq += float(diff.pow(2).sum().item())
                        amp = (out_diff_sq / noise_norm_sq) ** 0.5
                except Exception:
                    amp = 1.0
                finally:
                    ph.remove()

            profile.layer_stats[name] = LayerActivationStats(
                sample_inputs=sample_x,
                output_energy=layer_e,
                amplification_factor=max(amp, 1e-6),
                max_abs_activation=max_abs,
                percentile_999_abs=p999,
                min_activation=min_v,
                max_activation=max_v,
                outlier_ratio=outlier_ratio,
                out_sample_inputs=out_sample,
                out_max_abs_activation=out_max_abs,
                out_min_activation=out_min_v,
                out_max_activation=out_max_v,
                out_percentile_999_abs=out_p999,
                calibrated_min_activation=in_range.lo,
                calibrated_max_activation=in_range.hi,
                calibrated_amax_activation=in_range.amax,
                calibrated_asym_min_activation=in_range_asym.lo,
                calibrated_asym_max_activation=in_range_asym.hi,
                out_calibrated_min_activation=out_range.lo,
                out_calibrated_max_activation=out_range.hi,
                out_calibrated_amax_activation=out_range.amax,
                out_calibrated_asym_min_activation=out_range_asym.lo,
                out_calibrated_asym_max_activation=out_range_asym.hi,
                activation_mean=in_hist.mean,
                activation_variance=in_hist.variance,
                calibrator=self.calibrator,
                hessian=hessians[name].hessian() if name in hessians else None,
                hessian_tokens=hessians[name].tokens if name in hessians else 0,
                task_jacobian_trace=task_trace,
            )

        return profile
