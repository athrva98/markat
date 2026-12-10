# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Forward-hook and FX-interpreter profiler collecting masks, Linear/Conv2d activations, and task-weighted sensitivities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F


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
    # MKT-302: streaming float64 input Hessian (2/N) sum(X^T X) over every
    # calibration token (unfolded patches for Conv2d); None when the layer
    # type has no single unfolded Hessian (grouped Conv2d). ``hessian_tokens``
    # counts the rows accumulated. Hand-built stats default to absent.
    hessian: torch.Tensor | None = None
    hessian_tokens: int = 0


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


class CalibrationProfiler:
    """Collects runtime mask invariants and per-layer Linear/Conv2d activation sensitivity data."""

    def __init__(
        self,
        max_tokens_per_layer: int = 512,
        max_conv_samples: int = 16,
        collect_hessian: bool = False,
    ) -> None:
        self.max_tokens_per_layer = max_tokens_per_layer
        self.max_conv_samples = max_conv_samples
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
        hessians: dict[str, HessianAccumulator] = {}
        captured_out_energy: dict[str, list[float]] = {}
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

                    # Bound the observed output samples exactly like the inputs
                    # so the output activation grid is calibrated on the same
                    # representative subset at no extra memory cost.
                    y = out.detach()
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
        try:
            with torch.no_grad():
                for batch in batches:
                    raw_out = gm(*batch)
                    t_out = _extract_primary_tensor(raw_out)
                    if t_out is not None:
                        ref_outputs.append(t_out.detach().clone())
                        out_energies.append(float(t_out.detach().float().pow(2).sum().item()))
        finally:
            for h in hooks:
                h.remove()

        profile.reference_outputs = ref_outputs
        profile.mean_output_energy = sum(out_energies) / max(len(out_energies), 1)

        first_batch = batches[0]
        base_out = ref_outputs[0].float() if ref_outputs else None
        chan_w_tensor: torch.Tensor | None = None
        if base_out is not None and output_channel_weights is not None:
            if len(output_channel_weights) == base_out.shape[-1]:
                chan_w_tensor = torch.tensor(
                    output_channel_weights, dtype=torch.float32, device=base_out.device
                )

        for name, mod in target_modules.items():
            chunks = captured_inputs.get(name, [])
            if not chunks:
                continue
            sample_x, max_abs, p999, min_v, max_v = _sample_activation_stats(chunks)
            assert sample_x is not None
            xf = sample_x.float()
            med_abs = float(xf.abs().median().item()) if xf.numel() > 0 else 1.0

            out_sample, out_max_abs, out_p999, out_min_v, out_max_v = _sample_activation_stats(
                captured_outputs.get(name, [])
            )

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
            if base_out is not None:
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
                    pert_t = _extract_primary_tensor(pert_raw)
                    if pert_t is not None and noise_norm_sq > 0:
                        diff = pert_t.float() - base_out
                        if chan_w_tensor is not None:
                            diff = diff * chan_w_tensor
                        out_diff_sq = float(diff.pow(2).sum().item())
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
                hessian=hessians[name].hessian() if name in hessians else None,
                hessian_tokens=hessians[name].tokens if name in hessians else 0,
            )

        return profile
