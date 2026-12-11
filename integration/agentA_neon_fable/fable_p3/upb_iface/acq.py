"""Torch side of targeted acquisition (P4) and of the objectives study (P6).

Everything here is training-only: the result of a run is a set of weight deltas on existing tensors,
merged by addition, so serving cost is unchanged.

Model-internal localisation
---------------------------
No aligner is used. For an utterance whose text contains the focus segment, the *frozen* pretrained
model is run teacher-forced on the same audio under the true text and under a "locator" text in which
only that segment is replaced by a grossly different symbol. profile[t] = mean_dim (z_true - z_loc)^2
is where the backbone state depends on that symbol; normalised to [0, 1] it weights the frames.
Whether this profile is local is an empirical question (P3a measures it); ``locality`` reports it for
every run and the uniform-weight arm is the control.
"""
from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F

from .metrics import window_concentration
from .torch_core import Batch
from .vocab import ContractError


def ids_of(tok, text: str) -> torch.Tensor:
    return torch.tensor(tok.encode(text).ids, dtype=torch.long)


@torch.no_grad()
def locate(model, module, normalized: torch.Tensor, voice: torch.Tensor, tok, text: str, locator: str,
           window: int = 6) -> tuple[torch.Tensor, dict]:
    """Frame weights in [0, 1] for one utterance (normalized [1, T, C], voice [1, Tv, C]) and their locality."""
    frames = torch.tensor([voice.shape[1]])
    z_a = model.backbone_z(module, normalized, [ids_of(tok, text)], voice, frames, cfg_dropout=False)[0]
    z_b = model.backbone_z(module, normalized, [ids_of(tok, locator)], voice, frames, cfg_dropout=False)[0]
    profile = (z_a - z_b).square().mean(-1).float()
    stats = window_concentration(profile.tolist(), window)
    peak = float(profile.max())
    if peak <= 0:
        return torch.zeros_like(profile), stats
    smooth = F.max_pool1d(profile[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
    return (smooth / peak).clamp(0, 1), stats


def per_frame_flow(model, z: torch.Tensor, normalized: torch.Tensor, mask: torch.Tensor,
                   seed: int | None) -> torch.Tensor:
    """LSD loss per frame as a [B, T] tensor (zero outside ``mask``). With ``seed``, the noise and the
    time draws are reproducible, so two calls with equal shapes and seeds are paired."""
    fl = model.flow_lm
    if seed is not None:
        torch.manual_seed(seed)
    sel_z, target = z[mask], normalized[mask]
    noise = torch.randn_like(target)
    if getattr(model.flow, "fp32_loss", False):
        sel_z, target, noise = sel_z.float(), target.float(), noise.float()
    vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), noise, target)
    out = torch.zeros(mask.shape, device=vec.device, dtype=vec.dtype)
    out[mask] = vec
    return out


def acquisition_losses(model, teacher, batch: Batch, tokens: list[torch.Tensor], local: torch.Tensor,
                       twin_tokens: list[torch.Tensor | None], alpha: float, margin: float, seed: int,
                       with_contrast: bool) -> dict[str, torch.Tensor]:
    """flow      LSD on real audio, frames weighted 1 + alpha * local
    preserve  z distance to the frozen model, weighted (1 - local): everything outside the focus stays put
    eos       unchanged EOS objective
    contrast  on rows with a twin text: softplus(margin + loss(true) - loss(twin)) on the focus frames,
              both losses computed with the same noise and time draws
    """
    fl = model.flow_lm
    if local.shape != batch.mask.shape:
        raise ContractError("local weights must have the batch's [B, T] shape")
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std
    cpu_tokens = [t.cpu() for t in tokens]
    z = model.backbone_z(fl, normalized, cpu_tokens, batch.voice, batch.voice_frames, cfg_dropout=False)
    with torch.no_grad():
        z_ref = model.backbone_z(teacher, normalized, cpu_tokens, batch.voice, batch.voice_frames, cfg_dropout=False)
    mask = batch.mask
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    local = local.to(z.dtype) * mask

    ell = per_frame_flow(model, z, normalized, mask, seed)
    wf = (1.0 + alpha * local) * mask
    flow = (wf * ell).sum() / wf.sum().clamp_min(1)

    keep = (1.0 - local) * shifted
    preserve = ((z - z_ref).square().mean(-1) * keep).sum() / keep.sum().clamp_min(1)

    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    eos = ((is_eos * F.softplus(-logits) + ~is_eos * F.softplus(logits)) * shifted).sum() / shifted.sum().clamp_min(1)

    out = {"flow": flow, "preserve": preserve, "eos": eos,
           "focus_flow": ((local * ell).sum() / local.sum().clamp_min(1e-6)).detach()}
    idx = [i for i, t in enumerate(twin_tokens) if t is not None and float(local[i].sum()) > 0]
    if with_contrast and idx:
        sub = torch.tensor(idx, device=z.device)
        z_tw = model.backbone_z(fl, normalized[sub], [twin_tokens[i].cpu() for i in idx], batch.voice[sub],
                                batch.voice_frames[sub.cpu()], cfg_dropout=False)
        m, w = mask[sub], local[sub]
        l_true = per_frame_flow(model, z[sub], normalized[sub], m, seed + 1)
        l_twin = per_frame_flow(model, z_tw, normalized[sub], m, seed + 1)
        denom = w.sum(1).clamp_min(1e-6)
        a, b = (w * l_true).sum(1) / denom, (w * l_twin).sum(1) / denom
        out["contrast"] = F.softplus(margin + a - b).mean()
        out["contrast_acc"] = (b > a).float().mean().detach()
    else:
        out["contrast"] = z.new_zeros(())
        out["contrast_acc"] = z.new_full((), float("nan"))
    return out


# --------------------------------------------------------------------------- deltas
def trainable_names(fl, train_table: bool, layers: list[int]) -> list[str]:
    n_layers = len(fl.transformer.layers)
    bad = [i for i in layers if not 0 <= i < n_layers]
    if bad:
        raise ContractError(f"layers {bad} do not exist (the backbone has {n_layers})")
    prefixes = tuple(f"transformer.layers.{i}." for i in layers)
    names = [n for n, _ in fl.named_parameters() if prefixes and n.startswith(prefixes)]
    if train_table:
        names.append("conditioner.embed.weight")
    if not names:
        raise ContractError("nothing to train: give --train-table and/or --train-layers")
    return names


def set_trainable_by_name(fl, names: list[str]) -> list[torch.nn.Parameter]:
    wanted, params = set(names), []
    for n, p in fl.named_parameters():
        p.requires_grad_(n in wanted)
        if n in wanted:
            params.append(p)
    if len(params) != len(wanted):
        raise ContractError("some trainable names are not parameters of the model")
    return params


def snapshot(fl, names: list[str]) -> dict[str, torch.Tensor]:
    params = dict(fl.named_parameters())
    return {n: params[n].detach().cpu().clone() for n in names}


def export_delta(fl, base: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    params = dict(fl.named_parameters())
    return {n: (params[n].detach().cpu() - b).contiguous() for n, b in base.items()}


def truncate_rank(delta: dict[str, torch.Tensor], rank: int) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Best rank-``rank`` approximation of every matrix delta; returns it and the retained energy share."""
    out, energy = {}, {}
    for name, d in delta.items():
        if d.dim() != 2 or min(d.shape) <= rank or float(d.abs().max()) == 0.0:
            out[name], energy[name] = d, 1.0
            continue
        u, s, vh = torch.linalg.svd(d.double(), full_matrices=False)
        out[name] = ((u[:, :rank] * s[:rank]) @ vh[:rank]).to(d.dtype).contiguous()
        energy[name] = float((s[:rank] ** 2).sum() / (s ** 2).sum())
    return out, energy


@torch.no_grad()
def apply_delta(fl, delta: dict[str, torch.Tensor], sign: float = 1.0) -> None:
    """Add (sign=+1) or remove (sign=-1) a delta in place. Every tensor must match a parameter."""
    params = dict(fl.named_parameters())
    missing = [n for n in delta if n not in params]
    if missing:
        raise ContractError(f"delta tensors without a matching parameter: {missing[:3]}")
    for n, d in delta.items():
        if params[n].shape != d.shape:
            raise ContractError(f"shape mismatch for {n}")
        params[n].add_(sign * d.to(params[n].device, params[n].dtype))
