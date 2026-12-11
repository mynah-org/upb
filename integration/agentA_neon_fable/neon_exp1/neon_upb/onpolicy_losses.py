"""Verified E4-EOS batching, divergence-weighted on-policy LSD, z-anchor, and continuous Flow-DPO.

Design invariants verified by unit tests:
  1. Every batch explicitly pads +1 terminal invalid frame per row (`check_e4_mask`),
     guaranteeing 100% of rows receive positive EOS supervision.
  2. Divergence-weighted SFT upweights target-contrast frames (localized strictly from
     the model's own `z_diff_norm`, never from oracle phone timestamps) while anchoring
     non-target frames `(1 - loc_mask)` to the frozen reference backbone's `z_ref`!
  3. Continuous Flow-DPO uses shared `(t, x_0)` noise draws between policy and frozen
     reference on the LSD diagonal velocity objective, keeping variance low and
     gradients strictly finite without JVP double-backward instability.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F


class MaskContractError(RuntimeError):
    """Raised when an EOS/valid mask violates the E4 positive-EOS contract."""


@dataclass
class OnPolicyBatch:
    latents: torch.Tensor       # [B, T+1, C] raw Mimi latents (with terminal pad slot)
    mask: torch.Tensor          # [B, T+1] bool valid prefix; first False is EOS positive
    voice: torch.Tensor         # [B, Tv, C] raw Mimi voice prompt latents
    voice_frames: torch.Tensor  # [B] CPU int64
    tokens: list[torch.Tensor]  # list of B 1-D CPU int64 token tensors
    loc_weights: torch.Tensor   # [B, T+1] float in [0, 1] normalized localization mask (0 on non-target/pad)


def check_e4_mask(mask: torch.Tensor) -> None:
    """Enforce contiguous non-empty valid prefix AND at least one terminal invalid EOS slot per row."""
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise MaskContractError(f"mask must be 2D bool, got shape={tuple(mask.shape)} dtype={mask.dtype}")
    lengths = mask.sum(dim=1)
    prefix = torch.arange(mask.shape[1], device=mask.device)[None, :] < lengths[:, None]
    if not torch.equal(prefix, mask):
        raise MaskContractError("mask valid entries must form a contiguous prefix starting at frame 0")
    if bool((lengths < 1).any()):
        raise MaskContractError("every row must contain at least 1 valid audio frame")
    if bool((lengths >= mask.shape[1]).any()):
        raise MaskContractError("every row must leave >= 1 trailing invalid slot for positive EOS supervision")


def make_e4_batch(items: list[dict], device: torch.device) -> OnPolicyBatch:
    """Assemble an E4-compliant batch with +1 terminal invalid EOS frame per row.

    Each item dict requires:
      - `latents`: [Ti, C] raw Mimi latents
      - `voice`: [Tvi, C] raw Mimi voice latents
      - `tokens`: 1-D int64 tensor
    Optional:
      - `loc_mask`: [Ti] float in [0, 1] localization mask (defaults to zeros)
    """
    if not items:
        raise ValueError("make_e4_batch received empty items")
    c = items[0]["latents"].shape[-1]
    t_max = max(int(x["latents"].shape[0]) for x in items) + 1  # +1 guarantees E4 positive EOS slot
    v_max = max(int(x["voice"].shape[0]) for x in items)
    b = len(items)

    lat = torch.zeros(b, t_max, c, device=device, dtype=torch.float32)
    mask = torch.zeros(b, t_max, dtype=torch.bool, device=device)
    voice = torch.zeros(b, v_max, c, device=device, dtype=torch.float32)
    loc = torch.zeros(b, t_max, device=device, dtype=torch.float32)
    v_frames: list[int] = []
    tokens: list[torch.Tensor] = []

    for i, x in enumerate(items):
        n = int(x["latents"].shape[0])
        m = int(x["voice"].shape[0])
        if n < 1 or m < 1:
            raise MaskContractError(f"empty latents (n={n}) or voice (m={m}) in batch item {i}")
        lat[i, :n] = x["latents"].to(device=device, dtype=torch.float32)
        mask[i, :n] = True
        voice[i, :m] = x["voice"].to(device=device, dtype=torch.float32)
        v_frames.append(m)
        tokens.append(x["tokens"].detach().cpu().long())
        if "loc_mask" in x and x["loc_mask"] is not None:
            lm = torch.as_tensor(x["loc_mask"], dtype=torch.float32, device=device).reshape(-1)
            k = min(n, int(lm.numel()))
            loc[i, :k] = lm[:k].clamp(0.0, 1.0)

    check_e4_mask(mask)
    return OnPolicyBatch(
        latents=lat,
        mask=mask,
        voice=voice,
        voice_frames=torch.tensor(v_frames, dtype=torch.long),
        tokens=tokens,
        loc_weights=loc,
    )


def build_localization_mask(z_diff_norm: list[float], power: float = 1.0, floor: float = 0.0) -> list[float]:
    """Normalize deterministic `z_diff_norm` into [0, 1] per-frame target localization weights."""
    if not z_diff_norm:
        return []
    t = torch.tensor(z_diff_norm, dtype=torch.float32).clamp_min(0.0)
    peak = float(t.max().item())
    if peak <= 1e-8:
        return [0.0] * len(z_diff_norm)
    normed = (t / peak).pow(power)
    if floor > 0.0:
        normed = torch.where(normed >= floor, normed, torch.zeros_like(normed))
    return normed.tolist()


def e4_eos_loss(eos_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Official Pocket E4 EOS binary cross-entropy: 1 on first invalid frame, 0 on valid frames."""
    check_e4_mask(mask)
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)  # valid frames + first invalid frame
    is_eos = ~mask
    is_eos[:, 0] = False
    loss = is_eos * F.softplus(-eos_logits) + (~is_eos) * F.softplus(eos_logits)
    return (loss * shifted).sum() / shifted.sum().clamp_min(1)


def weighted_sft_and_anchor_loss(
    model,
    ref_flow_lm,
    batch: OnPolicyBatch,
    *,
    target_alpha: float = 4.0,
    w_flow: float = 1.0,
    w_eos: float = 0.1,
    w_anchor: float = 1.0,
    cfg_dropout: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Divergence-weighted LSD + E4 EOS + non-target `z`-anchor MSE against frozen reference.

    On target frames (`loc_weights ~ 1`), flow loss is amplified by `1 + target_alpha`
    and the anchor weight `(1 - loc_weights)` relaxes toward 0. On non-target carrier
    frames and the terminal EOS slot (`loc_weights == 0`), `z` is explicitly anchored
    to the frozen reference `z_ref` to prevent speaker, neighbor, and EOS drift.
    """
    check_e4_mask(batch.mask)
    fl = model.flow_lm
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std

    z = model.backbone_z(
        fl, normalized, batch.tokens, batch.voice, batch.voice_frames, cfg_dropout=cfg_dropout
    )
    with torch.no_grad():
        z_ref = model.backbone_z(
            ref_flow_lm, normalized, batch.tokens, batch.voice, batch.voice_frames, cfg_dropout=False
        )

    mask = batch.mask
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)

    # Non-target z-anchor (includes EOS frame where loc_weights == 0)
    non_target = (1.0 - batch.loc_weights) * shifted.to(z.dtype)
    anchor_mse = ((z - z_ref).square().mean(dim=-1) * non_target).sum() / non_target.sum().clamp_min(1.0)

    # E4 positive EOS supervision
    eos_logits = fl.out_eos(z).squeeze(-1)
    eos = e4_eos_loss(eos_logits, mask)

    # Localized frame-weighted LSD loss
    sel_z = z[mask]
    sel_target = normalized[mask]
    sel_w = 1.0 + float(target_alpha) * batch.loc_weights[mask]
    noise = torch.randn_like(sel_target)
    if getattr(model.flow, "fp32_loss", False):
        sel_z_f, sel_target_f, noise_f = sel_z.float(), sel_target.float(), noise.float()
        flow_vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z_f), noise_f, sel_target_f)
    else:
        flow_vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), noise, sel_target)
    flow = (flow_vec * sel_w).sum() / sel_w.sum().clamp_min(1.0)

    total = w_flow * flow + w_eos * eos + w_anchor * anchor_mse
    metrics = {
        "total": float(total.detach()),
        "flow": float(flow.detach()),
        "eos": float(eos.detach()),
        "anchor_mse": float(anchor_mse.detach()),
        "mean_loc_weight": float(batch.loc_weights[mask].mean().detach()),
    }
    return total, metrics


def _diagonal_velocity_mse(
    flow_net,
    z_sel: torch.Tensor,       # [N, D]
    target_sel: torch.Tensor,  # [N, C]
    noise: torch.Tensor,       # [N, C]
    t: torch.Tensor,           # [N, 1]
) -> torch.Tensor:
    """Per-frame instantaneous LSD diagonal velocity-matching MSE [N]."""
    x_t = t * target_sel + (1.0 - t) * noise
    v_target = target_sel - noise
    v_pred = flow_net(z_sel, t, t, x_t)
    return (v_pred - v_target).square().mean(dim=-1)


def continuous_flow_dpo_loss(
    model,
    ref_flow_lm,
    win_batch: OnPolicyBatch,
    lose_batch: OnPolicyBatch,
    *,
    beta: float = 2.0,
    target_alpha: float = 4.0,
    w_dpo: float = 1.0,
    w_sft_win: float = 0.25,
    w_eos: float = 0.1,
    w_anchor: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Shared-noise, shared-timestep Continuous Flow-DPO on paired (chosen, rejected) rollouts.

    For each paired example b, computes weighted per-utterance velocity MSE under the
    trainable policy (`fl`) and frozen reference (`ref_flow_lm`) with IDENTICAL `(noise, t)`:
        delta_w[b] = L_policy(win[b])  - L_ref(win[b])
        delta_l[b] = L_policy(lose[b]) - L_ref(lose[b])
        L_DPO      = -log sigmoid( -beta * (delta_w[b] - delta_l[b]) )

    Minimizing L_DPO drives `delta_w < delta_l` (improving chosen velocity fit relative to
    rejected velocity fit) specifically on the contrast-localized frames while preserving
    non-target carrier frames via `w_anchor` and stopping via E4 `w_eos`.
    """
    check_e4_mask(win_batch.mask)
    check_e4_mask(lose_batch.mask)
    if win_batch.latents.shape[0] != lose_batch.latents.shape[0]:
        raise ValueError("win_batch and lose_batch must have identical batch size")

    fl = model.flow_lm
    B = win_batch.latents.shape[0]

    def _run_side(batch: OnPolicyBatch, lognorm_mean: float = 0.4, lognorm_std: float = 1.0):
        norm_lat = (batch.latents - fl.emb_mean) / fl.emb_std
        z_pol = model.backbone_z(
            fl, norm_lat, batch.tokens, batch.voice, batch.voice_frames, cfg_dropout=False
        )
        with torch.no_grad():
            z_ref = model.backbone_z(
                ref_flow_lm, norm_lat, batch.tokens, batch.voice, batch.voice_frames, cfg_dropout=False
            )
        m = batch.mask
        z_pol_sel = z_pol[m]
        z_ref_sel = z_ref[m]
        tgt_sel = norm_lat[m]
        noise = torch.randn_like(tgt_sel)
        t = torch.sigmoid(torch.randn_like(tgt_sel[..., :1]) * lognorm_std + lognorm_mean)

        pol_err = _diagonal_velocity_mse(fl.flow_net, z_pol_sel, tgt_sel, noise, t)
        with torch.no_grad():
            ref_err = _diagonal_velocity_mse(ref_flow_lm.flow_net, z_ref_sel, tgt_sel, noise, t)

        # Aggregate per-utterance weighted errors [B]
        w_frame = 1.0 + float(target_alpha) * batch.loc_weights  # [B, T+1]
        pol_full = torch.zeros_like(w_frame)
        ref_full = torch.zeros_like(w_frame)
        pol_full[m] = pol_err
        ref_full[m] = ref_err
        w_valid = w_frame * m.to(w_frame.dtype)
        denom = w_valid.sum(dim=1).clamp_min(1.0)
        pol_utt = (pol_full * w_valid).sum(dim=1) / denom  # [B]
        ref_utt = (ref_full * w_valid).sum(dim=1) / denom  # [B]
        return z_pol, z_ref, pol_utt, ref_utt

    z_win, z_win_ref, pol_w, ref_w = _run_side(win_batch)
    _, _, pol_l, ref_l = _run_side(lose_batch)

    delta_w = pol_w - ref_w  # want negative (policy beats ref on win)
    delta_l = pol_l - ref_l  # want positive (policy worsens vs ref on lose)
    margin = delta_l - delta_w  # positive = policy prefers chosen over rejected
    dpo_loss = F.softplus(-float(beta) * margin).mean()

    # Auxiliary anchor + E4 EOS + mild chosen-SFT stabilizer (prevents DPO likelihood collapse)
    shifted_w = torch.cat([win_batch.mask[:, :1], win_batch.mask[:, :-1]], dim=1)
    non_target_w = (1.0 - win_batch.loc_weights) * shifted_w.to(z_win.dtype)
    anchor_mse = ((z_win - z_win_ref).square().mean(dim=-1) * non_target_w).sum() / non_target_w.sum().clamp_min(1.0)
    eos_win = e4_eos_loss(fl.out_eos(z_win).squeeze(-1), win_batch.mask)
    sft_win = pol_w.mean()

    total = w_dpo * dpo_loss + w_sft_win * sft_win + w_eos * eos_win + w_anchor * anchor_mse
    metrics = {
        "total": float(total.detach()),
        "dpo_loss": float(dpo_loss.detach()),
        "dpo_margin": float(margin.mean().detach()),
        "dpo_implicit_acc": float((margin > 0).float().mean().detach()),
        "delta_win": float(delta_w.mean().detach()),
        "delta_lose": float(delta_l.mean().detach()),
        "sft_win": float(sft_win.detach()),
        "eos": float(eos_win.detach()),
        "anchor_mse": float(anchor_mse.detach()),
        "batch_size": int(B),
    }
    return total, metrics
