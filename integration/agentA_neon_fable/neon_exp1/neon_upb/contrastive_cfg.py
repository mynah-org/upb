"""3-branch Contrastive / Negative Phonetic CFG sampler for Pocket FlowLM.

Runs `[pos, neg, uncond]` in ONE synchronized batched streaming pass over the
identical Pocket `FlowLMModel` and `MimiModel`, sharing latent feedback `x_lat`
and noise draws across all 3 branches.

At every frame t:
    z_cfg(t)  = z_uncond(t) + cfg * (z_pos(t) - z_uncond(t))
    delta(t)  = direction(z_pos(t) - z_neg(t))         # true contrastive OR norm-matched orthogonal random control
    gate(t)   = 1.0  (gate_mode="none")
                or soft/hard gate on ||z_pos - z_neg|| / (||z_pos - z_uncond|| + eps)
    z_out(t)  = z_cfg(t) + gamma * gate(t) * delta(t)

EOS decoupling:
    eos_source="pos_cfg"     -> out_eos(z_cfg)  (isolates phonetic contrast from EOS drift)
    eos_source="contrastive" -> out_eos(z_out)  (lets duration contrasts move EOS too)

Parity guarantee:
    When gamma == 0.0 (with any eos_source), z_out == z_cfg identically, reproducing
    the exact sampling trajectory of stock `PhonemeBatchTTS` / `TrainableTTS.generate`.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as Fn


def right_align(widths: list[int]) -> tuple[int, list[int]]:
    w = max(widths)
    return w, [w - x for x in widths]


def _orthogonal_random_like(delta: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Deterministic unit-matched random vector orthogonal to `delta` with identical L2 norm."""
    orig_norm = delta.norm(dim=-1, keepdim=True)
    rand = torch.randn(delta.shape, generator=gen, device="cpu", dtype=torch.float32).to(
        device=delta.device, dtype=delta.dtype
    )
    # Remove projection along delta (Gram-Schmidt) so control is strictly orthogonal to contrastive axis.
    unit_d = delta / orig_norm.clamp_min(1e-8)
    proj = (rand * unit_d).sum(dim=-1, keepdim=True) * unit_d
    orth = rand - proj
    orth_norm = orth.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return orth * (orig_norm / orth_norm)


def compute_contrastive_z(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    z_uncond: torch.Tensor,
    cfg: float,
    gamma: float,
    gate_mode: str = "none",
    gate_tau: float = 0.20,
    gate_temp: float = 0.05,
    control_mode: str = "none",
    control_gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute guided z_cfg, contrastive z_out, and per-frame diagnostic metrics.

    All inputs have shape `[B, D]` in float32.
    """
    if gate_mode not in ("none", "soft_relative", "hard_relative"):
        raise ValueError(f"unsupported gate_mode={gate_mode!r}")
    if control_mode not in ("none", "random_dir"):
        raise ValueError(f"unsupported control_mode={control_mode!r}")

    z_cfg = z_uncond + cfg * (z_pos - z_uncond) if cfg != 1.0 else z_pos
    raw_delta = z_pos - z_neg
    diff_norm = raw_delta.norm(dim=-1)                       # [B]
    cfg_norm = (z_pos - z_uncond).norm(dim=-1)               # [B]
    rel_div = diff_norm / cfg_norm.clamp_min(1e-6)           # [B]

    if gate_mode == "none":
        gate = torch.ones_like(rel_div)
    elif gate_mode == "soft_relative":
        gate = torch.sigmoid((rel_div - gate_tau) / max(gate_temp, 1e-4))
    else:  # hard_relative
        gate = (rel_div >= gate_tau).to(z_pos.dtype)

    if gamma == 0.0:
        z_out = z_cfg
        eff_delta_norm = torch.zeros_like(diff_norm)
    else:
        if control_mode == "random_dir":
            if control_gen is None:
                control_gen = torch.Generator().manual_seed(0)
            direction = _orthogonal_random_like(raw_delta, control_gen)
        else:
            direction = raw_delta
        push = (gamma * gate)[:, None] * direction
        z_out = z_cfg + push
        eff_delta_norm = push.norm(dim=-1)

    diag = {
        "z_diff_norm": diff_norm,
        "z_cfg_norm": cfg_norm,
        "z_rel_div": rel_div,
        "gate": gate,
        "eff_delta_norm": eff_delta_norm,
    }
    return z_cfg, z_out, diag


@dataclass
class ContrastiveRollout:
    latents_norm: torch.Tensor       # [T, ldim] normalized latents kept before EOS
    latents_raw: torch.Tensor        # [T, ldim] unnormalized Mimi latents (latents_norm * emb_std + emb_mean)
    waveform: np.ndarray | None      # [N_samples] float32 if decoded else None
    frames: int
    hit_max_frames: bool
    z_diff_norm: list[float]         # [T] ||z_pos - z_neg||_2
    z_cfg_norm: list[float]          # [T] ||z_pos - z_uncond||_2
    z_rel_div: list[float]           # [T] relative divergence
    gate: list[float]                # [T] applied gate value
    eff_delta_norm: list[float]      # [T] applied ||gamma * gate * dir||_2
    eos_logit_pos_cfg: list[float]   # [T_all] EOS logit evaluated on z_cfg
    eos_logit_out: list[float]       # [T_all] EOS logit evaluated on z_out
    config: dict


def _decode_fn(flow_type: str) -> Callable:
    from pocket_tts.models import flow_lm as F
    return {
        "lsd": F.lsd_decode,
        "flow_matching": F.ot_decode,
        "drifting": F.drifting_decode,
        "pointwise": F.pointwise_decode,
    }[flow_type]


@torch.no_grad()
def generate_contrastive_rollout(
    flow_lm,
    pos_tokens: torch.Tensor,
    neg_tokens: torch.Tensor,
    voice_latents: torch.Tensor,
    *,
    mimi=None,
    cfg: float = 2.0,
    gamma: float = 0.0,
    temp: float = 0.3,
    eos_threshold: float = -1.0,
    eos_countdown: int = 1,
    n_steps: int = 1,
    max_frames: int = 375,
    seed: int = 11,
    gate_mode: str = "none",
    gate_tau: float = 0.20,
    gate_temp: float = 0.05,
    eos_source: str = "pos_cfg",
    control_mode: str = "none",
    control_seed: int = 99991,
    noise_clamp: float | None = None,
) -> ContrastiveRollout:
    """Run synchronized 3-branch `[pos, neg, uncond]` generation on a Pocket `FlowLMModel`.

    Matches `hybrid.tts.phonemes.batch.PhonemeBatchTTS.stream` exact prefix assembly,
    right-aligned per-row KV padding, RoPE offsets, noise draw, LSD decode, and EOS
    countdown rules.
    """
    if eos_source not in ("pos_cfg", "contrastive"):
        raise ValueError(f"unsupported eos_source={eos_source!r}")
    if not getattr(flow_lm, "insert_bos_before_voice", False):
        raise ValueError("Contrastive CFG requires FlowLM with insert_bos_before_voice=True")

    from pocket_tts.modules.stateful_module import increment_steps, init_states

    dev = flow_lm.bos_emb.device
    dtype = flow_lm.bos_emb.dtype
    decode = _decode_fn(flow_lm.flow_type)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    ctrl_gen = torch.Generator().manual_seed(int(control_seed) + int(seed) * 1009)

    v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype), flow_lm.speaker_proj_weight)[0]
    t_pos = flow_lm.conditioner(pos_tokens[None].to(dev))[0]
    t_neg = flow_lm.conditioner(neg_tokens[None].to(dev))[0]

    row_pos = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_pos], dim=0)
    row_neg = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_neg], dim=0)
    row_unc = flow_lm.bos_before_voice[0]  # [1, D]

    rows = [row_pos, row_neg, row_unc]
    widths = [r.shape[0] for r in rows]
    width, pads = right_align(widths)
    R = 3

    prefix = torch.zeros(R, width, row_pos.shape[-1], device=dev, dtype=row_pos.dtype)
    for b, r in enumerate(rows):
        prefix[b, width - r.shape[0] :] = r

    state = init_states(flow_lm, R, width + max_frames + 2)
    pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
    has_pad = False
    for s in state.values():
        if isinstance(s, dict) and "pad" in s:
            s["pad"].copy_(pad_t)
            has_pad = True
    if not has_pad:
        raise RuntimeError("FlowLM state lacks per-row 'pad'; install pocket-tts with right-aligned batching")

    x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
    first = True
    countdown = -1
    kept_latents: list[torch.Tensor] = []
    z_diff_hist: list[float] = []
    z_cfg_hist: list[float] = []
    z_rel_hist: list[float] = []
    gate_hist: list[float] = []
    eff_hist: list[float] = []
    eos_pos_hist: list[float] = []
    eos_out_hist: list[float] = []
    ended = False

    for _t in range(max_frames):
        inp = flow_lm.input_linear(x_lat)
        if first:
            inp = torch.cat([prefix, inp], dim=1)
            first = False
        out = flow_lm.out_norm(flow_lm.transformer(inp, state))
        if flow_lm.z_proj is not None:
            out = flow_lm.z_proj(out)
        increment_steps(flow_lm, state, increment=inp.shape[1])

        z_all = out[:, -1].float()  # [3, D]
        z_pos = z_all[0:1]
        z_neg = z_all[1:2]
        z_unc = z_all[2:3]

        z_cfg, z_out, diag = compute_contrastive_z(
            z_pos=z_pos,
            z_neg=z_neg,
            z_uncond=z_unc,
            cfg=cfg,
            gamma=gamma,
            gate_mode=gate_mode,
            gate_tau=gate_tau,
            gate_temp=gate_temp,
            control_mode=control_mode,
            control_gen=ctrl_gen,
        )

        noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z_out.dtype)
        if noise_clamp is not None:
            noise = noise.clamp(-float(noise_clamp), float(noise_clamp))
        latent = decode(partial(flow_lm.flow_net, z_out), noise, n_steps)  # [1, ldim]

        eos_pos_val = float(flow_lm.out_eos(z_cfg).squeeze().item())
        eos_out_val = float(flow_lm.out_eos(z_out).squeeze().item())
        eos_pos_hist.append(eos_pos_val)
        eos_out_hist.append(eos_out_val)

        eos_val = eos_pos_val if eos_source == "pos_cfg" else eos_out_val
        if eos_val > eos_threshold and countdown < 0:
            countdown = int(eos_countdown)
        if countdown > 0:
            countdown -= 1
        if countdown == 0:
            ended = True
            break

        kept_latents.append(latent[0].detach().cpu())
        z_diff_hist.append(float(diag["z_diff_norm"][0].item()))
        z_cfg_hist.append(float(diag["z_cfg_norm"][0].item()))
        z_rel_hist.append(float(diag["z_rel_div"][0].item()))
        gate_hist.append(float(diag["gate"][0].item()))
        eff_hist.append(float(diag["eff_delta_norm"][0].item()))

        nxt = latent[:, None, :].to(dtype)
        x_lat = nxt.expand(R, 1, -1).contiguous()

    if kept_latents:
        lat_norm = torch.stack(kept_latents, dim=0)  # [T, ldim]
        lat_raw = lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu()
    else:
        lat_norm = torch.zeros(0, flow_lm.ldim, dtype=torch.float32)
        lat_raw = torch.zeros(0, flow_lm.ldim, dtype=torch.float32)

    wav = None
    if mimi is not None:
        if lat_raw.shape[0] == 0:
            wav = np.zeros(0, dtype=np.float32)
        else:
            ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
            mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
            audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
            increment_steps(mimi, mstate, increment=ratio * lat_raw.shape[0])
            wav = audio[0, 0].detach().float().cpu().numpy().copy()

    return ContrastiveRollout(
        latents_norm=lat_norm,
        latents_raw=lat_raw,
        waveform=wav,
        frames=int(lat_norm.shape[0]),
        hit_max_frames=not ended,
        z_diff_norm=z_diff_hist,
        z_cfg_norm=z_cfg_hist,
        z_rel_div=z_rel_hist,
        gate=gate_hist,
        eff_delta_norm=eff_hist,
        eos_logit_pos_cfg=eos_pos_hist,
        eos_logit_out=eos_out_hist,
        config={
            "cfg": cfg,
            "gamma": gamma,
            "temp": temp,
            "eos_threshold": eos_threshold,
            "eos_countdown": eos_countdown,
            "n_steps": n_steps,
            "max_frames": max_frames,
            "seed": seed,
            "gate_mode": gate_mode,
            "gate_tau": gate_tau,
            "gate_temp": gate_temp,
            "eos_source": eos_source,
            "control_mode": control_mode,
            "control_seed": control_seed,
        },
    )
