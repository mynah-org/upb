"""Zero-decode-overhead serving bridge between `ContextualPhoneticEncoder` and Pocket `PhonemeBatchTTS`.

Because `PhonemeBatchTTS` calls `fl.conditioner(...)` ONCE per utterance during prefix
prefill (before the autoregressive decode loop / CUDA graph ever runs), replacing only
the text prefix embedding computation preserves 100% of Pocket's streaming decode loop,
KV cache layout, CFG guidance, EOS countdown, and Mimi streaming decode!
"""
from __future__ import annotations

import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as Fn

from .encoder import ContextualPhoneticEncoder


def right_align(widths: list[int]) -> tuple[int, list[int]]:
    w = max(widths)
    return w, [w - x for x in widths]


def _decode_fn(flow_type: str):
    from pocket_tts.models import flow_lm as F
    return {
        "lsd": F.lsd_decode,
        "flow_matching": F.ot_decode,
        "drifting": F.drifting_decode,
        "pointwise": F.pointwise_decode,
    }[flow_type]


@torch.no_grad()
def generate_with_cpe(
    flow_lm,
    cpe: ContextualPhoneticEncoder,
    ipa: str,
    voice_latents: torch.Tensor,
    *,
    language: str | None = None,
    mimi=None,
    cfg: float = 2.0,
    temp: float = 0.3,
    eos_threshold: float = -1.0,
    eos_countdown: int = 1,
    n_steps: int = 1,
    max_frames: int = 375,
    seed: int = 11,
    boundary_events: list[str | None] | None = None,
    boundary_known: list[bool] | None = None,
) -> dict:
    """Free-running guided generation using `ContextualPhoneticEncoder` for the text prefix.

    Mirrors `PhonemeBatchTTS.stream` exact prefix layout, right-alignment, CFG branch,
    noise draw, LSD decode, and EOS countdown, while also recording exact prefix-encoder
    latency (`cpe_prefill_ms`) to verify negligible serving overhead.
    """
    from pocket_tts.modules.stateful_module import increment_steps, init_states

    dev = flow_lm.bos_emb.device
    dtype = flow_lm.bos_emb.dtype
    decode = _decode_fn(flow_lm.flow_type)

    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    t0 = time.perf_counter()
    if (boundary_events is None) != (boundary_known is None):
        raise ValueError("boundary_events and boundary_known must be supplied together")
    if boundary_events is None:
        t_emb_batch, t_lens = cpe.encode_texts([ipa], languages=[language])
    else:
        # Native UPB encoders accept typed orthographic boundary metadata;
        # legacy CPEs intentionally keep the old call contract.
        t_emb_batch, t_lens = cpe.encode_texts([ipa], languages=[language], boundary_events=[boundary_events],
                                               boundary_known=[boundary_known])
    cpe_ms = (time.perf_counter() - t0) * 1000.0
    n_seg = int(t_lens[0].item())
    t_emb = t_emb_batch[0, :n_seg].to(dev, dtype)

    v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype), flow_lm.speaker_proj_weight)[0]
    row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)

    use_cfg = cfg != 1.0
    rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
    widths = [r.shape[0] for r in rows]
    width, pads = right_align(widths)
    R = len(rows)

    prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
    for b, r in enumerate(rows):
        prefix[b, width - r.shape[0] :] = r

    state = init_states(flow_lm, R, width + max_frames + 2)
    pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
    for s in state.values():
        if isinstance(s, dict) and "pad" in s:
            s["pad"].copy_(pad_t)

    x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
    first = True
    countdown = -1
    kept = []
    ended = False

    t_dec0 = time.perf_counter()
    for _ in range(max_frames):
        inp = flow_lm.input_linear(x_lat)
        if first:
            inp = torch.cat([prefix, inp], dim=1)
            first = False
        out = flow_lm.out_norm(flow_lm.transformer(inp, state))
        if flow_lm.z_proj is not None:
            out = flow_lm.z_proj(out)
        increment_steps(flow_lm, state, increment=inp.shape[1])

        z_all = out[:, -1].float()
        z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
        noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
        latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
        eos_val = float(flow_lm.out_eos(z).squeeze().item())
        if eos_val > eos_threshold and countdown < 0:
            countdown = int(eos_countdown)
        if countdown > 0:
            countdown -= 1
        if countdown == 0:
            ended = True
            break
        kept.append(latent[0].detach().cpu())
        nxt = latent[:, None, :].to(dtype)
        x_lat = nxt.expand(R, 1, -1).contiguous()
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    if kept:
        lat_norm = torch.stack(kept, dim=0)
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

    return {
        "latents_raw": lat_raw,
        "waveform": wav,
        "frames": int(lat_raw.shape[0]),
        "hit_max_frames": not ended,
        "segment_length": n_seg,
        "cpe_prefill_ms": cpe_ms,
        "decode_ms": decode_ms,
    }
