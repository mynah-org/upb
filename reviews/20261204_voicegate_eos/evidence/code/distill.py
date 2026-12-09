"""Multi-layer subspace distillation, E4 EOS enforcement, auxiliary phonetic probe, and attention entropy.

Key scientific mechanism:
  Pocket's pretrained LUT is near-random (`norm ~ 32`), so its key->phoneme dictionary
  lives in the early transformer layers (Layers 0-4). Standard final-`z` distillation
  only supervises Layer 23 output. `MultiLayerBackboneCapture` hooks intermediate layers
  (e.g. `{4, 12, 23}`) on BOTH frozen Unigram teacher and CPE student, gathering the
  exact frame-aligned audio slice `[prefix_len : prefix_len + T]` even when student
  segment length L_s != teacher Unigram length L_t!
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from .encoder import ContextualPhoneticEncoder


class MaskError(RuntimeError):
    pass


@dataclass
class CPEBatch:
    latents: torch.Tensor           # [B, T+1, C] raw Mimi latents (+1 E4 EOS slot)
    mask: torch.Tensor              # [B, T+1] bool valid prefix; first False is EOS positive
    voice: torch.Tensor             # [B, Tv, C]
    voice_frames: torch.Tensor      # [B] CPU int64
    teacher_tokens: list[torch.Tensor]  # original Unigram ids (CPU)
    texts: list[str]
    languages: list[str | None]


def check_e4_mask(mask: torch.Tensor) -> None:
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise MaskError("mask must be 2D bool")
    lengths = mask.sum(dim=1)
    prefix = torch.arange(mask.shape[1], device=mask.device)[None, :] < lengths[:, None]
    if not torch.equal(prefix, mask) or bool((lengths < 1).any()) or bool((lengths >= mask.shape[1]).any()):
        raise MaskError("invalid E4 mask: every row must have a non-empty valid prefix and >= 1 terminal EOS slot")


def make_cpe_batch(items: list[dict], device: torch.device) -> CPEBatch:
    c = items[0]["latents"].shape[-1]
    t_max = max(int(x["latents"].shape[0]) for x in items) + 1
    v_max = max(int(x["voice"].shape[0]) for x in items)
    b = len(items)
    lat = torch.zeros(b, t_max, c, device=device, dtype=torch.float32)
    mask = torch.zeros(b, t_max, dtype=torch.bool, device=device)
    voice = torch.zeros(b, v_max, c, device=device, dtype=torch.float32)
    v_frames = []
    t_toks = []
    texts = []
    langs = []
    for i, x in enumerate(items):
        n, m = int(x["latents"].shape[0]), int(x["voice"].shape[0])
        if n < 1 or m < 1:
            raise MaskError(f"empty audio/voice latents at row {i}")
        lat[i, :n] = x["latents"].to(device=device, dtype=torch.float32)
        mask[i, :n] = True
        voice[i, :m] = x["voice"].to(device=device, dtype=torch.float32)
        v_frames.append(m)
        t_toks.append(x["teacher_tokens"].detach().cpu().long())
        texts.append(x["ipa"])
        langs.append(x.get("language"))
    check_e4_mask(mask)
    return CPEBatch(lat, mask, voice, torch.tensor(v_frames, dtype=torch.long), t_toks, texts, langs)


def assemble_sequence_with_prefix_embeddings(
    flow_lm,
    normalized_latents: torch.Tensor,  # [B, T, C]
    text_emb: torch.Tensor,            # [B, Lmax, D]
    text_lens: torch.Tensor,           # [B] int64
    voice_latents: torch.Tensor,       # [B, Tv, C]
    num_voice_prompt_frames: torch.Tensor,  # [B] CPU int64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Pocket sequence layout `[bos_before_voice, voice, text_emb, bos, audio]`."""
    B, T_audio, _ = normalized_latents.shape
    dev = normalized_latents.device
    bos = flow_lm.bos_emb.view(1, 1, -1).expand(B, 1, -1)
    audio_in = torch.cat([bos, normalized_latents[:, :-1]], dim=1)
    audio_emb = flow_lm.input_linear(audio_in)
    dtype = audio_emb.dtype

    voice_emb = F.linear(voice_latents.to(flow_lm.speaker_proj_weight.dtype), flow_lm.speaker_proj_weight)
    Tv = voice_emb.shape[1]
    Lmax = text_emb.shape[1]
    v_len_cpu = num_voice_prompt_frames.cpu().long().clamp(max=Tv)
    t_len_cpu = text_lens.cpu().long().clamp(max=Lmax)
    prefix_lengths_cpu = 1 + v_len_cpu + t_len_cpu
    max_len = int((prefix_lengths_cpu + T_audio).max())

    v_len = v_len_cpu.to(dev)
    t_len = t_len_cpu.to(dev)
    prefix_lengths = prefix_lengths_cpu.to(dev)
    x = torch.zeros(B, max_len, audio_emb.shape[-1], device=dev, dtype=dtype)
    x[:, 0] = flow_lm.bos_before_voice[0].to(dtype)

    rows = torch.arange(B, device=dev)
    vpos = 1 + torch.arange(Tv, device=dev)
    vmask = torch.arange(Tv, device=dev)[None, :] < v_len[:, None]
    x[rows[:, None].expand(-1, Tv)[vmask], vpos[None, :].expand(B, -1)[vmask]] = voice_emb.to(dtype)[vmask]

    tpos = 1 + v_len[:, None] + torch.arange(Lmax, device=dev)[None, :]
    tmask = torch.arange(Lmax, device=dev)[None, :] < t_len[:, None]
    x[rows[:, None].expand(-1, Lmax)[tmask], tpos[tmask]] = text_emb.to(dtype)[tmask]

    apos = prefix_lengths[:, None] + torch.arange(T_audio, device=dev)[None, :]
    x[rows[:, None].expand(-1, T_audio).reshape(-1), apos.reshape(-1)] = audio_emb.reshape(-1, audio_emb.shape[-1])
    return x, prefix_lengths


def forward_backbone_with_captures(
    flow_lm,
    x: torch.Tensor,
    prefix_lengths: torch.Tensor,
    T_audio: int,
    capture_layers: tuple[int, ...] = (),
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Run Pocket `StreamingTransformer`, returning final `z [B, T, D]` and hooked layer slices."""
    captured: dict[int, torch.Tensor] = {}
    handles = []
    n_layers = len(flow_lm.transformer.layers)
    valid_layers = tuple(sorted({i for i in capture_layers if 0 <= i < n_layers}))
    idx = prefix_lengths[:, None] + torch.arange(T_audio, device=x.device)[None, :]

    def _gather(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.gather(1, idx[:, :, None].expand(-1, -1, tensor.shape[-1]))

    for layer_idx in valid_layers:
        def _hook(_mod, _inp, out, li=layer_idx):
            captured[li] = _gather(out)
        handles.append(flow_lm.transformer.layers[layer_idx].register_forward_hook(_hook))

    try:
        out = flow_lm.out_norm(flow_lm.transformer(x, model_state=None))
        if flow_lm.z_proj is not None:
            out = flow_lm.z_proj(out)
    finally:
        for h in handles:
            h.remove()

    z = _gather(out)
    return z, captured


def cpe_distillation_loss(
    model,
    teacher_fl,
    cpe: ContextualPhoneticEncoder,
    batch: CPEBatch,
    *,
    distill_layers: tuple[int, ...] = (4, 12),
    w_z: float = 1.0,
    w_layers: float = 0.5,
    w_flow: float = 0.25,
    w_eos: float = 0.1,
    override_languages: list[str | None] | None = None,
    aux_probe: nn.Module | None = None,
    w_aux_probe: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-layer subspace distillation + final `z` MSE + LSD flow + E4 EOS supervision.

    Teacher receives exact original Unigram ids; student receives CPE embeddings from
    canonical IPA segments (+ language IDs). All intermediate layer captures and final `z`
    are gathered on the identical audio-frame timeline `[prefix_len : prefix_len + T]`.
    """
    check_e4_mask(batch.mask)
    fl = model.flow_lm
    normalized = (batch.latents - fl.emb_mean) / fl.emb_std
    T_audio = normalized.shape[1]

    langs = batch.languages if override_languages is None else override_languages
    pack = cpe.featurize_texts(batch.texts, languages=langs, device=normalized.device)
    text_emb = cpe(pack["features"], pack["seg_ids"], pack["seg_mask"], pack["lang_ids"])

    # Student forward with multi-layer capture
    x_s, pref_s = assemble_sequence_with_prefix_embeddings(
        fl, normalized, text_emb, pack["lengths"], batch.voice, batch.voice_frames
    )
    z_s, caps_s = forward_backbone_with_captures(fl, x_s, pref_s, T_audio, capture_layers=distill_layers)

    # Frozen teacher forward on original Unigram tokens
    with torch.no_grad():
        from training.modules.conditioner import build_sequences_with_conditions
        x_t, pref_t = build_sequences_with_conditions(
            model.args,
            normalized,
            batch.teacher_tokens,
            batch.voice,
            cfg_dropout=False,
            num_voice_prompt_frames=batch.voice_frames,
            fl=teacher_fl,
            force_null=False,
        )
        z_t, caps_t = forward_backbone_with_captures(teacher_fl, x_t, pref_t, T_audio, capture_layers=distill_layers)

    mask = batch.mask
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    denom = shifted.sum().clamp_min(1)

    z_mse = ((z_s - z_t).square().mean(dim=-1) * shifted).sum() / denom

    layer_losses = []
    for li in sorted(caps_s.keys()):
        lmse = ((caps_s[li] - caps_t[li]).square().mean(dim=-1) * shifted).sum() / denom
        layer_losses.append(lmse)
    layer_mse = torch.stack(layer_losses).mean() if layer_losses else torch.zeros((), device=z_s.device)

    # E4 positive EOS supervision
    is_eos = ~mask
    is_eos[:, 0] = False
    eos_logits = fl.out_eos(z_s).squeeze(-1)
    eos_loss = ((is_eos * F.softplus(-eos_logits) + (~is_eos) * F.softplus(eos_logits)) * shifted).sum() / denom

    # LSD flow anchor on valid audio frames
    sel_z, sel_tgt = z_s[mask], normalized[mask]
    noise = torch.randn_like(sel_tgt)
    if getattr(model.flow, "fp32_loss", False):
        flow_vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z.float()), noise.float(), sel_tgt.float())
    else:
        flow_vec, _, _ = model.flow.loss(partial(fl.flow_net, sel_z), noise, sel_tgt)
    flow_loss = flow_vec.mean()

    # Optional training-only utterance-level phonetic feature grounding probe on mid-layer hidden states
    aux_loss = torch.zeros((), device=z_s.device)
    if aux_probe is not None and w_aux_probe > 0.0 and caps_s:
        mid_li = sorted(caps_s.keys())[-1]
        h_mid = caps_s[mid_li]  # [B, T, D]
        valid_f = mask.unsqueeze(-1).to(h_mid.dtype)
        pooled_h = (h_mid * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        # Predict utterance-level active phonetic feature presence (multi-label BCE; deleted at inference)
        feat_target = (pack["features"].max(dim=1).values > 0.5).to(h_mid.dtype)
        aux_loss = F.binary_cross_entropy_with_logits(aux_probe(pooled_h), feat_target)

    total = w_z * z_mse + w_layers * layer_mse + w_flow * flow_loss + w_eos * eos_loss + w_aux_probe * aux_loss
    metrics = {
        "total": float(total.detach()),
        "z_mse": float(z_mse.detach()),
        "layer_mse": float(layer_mse.detach()),
        "flow": float(flow_loss.detach()),
        "eos": float(eos_loss.detach()),
        "aux_probe": float(aux_loss.detach()),
        "mean_seg_len": float(pack["lengths"].float().mean().detach()),
        "mean_unigram_len": float(sum(t.numel() for t in batch.teacher_tokens) / len(batch.teacher_tokens)),
    }
    return total, metrics


@torch.no_grad()
def measure_text_attention_entropy(
    flow_lm,
    cpe: ContextualPhoneticEncoder,
    batch: CPEBatch,
    override_languages: list[str | None] | None = None,
) -> dict[str, float]:
    """Measure normalized text-attention entropy from audio frames to prefix text tokens.

    Directly tests our cross-review v2 hypothesis: does the Contextual Prefix Encoder
    produce sharper (lower-entropy) content-based attention than a flat linear LUT?
    """
    normalized = (batch.latents - flow_lm.emb_mean) / flow_lm.emb_std
    T_audio = normalized.shape[1]
    langs = batch.languages if override_languages is None else override_languages
    pack = cpe.featurize_texts(batch.texts, languages=langs, device=normalized.device)
    text_emb = cpe(pack["features"], pack["seg_ids"], pack["seg_mask"], pack["lang_ids"])
    x, pref_lens = assemble_sequence_with_prefix_embeddings(
        flow_lm, normalized, text_emb, pack["lengths"], batch.voice, batch.voice_frames
    )

    orig_sdpa = F.scaled_dot_product_attention
    entropies: list[float] = []
    text_masses: list[float] = []

    def _wrapped_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        out = orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
        # q, k: [B, H, S, Dh]
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        S = scores.shape[-1]
        if is_causal:
            cm = torch.triu(torch.ones(S, S, device=scores.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(cm[None, None], float("-inf"))
        elif attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask.to(scores.dtype)
        probs = torch.softmax(scores, dim=-1)  # [B, H, S, S]
        B_cur = probs.shape[0]
        for b in range(B_cur):
            v_end = 1 + int(batch.voice_frames[b].item())
            t_len = int(pack["lengths"][b].item())
            p_end = int(pref_lens[b].item())
            n_valid = int(batch.mask[b].sum().item())
            if t_len < 2 or n_valid < 1:
                continue
            # Audio queries -> text keys slice [H, n_valid, t_len]
            p_txt = probs[b, :, p_end : p_end + n_valid, v_end : v_end + t_len]
            mass = p_txt.sum(dim=-1)  # [H, n_valid]
            text_masses.append(float(mass.mean().item()))
            p_cond = p_txt / mass.unsqueeze(-1).clamp_min(1e-8)
            ent = -(p_cond * p_cond.clamp_min(1e-8).log()).sum(dim=-1)  # [H, n_valid]
            # Normalize entropy by log(t_len) so it lies in [0, 1] independent of text length
            ent_norm = ent / float(torch.log(torch.tensor(float(t_len))).item())
            entropies.append(float(ent_norm.mean().item()))
        return out

    F.scaled_dot_product_attention = _wrapped_sdpa
    try:
        flow_lm.transformer(x, model_state=None)
    finally:
        F.scaled_dot_product_attention = orig_sdpa

    return {
        "mean_norm_text_entropy": float(sum(entropies) / max(len(entropies), 1)),
        "mean_text_attention_mass": float(sum(text_masses) / max(len(text_masses), 1)),
        "samples": len(entropies),
    }
