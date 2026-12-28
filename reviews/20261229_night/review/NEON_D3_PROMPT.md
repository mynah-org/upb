# Independent review: D3 guided-EOS supervision port (UPB, 2026-12-28 night continuation)

You are an independent ML/scientific reviewer. Read-only review. Do not edit anything, do not run commands, do not grant GO for training. Classify every finding as CONFIRMED DEFECT / RISK / QUESTION, with file+function evidence. End with a verdict: ACCEPT / ACCEPT-WITH-CHANGES / REJECT, and the smallest falsifying test for your main concern.

## Context (measured facts from tonight, dgx1)
- Parent checkpoint D3A3000 (EMA). Factorial capture (18 battery items, cfg=2, thr=-1.0, countdown 1): every item ended; at the guided stop frame the guided logit margin above -1.0 was thin (<= ~2 logits). The conditional branch never crossed -1.0 in 2/18 items; the unconditional branch never crossed in 7/18. Mid-utterance all branches sit at logit ~ -6..-11. Guided = null + 2*(cond-null) was verified affine on captured branch z (maxdiff 3.8e-6); offline recompute of branch logits from fp16 z matches within 0.0028.
- The hypothesis under test (M0 pilot): supervising BCE on the guided logit (the exact quantity serving thresholds) instead of the conditional logit improves termination reliability (less excessive terminal silence, no compensating premature stops), at matched total EOS weight.
- Question 1: is the implementation below a faithful, correctly-wired realization of that hypothesis? Find wiring/input/label/RNG defects.
- Question 2: is the matched pilot design (500-step continuation of the D3A recipe from D3A3000; control arm eos_weight=0.1/guided off; D3 arm eos_weight=0/guided_eos_weight=0.1/guided_cfg=2.0; all else identical incl. anchor_vel=1.0, anchor_eos=0.01 to the same parent) the smallest informative comparison? What confounders remain (e.g. double backprop cost changing effective batch dynamics; anchor_eos anchoring the cond logit in the D3 arm; TF history in the null pass vs free-running null states at serving)?
- Question 3: what would make you reject the hypothesis from the pilot readout (permanent EOS battery: terminal-silence p50/p90/p95/max + tail rates >0.5/1/2/5/10s, premature-stop, omission, repetition, cap rates, paired vs control)?

## File 1: upbn/objective3.py (full)
"""Corrected training objective and instrumentation (recipe revision 3).

The trainers of revision 2 (`train.py`, `acquire.py`) are kept unchanged: every result recorded before 2026-12-10
was produced by them. This module holds the corrections verified on 2026-12-10
(`reviews/20261210_neon_training_review/VERIFICATION.md`); revision-3 entry points import from here.

1. Fixed loss weight. The flow objective carries a learned log-variance network (`model.flow.w_s_t`) that is zero
   in the released base model and was trained inside the backbone group: one scalar drifting linearly, lowering
   every logged loss and dominating the clipped gradient norm. `fix_flow_weight` replaces it by a constant
   REFERENCE_LOGVAR = 0.0 (weight exp(0) = 1, i.e. the objective of the base model at its released state). The
   module keeps its tensors as buffers under the same names, so checkpoints of both revisions load each other
   strictly; the stored values are inert. It has no parameters: it cannot enter an optimiser, a clipped group or
   an EMA.
2. Separate terms. `native_loss3` returns the unweighted per-dimension flow_diag and flow_distill errors and the
   EOS loss separately (flow_distill is None on the steps where the objective skips it).
3. Contrast pass. `contrast_terms3` encodes the true and the twin text under the SAME dropout draws (language,
   interaction, unknown-symbol), the same voice-dropout decision, the same noise and the same flow time, and uses
   the instantaneous flow_diag error only: no gradient of the margin goes through the self-distillation term.
   An optional frame selection restricts the margin to the frames where the two texts change the conditioning
   most (top fraction of ||z_true - z_twin|| per row, detached).
4. Function-space anchor. `anchor_terms` keeps the student's conditioning vector and EOS logit on selected rows
   close to those of a frozen copy of the parent under identical inputs and dropout draws. `anchor_vel_term`
   (r8) additionally matches the instantaneous flow velocity itself on the selected rows: the parent velocity
   at the same interpolant point is a zero-variance distillation target (exact at the fork), unlike the
   ground-truth flow-matching target, and it constrains the flow net that `anchor_terms` cannot see.
5. `grad_report` gives the gradient norm per parameter group and the clipping decision, for telemetry.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

REFERENCE_LOGVAR = 0.0
RECIPE_REVISION = 3


class FixedLogVar(nn.Module):
    """Constant log-variance in place of the learned network; same state-dict keys, no parameters."""

    def __init__(self, old: nn.Module, value: float = REFERENCE_LOGVAR):
        super().__init__()
        self.value = float(value)
        for module in old.modules():                           # any depth: no parameter of the old network survives
            holder = self if module is old else module         # tensors held by the old module itself move here
            for pname in list(module._parameters):
                t = module._parameters.pop(pname)
                if t is not None:
                    holder.register_buffer(pname, t.detach().clone())
        for pname, t in list(old._buffers.items()):
            if t is not None and pname not in self._buffers:
                self.register_buffer(pname, t)
        for name, child in old.named_children():
            self.add_module(name, child)

    def forward(self, input: torch.Tensor, *rest: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return input.new_full((*input.shape[:-1], 1), self.value)


def fix_flow_weight(model, value: float = REFERENCE_LOGVAR) -> dict:
    """Replace the learned loss weight of `model.flow` by a constant. Idempotent. Returns what was found."""
    flow = model.flow
    old = getattr(flow, "w_s_t", None)
    if old is None:
        return {"present": False, "reference_logvar": value}
    if isinstance(old, FixedLogVar):
        old.value = float(value)
        return {"present": True, "already_fixed": True, "reference_logvar": value}
    found = {k: float(v.detach().abs().max()) for k, v in old.state_dict().items()}
    flow.w_s_t = FixedLogVar(old, value)
    assert not list(flow.w_s_t.parameters())
    return {"present": True, "already_fixed": False, "reference_logvar": value, "abs_max_before": found}


def rng_snapshot(device: torch.device):
    return torch.random.get_rng_state(), (torch.cuda.get_rng_state_all() if device.type == "cuda" else None)


def rng_restore(state) -> None:
    cpu, cuda = state
    torch.random.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


def _backbone_z(fl, x: torch.Tensor, prefix: torch.Tensor, T_audio: int) -> torch.Tensor:
    out = fl.out_norm(fl.transformer(x, model_state=None))
    if fl.z_proj is not None:
        out = fl.z_proj(out)
    idx = prefix[:, None] + torch.arange(T_audio, device=out.device)[None, :]
    return out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))


def _eos_loss(fl, z: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    is_eos = ~mask
    is_eos[:, 0] = False
    logits = fl.out_eos(z).squeeze(-1)
    loss = ((is_eos * F.softplus(-logits) + (~is_eos) * F.softplus(logits)) * shifted).sum() / shifted.sum().clamp_min(1)
    return loss, logits


def native_loss3(model, enc, batch, *, assemble, text_dropout=0.0, voice_dropout=0.0, fbm=1, eos_weight=0.1,
                 force_null=False, history_noise=0.0, anchor=None, voice_dropout_rows=None,
                 guided_weight=0.0, guided_cfg=2.0):
    """The revision-2 objective with a fixed loss weight expected on the model, its terms reported separately,
    optional noise on the teacher-forced audio history (inputs only, targets clean) and an optional function-space
    anchor: anchor = {"model": frozen, "enc": frozen, "rows": bool (B,), "z_weight": w, "eos_weight": w} plus the
    optional r8 keys "vel_weight" (default 0) and "vel_null_prob" (default 0, see below).
    `voice_dropout_rows` (B,) gives each row its own voice-dropout probability (donor rows against replay rows); it
    consumes the same random draw as the scalar whenever the scalar would draw, and one draw when only the per-row
    probabilities are non-zero.

    The anchor (docs/SUPERVISED_TRACK.md section 28, ANCHOR-EOS) runs the frozen parent on the SAME inputs and the
    SAME dropout draws (the teacher pass restores both RNG snapshots, so it never shifts the student's stream) and
    adds z_weight * anchor_z + eos_weight * anchor_eos on the selected rows only; either weight may be 0 (EOS-only
    anchoring leaves the z term computed but unweighted). With vel_weight > 0 the frozen parent's instantaneous
    velocity is matched too (`anchor_vel_term`, same interpolant point for student and teacher, per-dimension
    units like the native flow term; the velocity noise/time and the null-row draw come from a domain-separated
    local Generator seeded by one draw from the restored-RNG block, so the student's stream and the native
    flow/EOS terms are bit-identical to the vel_weight = 0 path and the velocity draws alias no later stream
    segment). With vel_null_prob > 0 a random subset of the anchor rows additionally gets a sliced
    student/teacher pass (only the drawn rows) with keep_text forced off, anchoring the unconditional velocity
    branch that cfg serving combines (`anchor_vel_null`, scaled by the drawn fraction n_null/n_anchor so its
    expected weight is vel_null_prob * vel_weight at any replay row count); text embeddings are reused from the
    conditioned pass, which is exact because `assemble` writes no text token for a dropped row. LIMIT: the
    z/EOS anchors and the guided combination itself are still not anchored -- only the conditioned pass (per-row
    random text/voice dropouts shared with the teacher) and, when vel_null_prob > 0, the unconditional velocity
    on the drawn subset are matched. With the anchor active the metrics carry
    `anchor_eos_ratio` = anchor_eos / (eos_weight * eos), the section-28 lambda-calibration audit ratio (0 when the
    denominator is 0); with no anchor the returned dict and total are exactly as before.

    Guided-EOS supervision (2026-12-28, D3): with guided_weight > 0 an
    unconditional pass (keep_text=keep_voice=False, the bos-only row
    serving combines) runs on the same teacher-forced history under an
    RNG snapshot/restore, and BCE is added on out_eos(z_guided) with
    z_guided = z_null + guided_cfg * (z_cond - z_null) -- the exact
    logit serving thresholds. Gradients flow through both branches and
    the head. guided_weight=0 (default) is bit-identical to the
    pre-D3 objective."""
    from functools import partial
    if not math.isfinite(guided_weight) or guided_weight < 0:
        raise ValueError(f"guided_weight must be finite and >= 0, got {guided_weight}")
    if not math.isfinite(guided_cfg) or guided_cfg <= 0:
        raise ValueError(f"guided_cfg must be finite and > 0, got {guided_cfg}")

    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, T, _ = normalized.shape
    enc_rng = rng_snapshot(normalized.device)
    text_emb = enc(batch["pack"])
    if force_null:
        keep_text = keep_voice = torch.zeros(B, dtype=torch.bool)
    else:
        keep_text = torch.rand(B) >= text_dropout if text_dropout > 0 else torch.ones(B, dtype=torch.bool)
        if voice_dropout_rows is not None and (voice_dropout > 0 or bool((voice_dropout_rows > 0).any())):
            keep_voice = torch.rand(B) >= voice_dropout_rows.to(torch.float32).cpu()
        else:
            keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    history = normalized
    if history_noise > 0 and model.training:
        history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)
    lens, voice, vframes = batch["pack"]["lengths"], batch["voice"], batch["voice_frames"]
    body_rng = rng_snapshot(normalized.device)                 # for the anchor teacher: same draws in the backbone too
    x, prefix = assemble(fl, history, text_emb, lens, voice, vframes, keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, T)
    mask = batch["mask"]
    eos_loss, eos_logits = _eos_loss(fl, z, mask)
    sel_z, target = z[mask].float(), normalized[mask].float()
    if fbm > 1:
        sel_z, target = sel_z.repeat(fbm, 1), target.repeat(fbm, 1)
    vec, metrics, _ = model.flow.loss(partial(fl.flow_net, sel_z), torch.randn_like(target), target)
    flow_loss = vec.mean()
    total = flow_loss + eos_weight * eos_loss
    guided_loss = None
    if guided_weight > 0:
        _gsnap = rng_snapshot(normalized.device)
        _false = torch.zeros(B, dtype=torch.bool, device=normalized.device)
        _nx, _nprefix = assemble(fl, history, text_emb, lens, voice, vframes, _false, _false)
        _nz = _backbone_z(fl, _nx, _nprefix, T)
        rng_restore(_gsnap)
        guided_loss, _ = _eos_loss(fl, _nz + guided_cfg * (z - _nz), mask)
        total = total + guided_weight * guided_loss
    dim = target.shape[-1]
    out = {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
           **({"eos_guided": float(guided_loss.detach())} if guided_loss is not None else {}),
           "flow_diag": float(metrics["flow_diag"].detach()) / dim,
           "flow_distill": float(metrics["flow_distill"].detach()) / dim if "flow_distill" in metrics else None,
           "dropped_text": int((~keep_text).sum()), "dropped_voice": int((~keep_voice).sum())}
    if anchor is not None and bool(anchor["rows"].any()):
        vel_weight = float(anchor.get("vel_weight", 0.0))       # r8: absent in pre-r8 anchor dicts, where it was off
        vel_null_prob = float(anchor.get("vel_null_prob", 0.0))
        if not math.isfinite(vel_weight) or vel_weight < 0:
            raise ValueError(f"anchor vel_weight must be finite and >= 0, got {vel_weight}")
        if not 0.0 <= vel_null_prob <= 1.0:
            raise ValueError(f"anchor vel_null_prob must be in [0, 1], got {vel_null_prob}")
        if vel_null_prob > 0 and vel_weight == 0:
            raise ValueError("anchor vel_null_prob needs vel_weight > 0 (it only adds an unconditional pass to the velocity anchor)")
        after = rng_snapshot(normalized.device)
        with torch.no_grad():
            rng_restore(enc_rng)                               # the frozen encoder sees the same dropout draws
            t_emb = anchor["enc"](batch["pack"])
            rng_restore(body_rng)                              # and the same draws in the backbone, if it has any
            tx, tprefix = assemble(anchor["model"].flow_lm, history, t_emb, lens, voice, vframes, keep_text, keep_voice)
            tz = _backbone_z(anchor["model"].flow_lm, tx, tprefix, T)
            t_logits = anchor["model"].flow_lm.out_eos(tz).squeeze(-1)
        vel_noise = vel_t = vel_null_noise = vel_null_t = vel_null_rows = None
        rows_cpu = anchor["rows"].detach().cpu()
        if vel_weight > 0:
            # Domain-separated local generator (Neon #8): one int64 seed is drawn from the restored stream and
            # rewound, then every velocity draw comes from a private Generator seeded by it. The student's
            # stream (CPU and CUDA: rng_snapshot always saves both) is bit-identical after the block, and the
            # velocity draws alias no segment of any later global-stream consumer (they come from the local
            # generator, not from re-reading the rewound segment). The seed advances every step because the
            # native draws between steps advance the stream the seed is drawn from.
            rng_restore(after)
            seed = int(torch.randint(0, 2**62, (1,), dtype=torch.int64).item()) ^ 0x5EED5EED
            gen = torch.Generator(device=normalized.device).manual_seed(seed & ((1 << 63) - 1))
            sel = mask & anchor["rows"].to(mask.device)[:, None]
            vel_noise = torch.randn_like(normalized[sel].float(), generator=gen)
            vel_t = torch.rand((int(sel.sum()), 1), device=normalized.device, dtype=torch.float32, generator=gen)
            if vel_null_prob > 0:
                draw = torch.rand(rows_cpu.shape[0], device=normalized.device, generator=gen)
                vel_null_rows = rows_cpu & (draw.cpu() < vel_null_prob)
                nsel = mask & vel_null_rows.to(mask.device)[:, None]
                vel_null_noise = torch.randn_like(normalized[nsel].float(), generator=gen)
                vel_null_t = torch.rand((int(nsel.sum()), 1), device=normalized.device, dtype=torch.float32, generator=gen)
            rng_restore(after)
        else:
            rng_restore(after)                                 # as before r8: the teacher pass never shifts the stream
        a_z, a_eos = anchor_terms(z, tz, eos_logits, t_logits, mask, anchor["rows"].to(mask.device))
        if anchor.get("eos_weight", 0.0) > 0:                   # never attach 0.0 * a_eos to the graph (as for a_z below)
            total = total + anchor["eos_weight"] * a_eos
        if anchor.get("z_weight", 0.0) > 0:                     # never attach 0.0 * a_z to the graph (section-28 EOS-only mode)
            total = total + anchor["z_weight"] * a_z
        denom = eos_weight * float(eos_loss.detach())          # section 28: ratios of the anchor EOS term to the weighted native EOS BCE
        out.update({"anchor_z": float(a_z.detach()), "anchor_eos": float(a_eos.detach()),
                    "anchor_eos_ratio": float(a_eos.detach()) / denom if denom > 0 else 0.0,
                    "anchor_eos_weighted_ratio": anchor.get("eos_weight", 0.0) * float(a_eos.detach()) / denom if denom > 0 else 0.0})
        if vel_weight > 0:
            a_vel, vel_rel = anchor_vel_term(model, anchor["model"], z, tz, normalized, mask,
                                             anchor["rows"].to(mask.device), noise=vel_noise, t=vel_t)
            total = total + vel_weight * a_vel
            fdenom = float(flow_loss.detach())                 # ratios of the velocity anchor to the native flow term
            v = float(a_vel.detach())
            out.update({"anchor_vel": v,
                        "anchor_vel_ratio": v / fdenom if fdenom > 0 else 0.0,
                        "anchor_vel_weighted_ratio": vel_weight * v / fdenom if fdenom > 0 else 0.0,
                        "anchor_vel_rel": float(vel_rel.detach()) if vel_rel is not None else None})
            if vel_null_prob > 0:
                # Sliced null pass (Neon #8): only the drawn rows go through assemble/backbone, so compute and
                # retained activations scale with n_null, not B. The contribution is scaled by the drawn
                # fraction n_null/n_anchor, so its expected weight is vel_null_prob * vel_weight times the
                # per-row term -- invariant to the replay row count (the unscaled form's expected factor was
                # 1-(1-p)^n_anchor, which silently rescales with batch_size/donor_share). Keys are emitted on
                # every vel_null_prob > 0 step, including 0-row draws.
                n_anchor = int(rows_cpu.sum())
                n_null = int(vel_null_rows.sum()) if vel_null_rows is not None else 0
                frac = n_null / n_anchor if n_anchor > 0 else 0.0
                if n_null > 0:
                    idx_dev, idx_cpu = vel_null_rows.to(mask.device), vel_null_rows
                    keep_text_sub = torch.zeros(n_null, dtype=torch.bool, device=keep_text.device)
                    keep_voice_sub = keep_voice[vel_null_rows.to(keep_voice.device)]
                    rng_restore(body_rng)                      # student/teacher null passes share backbone draws
                    kx, kprefix = assemble(fl, history[idx_dev], text_emb[idx_dev], lens[idx_cpu],
                                           voice[idx_dev], vframes[idx_cpu], keep_text_sub, keep_voice_sub)
                    kz = _backbone_z(fl, kx, kprefix, T)
                    with torch.no_grad():
                        rng_restore(body_rng)
                        ktx, ktprefix = assemble(anchor["model"].flow_lm, history[idx_dev], t_emb[idx_dev], lens[idx_cpu],
                                                 voice[idx_dev], vframes[idx_cpu], keep_text_sub, keep_voice_sub)
                        ktz = _backbone_z(anchor["model"].flow_lm, ktx, ktprefix, T)
                    rng_restore(after)                         # the student's stream is still untouched
                    a_vel_null, null_rel = anchor_vel_term(
                        model, anchor["model"], kz, ktz, normalized[idx_dev], mask[idx_dev],
                        torch.ones(n_null, dtype=torch.bool, device=mask.device),
                        noise=vel_null_noise, t=vel_null_t)
                    total = total + vel_weight * frac * a_vel_null
                    vn = float(a_vel_null.detach())
                    out.update({"anchor_vel_null": vn,
                                "anchor_vel_null_ratio": vn / fdenom if fdenom > 0 else 0.0,
                                "anchor_vel_null_weighted_ratio": vel_weight * frac * vn / fdenom if fdenom > 0 else 0.0,
                                "anchor_vel_null_rel": float(null_rel.detach()) if null_rel is not None else None,
                                "anchor_vel_null_rows": n_null, "anchor_vel_null_frac": frac})
                else:
                    out.update({"anchor_vel_null": None, "anchor_vel_null_ratio": 0.0,
                                "anchor_vel_null_weighted_ratio": 0.0, "anchor_vel_null_rel": None,
                                "anchor_vel_null_rows": 0, "anchor_vel_null_frac": 0.0})
    out["total"] = float(total.detach())
    return total, out


def anchor_terms(z, tz, eos_logits, t_logits, mask, rows):
    """Mean squared distance to the frozen parent on the valid audio frames of the selected rows: conditioning
    vector (per dimension, relative to the parent's mean square so the weight is scale-free) and EOS logit
    (every slot that carries an EOS target, i.e. the valid frames and the terminal slot). The two terms are
    independent: with z_weight = 0 (section 28 EOS-only anchoring) the EOS term above is unchanged by any z
    distance, and slots outside the selected rows or outside the shifted EOS mask contribute nothing."""
    m = (mask & rows[:, None]).unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    a_z = ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)
    shifted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    e = (shifted & rows[:, None]).float()
    a_eos = ((eos_logits.float() - t_logits.float()).square() * e).sum() / e.sum().clamp_min(1)
    return a_z, a_eos


def anchor_vel_term(model, t_model, z, tz, normalized, mask, rows, *, noise, t):
    """Mean squared instantaneous-velocity distance to the frozen parent on the valid frames of the selected
    rows, in the same units as `flow_diag_frames`: the student reads its own conditioning `z`, the teacher
    (under no_grad) reads `tz`, and both read the SAME interpolant x_t = t * x1 + (1 - t) * noise at the same t.
    Units are per-dimension MSE (mean over frames and latent dims): the native `flow_loss` is likewise
    per-dimension (the LSD objective sums `flow_diag` over the latent dim and divides by it under the fixed
    loss weight, as `native_loss3`'s own flow_diag reporting does), so `anchor_vel` and `flow` are directly
    comparable and a vel_weight is calibrated against the native flow term. `noise` is shaped like the
    selected x1 frames and `t` is (n_frames, 1). Returns (term, rel) where rel = term / mean(v_teacher^2)
    is a scale-free diagnostic, None when the teacher velocity is exactly zero or no frame is selected (an
    exact-zero denominator has no meaningful ratio; these terms are diagnostics, unlike the clamped scale
    in `anchor_terms`).

    Both flow_net calls are bracketed by an RNG snapshot/restore (student entry state restored before the
    teacher call and again after it): if a flow net ever gained a stochastic layer in train() mode, student
    and teacher would still see identical draws and the caller's stream would be untouched."""
    sel = mask & rows[:, None]
    if not bool(sel.any()):
        return z.new_zeros(()), None
    z_s, z_t, x1 = z[sel].float(), tz[sel].float(), normalized[sel].float()
    x_t = t * x1 + (1.0 - t) * noise
    state = rng_snapshot(z.device)
    v_s = model.flow_lm.flow_net(z_s, t, t, x_t)
    rng_restore(state)
    with torch.no_grad():
        v_t = t_model.flow_lm.flow_net(z_t, t, t, x_t)
    rng_restore(state)
    term = (v_s - v_t).square().mean()
    denom = float(v_t.square().mean().detach())
    return term, (term.detach() / denom if denom > 0 else None)


def flow_diag_frames(model, z_sel: torch.Tensor, target: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Instantaneous flow-matching error per frame (mean over latent dimensions), at given noise and time."""
    x_t = t * target + (1 - t) * noise
    pred = model.flow_lm.flow_net(z_sel, t, t, x_t)
    return (pred - (target - noise)).square().mean(-1)


def frame_selection(z_true: torch.Tensor, z_twin: torch.Tensor, mask: torch.Tensor, frac: float) -> torch.Tensor:
    """Bool (B, T): the valid frames kept for the margin. frac <= 0 keeps all valid frames; otherwise, per row, the
    ceil(frac * valid) frames where the two texts move the conditioning vector most."""
    if frac <= 0:
        return mask.clone()
    d = (z_true.detach().float() - z_twin.detach().float()).norm(dim=-1).masked_fill(~mask, -1.0)
    keep = torch.zeros_like(mask)
    for b in range(mask.shape[0]):
        n = int(mask[b].sum())
        if n:
            keep[b, d[b].topk(min(n, max(1, math.ceil(frac * n)))).indices] = True
    return keep & mask


def local_anchor(z: torch.Tensor, tz: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """Mean squared distance between the student's and a frozen teacher's conditioning vectors on the selected
    frames, per dimension, relative to the teacher's mean square there (scale-free, as `anchor_terms`)."""
    m = sel.unsqueeze(-1).float()
    n = m.sum().clamp_min(1)
    scale = (tz.float().square().mean(-1, keepdim=True) * m).sum() / n
    return ((z.float() - tz.float()).square().mean(-1, keepdim=True) * m).sum() / n / scale.clamp_min(1e-8)


def contrast_terms3(model, enc, batch: dict, twin_pack: dict, *, assemble, margin: float, voice_dropout: float = 0.0,
                    frame_frac: float = 0.0, history_noise: float = 0.0, detach_twin: bool = False,
                    keep: dict | None = None, terms: dict | None = None) -> tuple[torch.Tensor, dict]:
    """Hinge on (twin error - true error) per row, flow_diag only, everything random shared between the two texts.

    Revision 6 (audit ledger D12-16; both off by default, and then no extra random number is drawn and the pass is
    bit-identical to revision 5):
    `detach_twin`  the twin text's error enters the hinge as a constant. Before, the hinge could be met by RAISING
                   the error of the plain twin's text on the marked segment's audio — by any change to the plain
                   segment, damage included. Detached, the only way to meet it is to lower the true text's error.
    `keep`         {"model": frozen, "enc": frozen}: the stage-start model. The student's conditioning vectors under
                   the TWIN text are pulled to the teacher's under the same twin text, same inputs and same random
                   draws, on the frames the hinge uses: the plain twin keeps the function it had before the stage,
                   in the very contexts where the marked segment is learned. Both read the twin text under the NULL
                   language (independent review 2026-12-12): under the donor language the anchor would hold the new
                   language's own FiLM row at its untrained value on every segment. This is one more student pass.
                   The term is returned as a tensor in `terms["keep"]` (the caller weights it; the metrics stay
                   plain numbers, "twin_keep" is its value). `keep` without `terms` is an error.

    `history_noise` (revision 4, audit ledger NA-I03): the teacher-forced audio history of the contrast pass gets
    the same kind of noise as the main pass (inputs only, targets clean, training mode only), ONE draw shared by the
    true and the twin text, so that a donor arm trained with history noise does not see a clean history in the
    margin and a noised one in the main loss. With 0 no random number is drawn: the pass is bit-identical to
    revision 3. `twin_history_rms` reports the measured noise level on the valid frames.

    Units. The errors are multiplied by the flow objective's own weight of the flow_diag term (`model.flow.p_equal`,
    0.75 in the base recipe), so margin and weight mean what they mean in the main loss at the fixed loss weight
    (flow = p_equal * flow_diag on the steps without self-distillation). The revision-2 margin was computed on
    that weighted loss (times exp of the drifting log-variance, about 0.80-0.81 in all); the first revision-3
    version used the bare per-dimension error, i.e. a margin about 1.25 times looser in flow_diag units and a
    gradient 1.24-1.33 times larger than revision 2 at the same options (implementation audit 2026-12-10, D-10).
    `twin_gap_diag` reports the gap in bare flow_diag units."""
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    dev = normalized.device
    keep_text = torch.ones(B, dtype=torch.bool)
    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    c_history, c_rms = normalized, 0.0
    if history_noise > 0 and model.training:
        c_delta = history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1)   # one draw for both texts
        c_history = normalized + c_delta
        # measured on what the backbone will really get (history minus clean history), valid frames only
        c_rms = float((c_history - normalized)[batch["mask"]].float().square().mean().sqrt()) if bool(batch["mask"].any()) else 0.0
    if keep is not None and terms is None:
        raise ValueError("keep needs terms: the anchor term is returned through it")
    twin_free = detach_twin                                    # revision 6: nothing differentiates through the twin branch of the hinge
    state = rng_snapshot(dev)
    true_emb = enc(batch["pack"])
    rng_restore(state)
    twin_emb = enc(twin_pack)
    if twin_free:
        twin_emb = twin_emb.detach()
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, twin_pack["lengths"]):
        raise ValueError("true and twin texts must have the same segment counts")

    def run(emb):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not (twin_free and emb is twin_emb)):   # no graph for a detached twin
            x, prefix = assemble(fl, c_history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
            return _backbone_z(fl, x, prefix, Ta)

    body = rng_snapshot(dev)
    z_true = run(true_emb)
    rng_restore(body)                                          # same draws in the backbone for the twin, if it has any
    z_twin = run(twin_emb)
    mask = batch["mask"]
    sel = frame_selection(z_true, z_twin, mask, frame_frac)
    target = normalized[sel].float()
    noise = torch.randn_like(target)
    t = model.flow.sample_t(target)
    head = rng_snapshot(dev)
    e_true = flow_diag_frames(model, z_true[sel].float(), target, noise, t)
    rng_restore(head)
    if detach_twin:
        with torch.no_grad():
            e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
    else:
        e_twin = flow_diag_frames(model, z_twin[sel].float(), target, noise, t)
    keep_term = None
    if keep is not None:
        after = rng_snapshot(dev)
        null_pack = {**twin_pack, "lang_ids": torch.zeros_like(twin_pack["lang_ids"])}      # id 0 = the null language
        rng_restore(state)
        s_emb = enc(null_pack)                                 # the student's twin text under the null language
        rng_restore(body)
        z_keep = run(s_emb)
        with torch.no_grad():
            rng_restore(state)                                 # the frozen encoder takes the same dropout draws
            t_emb = keep["enc"](null_pack)
            rng_restore(body)
            tx, tprefix = assemble(keep["model"].flow_lm, c_history, t_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
            tz = _backbone_z(keep["model"].flow_lm, tx, tprefix, Ta)
        rng_restore(after)
        keep_term = local_anchor(z_keep, tz, sel)
    scale = float(getattr(model.flow, "p_equal", 1.0))
    rows = torch.arange(B, device=dev)[:, None].expand_as(sel)[sel]
    count = sel.sum(1).clamp_min(1)
    gap = scale * torch.zeros(B, device=dev, dtype=e_true.dtype).index_add_(0, rows, e_twin - e_true) / count
    twin = F.relu(margin - gap).mean()
    out = {"twin_gap": float(gap.mean().detach()), "twin_gap_diag": float(gap.mean().detach()) / scale,
           "twin_scale": scale, "twin": float(twin.detach()),
           "twin_active": float((gap.detach() < margin).float().mean()),
           "twin_frames": float(sel.sum()) / max(float(mask.sum()), 1.0),
           "twin_dropped_voice": int((~keep_voice).sum()), "twin_history_rms": c_rms}
    if detach_twin or keep is not None:                        # revision-6 telemetry only when a revision-6 option is on
        scale_rows = torch.zeros(B, device=dev, dtype=e_true.dtype)
        out["twin_err_true"] = float((scale * scale_rows.index_add(0, rows, e_true.detach()) / count).mean())
        out["twin_err_twin"] = float((scale * scale_rows.index_add(0, rows, e_twin.detach()) / count).mean())
    if keep_term is not None:
        out["twin_keep"] = float(keep_term.detach())
        terms["keep"] = keep_term
    return twin, out


def retain_terms(model, enc, batch: dict, edit_pack: dict, teacher: dict, *, assemble, voice_dropout: float = 0.0,
                 frame_frac: float = 0.0, history_noise: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Retention of a capability acquired BEFORE this stage, without its audio (revision 6).

    The rows are rows of the current stage whose text holds the PLAIN counterpart of an earlier acquired segment;
    `edit_pack` is the same text with that plain segment replaced by the acquired one (same segment count). The
    stage-start model (`teacher`, frozen, it holds the capability) and the student both read the EDITED text over
    the same audio history with the same random draws; the student's conditioning vectors are pulled to the
    teacher's on the frames where the TEACHER separates the edited text from the true one most (`frame_frac` of the
    valid frames per row; <= 0: all valid frames). What is kept is the function "this text makes these vectors",
    which is what generation uses; no audio of the earlier capability is needed.
    Limits: the audio history is that of the plain segment, not of the acquired one; and nothing here is positive
    supervision of the earlier capability, it only resists drift away from the stage-start function."""
    fl = model.flow_lm
    normalized = (batch["latents"] - fl.emb_mean) / fl.emb_std
    B, Ta, _ = normalized.shape
    dev = normalized.device
    keep_text = torch.ones(B, dtype=torch.bool)
    keep_voice = torch.rand(B) >= voice_dropout if voice_dropout > 0 else torch.ones(B, dtype=torch.bool)
    r_history = normalized                                     # (own names: the pinned mutation checks of the main pass locate its lines by text)
    if model.training and history_noise > 0:
        r_history = normalized + history_noise * torch.randn_like(normalized) * batch["mask"].unsqueeze(-1).to(normalized.dtype)
    lens = batch["pack"]["lengths"]
    if not torch.equal(lens, edit_pack["lengths"]):
        raise ValueError("true and edited texts must have the same segment counts")
    state = rng_snapshot(dev)
    s_emb = enc(edit_pack)
    body = rng_snapshot(dev)
    x, prefix = assemble(fl, r_history, s_emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
    z = _backbone_z(fl, x, prefix, Ta)
    after = rng_snapshot(dev)
    tfl = teacher["model"].flow_lm

    def t_run(pack):
        rng_restore(state)
        emb = teacher["enc"](pack)
        rng_restore(body)
        tx, tprefix = assemble(tfl, r_history, emb, lens, batch["voice"], batch["voice_frames"], keep_text, keep_voice)
        return _backbone_z(tfl, tx, tprefix, Ta)

    with torch.no_grad():
        tz_edit, tz_true = t_run(edit_pack), t_run(batch["pack"])
    rng_restore(after)
    sel = frame_selection(tz_edit, tz_true, batch["mask"], frame_frac)
    term = local_anchor(z, tz_edit, sel)
    moved = 0.0
    if bool(sel.any()):                                        # an empty selection (no valid frame) must not write NaN
        moved = float((tz_edit.float() - tz_true.float()).norm(dim=-1)[sel].mean() / tz_true.float().norm(dim=-1)[sel].mean().clamp_min(1e-8))
    return term, {"retain": float(term.detach()), "retain_frames": float(sel.sum()) / max(float(batch["mask"].sum()), 1.0),
                  "retain_teacher_separation": moved}


def group_of(name: str) -> str:
    """Parameter group of a `model.` / `cpe.` qualified name (same grouping as the gradient anatomy)."""
    if name.startswith("cpe."):
        return "upb_encoder"
    name = name.removeprefix("model.")
    if name.startswith("flow_lm.transformer.layers."):
        return "layer_%02d" % int(name.split(".")[3])
    for key in ("flow_lm.flow_net", "flow_lm.out_eos", "flow_lm.input_linear", "flow_lm.speaker_proj_weight",
                "flow_lm.out_norm", "flow."):
        if name.startswith(key):
            return key.split(".", 1)[1].rstrip(".") if key != "flow." else "flow_objective"
    return "other_backbone"


def grad_report(named: dict[str, torch.Tensor]) -> dict[str, float]:
    """Gradient L2 norm per parameter group, over the parameters that received a gradient."""
    sq: dict[str, float] = {}
    for name, p in named.items():
        if p.grad is not None:
            g = group_of(name)
            sq[g] = sq.get(g, 0.0) + float(p.grad.detach().float().square().sum())
    return {g: math.sqrt(v) for g, v in sorted(sq.items())}


## File 2: upbn/acquire3.py (guided-relevant excerpts: resume lock, argparse, validation, call sites)
MODULES = {"flow_net": ("flow_net",), "input_linear": ("input_linear",), "out_norm": ("out_norm",), "out_eos": ("out_eos",),
           "speaker_proj": ("speaker_proj_weight",), "bos": ("bos_emb", "bos_before_voice")}
# arguments that define the experiment: a resume must carry the same values as the checkpoint it continues
ANCHOR_VEL_KEYS = ("anchor_vel_weight", "anchor_vel_null_prob")   # r8: absent from pre-r8 checkpoints, where both were off (0.0)
GUIDED_DEFAULTS = {"guided_eos_weight": 0.0, "guided_cfg": 2.0}   # D3 (2026-12-28): absent from older checkpoints, where the pass was off
RESUME_LOCKED = ("parent_weights", "donor_language", "init_language_from", "replay_languages", "exclude_donor_segments",
                 "max_donor_rows", "max_replay_rows", "max_dev_rows", "replay_stratified", "scope", "selective_layers", "selective_modules",
                 "freeze_modules", "steps", "batch_size", "donor_share", "contrast_batch", "twin_pairs", "twin_weight",
                 "twin_margin", "twin_frame_frac", "anchor_z_weight", "anchor_eos_weight", "anchor_vel_weight",
                 "anchor_vel_null_prob", "history_noise",
                 "flow_batch_multiplier", "text_dropout", "voice_dropout", "donor_voice_dropout", "lr_backbone",
                 "lr_encoder", "lr_min_ratio", "warmup", "weight_decay", "clip", "ema_decay", "eos_weight", "guided_eos_weight",
                 "guided_cfg", "eval_every",
                 "seed", "eval_seed", "max_seconds", "prompt_seconds", "allow_existing_language")
...
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eos-weight", type=float, default=0.1)
    p.add_argument("--guided-eos-weight", type=float, default=0.0,
                   help="D3 (2026-12-28): weight of BCE on the serving guided EOS logit out_eos(z_null + cfg*(z_cond-z_null)); "
                        "0 = off (bit-identical to the pre-D3 objective). The unconditional pass runs under RNG restore. The "
                        "controlled arm pairs this with --eos-weight 0, i.e. EOS supervision moves entirely onto the guided logit.")
    p.add_argument("--guided-cfg", type=float, default=2.0,
                   help="CFG scale of the guided-EOS combination; serving default is 2.0")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", default="250,500,1000")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--eval-seed", type=int, default=424242)
...
        if k in GUIDED_DEFAULTS:
            return GUIDED_DEFAULTS[k]
        return 0.0 if k in ANCHOR_VEL_KEYS else None
    return {k: (_stored(k), now[k]) for k in RESUME_LOCKED if _stored(k) != now[k]}


def fresh_encoder(cfg_json: dict, state: dict | None = None):
    """Encoder built on a private copy of the checkpoint's configuration. `add_language` appends to the language
    list of the configuration it was built from; without the copy the student's new language leaked into the
    parent checkpoint's configuration and the anchor teacher (stored without that language) could not be loaded
    (GPU smoke of 2026-12-10)."""
    return build_encoder(copy.deepcopy(cfg_json), state)


def main(argv=None) -> int:
...
    donor_idx, replay_idx = list(range(len(donor))), list(range(len(replay)))
    replay_by_lang: dict[str, list[int]] = {}
    for i, it in enumerate(replay):
        replay_by_lang.setdefault(str(it.get("language")), []).append(i)
    replay_langs_sorted = sorted(replay_by_lang)
    clip_stats.load(clip_state)
    # anchor rows are marked BY POSITION in the mixed main batch: rows[:n_donor] are donor rows and rows[n_donor:]
    # are replay rows (the batch is built donor-first below), so the replay tail is the anchor set for every
    # anchor term (z, EOS, velocity). There is no per-row flag in the manifests; a row is an anchor row iff it
    # was drawn from the replay pool into this position.
    anchor_rows = torch.arange(a.batch_size) >= n_donor          # the replay rows of the main batch
    vd_rows = None
    if contrast_vd != a.voice_dropout:
        vd_rows = torch.where(anchor_rows, torch.tensor(a.voice_dropout), torch.tensor(contrast_vd))
    anchor_calibration = None
    if use_anchor and step == 0 and not a.resume and replay:     # section 28: the step-0 calibration record (audit only; lambda is never tuned here)
        chunk = replay[:a.batch_size]                            # deterministic first replay rows: no sampler draw is consumed
        st, fr = O.rng_snapshot(device), T.flow_rng_state(model)
        with torch.no_grad():                                    # audit only: never pin an autograd graph for the whole run
            _cm_loss, cm = O.native_loss3(model, enc, T.collate(chunk, device), assemble=T.assemble, text_dropout=a.text_dropout,
                                          voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight,
                                          history_noise=a.history_noise, guided_weight=a.guided_eos_weight, guided_cfg=a.guided_cfg,
                                          anchor={**teacher, "rows": torch.ones(len(chunk), dtype=torch.bool)})
        del _cm_loss
        O.rng_restore(st); T.set_flow_rng_state(model, fr)       # the training (and flow) streams continue untouched
        anchor_calibration = {"step": 0, "anchor_z": cm.get("anchor_z"), "anchor_eos": cm.get("anchor_eos"),
                              "anchor_vel": cm.get("anchor_vel"), "anchor_vel_ratio": cm.get("anchor_vel_ratio"),
                              "anchor_vel_weighted_ratio": cm.get("anchor_vel_weighted_ratio"),
                              "anchor_vel_null": cm.get("anchor_vel_null"),
                              "eos": cm["eos"], "eos_guided": cm.get("eos_guided"), "anchor_eos_ratio": cm.get("anchor_eos_ratio"),
                              "anchor_eos_weighted_ratio": cm.get("anchor_eos_weighted_ratio"),
                              "anchor_eos_weight": a.anchor_eos_weight, "anchor_z_weight": a.anchor_z_weight,
                              "anchor_vel_weight": a.anchor_vel_weight, "anchor_vel_null_prob": a.anchor_vel_null_prob,
                              "eos_weight": a.eos_weight, "rows": "first replay rows, all anchored",
                              "note": "fork-identity sanity check only: at the fork the student equals the parent, "
                                      "so the anchor terms are ~0 by construction and this record cannot calibrate "
                                      "lambda. Lambda is set before the arm from the drifted-checkpoint measurement "
                                      "(section 28 addendum): lambda * anchor_eos_ratio (the recorded "
                                      "anchor_eos_weighted_ratio) ~0.1-0.3 at the B3@500 drift scale"}
        write_json(a.out / "anchor_calibration.json", anchor_calibration)   # separate file: train_telemetry.jsonl stays one schema per step

## File 3: tests/test_objective3.py (new guided tests)

# --- D3 guided-EOS supervision (2026-12-28) ---------------------------------------------

def _guided_call(model, enc, batch, **kw):
    return O.native_loss3(model, enc, batch, assemble=assemble, text_dropout=0.25, voice_dropout=0.25,
                          eos_weight=kw.pop("eos_weight", 0.1), **kw)


def test_guided_off_is_bit_identical_and_unreported():
    """guided_weight=0 must not add a term, a metric, or consume any RNG draw (the anchor-test pattern)."""
    model, enc, batch = world()
    torch.manual_seed(5)
    l0, m0 = _guided_call(model, enc, batch)
    d0 = torch.rand(3)
    torch.manual_seed(5)
    l1, m1 = _guided_call(model, enc, batch, guided_weight=0.0)
    assert abs(l0.item() - l1.item()) == 0.0 and torch.equal(d0, torch.rand(3))
    assert "eos_guided" not in m0 and "eos_guided" not in m1


def test_guided_pass_does_not_shift_the_stream_and_adds_its_term():
    model, enc, batch = world()
    torch.manual_seed(5)
    l0, m0 = _guided_call(model, enc, batch)
    d0 = torch.rand(3)
    torch.manual_seed(5)
    l1, m1 = _guided_call(model, enc, batch, guided_weight=0.3)
    assert torch.equal(d0, torch.rand(3)), "the unconditional pass consumed training-stream draws"
    assert "eos_guided" in m1 and m1["eos_guided"] >= 0.0
    assert abs(l1.item() - (l0.item() + 0.3 * m1["eos_guided"])) < 1e-6


def test_guided_cfg1_recovers_the_conditioned_eos_term():
    """At cfg=1, z_guided == z_cond exactly, so the guided term must equal the conditioned EOS term."""
    model, enc, batch = world()
    torch.manual_seed(5)
    _, m = _guided_call(model, enc, batch, guided_weight=1.0, guided_cfg=1.0)
    assert abs(m["eos_guided"] - m["eos"]) < 1e-6


def test_guided_gradient_reaches_head_and_backbone():
    model, enc, batch = world()
    loss, m = _guided_call(model, enc, batch, eos_weight=0.0, guided_weight=0.5)
    loss.backward()
    head = model.flow_lm.out_eos.weight.grad
    assert head is not None and float(head.norm()) > 0.0
    layer = model.flow_lm.transformer.layers[0].lin.weight.grad
    assert layer is not None and float(layer.norm()) > 0.0


def test_guided_invalid_parameters_raise():
    model, enc, batch = world()
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, guided_weight=-0.1)
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, guided_weight=0.5, guided_cfg=0.0)
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, guided_weight=0.5, guided_cfg=float("inf"))

## Measured factorial readout (FULL panel, 18 items)
cs__12521091286679173627__s11__cfg2__true frames=73 cross_g=72 cross_c=72 cross_n=72 at_stop guided=[-5.55, -5.06, 2.65] cond=[-4.92, -4.6, 1.93] null=[-4.3, -4.14, 1.22]
cs__2073502111743124627__s11__cfg2__true frames=22 cross_g=21 cross_c=None cross_n=None at_stop guided=[-10.31, -6.44, -0.77] cond=[-8.63, -5.45, -1.42] null=[-6.95, -4.45, -2.06]
cs__5010955154078024127__s11__cfg2__true frames=93 cross_g=92 cross_c=92 cross_n=88 at_stop guided=[-4.06, -3.04, -0.69] cond=[-3.92, -2.74, -0.75] null=[-3.79, -2.43, -0.81]
cs__common_voice_cs_21259226__s11__cfg2__true frames=49 cross_g=48 cross_c=48 cross_n=None at_stop guided=[-7.34, -5.23, 0.24] cond=[-7.69, -6.1, -0.55] null=[-8.04, -6.98, -1.34]
cs__common_voice_cs_23651974__s11__cfg2__true frames=60 cross_g=59 cross_c=58 cross_n=58 at_stop guided=[-9.4, -1.08, -0.32] cond=[-8.87, -0.48, -0.45] null=[-8.33, 0.12, -0.58]
cs__common_voice_cs_23962588__s11__cfg2__true frames=35 cross_g=34 cross_c=34 cross_n=34 at_stop guided=[-9.28, -6.29, 2.1] cond=[-8.04, -4.93, 1.46] null=[-6.79, -3.57, 0.83]
en__18190151322333920420__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop guided=[-6.93, -6.9, 5.73] cond=[-7.29, -7.26, 5.85] null=[-7.65, -7.62, 5.97]
hi__86861138351950207__s11__cfg2__true frames=84 cross_g=83 cross_c=83 cross_n=83 at_stop guided=[-2.57, -2.37, 6.06] cond=[-3.09, -2.91, 5.28] null=[-3.6, -3.44, 4.51]
sw__10465326598446755077__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop guided=[-5.38, -5.69, 2.6] cond=[-5.84, -6.09, 0.88] null=[-6.31, -6.49, -0.85]
sw__common_voice_sw_29924575__s11__cfg2__true frames=51 cross_g=50 cross_c=50 cross_n=None at_stop guided=[-5.41, -2.53, -0.74] cond=[-4.86, -2.54, -0.99] null=[-4.3, -2.54, -1.24]
xh__59976144483832243__s11__cfg2__true frames=133 cross_g=132 cross_c=132 cross_n=None at_stop guided=[-5.76, -6.34, 0.99] cond=[-6.19, -6.74, -0.26] null=[-6.62, -7.15, -1.51]
yo__14277085242229018677__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop guided=[-4.02, -4.16, 0.89] cond=[-4.54, -4.67, 0.89] null=[-5.06, -5.18, 0.88]
yo__2150408803603130300__s11__cfg2__true frames=343 cross_g=342 cross_c=342 cross_n=342 at_stop guided=[-4.97, -3.73, 2.92] cond=[-5.23, -4.1, 3.45] null=[-5.49, -4.47, 3.98]
yo__2275489952229408605__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop guided=[-4.67, -4.85, 3.12] cond=[-4.88, -5.05, 2.79] null=[-5.09, -5.24, 2.47]
yo__4875550219833413819__s11__cfg2__true frames=96 cross_g=95 cross_c=None cross_n=None at_stop guided=[-3.37, -2.6, -0.71] cond=[-3.77, -2.98, -1.11] null=[-4.17, -3.36, -1.51]
yo__510660473082141163__s11__cfg2__true frames=69 cross_g=68 cross_c=68 cross_n=68 at_stop guided=[-4.57, -4.3, 1.01] cond=[-4.43, -4.09, 0.54] null=[-4.29, -3.88, 0.06]
yo__5999506952057863736__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop guided=[-5.65, -5.26, 4.93] cond=[-5.55, -5.32, 4.23] null=[-5.45, -5.39, 3.54]
yo__6252776663411204497__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop guided=[-4.5, -4.5, 4.67] cond=[-4.85, -4.89, 4.21] null=[-5.2, -5.28, 3.76]

Confirm in your first line: END OF INPUT reached, and state how many files you received. Separate measured facts from hypotheses.

END OF INPUT
