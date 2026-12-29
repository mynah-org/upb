You are an independent reviewer for a trainer change. Read-only review: do not edit, execute, launch jobs, access credentials, or grant GO.
First line of your reply MUST confirm: the END OF INPUT marker and the number of FILE sections you received.
Classify findings as MEASURED (from the code text) vs HYPOTHESIS. End with a clear verdict (ACCEPT / ACCEPT WITH FIXES / REJECT) and the blocking items, if any.

Context: UPB universal phonetic backbone trainer. The change adds optional C2 progress heads: a linear head on the conditioned backbone state z predicting per-frame remaining-content fraction (masked MSE, sigmoid) and a linear head predicting acoustic completion (masked BCE). Pre-registration in SHOOTOUT_PREREG.md. Claims to verify in the actual code:
1. Both weights 0 => bit-identical objective (no graph attach, no RNG consumption, no metric keys).
2. Masking: only keep_text rows and masked-in frames supervise; padding and the terminal EOS slot excluded; unaligned rows contribute nothing and cannot silently renormalize.
3. Gradient flow: joint training (backbone receives head gradients) as pre-registered; heads excluded from EMA; heads NOT in model state dict (separate payload key) so serving loads are unaffected.
4. Resume contract: fail-closed on head/config mismatch both directions; optimizer group structure consistent.
5. Coverage gate: weights>0 with zero labeled pool rows refuses to start (no silent no-op head).
6. Any path where weights>0 silently does not train, double-counts, or misaligns labels to frames (collate slicing vs latent lengths).
7. Checkpoint compat: old checkpoints load; new checkpoints with progress_heads load in old code paths that read model/ema keys.

Files follow. END OF INPUT after the last file.

===== FILE: upbn/objective3.py =====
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
                 guided_weight=0.0, guided_cfg=2.0, progress_heads=None, progress_weight=0.0,
                 ending_weight=0.0):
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
    serving combines -- verified against the serving recording loop)
    runs on the same teacher-forced history, sliced to the rows whose
    conditioned branch kept both text and voice (dropped rows define
    no serving guided logit), under body_rng restore so both branches
    share backbone draws and the training stream is untouched. BCE is
    added on out_eos(z_guided) with z_guided = z_null + guided_cfg *
    (z_cond - z_null) -- the exact logit serving thresholds -- and the
    detached unconditional-branch BCE is reported as `eos_null`.
    Gradients flow through both branches and the head. guided_weight=0
    (default) is bit-identical to the pre-D3 objective.

    C2 progress supervision (2026-12-29, SHOOTOUT_PREREG): with
    progress_weight > 0 (resp. ending_weight > 0) a linear head on z
    predicts the per-frame remaining-content fraction (sigmoid + masked
    MSE against batch["progress_remaining"]) resp. acoustic completion
    (BCE against batch["acoustic_done"]); batches carry per-frame masks
    ("progress_mask" / "ending_mask") from the alignment label builder.
    Only rows whose text was kept supervise (a dropped-text row defines
    no linguistic progress), and only masked-in frames count. Both
    weights 0 (default) attach nothing and are bit-identical to the
    pre-C2 objective. Heads are trainer-side diagnostics: they are not
    part of the checkpointed model state dict (acquire3 saves them under
    their own payload key) and carry no serving stop authority here."""
    from functools import partial
    if not math.isfinite(guided_weight) or guided_weight < 0:
        raise ValueError(f"guided_weight must be finite and >= 0, got {guided_weight}")
    if not math.isfinite(guided_cfg) or guided_cfg <= 0:
        raise ValueError(f"guided_cfg must be finite and > 0, got {guided_cfg}")
    if not math.isfinite(eos_weight) or eos_weight < 0:
        raise ValueError(f"eos_weight must be finite and >= 0, got {eos_weight}")
    if not math.isfinite(progress_weight) or progress_weight < 0:
        raise ValueError(f"progress_weight must be finite and >= 0, got {progress_weight}")
    if not math.isfinite(ending_weight) or ending_weight < 0:
        raise ValueError(f"ending_weight must be finite and >= 0, got {ending_weight}")
    if progress_weight > 0 or ending_weight > 0:
        if not isinstance(progress_heads, dict):
            raise ValueError("progress/ending weights > 0 require progress_heads dict of linear heads")
        if progress_weight > 0 and ("progress" not in progress_heads or "progress_remaining" not in batch or "progress_mask" not in batch):
            raise ValueError("progress_weight > 0 requires progress_heads['progress'] and batch progress_remaining/progress_mask")
        if ending_weight > 0 and ("ending" not in progress_heads or "acoustic_done" not in batch or "ending_mask" not in batch):
            raise ValueError("ending_weight > 0 requires progress_heads['ending'] and batch acoustic_done/ending_mask")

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
    total = flow_loss
    if eos_weight > 0:                       # never attach 0.0 * eos_loss to the graph
        total = total + eos_weight * eos_loss
    guided_loss = None
    eos_null_value = None
    guided_rows = 0
    if guided_weight > 0:
        eligible = keep_text & keep_voice    # only fully conditioned rows define a serving guided logit
        guided_rows = int(eligible.sum())
        if guided_rows > 0:
            _gsnap = rng_snapshot(normalized.device)
            _idx_dev, _idx_cpu = eligible.to(normalized.device), eligible.cpu()
            _false = torch.zeros(guided_rows, dtype=torch.bool, device=keep_text.device)
            rng_restore(body_rng)            # the null pass shares the conditioned pass's backbone draws
            _nx, _nprefix = assemble(fl, history[_idx_dev], text_emb[_idx_dev], lens[_idx_cpu],
                                     voice[_idx_dev], vframes[_idx_cpu], _false, _false)
            _nz = _backbone_z(fl, _nx, _nprefix, T)
            rng_restore(_gsnap)
            guided_loss, _ = _eos_loss(fl, _nz + guided_cfg * (z[_idx_dev] - _nz), mask[_idx_dev])
            total = total + guided_weight * guided_loss
            with torch.no_grad():            # telemetry only: watch for null-branch drift (Neon review)
                eos_null_value = float(_eos_loss(fl, _nz, mask[_idx_dev])[0].detach())
    progress_loss = ending_loss = None
    progress_frames = ending_frames = 0
    if progress_weight > 0 or ending_weight > 0:
        keep_t = keep_text.to(mask.device)
        if progress_weight > 0:
            pm = batch["progress_mask"].to(mask.device) & mask & keep_t[:, None]
            progress_frames = int(pm.sum())
            if progress_frames > 0:
                pred = torch.sigmoid(progress_heads["progress"](z).squeeze(-1))
                tgt = batch["progress_remaining"].to(device=z.device, dtype=z.dtype)
                progress_loss = (((pred - tgt) ** 2) * pm).sum() / pm.sum()
                total = total + progress_weight * progress_loss
        if ending_weight > 0:
            em = batch["ending_mask"].to(mask.device) & mask & keep_t[:, None]
            ending_frames = int(em.sum())
            if ending_frames > 0:
                logits_e = progress_heads["ending"](z).squeeze(-1)
                tgt_e = batch["acoustic_done"].to(device=z.device, dtype=z.dtype)
                ending_loss = (F.binary_cross_entropy_with_logits(logits_e, tgt_e, reduction="none") * em).sum() / em.sum()
                total = total + ending_weight * ending_loss
    dim = target.shape[-1]
    out = {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
           **({"eos_guided": float(guided_loss.detach()), "eos_null": eos_null_value,
               "guided_rows": guided_rows} if guided_loss is not None else {}),
           **({"progress": float(progress_loss.detach()) if progress_loss is not None else None,
               "ending": float(ending_loss.detach()) if ending_loss is not None else None,
               "progress_frames": progress_frames, "ending_frames": ending_frames}
              if (progress_weight > 0 or ending_weight > 0) else {}),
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
        denom = eos_weight * float(eos_loss.detach()) + (guided_weight * float(guided_loss.detach())  # section 28: ratios to the total active EOS supervision (guided included, D3)
                                                            if guided_loss is not None else 0.0)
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

===== FILE: upbn/acquire3.py =====
#!/usr/bin/env python3
"""Incremental donor admission, recipe revision 3 (corrected trainer; `acquire.py` is the unchanged revision 2).

Same task, data handling, checkpoint schema and resume contract as `acquire.py`. Differences, all from the
verification of 2026-12-10 (`reviews/20261210_neon_training_review/VERIFICATION.md`):

  loss weight      the learned loss weight of the flow objective is replaced by the constant reference
                   (log-variance 0.0, see objective3.py): not optimised, not clipped, not averaged.
  telemetry        unweighted flow_diag / flow_distill / EOS / twin / anchor terms, gradient norm per parameter
                   group before clipping, and how often each clipped group was clipped.
  contrast pass    true and twin text share every random draw (encoder dropouts, voice dropout decision, noise,
                   flow time); the configured --voice-dropout applies to it; the margin uses the instantaneous
                   flow_diag error only (no gradient through the self-distillation term); optional restriction to
                   the frames the edit moves most (--twin-frame-frac).
  replay draws     no row is drawn for an objective that is switched off (the invariance term of revision 2 is
                   not part of this trainer).
  scope            --selective-modules / --freeze-modules name backbone modules besides transformer layers, so
                   the flow head, the input projection and the voice projection can be isolated.
  retention        optional function-space anchor of the replay rows to the frozen parent (--anchor-z-weight,
                   --anchor-eos-weight, --anchor-vel-weight); optional noise on the teacher-forced audio history
                   (--history-noise). Section 28 (ANCHOR-EOS): --anchor-eos-weight alone (z weight 0) matches the
                   child's EOS logits to the frozen parent's on replay rows, same dropout draws. r8:
                   --anchor-vel-weight matches the parent's instantaneous flow velocity on replay rows (same
                   interpolant point; exact at the fork), and --anchor-vel-null-prob additionally anchors the
                   velocity of a random subset of replay rows with the text dropped (the unconditional branch
                   cfg serving combines). The z/EOS anchors and the guided combination itself still have no
                   unconditional pass (only per-row text/voice dropout in the one conditioned pass, plus the
                   r8 null-velocity pass), so the serving-time guided combination is not anchored; this limit
                   is recorded in the run config.
  dev losses       evaluated with the fixed weight and reported per term, so they are comparable across runs.

Symmetric twins need no code: list both directions in --twin-pairs (q:k,k:q,...).
Every option that changes the objective is off by default; a revision-3 arm differs from its control in one flag.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import objective3 as O  # noqa: E402
from upbn import phonetics_v2 as v2  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402
from upbn import train as T  # noqa: E402
from upbn.acquire import parse_layers, twin_text  # noqa: E402
from upbn.encoder import build_encoder  # noqa: E402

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


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--parent-weights", choices=("raw", "ema"), default="ema")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--donor-manifest", type=Path, required=True)
    p.add_argument("--donor-dev-manifest", type=Path, required=True)
    p.add_argument("--donor-language", required=True)
    p.add_argument("--allow-existing-language", action="store_true",
                   help="continue from a parent that already has the donor language (consolidation stage); "
                        "without it such a parent is refused")
    p.add_argument("--init-language-from", default="")
    p.add_argument("--replay-manifest", type=Path, required=True)
    p.add_argument("--replay-dev-manifest", type=Path, required=True)
    p.add_argument("--replay-languages", default="en,it,hi,xh,yo,sw,cs")
    p.add_argument("--exclude-donor-segments", default="")
    p.add_argument("--atomic-add-donor-segments", action="store_true",
                   help="atomic encoder only: give every segment of the donor rows USED for training (after --exclude-donor-segments and the row cap) "
                        "its own vocabulary row, copied from <unk>; an excluded (held-out) segment stays <unk>")
    p.add_argument("--max-donor-rows", type=int, default=0)
    p.add_argument("--max-replay-rows", type=int, default=0)
    p.add_argument("--max-dev-rows", type=int, default=0, help="0 = the full dev sets (200 donor rows, all replay rows); "
                   "a small number only for preflights on the CPU")
    p.add_argument("--replay-stratified", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scope", choices=("encoder", "selective", "joint"), required=True)
    p.add_argument("--selective-layers", default="", help="transformer layers trained in the selective scope")
    p.add_argument("--selective-modules", default="out_eos",
                   help=f"backbone modules trained in the selective scope, from {sorted(MODULES)}")
    p.add_argument("--freeze-modules", default="", help=f"modules kept frozen in the joint scope, from {sorted(MODULES)}")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--donor-share", type=float, default=0.5)
    p.add_argument("--contrast-batch", type=int, default=4)
    p.add_argument("--twin-pairs", default="q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r")
    p.add_argument("--twin-weight", type=float, default=0.0)
    p.add_argument("--twin-margin", type=float, default=0.05)
    p.add_argument("--twin-frame-frac", type=float, default=0.0, help="0 = every frame; else the top share per row")
    p.add_argument("--twin-detach", action="store_true",
                   help="revision 6: the twin text's error is a constant of the hinge (it cannot be met by degrading the plain twin)")
    p.add_argument("--twin-keep-weight", type=float, default=0.0,
                   help="revision 6: weight of the local anchor of the twin text's conditioning vectors to the stage-start model")
    p.add_argument("--retain-pairs", default="",
                   help="revision 6: PLAIN:ACQUIRED pairs of capabilities acquired before this stage (z:zˤ,...); rows holding the plain "
                        "segment are read with it replaced and anchored to the stage-start model")
    p.add_argument("--retain-weight", type=float, default=0.0)
    p.add_argument("--retain-frame-frac", type=float, default=0.25)
    p.add_argument("--anchor-z-weight", type=float, default=0.0,
                   help="weight of the parent anchor on the conditioning vector z, replay rows (0 = off); section-28 runs leave it 0 unless stated")
    p.add_argument("--anchor-eos-weight", type=float, default=0.0,
                   help="section 28 ANCHOR-EOS: weight lambda of EOS-logit matching to the frozen parent on replay rows, same dropout draws (0 = off); "
                        "conditioned pass only -- no unconditional/CFG pass exists in training, so the serving guided combination is not anchored")
    p.add_argument("--anchor-vel-weight", type=float, default=0.0,
                   help="r8: weight of instantaneous-velocity matching to the frozen parent on replay rows, at the same interpolant point "
                        "for student and teacher (0 = off, bit-identical to the pre-r8 objective); applies to replay rows only, like the other anchors")
    p.add_argument("--anchor-vel-null-prob", type=float, default=0.0,
                   help="r8: share of anchor (replay) rows that additionally get a keep_text=False velocity pass against the frozen parent, "
                        "anchoring the unconditional branch cfg serving combines (0 = off; needs --anchor-vel-weight > 0; effective weight "
                        "scales with the drawn fraction, expected p x --anchor-vel-weight at any replay row count); EOS/z anchors stay conditioned-only")
    p.add_argument("--history-noise", type=float, default=0.0, help="std of noise on the teacher-forced history (normalised latents)")
    p.add_argument("--flow-batch-multiplier", type=int, default=1)
    p.add_argument("--text-dropout", type=float, default=0.2)
    p.add_argument("--voice-dropout", type=float, default=0.2)
    p.add_argument("--donor-voice-dropout", type=float, default=-1.0,
                   help="voice dropout of donor rows, in the main batch, in the contrast pass and in the retention pass; "
                        "negative = same as --voice-dropout (replay rows always use --voice-dropout)")
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--lr-encoder", type=float, default=2e-4)
    p.add_argument("--lr-min-ratio", type=float, default=1.0)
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
    p.add_argument("--progress-weight", type=float, default=0.0,
                   help="C2 (2026-12-29): weight of masked MSE on the remaining-content head over z (labels from the "
                        "alignment label builder, carried per pool row as progress_remaining); 0 = off (bit-identical).")
    p.add_argument("--ending-weight", type=float, default=0.0,
                   help="C2: weight of masked BCE on the acoustic-completion head over z (row field acoustic_done); 0 = off.")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", default="250,500,1000")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--stop-at", type=int, default=0)
    p.add_argument("--no-initial-save", action="store_true")
    p.add_argument("--recipe", default="acq3")
    return p.parse_args(argv)


def module_list(spec: str) -> list[str]:
    names = [x.strip() for x in spec.split(",") if x.strip()]
    bad = [n for n in names if n not in MODULES]
    if bad:
        raise SystemExit(f"unknown modules {bad}; known: {sorted(MODULES)}")
    return names


def module_params(fl, name: str) -> list[torch.nn.Parameter]:
    out: list[torch.nn.Parameter] = []
    for attr in MODULES[name]:
        obj = getattr(fl, attr, None)
        if obj is None:
            continue                                           # optional tensors (e.g. bos_before_voice) may be absent
        out += [obj] if isinstance(obj, torch.nn.Parameter) else list(obj.parameters())
    if not out:
        raise SystemExit(f"module {name!r} has no parameters in this model")
    return out


def set_scope(model, scope: str, layers: list[int], selective: list[str], frozen: list[str]) -> list[torch.nn.Parameter]:
    """Mark the trainable backbone parameters for a scope and return them. The loss-weight module of the flow
    objective must already be fixed (it then has no parameters and can never be selected)."""
    for p in model.parameters():
        p.requires_grad_(False)
    fl = model.flow_lm
    if scope == "joint":
        for p in model.parameters():
            p.requires_grad_(True)
        fl.conditioner.embed.weight.requires_grad_(False)       # bypassed by the encoder
        for name in frozen:
            for p in module_params(fl, name):
                p.requires_grad_(False)
    elif scope == "selective":
        for i in layers:
            for p in fl.transformer.layers[i].parameters():
                p.requires_grad_(True)
        for name in selective:
            for p in module_params(fl, name):
                p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


class ClipStats:
    """Share of steps on which a group's gradient norm exceeded the clip, since the last report."""

    def __init__(self, clip: float):
        self.clip, self.n, self.hit, self.peak = clip, {}, {}, {}

    def add(self, group: str, norm: float) -> None:
        self.n[group] = self.n.get(group, 0) + 1
        self.hit[group] = self.hit.get(group, 0) + (norm > self.clip)
        self.peak[group] = max(self.peak.get(group, 0.0), norm)

    def report(self) -> dict:
        out = {g: {"steps": self.n[g], "clipped_share": self.hit[g] / self.n[g], "max_norm": self.peak[g]} for g in self.n}
        self.n, self.hit, self.peak = {}, {}, {}
        return out

    def state(self) -> dict:
        return {"n": dict(self.n), "hit": dict(self.hit), "peak": dict(self.peak)}

    def load(self, state: dict | None) -> None:
        if state:
            self.n, self.hit, self.peak = dict(state["n"]), dict(state["hit"]), dict(state["peak"])


def write_json(path: Path, obj) -> None:
    """Atomic: a reader (peer sync, queue, a restart after a power cut) never sees a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def sync_dir(path: Path) -> None:
    """Make a rename durable: after a power cut the directory entry must be there, not only the file's blocks."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    """Records of a JSONL log and the lines that are not complete JSON. Only the LAST line may be torn (a power cut
    during an append); a malformed line anywhere else is corruption and stops the run."""
    lines = path.read_text().splitlines() if path.exists() else []
    recs, torn = [], []
    for i, line in enumerate(lines):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise SystemExit(f"{path}: line {i + 1} is not JSON and is not the last line")
            torn.append(line)
    return recs, torn


def truncate_log(path: Path, step: int) -> int:
    """Drop the records of a JSONL log beyond `step` (a run that died after its last checkpoint left them); the
    removed lines are kept next to the log. Returns the number of lines removed."""
    if not path.exists():
        return 0
    recs, torn = read_jsonl(path)                              # a torn last line (power cut during the append) goes aside too
    lines = path.read_text().splitlines()[:len(recs)]          # the original text of the complete records
    keep = [x for x, r in zip(lines, recs) if int(r.get("step", 0)) <= step]
    drop = [x for x, r in zip(lines, recs) if int(r.get("step", 0)) > step] + torn
    if drop:
        with path.with_name(f"{path.name}.after_step_{step:06d}").open("a") as f:
            f.write("\n".join(drop) + "\n")
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w") as f:
            f.write("".join(x + "\n" for x in keep))
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    return len(drop)


@torch.no_grad()
def eval_terms(model, enc, items, batch_size, device, seed, eos_weight=0.1) -> dict:
    """Dev terms with the fixed loss weight; no generator used by the training is advanced."""
    if not items:
        return {"rows": 0}
    state, flow_rng = O.rng_snapshot(device), T.flow_rng_state(model)
    torch.manual_seed(seed)
    model.eval(); enc.eval()
    keys = ("total", "flow", "eos", "flow_diag", "flow_distill")
    sums, n = dict.fromkeys(keys, 0.0), 0
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        _, m = O.native_loss3(model, enc, T.collate(chunk, device), assemble=T.assemble, fbm=4, eos_weight=eos_weight)
        for k in keys:
            sums[k] += m[k] * len(chunk)                       # eval mode: every term is computed; None would be a bug
        n += len(chunk)
    model.train(); enc.train()
    O.rng_restore(state)
    T.set_flow_rng_state(model, flow_rng)
    return {k: v / n for k, v in sums.items()} | {"rows": n}


def atomic_extension_problems(flag: bool, resume: bool, stored_config: dict | None, vocab_keys: set, donor_keys: list[str], excluded: set, base_key) -> list[str]:
    """Consistency of the atomic vocabulary extension (revision 5) for a run about to train. `vocab_keys`: the student's
    vocabulary after loading (and, on a fresh run, after extending). On a resume the checkpoint decides the vocabulary:
    the option must be given exactly when the run being continued extended it, every donor segment used now must have
    its row, no excluded segment may have one, and the recorded rows must be donor segments of this run."""
    stored = (stored_config or {}).get("atomic_segments_added")
    problems = []
    if resume and bool(stored) != bool(flag):
        problems.append("--atomic-add-donor-segments must be given exactly when the run being continued extended the vocabulary")
    if not flag:
        return problems
    missing = [k for k in donor_keys if k not in vocab_keys]
    if missing:
        problems.append(f"donor segments without a vocabulary row: {missing[:5]}")
    held = sorted(k for k in vocab_keys if base_key(k).replace("ː", "") in excluded)
    if held:
        problems.append(f"an excluded segment has a vocabulary row: {held[:5]}")
    if resume and stored and not set(stored) <= set(donor_keys):
        problems.append("the rows added by the run being continued are not donor segments of this command (other donor rows or exclusions)")
    return problems


CONTRAST_HISTORY = "noised_with_history_noise"       # revision 4: the margin pass sees the same kind of history as the main pass


def contrast_history_problem(stored_config: dict | None, a) -> str | None:
    """Revision 3 and revision 4 take the same options with another meaning when history noise and the margin pass are
    both on (clean history in the margin before, noised since). A run with both can only continue a checkpoint whose
    configuration says its margin pass was noised; anything else would change the objective in the middle of a run."""
    if a.history_noise > 0 and a.twin_weight > 0 and a.donor_share > 0 and (stored_config or {}).get("contrast_history") != CONTRAST_HISTORY:
        return ("--resume: the run being continued was written by a revision whose margin pass used the clean history; "
                "with --history-noise and the margin pass on, this revision would change the objective mid-run")
    return None


REVISION6 = ("twin_detach", "twin_keep_weight", "retain_pairs", "retain_weight")


def revision6_on(cfg) -> list[str]:
    """Names of the revision-6 terms that are switched on in a stored configuration or an argument namespace."""
    get = cfg.get if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
    return [k for k in REVISION6 if get(k) not in (None, False, 0, 0.0, "")]


def revision6_resume_problem(stored_config: dict | None, a) -> str | None:
    """Revision-6 terms are not part of the resume contract. Both directions are refused: asking for them on a
    resume, and resuming a checkpoint that was trained with them (it would silently continue as revision 5, with
    the repulsive gradient back and the anchors gone: independent review 2026-12-12)."""
    if revision6_on(a):
        return f"--resume with revision-6 terms {revision6_on(a)}: not part of the resume contract (run them in one piece)"
    if stored_config is not None and revision6_on(stored_config):
        return f"--resume: the checkpoint was trained with revision-6 terms {revision6_on(stored_config)}; it cannot be continued"
    return None


def parse_pairs(spec: str, what: str) -> dict:
    """FROM:TO pairs of one option; malformed, repeated or self-mapping entries are refused."""
    out: dict = {}
    for x in (y.strip() for y in spec.split(",")):
        if not x:
            continue
        parts = x.split(":")
        if len(parts) != 2 or not parts[0] or not parts[1] or parts[0] == parts[1] or parts[0] in out:
            raise SystemExit(f"{what}: malformed, repeated or self-mapping pair {x!r}")
        out[parts[0]] = parts[1]
    if not out:
        raise SystemExit(f"{what}: no pair given")
    return out


def locked_options(a) -> dict:
    """The experiment-defining options exactly as given on the command line (the stored `config` replaces some of
    them by derived values, e.g. the parsed twin pairs: comparing against those refused every resume, 2026-12-10)."""
    return {k: getattr(a, k) for k in RESUME_LOCKED}


def options_diff(stored: dict | None, a) -> dict:
    """{option: (stored, given)} for every locked option that differs; a checkpoint without the record cannot be
    validated and is reported as such."""
    if not stored:
        return {"options": ("not recorded in the checkpoint", "cannot validate the resume")}
    now = locked_options(a)
    # pre-r8 checkpoints have no r8 keys: they were off there, so a missing key reads as 0.0 (resume with the r8
    # velocity anchor on is still refused, as (0.0, given) differs)
    def _stored(k):
        if k in stored:
            return stored[k]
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
    a = parse(argv)
    device = torch.device(a.device)
    if a.history_noise < 0:
        raise SystemExit("--history-noise must be >= 0")
    if not math.isfinite(a.guided_eos_weight) or a.guided_eos_weight < 0:
        raise SystemExit("--guided-eos-weight must be finite and >= 0 (0 = off)")
    if not math.isfinite(a.guided_cfg) or a.guided_cfg <= 0:
        raise SystemExit("--guided-cfg must be finite and > 0")
    if not math.isfinite(a.progress_weight) or a.progress_weight < 0:
        raise SystemExit("--progress-weight must be finite and >= 0 (0 = off)")
    if not math.isfinite(a.ending_weight) or a.ending_weight < 0:
        raise SystemExit("--ending-weight must be finite and >= 0 (0 = off)")
    if not a.resume and a.out.exists() and any(a.out.iterdir()):
        # a finished run, or the partial output of a run that died: a fresh start there would append to its logs and
        # keep its checkpoints next to the new ones. Continue it with --resume or use a new directory.
        raise SystemExit(f"refusing to start a fresh run in a non-empty directory: {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    if Path(os.path.realpath(a.out)).is_relative_to(Path(os.path.realpath(a.parent.parent))):
        raise SystemExit("the output directory must not be inside the parent's run directory")
    selective, frozen = module_list(a.selective_modules), module_list(a.freeze_modules)
    if a.scope != "selective" and (a.selective_layers or a.selective_modules != "out_eos"):
        raise SystemExit("--selective-layers / --selective-modules need --scope selective")
    if a.scope != "joint" and frozen:
        raise SystemExit("--freeze-modules needs --scope joint")
    if not (math.isfinite(a.anchor_z_weight) and math.isfinite(a.anchor_eos_weight)
            and math.isfinite(a.anchor_vel_weight) and math.isfinite(a.anchor_vel_null_prob)) \
            or a.anchor_z_weight < 0 or a.anchor_eos_weight < 0 or a.anchor_vel_weight < 0:
        raise SystemExit("--anchor-z-weight, --anchor-eos-weight, --anchor-vel-weight and --anchor-vel-null-prob "
                         "must be finite, the weights >= 0 (0 = off)")
    if not 0.0 <= a.anchor_vel_null_prob <= 1.0:
        raise SystemExit("--anchor-vel-null-prob must be in [0, 1] (share of anchor rows anchored with the text dropped)")
    if a.anchor_vel_null_prob > 0 and a.anchor_vel_weight == 0:
        raise SystemExit("--anchor-vel-null-prob needs --anchor-vel-weight > 0 (it only adds an unconditional pass to the velocity anchor)")
    use_anchor = a.anchor_z_weight > 0 or a.anchor_eos_weight > 0 or a.anchor_vel_weight > 0
    if use_anchor and not 0.0 <= a.donor_share <= 1.0:
        raise SystemExit("--donor-share must be in [0, 1] when the anchor is on (anchor rows are the replay rows)")
    if use_anchor and int(round(a.batch_size * a.donor_share)) >= a.batch_size:
        raise SystemExit("the anchor acts on replay rows: --donor-share leaves none in the batch")
    if a.twin_keep_weight < 0 or a.retain_weight < 0:
        raise SystemExit("--twin-keep-weight and --retain-weight must be >= 0")
    if (a.retain_weight > 0) != bool(a.retain_pairs.strip()):
        raise SystemExit("--retain-weight and --retain-pairs go together")
    if (a.twin_detach or a.twin_keep_weight > 0) and not (a.twin_weight > 0 and a.donor_share > 0):
        raise SystemExit("--twin-detach / --twin-keep-weight act in the margin pass: it is off (--twin-weight, --donor-share)")
    if a.retain_weight > 0 and not a.donor_share > 0:
        raise SystemExit("--retain-weight acts on donor rows: --donor-share leaves none")
    if not 0.0 <= a.retain_frame_frac <= 1.0 or not 0.0 <= a.twin_frame_frac <= 1.0:
        raise SystemExit("--retain-frame-frac and --twin-frame-frac must be in [0, 1]")
    if a.retain_weight > 0:
        marked = set(parse_pairs(a.twin_pairs, "--twin-pairs")) if a.twin_pairs.strip() else set()
        wrong = sorted(set(parse_pairs(a.retain_pairs, "--retain-pairs")) & marked)
        if wrong:                                              # --twin-pairs is MARKED:PLAIN, --retain-pairs is PLAIN:ACQUIRED
            raise SystemExit(f"--retain-pairs is PLAIN:ACQUIRED; {wrong} are marked segments of --twin-pairs (direction reversed?)")
    if a.resume and revision6_on(a):
        raise SystemExit(revision6_resume_problem(None, a))
    use_teacher = use_anchor or a.twin_keep_weight > 0 or a.retain_weight > 0
    last_step = min(a.steps, a.stop_at) if a.stop_at else a.steps
    save_steps = {int(x) for x in a.save_every.split(",") if x.strip()} | {last_step}
    random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    sys.path.insert(0, str(T.CPE_ROOT / "bin")); sys.path.insert(0, str(T.CPE_ROOT))
    from train_cpe_distill import assign_independent_prompts, cache_audio_rows, read_manifest

    def weights_of(ck: dict, which: str) -> tuple[dict, dict]:
        model_state, cpe_state = dict(ck["model"]), dict(ck["cpe"])
        if which == "ema":
            if not ck.get("ema"):
                raise SystemExit("--parent-weights ema: the parent has no EMA")
            for k, t in ck["ema"].items():
                group, name = k.split(".", 1)
                tgt = model_state if group == "model" else cpe_state
                tgt[name] = t.detach().cpu().to(tgt[name].dtype)
        return model_state, cpe_state

    src = a.resume or a.parent
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if ck.get("schema") != T.CHECKPOINT_SCHEMA:
        raise SystemExit(f"{src} is not a {T.CHECKPOINT_SCHEMA} checkpoint")
    parent_sha = T.sha256(a.parent)
    if a.resume:
        was = ck.get("parent") or {}
        if was.get("sha256") != parent_sha or was.get("weights") != a.parent_weights:
            raise SystemExit(f"--resume: --parent / --parent-weights differ from the run being continued "
                             f"({was.get('path')}, {was.get('weights')})")
        r6 = revision6_resume_problem(ck["config"], a)
        if r6:
            raise SystemExit(r6)
        diff = options_diff(ck["config"].get("options"), a)
        if diff:
            raise SystemExit(f"--resume: options differ from the run being continued (stored, given): {diff}")
        if contrast_history_problem(ck["config"], a):
            raise SystemExit(contrast_history_problem(ck["config"], a))
        if int(ck["step"]) > last_step:
            raise SystemExit(f"--resume: the checkpoint is at step {ck['step']}, beyond the last step {last_step}")
    model, mimi = T.make_model(a.model_dir, a.pocket_root, a.batch_size, device)
    model_sha, tok_sha = T.sha256(a.model_dir / "model.safetensors"), T.sha256(a.model_dir / "tokenizer.json")
    if model_sha != ck["config"]["model_sha256"]:
        raise SystemExit("the base model is not the parent checkpoint's base model")
    model_state, cpe_state = weights_of(ck, "raw" if a.resume else a.parent_weights)
    model.load_state_dict(model_state, strict=True)
    flow_weight = O.fix_flow_weight(model)                      # after the load: stored values become inert buffers
    enc = fresh_encoder(ck["cpe_config"], cpe_state).to(device)
    seg_cfg = enc.cfg.segmenter

    donor_raw = [r for r in read_manifest(a.donor_manifest, 0, []) if str(r.get("language")) == a.donor_language]
    donor_dev_raw = [r for r in read_manifest(a.donor_dev_manifest, 0, []) if str(r.get("language")) == a.donor_language]
    excl = {v2.base_segment_key(v2.normalize_ipa(s.strip(), seg_cfg)) for s in a.exclude_donor_segments.split(",") if s.strip()}
    removed = 0
    if excl:
        keep_rows = [r for r in donor_raw if not any(v2.base_segment_key(t.text).replace("ː", "") in excl
                                                    for t in v2.segment_utterance(r["ipa"], seg_cfg))]
        removed, donor_raw = len(donor_raw) - len(keep_rows), keep_rows
    order_key = lambda r: hashlib.sha256(str(r["filename"]).encode()).hexdigest()  # noqa: E731
    if a.max_donor_rows:
        donor_raw = sorted(donor_raw, key=order_key)[:a.max_donor_rows]
    replay_langs = {x.strip() for x in a.replay_languages.split(",") if x.strip()}
    replay_raw = T.filtered(read_manifest(a.replay_manifest, 0, []), replay_langs)
    if a.max_replay_rows and a.replay_stratified:
        quota = a.max_replay_rows // max(len({str(r["language"]) for r in replay_raw}), 1)
        seen: dict[str, int] = {}
        kept = []
        for r in sorted(replay_raw, key=order_key):
            if seen.get(str(r["language"]), 0) < quota:
                seen[str(r["language"])] = seen.get(str(r["language"]), 0) + 1
                kept.append(r)
        replay_raw = kept
    elif a.max_replay_rows:
        replay_raw = sorted(replay_raw, key=order_key)[:a.max_replay_rows]
    replay_dev_raw = T.filtered(read_manifest(a.replay_dev_manifest, 0, []), replay_langs)
    if {str(r["speaker"]) for r in donor_raw} & {str(r["speaker"]) for r in donor_dev_raw}:
        raise RuntimeError("donor train / dev speaker overlap")
    dev_words = {w for r in donor_dev_raw for w in r["ipa"].split()}
    donor_raw, d1 = assign_independent_prompts(donor_raw, donor_raw, a.seed)
    donor_dev_raw, d2 = assign_independent_prompts(donor_dev_raw, donor_dev_raw, a.seed + 1)
    replay_raw, d3 = assign_independent_prompts(replay_raw, replay_raw, a.seed + 2)
    replay_dev_raw, d4 = assign_independent_prompts(replay_dev_raw, replay_dev_raw, a.seed + 3)
    for r in donor_raw + donor_dev_raw + replay_raw + replay_dev_raw:
        if os.path.realpath(str(r["prompt_audio"])) == os.path.realpath(str(r["audio"])):
            raise RuntimeError(f"prompt equals target recording: {r['filename']}")

    init = [x.strip() for x in a.init_language_from.split(",") if x.strip()]
    profile = v3.profile_from_rows(a.donor_language, [r["ipa"] for r in donor_raw])
    language_known = a.donor_language in enc.cfg.languages      # before anything is added
    if not a.resume:
        if language_known and not a.allow_existing_language:
            raise SystemExit(f"{a.donor_language} is already a language of the parent (--allow-existing-language to continue it)")
        if not language_known:
            enc.add_language(a.donor_language, init_from=init or None, profile=profile)
    # revision 5 (ledger OWN-28): the atomic control of the composition stage. Without it every new donor segment is the
    # one <unk> row and a seen segment cannot be told from a held-out one. Resume: the checkpoint's vocabulary already
    # holds the rows (nothing is added twice).
    atomic_added = None
    donor_keys = enc.atomic_keys_of([r["ipa"] for r in donor_raw]) if enc.arm == "atomic_fixed" else []
    if a.atomic_add_donor_segments:
        if enc.arm != "atomic_fixed":
            raise SystemExit("--atomic-add-donor-segments is for a parent with the atomic encoder")
        if a.donor_share <= 0:
            raise SystemExit("--atomic-add-donor-segments needs donor rows (a replay-only run would add rows that are never trained)")
        if a.resume:
            atomic_added = ck["config"].get("atomic_segments_added")
        else:
            atomic_added = enc.add_segments(donor_keys)
            if not atomic_added:
                raise SystemExit("--atomic-add-donor-segments: the parent's vocabulary already holds every donor segment; nothing to add")
    if enc.arm == "atomic_fixed":
        bad = atomic_extension_problems(a.atomic_add_donor_segments, bool(a.resume), ck["config"] if a.resume else None, set(enc.seg_to_id), donor_keys, excl, v2.base_segment_key)
        if bad:
            raise SystemExit("atomic vocabulary: " + "; ".join(bad))

    teacher = None
    if use_teacher:
        pck = ck if not a.resume else torch.load(a.parent, map_location="cpu", weights_only=False)
        t_model_state, t_cpe_state = weights_of(pck, a.parent_weights)
        t_model = copy.deepcopy(model)
        t_model.load_state_dict(t_model_state, strict=True)
        t_enc = fresh_encoder(pck["cpe_config"], t_cpe_state).to(device)
        if a.donor_language not in t_enc.cfg.languages:
            t_enc.add_language(a.donor_language, init_from=init or None, profile=profile)
        if a.atomic_add_donor_segments:                        # same ids as the student; rows = the parent's <unk>: the teacher's function is the parent's
            t_enc.add_segments([k for k in enc.cfg.atomic_vocab if k not in t_enc.seg_to_id])
        if list(t_enc.cfg.atomic_vocab) != list(enc.cfg.atomic_vocab):      # always: a teacher with other ids would be read with the student's
            raise SystemExit("anchor teacher and student disagree on the atomic vocabulary")
        if list(t_enc.cfg.languages) != list(enc.cfg.languages):
            raise SystemExit("anchor teacher and student disagree on the language list")
        for p in list(t_model.parameters()) + list(t_enc.parameters()):
            p.requires_grad_(False)
        assert not any(p.requires_grad for p in list(t_model.parameters()) + list(t_enc.parameters())), \
            "the anchor teacher must stay frozen (requires_grad False on model and encoder throughout)"
        # train mode (NOT eval) on purpose: frozen means requires_grad False plus the no_grad teacher passes in
        # native_loss3; train mode lets the teacher take the student's dropout draws (enc_rng/body_rng restores),
        # which is what makes the anchor exactly zero at the fork. eval() would disable teacher dropout and
        # silently break that identity.
        t_model.train(); t_enc.train()
        teacher = {"model": t_model, "enc": t_enc, "z_weight": a.anchor_z_weight, "eos_weight": a.anchor_eos_weight,
                   "vel_weight": a.anchor_vel_weight, "vel_null_prob": a.anchor_vel_null_prob}
        del pck

    from pocket_tts.data.audio_utils import convert_audio
    from functools import partial
    cache = partial(cache_audio_rows, mimi=mimi, tokenizer=model.flow_lm.conditioner.tokenizer, convert_audio=convert_audio,
                    device=device, max_s=a.max_seconds, prompt_s=a.prompt_seconds)
    donor, _ = cache(donor_raw)
    donor_dev, _ = cache(donor_dev_raw[:a.max_dev_rows or 200])
    replay, _ = cache(replay_raw)
    replay_dev, _ = cache(replay_dev_raw[:a.max_dev_rows] if a.max_dev_rows else replay_dev_raw)
    pairs = dict(x.split(":") for x in a.twin_pairs.split(",") if x.strip())
    feat = {"segments": 0, "unknown_symbol": 0, "atomic_unknown": 0, "atomic_fallback_base": 0, "unknown_language_rows": 0}

    def pack_of(ipa: str, lang: str | None) -> dict:
        pk = enc.featurize_texts([ipa], [lang], device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        for k in feat:
            feat[k] += pk["stats"][k]
        return {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}

    for it in donor + donor_dev + replay + replay_dev:
        it["pack"] = pack_of(it["ipa"], it.get("language"))
    contrast_rows = []
    for i, it in enumerate(donor):
        text, n = twin_text(it["ipa"], pairs, seg_cfg)
        if n:
            it["twin_pack"] = pack_of(text, it.get("language"))
            assert it["twin_pack"]["features"].shape[0] == it["pack"]["features"].shape[0], "twin changed the segment count"
            contrast_rows.append(i)
    retain_rows = []
    if a.retain_weight > 0:
        retain_pairs = parse_pairs(a.retain_pairs, "--retain-pairs")
        for i, it in enumerate(donor):
            text, n = twin_text(it["ipa"], retain_pairs, seg_cfg)
            if n:
                it["retain_pack"] = pack_of(text, it.get("language"))
                if it["retain_pack"]["features"].shape[0] != it["pack"]["features"].shape[0]:
                    raise ValueError("the retention edit changed the segment count")
                retain_rows.append(i)
        if len(retain_rows) < a.contrast_batch:
            raise RuntimeError("not enough donor rows carry the plain counterpart of a retained segment")
    use_contrast = a.twin_weight > 0 and a.donor_share > 0
    if use_contrast and len(contrast_rows) < a.contrast_batch:
        raise RuntimeError("not enough donor rows carry a target phone")

    for p in mimi.parameters():
        p.requires_grad_(False)
    layers_trained = parse_layers(a.selective_layers) if a.scope == "selective" else []
    backbone = set_scope(model, a.scope, layers_trained, selective, frozen)
    encoder_params = list(enc.parameters())
    groups = [{"params": encoder_params, "lr": a.lr_encoder, "weight_decay": 0.0, "name": "upb_encoder"}]
    if backbone:
        groups.insert(0, {"params": backbone, "lr": a.lr_backbone, "weight_decay": a.weight_decay, "name": "backbone"})
    # C2 progress heads (trainer-side diagnostics on z; excluded from EMA and from the
    # checkpointed model state dict — saved under their own payload key in save()).
    progress_heads = None
    if a.progress_weight > 0 or a.ending_weight > 0:
        for wname, key in (("progress", "progress_remaining"), ("ending", "acoustic_done")):
            w = a.progress_weight if key == "progress_remaining" else a.ending_weight
            if w > 0 and not any(it.get(key) is not None for it in donor + replay):
                raise SystemExit(f"C2 coverage gate: --{'progress' if key == 'progress_remaining' else 'ending'}-weight > 0 "
                                 f"but no donor/replay row carries {key} labels; refusing a silent no-op head")
        _zd = model.flow_lm.out_eos.in_features
        progress_heads = {}
        if a.progress_weight > 0:
            progress_heads["progress"] = nn.Linear(_zd, 1).to(device)
        if a.ending_weight > 0:
            progress_heads["ending"] = nn.Linear(_zd, 1).to(device)
        groups.append({"params": [p for h in progress_heads.values() for p in h.parameters()],
                       "lr": a.lr_backbone, "weight_decay": 0.0, "name": "progress_heads"})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    named = {f"model.{k}": p for k, p in model.named_parameters() if p.requires_grad}
    named.update({f"cpe.{k}": p for k, p in enc.named_parameters()})
    assert not any(".flow.w_s_t." in k for k in named), "the loss weight must not be trainable"
    ema = T.EMA(named, a.ema_decay) if a.ema_decay > 0 else None

    step = 0
    sampler = {"donor": [[], 0, 0], "replay": [[], 0, 0], "contrast": [[], 0, 0]}
    if a.resume:
        if progress_heads is not None and not ck.get("progress_heads"):
            raise SystemExit("resume: C2 weights > 0 but the checkpoint carries no progress_heads (config mismatch)")
        if progress_heads is None and ck.get("progress_heads"):
            raise SystemExit("resume: checkpoint carries progress_heads but C2 weights are 0 (config mismatch)")
        if progress_heads is not None:
            for _k, _h in progress_heads.items():
                _h.load_state_dict(ck["progress_heads"][_k], strict=True)
        opt.load_state_dict(ck["optimizer"])
        step, sampler = int(ck["step"]), ck["acq_sampler"]
        random.setstate(ck["rng_python"]); torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        T.set_flow_rng_state(model, ck.get("rng_flow"))
        if ema is not None and ck.get("ema"):
            ema.shadow = {k: t.to(device).float() for k, t in ck["ema"].items()}
    if a.resume:                                              # the run keeps the provenance of its fork
        parent = dict(ck["parent"])
        resumed_from = {"path": str(a.resume), "sha256": T.sha256(a.resume), "step": int(ck["step"])}
    else:
        parent = {"path": str(a.parent), "sha256": parent_sha, "step": int(ck["step"]), "weights": a.parent_weights,
                  "mode": "donor_admission_fork" if not language_known else "continuation_known_language",
                  "arm": ck["cpe_config"]["arm"]}
        resumed_from = None
    clip_state = ck.get("clip_stats") if a.resume else None
    parent_cfg = ck["config"]
    del ck

    n_donor = int(round(a.batch_size * a.donor_share))
    contrast_vd = a.voice_dropout if a.donor_voice_dropout < 0 else a.donor_voice_dropout
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    if a.resume:
        prev = json.loads((a.out / "config.json").read_text()) if (a.out / "config.json").exists() else {}
        config["resumes"] = list(prev.get("resumes", [])) + [resumed_from]
        removed_lines = {n: truncate_log(a.out / n, step) for n in ("train_telemetry.jsonl", "progress.jsonl")}
        config["resumes"][-1]["log_lines_beyond_checkpoint_set_aside"] = removed_lines
    config.update({
        "options": locked_options(a), "parent": parent, "model_sha256": model_sha, "tokenizer_sha256": tok_sha, "contract_revision": 2,
        "recipe_revision": O.RECIPE_REVISION, "contrast_history": CONTRAST_HISTORY, "flow_weight": flow_weight, "donor_voice_dropout_effective": contrast_vd,
        "feature_version": parent_cfg.get("feature_version"), "kind": "donor_admission",
        "sources": {f"upbn/{n}": T.sha256(HERE / n) for n in ("acquire3.py", "objective3.py", "acquire.py", "train.py",
                                                             "encoder.py", "schema_v3.py", "phonetics_v2.py")},
        **({"atomic_segments_added": atomic_added, "atomic_vocab_size": len(enc.cfg.atomic_vocab)} if atomic_added else {}),
        "donor_rows": len(donor), "donor_seconds": float(sum(float(r.get("duration") or 0) for r in donor)),
        "donor_speakers": len({str(r["speaker"]) for r in donor}), "donor_rows_removed_excluded": removed,
        "excluded_segments": sorted(excl), "contrast_rows": len(contrast_rows), "replay_rows": len(replay),
        "donor_dev_rows": len(donor_dev), "replay_dev_rows": len(replay_dev),
        "donor_dev_words_seen_in_train": sum(w in {x for r in donor_raw for x in r["ipa"].split()} for w in dev_words) / max(len(dev_words), 1),
        "dropped_prompt": [d1, d2, d3, d4], "donor_rows_per_step": n_donor, "replay_rows_per_step": a.batch_size - n_donor,
        "replay_rows_by_language": {lg: sum(str(r.get("language")) == lg for r in replay)
                                    for lg in sorted({str(r.get("language")) for r in replay})},
        "layers_trained": layers_trained, "modules_trained": selective if a.scope == "selective" else None,
        "modules_frozen": frozen, "trainable_backbone_parameters": sum(p.numel() for p in backbone),
        "trainable_by_group": {g: sum(p.numel() for k, p in named.items() if O.group_of(k) == g)
                               for g in sorted({O.group_of(k) for k in named})},
        "trainable_encoder_parameters": sum(p.numel() for p in encoder_params), "featurization": feat,
        "languages": list(enc.cfg.languages), "twin_pairs": pairs,
        **({"retain_pairs_parsed": retain_pairs, "retain_rows": len(retain_rows)} if a.retain_weight > 0 else {}),
        **({"anchor_eos_pass": "conditioned_pass_only",
            "anchor_cfg_limitation": "no unconditional/CFG pass exists in this trainer for the z/EOS anchors; the "
                                     "serving-time guided combination (cfg) itself is not anchored (section 28)"} if use_anchor else {}),
        **({"anchor_vel_pass": "instantaneous velocity matching to the frozen parent on replay rows at the same "
                               "interpolant point (r8)",
             **({"anchor_vel_null_pass": "keep_text=False velocity matching on a random subset of anchor rows "
                                         "(the unconditional branch cfg serving combines); z/EOS anchors remain "
                                         "conditioned-pass only"} if a.anchor_vel_null_prob > 0 else {})}
            if a.anchor_vel_weight > 0 else {}),
        "manifests_sha256": {str(p): T.sha256(p) for p in (a.donor_manifest, a.donor_dev_manifest, a.replay_manifest, a.replay_dev_manifest)},
    })
    write_json(a.out / "config.json", config)
    t0 = time.time()

    clip_stats = ClipStats(a.clip)

    def draw(name: str, pool: list[int], n: int) -> list[int]:
        st = sampler.setdefault(name, [[], 0, 0])
        out: list[int] = []
        while len(out) < n:
            if st[1] >= len(st[0]):
                st[0] = list(pool); random.shuffle(st[0]); st[1] = 0; st[2] += 1
            take = st[0][st[1]:st[1] + n - len(out)]
            st[1] += len(take)
            out.extend(take)
        return out

    def save(step_now: int) -> None:
        path = a.out / f"checkpoint_{step_now:06d}.pt"
        if path.exists():
            return
        payload = {"schema": T.CHECKPOINT_SCHEMA, "step": step_now, "model": model.state_dict(), "cpe": enc.state_dict(),
                   "cpe_config": enc.cfg.to_json(), "ema": ema.shadow if ema is not None else None,
                   "optimizer": opt.state_dict(), "acq_sampler": sampler, "sampler_order": [], "sampler_pos": 0,
                   "completed_passes": sampler["donor"][2], "rng_python": random.getstate(), "rng_cpu": torch.get_rng_state(),
                   "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                   "rng_flow": T.flow_rng_state(model), "config": config, "clip_stats": clip_stats.state(),
                   "parent": parent, "exposure_rows": step_now * a.batch_size}
        if progress_heads is not None:      # C2 heads live outside the model state dict (serving never sees them)
            payload["progress_heads"] = {k: h.state_dict() for k, h in progress_heads.items()}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_dir(path.parent)
        write_json(a.out / f"checkpoint_{step_now:06d}.json",
                   {"step": step_now, "full": str(path), "full_sha256": T.sha256(path), "parent": parent})

    def evaluate(step_now: int) -> dict:
        done = next((h for h in history if h["step"] == step_now), None)
        if done is not None:
            return done                                        # already in progress.jsonl (resume): never twice
        rec = {"step": step_now,
               "donor_dev": eval_terms(model, enc, donor_dev, a.batch_size, device, a.eval_seed, a.eos_weight),
               "replay_dev": eval_terms(model, enc, replay_dev, a.batch_size, device, a.eval_seed + 1, a.eos_weight)}
        with (a.out / "progress.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        history.append(rec)
        return rec

    history = []
    if a.resume and (a.out / "progress.jsonl").exists():      # the evaluations of the run so far
        history = read_jsonl(a.out / "progress.jsonl")[0]      # truncate_log has already set a torn line aside
    if step == 0 and not a.resume:
        evaluate(0)
        torch.manual_seed(a.seed + 1)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(a.seed + 1)
        if not a.no_initial_save:
            save(0)     # AFTER the seeding: the step-0 checkpoint must hold the generator state the first step starts
                        # from. Saved before it, a resume from step 0 drew other numbers than the straight run
                        # (second review 2026-12-10; the evaluation restores every generator it uses)
    elif step % a.eval_every == 0 or step == last_step:
        evaluate(step)                                         # a run that died between its checkpoint and its evaluation
    model.train(); enc.train()
    by_name = {g["name"]: g for g in opt.param_groups}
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
                              "eos": cm["eos"], "eos_guided": cm.get("eos_guided"), "eos_null": cm.get("eos_null"),
                              "guided_eos_weight": a.guided_eos_weight, "guided_cfg": a.guided_cfg,
                              "anchor_eos_ratio": cm.get("anchor_eos_ratio"),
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

    def draw_replay(n: int) -> list[int]:
        if not a.replay_stratified:
            return draw("replay", replay_idx, n)
        out: list[int] = []
        for li in draw("replay_languages", list(range(len(replay_langs_sorted))), n):
            out.extend(draw(f"replay:{replay_langs_sorted[li]}", replay_by_lang[replay_langs_sorted[li]], 1))
        return out

    while step < last_step:
        step += 1
        if "backbone" in by_name:
            by_name["backbone"]["lr"] = a.lr_backbone * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        if "progress_heads" in by_name:
            by_name["progress_heads"]["lr"] = a.lr_backbone * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        by_name["upb_encoder"]["lr"] = a.lr_encoder * T.lr_factor(step, a.steps, a.warmup, a.lr_min_ratio)
        opt.zero_grad(set_to_none=True)
        rows = [donor[i] for i in draw("donor", donor_idx, n_donor)] + [replay[i] for i in draw_replay(a.batch_size - n_donor)]
        loss, m = O.native_loss3(model, enc, T.collate(rows, device), assemble=T.assemble, text_dropout=a.text_dropout,
                                 voice_dropout=a.voice_dropout, fbm=a.flow_batch_multiplier, eos_weight=a.eos_weight,
                                 history_noise=a.history_noise, voice_dropout_rows=vd_rows,
                                 guided_weight=a.guided_eos_weight, guided_cfg=a.guided_cfg,
                                 progress_heads=progress_heads, progress_weight=a.progress_weight,
                                 ending_weight=a.ending_weight,
                                 anchor=({**teacher, "rows": anchor_rows} if use_anchor else None))
        rec = dict(m)
        r6_terms: dict = {}
        if use_contrast:
            crow = [donor[i] for i in draw("contrast", contrast_rows, a.contrast_batch)]
            cb = T.collate(crow, device)
            twin_pack = T.collate([{**it, "pack": it["twin_pack"]} for it in crow], device)["pack"]
            twin, cs = O.contrast_terms3(model, enc, cb, twin_pack, assemble=T.assemble, margin=a.twin_margin,
                                         voice_dropout=contrast_vd, frame_frac=a.twin_frame_frac, history_noise=a.history_noise,
                                         **({"detach_twin": a.twin_detach, "keep": teacher if a.twin_keep_weight > 0 else None, "terms": r6_terms}
                                            if (a.twin_detach or a.twin_keep_weight > 0) else {}))
            loss = loss + a.twin_weight * twin
            if a.twin_keep_weight > 0:
                loss = loss + a.twin_keep_weight * r6_terms.pop("keep")
            rec.update(cs)
        if a.retain_weight > 0:
            rrow = [donor[i] for i in draw("retain", retain_rows, a.contrast_batch)]
            rb = T.collate(rrow, device)
            edit_pack = T.collate([{**it, "pack": it["retain_pack"]} for it in rrow], device)["pack"]
            ret, rs = O.retain_terms(model, enc, rb, edit_pack, teacher, assemble=T.assemble, voice_dropout=contrast_vd,
                                     frame_frac=a.retain_frame_frac, history_noise=a.history_noise)
            loss = loss + a.retain_weight * ret
            rec.update(rs)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        logging = step % 50 == 0 or step <= 10                # by global step: a resume logs what a straight run logs
        by_group = O.grad_report(named) if logging else None      # before clipping
        gn_b = float(torch.nn.utils.clip_grad_norm_(backbone, a.clip)) if backbone else 0.0
        gn_e = float(torch.nn.utils.clip_grad_norm_(encoder_params, a.clip))
        gn_h = float(torch.nn.utils.clip_grad_norm_(
            [p for h in progress_heads.values() for p in h.parameters()], a.clip)) if progress_heads else 0.0
        if backbone:
            clip_stats.add("backbone", gn_b)
        clip_stats.add("upb_encoder", gn_e)
        opt.step()
        if ema is not None:
            ema.update(step)
        if logging:
            rec.update({"step": step, "loss": float(loss.detach()), "grad_norm_backbone": gn_b, "grad_norm_encoder": gn_e,
                        **({"grad_norm_progress_heads": gn_h} if progress_heads else {}),
                        "grad_norm_by_group": by_group, "clipping": clip_stats.report(),
                        "elapsed_s": time.time() - t0, "donor_passes": sampler["donor"][2],
                        **({"retain_passes": sampler["retain"][2]} if "retain" in sampler else {}),
                        "replay_passes": {k: v[2] for k, v in sampler.items() if k.startswith("replay")}})
            with (a.out / "train_telemetry.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if step in save_steps:
            save(step)
        if step % a.eval_every == 0 or step == last_step:
            evaluate(step)

    result = {"schema": "upb-native-acquisition-result/3", "status": "COMPLETE" if step == a.steps else "STOPPED",
              "steps": step, "scope": a.scope, "elapsed_s": time.time() - t0, "parent": parent, "history": history,
              "config": config, "last_checkpoint": str(a.out / f"checkpoint_{step:06d}.pt"),
              **({"anchor_eos_calibration": anchor_calibration} if anchor_calibration is not None else {})}
    write_json(a.out / "results.json", result)
    print(json.dumps({"status": result["status"], "scope": a.scope, "steps": step, "last": history[-1] if history else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

===== FILE: upbn/train.py (collate only) =====
def collate(items: list[dict], device: torch.device) -> dict:
    """Batch of cached rows: latents with one terminal EOS slot, voice prompt, pre-computed encoder inputs."""
    c = items[0]["latents"].shape[-1]
    t_max = max(int(x["latents"].shape[0]) for x in items) + 1
    v_max = max(int(x["voice"].shape[0]) for x in items)
    l_max = max(int(x["pack"]["features"].shape[0]) for x in items)
    b = len(items)
    lat = torch.zeros(b, t_max, c)
    mask = torch.zeros(b, t_max, dtype=torch.bool)
    voice = torch.zeros(b, v_max, c)
    feats = torch.zeros(b, l_max, items[0]["pack"]["features"].shape[-1])
    seg_ids = torch.zeros(b, l_max, dtype=torch.long)
    seg_mask = torch.zeros(b, l_max, dtype=torch.bool)
    prog = torch.zeros(b, t_max); prog_m = torch.zeros(b, t_max, dtype=torch.bool)
    done = torch.zeros(b, t_max); done_m = torch.zeros(b, t_max, dtype=torch.bool)
    for i, x in enumerate(items):
        n, m, k = int(x["latents"].shape[0]), int(x["voice"].shape[0]), int(x["pack"]["features"].shape[0])
        lat[i, :n], mask[i, :n], voice[i, :m] = x["latents"], True, x["voice"]
        feats[i, :k], seg_ids[i, :k], seg_mask[i, :k] = x["pack"]["features"], x["pack"]["seg_ids"], True
        # C2 progress labels (optional per row): sliced to the row's real latent
        # frames, so the terminal EOS slot and padding stay masked out. Rows
        # without labels keep an all-False mask (excluded, never repaired).
        for key, dst, dstm in (("progress_remaining", prog, prog_m), ("acoustic_done", done, done_m)):
            if x.get(key) is not None:
                arr = torch.as_tensor(x[key], dtype=torch.float32).reshape(-1)
                kk = min(int(arr.shape[0]), n)
                if kk > 0:
                    dst[i, :kk], dstm[i, :kk] = arr[:kk], True
    pack = {"features": feats.to(device), "seg_ids": seg_ids.to(device), "seg_mask": seg_mask.to(device),
            "lengths": torch.tensor([int(x["pack"]["features"].shape[0]) for x in items]),
            "lang_ids": torch.tensor([int(x["pack"]["lang_id"]) for x in items], device=device)}
    return {"latents": lat.to(device), "mask": mask.to(device), "voice": voice.to(device),
            "voice_frames": torch.tensor([int(x["voice"].shape[0]) for x in items]), "pack": pack,
            "progress_remaining": prog.to(device), "progress_mask": prog_m.to(device),
            "acoustic_done": done.to(device), "ending_mask": done_m.to(device)}

===== FILE: tests/test_objective3.py (C2 section) =====
# --- C2 progress supervision (2026-12-29; SHOOTOUT_PREREG) --------------------------------

def _labeled_world(labeled=(0, 1, 3)):
    """world() variant whose items carry C2 labels on the given row indices.

    progress_remaining: linear 1 -> 0 over the row's latent frames;
    acoustic_done: 0 everywhere except the last real frame. Rows not in
    `labeled` carry no label fields at all (unaligned-pool exclusion)."""
    model, enc, _ = world()
    items = []
    for i, r in enumerate(ROWS):
        pk = enc.featurize_texts([r["ipa"]], [r["language"]], device=torch.device("cpu"), unknown_language="error")
        n = int(pk["lengths"][0])
        it = {"latents": torch.randn(6 + i, C), "voice": torch.randn(3 + i, C),
              "pack": {"features": pk["features"][0, :n], "seg_ids": pk["seg_ids"][0, :n], "lang_id": int(pk["lang_ids"][0])}}
        if i in labeled:
            frames = 6 + i
            it["progress_remaining"] = torch.linspace(1.0, 0.0, frames).tolist()
            done = [0.0] * frames; done[-1] = 1.0
            it["acoustic_done"] = done
        items.append(it)
    return model, enc, collate(items, torch.device("cpu")), items


def _c2_heads():
    return {"progress": nn.Linear(D, 1), "ending": nn.Linear(D, 1)}


def _reseed(model, seed=5):
    """Deterministic call pair: global RNG plus the toy Flow's private skip generator
    (manual_seed alone does not reset the Flow instance generator)."""
    torch.manual_seed(seed)
    model.flow._skip_rng.manual_seed(0)


def test_c2_off_is_bit_identical_and_unreported():
    model, enc, batch, _ = _labeled_world()
    _reseed(model)
    l0, m0 = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0)
    d0 = torch.rand(3)
    heads = _c2_heads()
    _reseed(model)
    l1, m1 = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                          progress_heads=heads, progress_weight=0.0, ending_weight=0.0)
    assert abs(l0.item() - l1.item()) == 0.0 and torch.equal(d0, torch.rand(3))
    assert "progress" not in m0 and "progress" not in m1 and "ending_frames" not in m1


def test_c2_terms_add_exactly_and_count_only_labeled_frames():
    model, enc, batch, items = _labeled_world()
    _reseed(model)
    l0, _ = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0)
    heads = _c2_heads()
    _reseed(model)
    l1, m1 = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                          progress_heads=heads, progress_weight=0.7, ending_weight=0.3)
    assert m1["progress"] >= 0.0 and m1["ending"] >= 0.0
    exp_frames = sum(6 + i for i in (0, 1, 3))          # unaligned row 2 contributes nothing
    assert m1["progress_frames"] == exp_frames and m1["ending_frames"] == exp_frames
    assert abs(l1.item() - (l0.item() + 0.7 * m1["progress"] + 0.3 * m1["ending"])) < 1e-6


def test_c2_unaligned_batch_attaches_nothing():
    model, enc, batch, _ = _labeled_world(labeled=())
    _reseed(model)
    l0, _ = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0)
    heads = _c2_heads()
    _reseed(model)
    l1, m1 = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                          progress_heads=heads, progress_weight=1.0, ending_weight=1.0)
    assert abs(l1.item() - l0.item()) == 0.0
    assert m1["progress_frames"] == 0 and m1["progress"] is None and m1["ending"] is None
    l1.backward()
    assert heads["progress"].weight.grad is None and heads["ending"].weight.grad is None


def test_c2_gradients_flow_to_heads_and_backbone():
    model, enc, batch, _ = _labeled_world()
    heads = _c2_heads()
    loss, _ = _guided_call(model, enc, batch, text_dropout=0.0, voice_dropout=0.0,
                           progress_heads=heads, progress_weight=1.0, ending_weight=1.0)
    loss.backward()
    assert heads["progress"].weight.grad is not None and heads["progress"].weight.grad.abs().sum() > 0
    assert heads["ending"].weight.grad is not None and heads["ending"].weight.grad.abs().sum() > 0
    bb = model.flow_lm.transformer.layers[0].lin.weight
    assert bb.grad is not None and bb.grad.abs().sum() > 0


def test_c2_fail_closed_contracts():
    model, enc, batch, _ = _labeled_world()
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, progress_weight=0.5)                       # no heads at all
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, progress_weight=0.5, progress_heads={})    # missing head
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, progress_weight=-0.5, progress_heads=_c2_heads())
    with pytest.raises(ValueError):
        _guided_call(model, enc, batch, ending_weight=float("inf"), progress_heads=_c2_heads())
    bare = {k: v for k, v in batch.items() if k != "progress_remaining"}
    with pytest.raises(ValueError):
        _guided_call(model, enc, bare, progress_weight=0.5, progress_heads=_c2_heads())


def test_c2_collate_slices_labels_and_excludes_eos_slot():
    _, _, batch, items = _labeled_world()
    pm = batch["progress_mask"]
    for i, it in enumerate(items):
        n = int(it["latents"].shape[0])
        assert bool(pm[i, n]) is False                     # terminal EOS slot never supervised
        if i == 2:
            assert not bool(pm[i].any())                   # unaligned row: nothing supervised
        else:
            assert int(pm[i].sum()) == n

===== FILE: reviews/20261229_night/stage0/SHOOTOUT_PREREG.md =====
# C2 progress-head shootout — pre-registration (2026-12-29, CPU-first)

Status: DESIGN-ONLY. No training authorized by this document; the
implementation step needs independent review (Neon/Helium) of the
actual code before any run, per AGENTS.md rule 7.

## Question

Does an auxiliary monotonic-progress head on the conditioned backbone
state (`z_cond`, the tensor `objective3.native_loss3` already feeds to
`out_eos`) learn a usable representation of *what remains to be
spoken*, such that (a) it beats clock/duration baselines on held-out
free-running trajectories, and (b) joint training improves raw
terminal-silence metrics vs a matched plain continuation?

## Arms (matched: same parent, data order, seed, steps)

- Parent: D3A3000-EMA (checkpoint_003000). Data: D1-clean pools
  (trailing silence ≤0.25 s at encoded end, verified per row — the
  hygiene variable is held constant, not tested here).
- A0 plain: ordinary flow + EOS (eos_weight 0.1), 500 steps.
- A1 progress: A0 + progress-head losses (below), 500 steps.
- Controller OFF for mechanism endpoints; controller ON reported
  secondarily (served metrics) once the readout pipeline exists.

## Progress labels (Stage-0 CPU prerequisite, QA-gated)

Per training row, per latent frame t (12.5 fps): remaining-content
fraction = 1 − (IPA units acoustically consumed by t)/(total IPA
units), from forced alignment of the reference audio (STIT CTC
alignment, offline only). Frame-level phoneme localization is NOT
assumed: labels are syllable/word-hierarchy fractions interpolated
between word boundaries. QA gate before any training: alignment
coverage measured and reported per language in the pool receipt;
rows failing alignment (or with unmapped phones) are excluded from
the progress loss only (never from flow/EOS). Smoke on the torture
panel: 262/308 aligned under default rules (`LABEL_SMOKE_RECEIPT.md`)
— coverage is inventory-bound (xh clicks, pt nasals), so the gate is
coverage-reporting + exclusion, not a blanket ≥99% requirement.
Label builder implementation + its tests are part of the reviewed
implementation step; no label code exists yet — this is the owed
CPU work, not a detail to improvise during training.

## Heads and losses (implementation contract)

- Progress head: linear row(s) on `z_cond` (same shape class as
  `out_eos`), predicting remaining fraction per frame; loss =
  masked MSE on valid frames (mask excludes padding and rows failing
  alignment QA), weight `progress_weight` (default 1.0, frozen before
  runs — no tuning after seeing endpoints).
- Acoustic-ending head: linear row on `z_cond` predicting
  STIT-bounds-derived acoustic completion (frame ≥ speech_end);
  masked BCE. This is the factorized half that distinguishes
  "content done, acoustics still ringing" from silence-as-babble.
- Gradient contract: heads train jointly (backbone receives both
  losses; stop-gradient variants are a follow-up arm only if the
  joint form degrades flow metrics — pre-registered here to avoid
  post-hoc arm shopping).
- Serving: heads are read-only diagnostics in the shootout; no stop
  authority is wired to them in this experiment. Any future stop use
  needs its own falsifier (cursor-complete but CTC-missing tails).

## Endpoints and kill criteria (frozen)

Primary (permanent battery, 188 gens/arm, paired, controller OFF):
raw trail>2s rate and cap rate, A1 vs A0 with paired bootstrap CI.
Secondary: progress-head free-running AUC/MAE on held-out captures
vs two baselines (elapsed-time clock; duration-ratio prior).
Kill criteria (any): (i) progress MAE not better than the clock
baseline on held-out speakers; (ii) A1−A0 trail>2s CI includes 0 and
caps not improved; (iii) flow-loss degradation >2% relative at
matched steps (the head is eating the backbone). A kill ends the
progress-head line; M1 v2 (on-manifold) becomes the next mechanism —
no threshold tuning of the controller in between.

## Cost and prerequisites

GPU estimate: 2 arms × 500 steps + battery gens ≈ 0.5–1.0 GPU-h
(M0 pilot scale). Prerequisites in order: (1) alignment label
builder + QA receipt; (2) head/loss implementation in
`upbn/objective3.py` + `acquire3.py` flags, unit tests incl. masked
rows and label-QA exclusion; (3) independent review of (1)+(2);
(4) 6-step smoke ONE entry; (5) shootout entries via clone_guard.
Every arm then runs the permanent battery before any promotion talk.

===== FILE: reviews/20261229_night/stage0/LABEL_SMOKE_RECEIPT.md =====
# C2 progress-label builder smoke (2026-12-29)

Builder: `build_progress_labels.py` (this directory) + pure core
`upbn/progress_labels.py` (deployed to dgx1 staging, hash recorded in
the run log). Pipeline per row: STIT `phonetics.segment` per word →
`ctc_tail.map_phones` (unmapped phone ⇒ row rejected) →
`ctc_tail.viterbi_states` over the full mapped target (None ⇒
rejected) → token states mapped to phone indices via `owner[]` →
remaining-phone / remaining-word fractions per latent frame
(ratio 4 CTC frames per latent frame; incomplete or non-monotone
alignments rejected, never renormalized).

Smoke panel: torture references (308 rows, dgx1 CPU via cpu.sh).
Result: **262/308 aligned (85.1%)**, 46 rejected fail-closed.
Coverage by language: cs 23/23, en 30/30, hi 30/30, it 28/28,
rw 10/10, sw 21/21, yo 30/30, es 30/30, de 28/28, ar 19/32,
pt 7/16, xh 6/30. Rejections are dominated by inventory gaps
(xh clicks ʘ/ǀ/ǃ and ɡʙ-type units absent from the XLSR-espeak
vocab; pt nasal/weak vowels unmapped under default rules) —
expected recogniser limits, not builder defects. Median aligned
row: 80 latent frames.

Consequence for `SHOOTOUT_PREREG.md`: the ≥99%-aligned QA gate is
NOT met at panel level under default mapping rules. Amended
contract: the progress loss trains on the aligned subset only
(mask excludes unaligned rows from progress loss, never from
flow/EOS), coverage is reported per language in the pool receipt,
and equiv-rule additions for pt/xh are an explicit pre-training
decision — not silent mapping repairs. Languages without recogniser
coverage simply contribute no progress supervision in v1.

Status: builder end-to-end verified on real audio; label semantics
unit-tested (8 pure tests). Still owed before any training:
heads/loss implementation in the trainer, independent review of
builder+heads+tests, D1-clean pool build with coverage receipt.

===== END OF INPUT =====
