# Independent ARCHITECTURAL review: permanent EOS / bounded generation for UPB (Helium XHigh)

Read-only. Do not edit, run commands, or grant GO. Classify findings CONFIRMED / RISK / QUESTION with file evidence. End with a ranked recommendation. Confirm END OF INPUT + file count in line 1. Separate measured facts from hypotheses.

## Role
You are the independent ML systems reviewer. UPB's owner has rejected further incremental EOS tuning and demands a permanent bounded-generation architecture. Your job is to challenge our current direction (M1 on-manifold supervision as next step), propose termination-by-construction alternatives, and identify which historical negatives deserve reconsideration. The subagent investigating the pocket-tts-timestamped fork and upstream issue #66 is still running; judge Track B on the evidence in this bundle plus your own knowledge, flagging what the fork audit must confirm.

## Measured evidence (dgx1, 2026-12-28 night; all numbers executed)
PERMANENT BATTERY (preserve panel, 188 gens/arm, EMA, cfg=2, thr=-1.0 — battery_v2.json):
- D3A3000-EMA: cap 5.85% (11/188), trail p50 0.88s p90 6.08s, >2s 20.7%, >5s 11.2%.
- D3b@3000-R1-EMA: cap 4.79%, p50 0.84s p90 6.48s, >2s 20.7%.
- yo catastrophic on both (cap 33-42%, trail p50 ~6s); it clean (p50 0.20s). Caps are seed-lottery (9-12/94 discordant pairs).
FACTORIAL (18 items, branch logits during free-running generation, OUT_EOS on cond/null/guided z; guided=null+2(cond-null) verified):
- Every item ended; guided margin above -1.0 at stop <=2 logits in 8/18.
- cond never crosses -1.0 in 2/18; null never crosses in 5/18. guided>cond>null at stop in 15/18.
- 6/18 stop at exactly frame 124 (unexplained cluster).
M0 PILOT (500-step matched continuations of D3A3000, battery paired n=188; finding S74-24):
- C0 (eos_weight .1), C2 (.2 plain), D3 (guided BCE .1 @cfg2, eos_weight 0).
- trail>2s: D3-C0 +2.13pp CI[0.00,+4.79]; D3-C2 +1.06pp CI includes 0. Caps C0 10 / C2 13 / D3 14.
- eos_null telemetry flat (no null drift); dev EOS BCE ~0.005 all arms (parent converged; tiny dose movement).
- ASR probe: no calibrated cells on preserve panel (guardrail UNMEASURED).
FIXED-Tv (16 items): permuting voice-prefix frame order at fixed multiset compresses duration monotonically (shuffle 0.746x, reverse 0.851x, swap2 0.950x median). Content completeness of shortened outputs NOT ASR-verified.
E-B prompt-tail trim (end_on_pause style): valid negative (paired median diff 0.0s).
S0: attention capture parity gates (i)(ii) PASS on outputs; in-situ SDPA fidelity gate (iii) still OWED -> attention cursor readouts PROVISIONAL.

## Questions
Q1 ARCHITECTURE: rank these as the path to bounded, reliable termination under cheap-inference constraints (CPU/GPU streaming, KV cache, no external ASR at serve time): (A) zero-training inference controller (state machine over existing signals: branch EOS logits, latent acoustic activity, buffering); (B) native timestamps / monotonic attention cursor; (C) explicit temporal event architecture (START/DUR/END/GAP heads, duration predictor); (D) M1 on-manifold free-running supervision; (E) combinations. For the winner, give the smallest falsifying experiment and the exact signals available causally at 12.5 latent fps. Challenge any assumption that M1 is necessary or sufficient.
Q2 CONTRACT: critique the proposed controller contract: states STARTING/SPEAKING/INTERNAL_PAUSE/CONTENT_COMPLETE/FINALIZING/RECOVERY/FINISHED/FAILED; invariants: no unbounded generation; never success on silence/elapsed time alone; last-token-attended != pronounced; protect quiet codas and internal pauses; termination reason + completeness status always emitted. What is missing or wrong? Where does bounded retry/suffix recovery help vs harm?
Q3 HISTORICAL NEGATIVES: from the audit excerpts, which load-bearing negatives are INVALID-IMPLEMENTATION / INVALID-MEASUREMENT / INCONCLUSIVE due to defects (replay filtering, Viterbi misread, bundle mismatch, measurer failure, TF/FR mismatch) and merit CPU recomputation before architecture freeze? Name the top 3 with exact recomputation.
Q4 RELEASE OBJECTIVES: zero observed caps, zero served successes with trail>2s, trail p95 <~0.8s on the release battery, no material premature/omission/repetition increase. Are these well-posed? Sample sizes needed for the zero-failure claims (rule-of-three bounds)? What would you change?
Q5 TRAINING-TIME PREVENTION: how should successive phonetic acquisitions preserve stopping (target-end truth, replay of endings, functional retention)? Which single mechanism most plausibly survives acquisitions, and how do we test survival on two acquisition transitions?

## File 1: upbn/objective3.py (full trainer objective incl. D3 guided term)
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
    serving combines -- verified against the serving recording loop)
    runs on the same teacher-forced history, sliced to the rows whose
    conditioned branch kept both text and voice (dropped rows define
    no serving guided logit), under body_rng restore so both branches
    share backbone draws and the training stream is untouched. BCE is
    added on out_eos(z_guided) with z_guided = z_null + guided_cfg *
    (z_cond - z_null) -- the exact logit serving thresholds -- and the
    detached unconditional-branch BCE is reported as `eos_null`.
    Gradients flow through both branches and the head. guided_weight=0
    (default) is bit-identical to the pre-D3 objective."""
    from functools import partial
    if not math.isfinite(guided_weight) or guided_weight < 0:
        raise ValueError(f"guided_weight must be finite and >= 0, got {guided_weight}")
    if not math.isfinite(guided_cfg) or guided_cfg <= 0:
        raise ValueError(f"guided_cfg must be finite and > 0, got {guided_cfg}")
    if not math.isfinite(eos_weight) or eos_weight < 0:
        raise ValueError(f"eos_weight must be finite and >= 0, got {eos_weight}")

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
    dim = target.shape[-1]
    out = {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
           **({"eos_guided": float(guided_loss.detach()), "eos_null": eos_null_value,
               "guided_rows": guided_rows} if guided_loss is not None else {}),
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


## File 2: serving-equivalent recording loop (factorial_branch_gen.py generate(), parity-checked vs serving bridge)
    def generate(flow_lm, cpe, ipa, voice_latents, *, language, mimi, cfg, temp, eos_threshold, eos_countdown,
                 max_frames, seed, n_steps=1):
        import numpy as np
        import torch
        import torch.nn.functional as Fn
        from pocket_tts.models import flow_lm as F
        from pocket_tts.modules.stateful_module import increment_steps, init_states

        decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode, "drifting": F.drifting_decode,
                  "pointwise": F.pointwise_decode}[flow_lm.flow_type]
        dev, dtype = flow_lm.bos_emb.device, flow_lm.bos_emb.dtype
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        zs, attn = [], []
        zcs, zns, eos_cs, eos_ns = [], [], [], []  # branch-z fork records
        name = index.get((CAPTURE["prompt"], ipa))
        spec, sources, scales = PLAN["conditions"].get(str(int(seed))), None, None
        if spec is not None:
            w = (PLAN["baseline"].get(name) or {}).get(str(spec.get("anchor_stream", spec["base"])))
            c = (PLAN.get("content", {}).get(name) or {}).get(str(spec["base"]))
            sources = noise_sources(spec, w, max_frames)
            scales = noise_scales(spec, w, c, max_frames)
            if sources is None or scales is None:    # an anchored condition on an item without that anchor
                sources = [(int(spec["base"]), t) for t in range(max_frames)]
                scales = [1.0] * max_frames
                spec = {**spec, "unanchored": True}

            def table(stream):
                # the stream exactly as the unmodified loop draws it: one draw of one frame per step after seeding
                if stream not in PLAN["tables"]:
                    torch.manual_seed(int(stream))
                    if dev.type == "cuda":
                        torch.cuda.manual_seed_all(int(stream))
                    PLAN["tables"][stream] = [torch.randn(1, flow_lm.ldim, device=dev, dtype=torch.float32)
                                              for _ in range(max_frames + 64)]
                return PLAN["tables"][stream]
            for stream in {s for s, _ in sources}:
                table(stream)
        with torch.no_grad():
            emb, lens = cpe.encode_texts([ipa], languages=[language])
            n_seg = int(lens[0])
            t_emb = emb[0, :n_seg].to(dev, dtype)
            v_emb = Fn.linear(voice_latents[None].to(dev, flow_lm.speaker_proj_weight.dtype), flow_lm.speaker_proj_weight)[0]
            n_b, n_v = int(flow_lm.bos_before_voice[0].shape[0]), int(v_emb.shape[0])
            row_cond = torch.cat([flow_lm.bos_before_voice[0], v_emb, t_emb], dim=0)
            use_cfg = cfg != 1.0
            rows = [row_cond, flow_lm.bos_before_voice[0]] if use_cfg else [row_cond]
            width = max(r.shape[0] for r in rows)
            pads = [width - r.shape[0] for r in rows]
            R = len(rows)
            prefix = torch.zeros(R, width, row_cond.shape[-1], device=dev, dtype=dtype)
            for b, r in enumerate(rows):
                prefix[b, width - r.shape[0]:] = r
            state = init_states(flow_lm, R, width + max_frames + 2)
            pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
            for s in state.values():
                if isinstance(s, dict) and "pad" in s:
                    s["pad"].copy_(pad_t)
            x_lat = flow_lm.bos_emb.view(1, 1, -1).expand(R, 1, -1)
            first, countdown, kept, ended, trace = True, -1, [], False, []
            for _ in range(max_frames):
                inp = flow_lm.input_linear(x_lat)
                if first:
                    inp = torch.cat([prefix, inp], dim=1)
                    first = False
                CAPTURE["on"] = []
                out = flow_lm.out_norm(flow_lm.transformer(inp, state))
                layers, CAPTURE["on"] = CAPTURE["on"], None
                if flow_lm.z_proj is not None:
                    out = flow_lm.z_proj(out)
                increment_steps(flow_lm, state, increment=inp.shape[1])
                z_all = out[:, -1].float()
                z = (z_all[1:2] + cfg * (z_all[0:1] - z_all[1:2])) if use_cfg else z_all[0:1]
                if sources is None:
                    noise = (temp ** 0.5) * torch.randn(1, flow_lm.ldim, device=dev, dtype=z.dtype)
                else:
                    st_, ix_ = sources[len(trace)]
                    noise = (temp ** 0.5) * scales[len(trace)] * PLAN["tables"][st_][ix_].to(z.dtype)
                latent = decode(partial(flow_lm.flow_net, z), noise, n_steps)
                eos_val = float(flow_lm.out_eos(z).squeeze().item())
                trace.append(eos_val)
                zs.append(z[0].detach().cpu())
                if use_cfg:
                    zcs.append(z_all[0].detach().cpu())
                    zns.append(z_all[1].detach().cpu())
                    eos_cs.append(float(flow_lm.out_eos(z_all[0:1]).squeeze().item()))
                    eos_ns.append(float(flow_lm.out_eos(z_all[1:2]).squeeze().item()))
                attn.append([region_masses(w.tolist(), n_b, n_v, n_seg) for w in layers])
                if eos_val > eos_threshold and countdown < 0:
                    countdown = int(eos_countdown)
                if countdown > 0:
                    countdown -= 1
                if countdown == 0:
                    ended = True
                    break
                kept.append(latent[0].detach().cpu())
                x_lat = latent[:, None, :].to(dtype).expand(R, 1, -1).contiguous()
            if kept:
                lat_norm = torch.stack(kept, dim=0)
                lat_raw = lat_norm * flow_lm.emb_std.detach().cpu() + flow_lm.emb_mean.detach().cpu()
                ratio = int(round(mimi.encoder_frame_rate / mimi.frame_rate))
                mstate = init_states(mimi, 1, (lat_raw.shape[0] + 2) * ratio)
                audio = mimi.decode_from_latent(lat_raw[None].to(dev, dtype), mstate)
                wav = audio[0, 0].detach().float().cpu().numpy().copy()
            else:
                lat_norm = torch.zeros(0, flow_lm.ldim)
                lat_raw = torch.zeros(0, flow_lm.ldim)
                wav = np.zeros(0, dtype=np.float32)
        if name is not None and max_frames > 60:      # the parity probe (60 frames) is not a design cell
            key = f"{name}__s{int(seed)}__cfg{cfg:g}__{'true' if language else 'null'}"
            widths = {len(a) for a in attn}
            np.savez_compressed(
                diag_dir / (key + ".npz"), eos=np.asarray(trace, dtype="float32"),
                lat=lat_norm.float().numpy().astype("float16"),
                z=torch.stack(zs).float().numpy().astype("float16"),
                z_cond=(torch.stack(zcs).float().numpy().astype("float16")
                        if zcs else np.zeros(0)),
                z_null=(torch.stack(zns).float().numpy().astype("float16")
                        if zns else np.zeros(0)),
                eos_cond=np.asarray(eos_cs, dtype="float32"),
                eos_null=np.asarray(eos_ns, dtype="float32"),
                attn=(np.asarray(attn, dtype="float16") if len(widths) == 1 and 0 not in widths else np.zeros(0)),
                layout=np.asarray([n_b, n_v, n_seg], dtype="int32"), ended=np.asarray(ended),
                unanchored=np.asarray(bool(spec and spec.get("unanchored"))))
        return {"latents_raw": lat_raw, "waveform": wav, "frames": int(lat_raw.shape[0]), "hit_max_frames": not ended,
                "segment_length": n_seg, "eos_trace": [round(x, 3) for x in trace]}
    return generate



## File 3: upbn/acquire3.py excerpts (resume lock, guided args)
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
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)

## File 4: historical negatives audit — verdict + table
## 0. Verdict in one paragraph

The frozen-state serving-monitor route is genuinely closed in its preregistered
forms (G1 margin 0.0, G2b 0.639, probe-M1 I-a AUC 0.29–0.52, E6 linear-z null,
top-head ablation shift 0) — these are valid negatives of tested *forms*, and
jointly they close *frozen readouts on D3A3000-class checkpoints*, never
backbone-adapted induction (Level II), which has never been run. The TF mechanism
reading (content-plan × acoustic-end, pure timer and pure progress×silence both
rejected) is valid within the TF regime only; its DELETE probe family and the
Part-A free-run trigger built on the §69 measurer are measurement-invalid.
The premature-truncation premise is dead family-wide on PT+AR (suppression
oracles 0/18 + 0/30); every "stop later" intervention aimed at it is moot.
Three historical items earn reruns — all CPU-first premise repairs that must
precede the planned S0/M0/M1/M2 GPU spend (§5). Everything else that looks like
a candidate rerun was either executed and validly falsified, never executed for
a recorded reason that still holds, or already superseded by a supported form.

## 1. How to read the classifications

- **VALID NEGATIVE** — the tested form was executed correctly, gates were
  pre-registered or measurement is decisive, and the form is dead. Subtype in
  the JSON (`scope`): `falsified_form` vs `falsified_family`.
- **VALID WITH LIMITED SCOPE** — a real measurement (positive or negative) whose
  licence stops at the tested checkpoint / panel / regime / recipe.
- **INCONCLUSIVE** — the locked rule fired no branch (intervals contain the
  null, underpowered cell, or calibration gate failed first). Not evidence of
  absence.
- **INVALID IMPLEMENTATION** — the run did not do what its label claims
  (wrong replay, wrong checkpoint, silent substitution, refused design
  executed differently). Recovered artifacts, where they exist, are noted.
- **INVALID MEASUREMENT** — the instrument or its interpretation was defective
  (Viterbi state encoding, duration bands as content rates, uncalibrated
  recogniser, replay-as-serving-selector). The underlying quantity is unknown,
  not negative.
- **NOT ACTUALLY EXECUTED** — design-only, gated off, refused as written, or
  absent from the record. An untested form is not a falsified form.
- **REPLICATION WARRANTED** — exactly three items (§5), each with a concrete
  defect or new evidence, a redesigned causal test, and a reason to precede
  the planned §13.43 GPU order.

Every row carries receipt citations. A row whose decisive receipt could not be
read in this checkout is marked UNVERIFIED-in-part in §6 (numbers then rest on
`FINDINGS.md`/`STATE.md` transcription, which is itself cited).

## 2. Defect-class accounting (where each known class bites)

| Defect class | Instances in this audit | Disposition |
|---|---|---|
| Replay-language filtering / stale launcher | SEQ46-01 (DE slice silently excluded, §37 verdict invalid), SEQ46-02 (dgx2 hard-coded r9pool7s; SEQDIST-S23/SEQZ1 misattributed), S74-01 (TAMIL1 zero-AR pool, research-only) | NEG-37 INVALID IMPLEMENTATION. Matched PV-only comparisons survive with reduced scope; §37 "capability replay falsified" must never be cited. |
| Viterbi-state misinterpretation (S69-04) | §69/69b/69c span contrasts + Part-A final-phone test (`s == 2*j+1` vs phone-index path; 1816/3621 empty spans by construction) | NEG-16/NEG-15 INVALID MEASUREMENT. Reasons superseded; §68 untouched; D1 fix-only rerun already repaired the sweep (AUC 0.53–0.58 → 0.93–0.96, empty spans 1816 → 0). |
| Wrong checkpoint / encoder-bundle mismatch | S62-04 (endpoint GENs ran ckpt2000 on 3000-step trains; byte-identical duplication), S74-06 D1/D2 clone defects (silent substitution measured parent; env-vs-positional bundle rev conflict) | NEG-44 INVALID IMPLEMENTATION (first-pass). Corrected @3000 / R2 / R4 reruns PASS with contract checks; `clone_guard.py` now guards pre-queue (PATCHED, worker redeploy owed — guard absence does not retroactively validate first passes). |
| Silent clone substitution failures | Same S74-06 D1 class; S61-01 `--save-every` scalar-vs-list (missing curve checkpoints, endpoints unaffected) | NEG-44. No EOS verdict rested on a substituted artifact after recovery; any citation of first-pass Gate-1 numbers is invalid. |
| Evaluation wrapper / manifest inconsistencies | S61-02 (`result.json` vs `results.json` queue labels), S74-06 interp wrapper INCONCLUSIVE on complete artifacts, S64-01 TF arming assumptions (all fail-closed pre-science), S62-01/02/03 queue/launcher incidents | NEG-44 sub-notes. Labels invalid, artifacts valid; harvests were read from output files. No EOS negative below rests on a wrapper label alone. |
| Confounded controls | FREEZE_TRUNC collinearity (S69-02 corrigendum), D4 nominal-step alignment, probe-M1 warp-MAE clock collinearity (correctly unused), variant-(a) deranged cells expected-null, AR presence+anchor joint change, T3 donor-seconds, ST2 worker confound in design | Handled per row (§3). The FREEZE_TRUNC overclaim was withdrawn and replaced by discriminating cells (§71b); D4 confound resolved by content-aligned curves; remaining confounds bound scope, they do not flip verdicts. |
| Invalid instrument calibration | PT pt-BR head on pt-PT battery (VAL PER 0.367 > 0.30 gate; DROP_LAST1 FC 0.827), ST1 Step-A estimate (rejects ~half of complete Kabyle), `internal_del` near chance, `p_complete` conjunctive legs, duration-ratio bands | NEG-07 (refused for this reason), NEG-26/27, NEG-45. Lock failures are valid negatives *for those instruments*; the underlying model quantities (PT finals, internal omissions) remain INCONCLUSIVE. |
| Insufficient power / missing held-out coverage | H1 §67 (PV n=85, PT n=31, 1 seed), E4 (2 judged items), prompt-transfer (n=12 rows / ~7 texts), KAVEL-velar pattern (n=17→34), G2a (no AR panel provided) | NEG-10, NEG-12, NEG-47 INCONCLUSIVE; NEG-31 replication warrant precisely because coverage is missing, not because a negative was weak. |

A recurring bookkeeping rule follows: **prevention ≠ causation ≠ cure**
(trimming NEG-09/10/11), **graft ≠ freeze** (NEG-33/34), **information ≠
controller** (NEG-18/24), **TF capacity ≠ free-run reliability** (NEG-13/29/30),
**screening statistic ≠ serving selector** (NEG-04/05). Most historical
overclaims in this record are one of these five collapses.

## 3. Verdict table

Polarity: "neg." = the tested claim died; "pos." = supported within scope.
Full decisive evidence per row is in §4; the JSON carries machine-readable fields.

| ID | Experiment (form tested) | Classification | Scope / subtype |
|---|---|---|---|
| NEG-01 | D1 EOS-head refit, universal form (Mixed21 + §43 replications) | VALID NEGATIVE | falsified_form; narrow tool survives |
| NEG-02 | §28 parent-anchored EOS-logit matching as cure (λ 0.0012/0.01/0.03) | VALID NEGATIVE | falsified_form (operating point) |
| NEG-03 | Velocity/z anchoring as retention (SEQDIST family) | VALID WITH LIMITED SCOPE | pos. partial at λ=1; EOS-cure claim never licensed |
| NEG-04 | Lead-A threshold rescue (Δb −1/−2) + head/backbone graft locus | VALID WITH LIMITED SCOPE | symptomatic pos.; locus = backbone |
| NEG-05 | Global bias/threshold cure for PV late (Δb ∈ [−4,+4]) | VALID NEGATIVE | falsified_form |
| NEG-06 | EOS-suppression oracle PT+AR (delay-to-recover-content) | VALID NEGATIVE | falsified_family (premature side, PT+AR) |
| NEG-07 | ST1 inference-threshold shortening, v1 as written | NOT ACTUALLY EXECUTED | refused at review (circular calibration) |
| NEG-08 | ST2 trimmed-targets repair, v1 as written (Dec-13) | NOT ACTUALLY EXECUTED | refused at review; successor forms are NEG-09/10 |
| NEG-09 | Prevention trimming SEQTRIM/TRIM25P (DE→ES→PT chain) | VALID WITH LIMITED SCOPE | pos. Type-A caps, that recipe |
| NEG-10 | H1-as-fix §67 sb-trimmed replay (1000 steps, 1 seed) | INCONCLUSIVE | locked rule, no branch fired |
| NEG-11 | TRIM-S23 §44 two-seed reading | INVALID IMPLEMENTATION | donor-only trimmed; verdict INCONCLUSIVE |
| NEG-12 | E4 duration-weighted PT replay (T3 41%→66%) | INCONCLUSIVE | proxy endpoint retired; 2 items |
| NEG-13 | TF mechanism series §66/§71/§71b (FREEZE/SILENCE/RATE_SLOW/TRUNC_ONLY) | VALID WITH LIMITED SCOPE | TF regime only; joint reading §71b+corrigendum |
| NEG-14 | DELETE / DELETE_ABS clock probes | INVALID MEASUREMENT | retired instrument (derailment) |
| NEG-15 | Part-A free-run decomposition trigger (S69-04) | REPLICATION WARRANTED (R1) | historical: INVALID MEASUREMENT |
| NEG-16 | §69/69b/69c acoustic leg as-run (+ D1 fix-only repair) | INVALID MEASUREMENT | superseded reasons; steered leg still INCONCLUSIVE after fix |
| NEG-17 | Probe-M1 explicit cursor, Level I-a (PT+DE linear+MLP) | VALID NEGATIVE | falsified_form (frozen D3A3000) |
| NEG-18 | Variant-(a) frozen p̂/m̂ two-channel head | VALID WITH LIMITED SCOPE | information yes (full mismatch); controller no |
| NEG-19 | E6 linear remaining-content probe on z | VALID NEGATIVE | falsified_form (linear-z) |
| NEG-20 | D4 head-averaged attention aggregate | VALID WITH LIMITED SCOPE | descriptive null for aggregate statistic |
| NEG-21 | ABL-TERM candidate-head ablation (L0H5/L1H13/L21H13/L0H6/L11H13/L1H9) | VALID NEGATIVE | falsified_form (TF steering); SHIFT-END untested |
| NEG-22 | scan384 all-head terminal-attention scan | VALID WITH LIMITED SCOPE | distributed signal; serving use INCONCLUSIVE |
| NEG-23 | tf_attn capture parity (97/100 cross-instrument) | VALID WITH LIMITED SCOPE | within-instrument comparisons stand |
| NEG-24 | M3 emission premise word→phone + RT→GEN transfer | VALID WITH LIMITED SCOPE | RT phone premise pos.; RT→GEN form neg. |
| NEG-25 | M3 soft-DP likelihood + discriminative completeness head (0.720) | REPLICATION WARRANTED (R3) | historical: VALID NEGATIVE (tested forms) |
| NEG-26 | ES `p_complete` battery-v4 conjunctive lock | VALID NEGATIVE | falsified_form (lock); tail/extra legs stand |
| NEG-27 | D2/D2B PT battery + pt-BR native head | INVALID MEASUREMENT | dialect confound; PT finals uncertifiable |
| NEG-28 | Residual screen G1 free-run (S74-05, FREECAP27) | VALID NEGATIVE | falsified_form (frozen serving monitor, PT) |
| NEG-29 | Residual TF diagnostic (margin FAIL, AUC 1.000) | VALID NEGATIVE | falsified_form (no plan lift over Z) |
| NEG-30 | Residual G2b TF→free carried diagnostic (S74-08) | VALID NEGATIVE | falsified_form (TF readout transfer) |
| NEG-31 | Residual G2a PT→AR transfer | REPLICATION WARRANTED (R2) | historical: NOT ACTUALLY EXECUTED |
| NEG-32 | CFG flow/EOS decoupling §23 Stage 1+2 (incl. C15E2) | VALID NEGATIVE | falsified_form (acceptance); hybrid mechanism scoped |
| NEG-33 | Post-training grafts as locus evidence (head inert / backbone transfers) | VALID WITH LIMITED SCOPE | locus only; never licenses a freeze claim |
| NEG-34 | Training-time freeze/scope rescues (SEQENC, LRBB03, BB-INTERP, encoder-only phase) | VALID NEGATIVE | falsified_forms (rescue claims); encoder-only phase INCONCLUSIVE sub-verdict |
| NEG-35 | LoRA/table frozen-backbone line (Mixed23 era) | VALID WITH LIMITED SCOPE | per-phone ACCESS vs ACQUISITION; frozen-head EOS trap |
| NEG-36 | PLAST L1/L3/L4 scopes (DE→ES, both seeds) | VALID WITH LIMITED SCOPE | L1-insufficient form neg.; adoption gate not met |
| NEG-37 | SEQ46-01/02 replay defects + TAMIL1 zero-AR (S74-01) | INVALID IMPLEMENTATION | §37 verdict invalid; TAMIL1 research-only |
| NEG-38 | AR replay-protection mitigation (S72-10, +360 AR rows) | VALID WITH LIMITED SCOPE | AR leg pos.; Pareto fail; presence/anchor confounded |
| NEG-39 | words[] temporal supervision readiness | NOT ACTUALLY EXECUTED | training arms gated/dropped; rejoin form neg. |
| NEG-40 | Historical detached-twin term → stopping attribution | VALID WITH LIMITED SCOPE | twin not the stopping cause (phonetic twin, not EOS twin) |
| NEG-41 | EOS Stop-Gradient Twin (P2) | NOT ACTUALLY EXECUTED | design only; subsumed as twin control arm |
| NEG-42 | NeuTTS-FSM / AVP-FSM native event tokens | NOT ACTUALLY EXECUTED | UPB form never run; Duplex analogue cross-project |
| NEG-43 | Recurrent in-loop temporal state (Candidate B) | NOT ACTUALLY EXECUTED | rejected as specified; premise weakened by G1 |
| NEG-44 | Clone/bundle/wrapper integrity incidents (S62-04, S74-06, S61-02, S64-01) | INVALID IMPLEMENTATION | first passes invalid; recovered artifacts valid |
| NEG-45 | Internal-omission rate (any panel) | INCONCLUSIVE | no locked instrument exists |
| NEG-46 | M2b cap forensics (63/66 silent tail) | VALID WITH LIMITED SCOPE | energy estimate, conditional on cap |
| NEG-47 | Prompt rhythm transfer (rate r≈−0.19 vs F0 r=0.82) | VALID WITH LIMITED SCOPE | descriptive n=12/~7 texts; precise rate null INCONCLUSIVE |


## File 5: historical negatives — replication warrants
## 5. Replication warrants (exactly three — all CPU-first)

Selection rule applied: a rerun earns GPU-order priority only if (a) a concrete
defect or missing measurement invalidates a premise the §13.43 plan stands on,
(b) the redesigned test is causal with matched controls and a pre-written
falsification rule, and (c) it is cheaper than the planned spend it de-risks.
All three below run on existing artifacts at 0 GPU-h (R2 has a gated ≤0.6 GPU-h
fallback only if taps are absent). They sequence *with* Stage −1 / Stage 0
battery registration, not instead of S0's GPU diagnostic: S0 stays the first
GPU spend; R1–R3 decide what S0/M0/M1/M2 results will be allowed to mean.

### R1 (NEG-15 + NEG-06 hardening) — Fixed-measurer content-leg recomputation

(a) **Defect/new evidence.** Part-A trigger evaluated with an unsatisfiable
final-phone test (S69-04): 0/23 on-time stops certifiable, trigger vacuous,
−13.9f PT free-run offset undiagnosed. Separately, the oracle's coverage 1.0
counts a 1-frame spurious visit; the strict minimum-duration audit over receipted
`end_frame_by_phone` spans was never run — yet "zero premature headroom" is the
premise on which §13.43 targets late/cap/babble and drops delay interventions.

(b) **Redesigned test (CPU, existing artifacts).** Inputs: EOSDUMP pv11/pt11 wavs +
`oracle_v1.json` / `oracle_ar_v1.json` spans (all already on worker/Mac receipts).
Fixed phone-index alignment (post-S69-04 convention, regression-tested), stop-sliced
audio (not full-cap head-silenced wavs), two computations sharing one code path:
(i) Part-A trigger re-evaluation under the locked ≥50% rule; (ii) strict coverage
recomputation requiring final-phone span ≥2 recogniser frames (40 ms), reported
with sensitivity at 1/2/4 frames, abstentions as cells with worst-case bounds.
Controls: on-time stops (|offset|≤0.1 s) must certify complete at a preregistered
rate (proposed ≥80%) or the run FAILS CLOSED as INCONCLUSIVE-measurer — no
trigger number reported. **Falsification rule:** if ≥50% of pt early stops show
genuine missing terminal phones under strict coverage (upper Wilson bound
reported), the truncation premise reopens and delay-family exclusions narrow to
the strict-audit scope; if content-complete holds under strict audit, NEG-06
hardens from visited-phone to realised-phone evidence. Either outcome is decisive
for endpoint definitions; neither costs GPU time.
**GPU-h: 0** (CPU recomputation; D1 precedent ~9 min diagnostic class; budget
≤1 CPU-h including review).

(c) **Why before planned M1/M2.** Planned EOS-1/EOS-2 train against late/cap
endpoints *because* NEG-06 killed the premature premise. If strict audit flips
even a minority of premature-band items to genuinely incomplete, M1/M2 acceptance
criteria (content-truncation guard) and the permanent battery's primary estimand
change before 2.5–7 GPU-h are spent. S0 (attention diagnostic) does not subsume
this: S0 measures a cursor correlate, R1 measures realised content. R1 is a
Stage −1 CPU prerequisite in the §13.43 table's own terms (battery registration).

### R2 (NEG-31) — G2a PT→AR frozen-transfer census + screen

(a) **Defect/new evidence.** G2a never ran: both residual receipts say NOT_TESTED
("AR panel not provided", transfer_detail empty). The frozen-route closure
(NEG-28) is thus PT/D3A3000-scoped, while every general statement ("no frozen
readout lifts", monitor designs rejected for AR serving) cites it panel-wide.
AR tap presence (L12/L20/z_pre_eos in screen form) was never censused.

(b) **Redesigned test (verbatim screen, existing captures first).** Step 1 (CPU,
fail-closed): tap census on AR free-run captures via
`experiments/r9/next/residual_head_screen.py --taps-census-only`; absent taps ⇒
record NOT_TESTED-capture and stop (no silent skip, no RT-trained substitute —
prohibited by NEG-24). Step 2: G2a exactly as preregistered — PT-best carried arm
(refit on all PT FREECAP27 items) → AR free-run, elapsed-matched (t, Lsym),
speaker+text-disjoint union-find split, bootstrap ≥1000, baselines clock /
EOS-logit-raw / Z-ceiling / dur_prior on the same table; diagnostic threshold
matched AUC ≥0.75 with margin rule reported. Matched control is the in-panel AR
raw EOS logit (the NEG-28 bar). **Falsification rule:** carried AUC <0.75 or
margin ≤0 closes AR frozen transfer (PT closure generalises to the second panel);
carried AUC ≥0.75 *with* ≥+0.15 margin over AR baselines reopens a frozen-monitor
preregistration for AR only (never a controller claim without battery-v2).
**GPU-h: 0** if AR taps exist; else a separately-gated capture block ≤0.6 GPU-h
(anchored estimate, `EOS_TAXONOMY.md` §2.5/§4.1) — decision recorded, not assumed.

(c) **Why before planned M1/M2.** Planned M1's premise ("frozen signal already
owned by EOS tap; adaptation must change states") cites NEG-28 panel-wide. R2

## File 6: upstream audit — head findings
## 0. Head findings

1. **All eight requested numbers exist and are merged PRs, not issues**
   (#244/#309/#311/#319/#334/#353/#394/#397) — `MEASURED` this pass (§2).
   The prior audit's timeline, titles and mechanisms survive re-verification
   with seven corrections (§1.2), the largest being: `#311`'s
   `final_punct_dropout` removes **only a final period**, never `?!`
   (prior matrix row was wrong); and `#394/#397` are not "unit-test only" —
   with issue #393 and retrain PR #398 they carry the 18/36 → 35/36
   number-reading result.
2. **The single largest UPB-vs-upstream EOS divergence is not in the EOS
   loss at all.** UPB-native training targets are whole files
   (`runtime/cpe/bin/train_cpe_distill.py:170-176`); upstream targets end at
   last-spoken-word end + 0.2 s (`training/dataloader/loader.py:109,190-198`,
   `TRAIL_SEC`). UPB's own Dec-18 prevention arm (energy-trimmed pools,
   SEQTRIM) then cured PV caps 5 → 0 on three seeds at step 2 with DE
   retention intact (`docs/SUPERVISED_TRACK.md:2329-2336`, `FINDINGS.md:492`)
   — `MEASURED`. But the Dec-22 training-fix form (speech-bounds-trimmed
   replay only, donor verbatim) is **INCONCLUSIVE** on its locked rule
   (`reviews/20261228_eos/EOS_EVIDENCE_MAP.md` row 11). Target-end truth is
   therefore a **measured contributor at prevention dose, not a closed
   sole cause** — the Dec-17 flag stands, narrowed (§6).
3. **UPB serving decides EOS on a CFG-extrapolated state that training never
   supervises, at threshold −1.0 with the firing frame excluded; upstream
   public serving decides on the single conditioned pass at threshold −4.0
   and keeps 1–3 frames after EOS.** Upstream's *trainer* `generate()` does
   use the CFG-combined logit like UPB (threshold −1.0, countdown 1) —
   `MEASURED` in `training/modules/model.py:294-310` — so UPB serving matches
   upstream *evaluation* code, not upstream *product* code. Either way the
   guided EOS logit is off-manifold for the head: UPB's own cfg=1-vs-cfg=2
   decomposition (54/100 caps vs 1; guided crossing +0.91 where cond-only
   sits at −6.14) localises caps to backbone-state distribution, not the
   stop rule (`STATE.md` 2026-12-15 CFG entry). Plausibility for the
   19.8% excess-silence / 2.26% caps8 pair: **high as modulator, already
   partly measured** (§4, D3).
4. **Two upstream guards UPB lacks cannot explain UPB's current failures.**
   The 6-frame minimum (#319, public path only — absent from upstream's own
   trainer `generate()`) only delays stopping; UPB has ~0 premature
   headroom (suppression oracles recover 0/18 PT, 0/30 AR content;
   `EOS_EVIDENCE_MAP.md` row 16 — `MEASURED`). Adopting it would move the
   19.8% late tail the wrong way. `end_on_pause` (#334) remains genuinely
   absent in every UPB serving path and is the cheapest untested serving
   divergence (§4, D5).
5. **Other fine-tuners do report exactly this failure family, and what
   resolved it upstream is data-end truth plus checkpoint selection — never
   threshold moves.** Kyutai's own #347/#353 (end-repeats from HiFi-TTS-2
   distillation ends; fixed by re-aligned Dora student), #393/#394/#398
   (final numbers cut from targets; fixed in loader + retrain), and the
   independent Farsi fine-tune (25/300 runaways → 7–8/300 shipped, best
   checkpoint 0/300; §5). Threshold lowering was tested to −10 in #347 and
   failed while cutting 32/180 healthy sentences — the strongest external
   corroboration of UPB's own §60 bias-shift falsification.

## 1. Prior-audit recovery (Step 1)

## File 7: upstream audit — divergences D1..D4 (mechanism summaries)
## 4. Divergences — mechanism, evidence, causal test, plausibility

UPB failure modes to judge against (all `MEASURED` in-repo): **excess
terminal silence 19.8%** of the 96-row diagnostic pack (77.1% natural,
~0 premature/omission under stated rules; `STATE.md` 2026-12-28 EOS window,
`reviews/20261228_eos2/neon/NEON_ANSWER.md:32`); **caps8 2.26%** on D3A3000
8-seed (>2.0% gate; `STATE.md:711,741`); **~0 premature headroom**
(suppression oracles 0/18 PT + 0/30 AR recoverable content,
`EOS_EVIDENCE_MAP.md` row 16). Plausibility = expected share of those three
if the divergence were removed alone (`HYPOTHESIS` unless marked measured).

### D1 — Target-end truth (terminal silence inside training targets)
- **Sources.** Upstream `training/dataloader/loader.py:109` (`TRAIL_SEC =
  0.2`), `:130-143` (`_last_word_end`, post-#394/#397), `:190-198` (audio
  path) and `:239-246` (latent path): target ends at last spoken word
  + 0.2 s; unaligned-last-spoken-word ⇒ keep file end. UPB-native default:
  whole recording (`train_cpe_distill.py:170,175`); `UPB_TRIM_SILENCE`
  energy trim exists (`:141-159`) but `upbn/train.py:344-346` refuses it
  for the receipt-backed recipe.
- **Intentional?** UPB-native by design (no word alignments; independent-mate
  prompt contract replaces upstream self-split), so the *absence* of
  alignment-based ends is intentional; carrying whole-file trails is an
  inherited unchecked consequence (`HYPOTHESIS` on intent, `MEASURED` code).
- **Consequence.** The frame before the EOS positive is trailing silence of
  pool-dependent length; the head learns "silence of unknown duration, then
  stop". At 12.5 fps the measured tails are not subtle: replay pool trail
  median 0.18 s but p90 1.03 s, 24.7% >0.5 s, 10.0% >1 s (n=299, STIT
  `speech_bounds`, `reviews/20261222_neon_h1/H1_PREP.md:45-48` — `MEASURED`);
  donor AR median 0.13 s / p90 0.19 s (pool built trimmed at
  speech-end+0.15 s). Median sits at upstream's 0.2 s allowance; the p90 tail
  (5× allowance) is the exposure.
- **UPB evidence.** Prevention form **SUPPORTED**: SEQTRIM (energy-end
  +0.15 s pools, `experiments/r9/build_trim_manifests.py` rule:
  trim iff trail−pad > 0.10 s) PV caps 0 vs 5 untrimmed, replicated seeds
  11/23/47, DE intact (`SUPERVISED_TRACK.md:2329-2336,2361-2364`; triage:
  caps Type-A silent-tail 53/53, manifest trails >0.25 s in 69–97% rows).
  Cure form **INCONCLUSIVE**: §67 sb-trimmed replay (donor verbatim,
  pad 0.24 s) vs D3a@1000 — PV-late Δ 0.000 CI includes 0, PT-premature
  adverse point (`EOS_EVIDENCE_MAP.md` row 11). Step-3 cure halves but does
  not hold when PT donor untrimmed (caps 6 vs 12). Nov experiment-X negative
  bounds light-touch doses.
- **Smallest causal test.** Already the cleanest available: matched
  continuation, identical parent/seed/panel, pools differing **only** in
  target ends (energy-end+0.15 vs verbatim, prompt_audio untouched), read
  caps + wasted-trail + PER (SEQTRIM design). Remaining discriminator:
  upstream-strength rule (every row cut, incl. ≤0.25 s trails) vs precedent
  threshold rule — separates "tail mass" from "any trail at all".
- **Plausibility.** **HIGH for excess silence; MEDIUM-HIGH for caps8 tail;
  nil for premature** (removing it cannot create headroom). This is the
  only divergence with a measured UPB prevention effect.

### D2 — Stop threshold and tail frames (−1.0/exclude vs −4.0/keep 1–3)
- **Sources.** Public: `default_parameters.py` `DEFAULT_EOS_THRESHOLD =
  -4.0` (fetched at `9c26eb0` ‡), `text_chunking.py` guess 3 frames ≤4 words
  else 1 (+2 in `tts_model.py:801`), kept frames `_autoregressive_generation`
  (`tts_model.py:998-1010`: frames appended until `eos_step +
  frames_after_eos`). Trainer/UPB: `model.py:294-310`; eval `:377-384`;
  `upb_tts.py:171-178`.
- **Intentional?** UPB inherited trainer-eval constants deliberately
  (evaluator pinned; bridge docstring claims parity with the Mixed serving
  loop). Accidental only in that product-serving semantics were never
  re-decided after adopting trainer constants (`HYPOTHESIS`).
- **Consequence.** UPB stops ~1–3 frames earlier in the tail and needs a
  logit 3 units higher to fire at all. Both effects *reduce* silence —
  so residual 19.8% silence occurs **despite** the stricter rule.
- **UPB evidence.** Global bias shifts Δb∈[−4,+4] falsified as cure
  (§60/61: no shift cures PV-late; item-persistent). Upstream #347:
  threshold −10 still repeats 4/30 and cuts 32/180 healthy. Convergent.
- **Causal test.** None needed for direction (already falsified); a
  frames-after-EOS A/B would only quantify tail-frame accounting.
- **Plausibility.** **LOW (ruled out as cause; ruled in as non-fix).**

### D3 — CFG-guided EOS logit (trained nowhere, served everywhere)
- **Sources.** Serving: eval `:372` `z = z_null + cfg·(z_cond − z_null)`,
  EOS on guided z `:375`; same `upb_tts.py:166-171`, bridge `:124-129`.
  Training: UPB dropout passes supervise cond and null separately
  (`train.py:238-240`); §28 anchor matches EOS on conditioned pass only —
  stated limit in code (`objective3.py:128-130`, `acquire3.py:704-706`);
  r8 vel-null anchors uncond *velocity*, not EOS. Upstream public path has
  no CFG at all; upstream distillation *does* supervise guided z
  (`model.py:111-122,172-175`, `distill_cfg_coef`) with EOS head frozen —
  i.e. upstream trains the backbone so the **guided** state is in-distribution
  for frozen heads. UPB trains no guided pass in any objective.
- **Intentional?** Accidental gap, now documented in-code as a limitation
  (anchor section) but not closed. Evidence: limitation text added with
  §28 (2026-12-15 era), vel-null added later for velocity only.
- **Consequence.** `out_eos` is affine (`flow_lm.py:127` on main): guided
  logit = null_logit + cfg·(cond−null)_projected — an extrapolation whose
  crossing time need not match either trained pass. Free-run states drift
  further (TF→free transfer AUC 1.000→0.639, S74-08 `MEASURED`), compounding.
- **UPB evidence.** cfg=1: PER 0.168 but 54/100 caps; cfg=2: PER 0.104,
  1 cap; guided crosses (+0.91) where cond-only caps at −6.14 (`STATE.md`
  2026-12-15; `CFG1_VS_CFG2_DECOMP` cited there). §60/61 bias-at-cfg1 ≈ −2.8
  coincidentally equals D1's refit bias — noted in STATE, not causal proof.
- **Smallest causal test.** Per-frame decomposition on existing captures:
  cond / null / guided crossing times on capped vs completed items (CPU,
  traces already recorded). Training discriminator: guided-EOS anchor or
  guided-pass EOS loss at small weight vs matched control (the §64d owed
  form; factorised P1 in `reviews/20261228_eos2/` is the current design).
- **Plausibility.** **MEDIUM-HIGH for caps8; MEDIUM for excess silence**
  (guided firing late = silence accumulates while cond state already
  "done" but below −1). Cannot explain premature (none exists).

### D4 — Minimum-frames guard absence
- **Sources.** #319 (§2). UPB loops check EOS from step 0
  (eval `:361-377` trace starts frame 0; `upb_tts.py:155-172`).
- **Intentional?** Absence inherited with trainer semantics; never preregistered
  as a UPB serving decision (`HYPOTHESIS`).
- **Consequence / evidence.** Guard only suppresses frames 0–5 firings.
  UPB premature population ≈ 0 by oracle (row 16 above); Tamil-LoRA
  1–3-frame empties are a different (adapter-spike) regime
  (`EOS_PLAYBOOK.md` §7). EOF-traces replay (prior E-C) can count
  <6-frame crossings at zero GPU cost — still the right closure check.
- **Plausibility.** **~NIL for 19.8%/2.26%; slightly negative if adopted**
  (delays every stop by up to 5 frames on short items). **Do not adopt as
  a caps/silence remedy.**

### D5 — Voice-prompt ending (`end_on_pause` absent; fixed 5 s cut)
- **Sources.** Upstream serving `tts_model.py:1151` + `audio_utils.py`
  `end_on_pause` (‡ at `9c26eb0`: pause 0.08 s default in fetched file).

## Factorial readout (18 items)
cs__12521091286679173627__s11__cfg2__true frames=73 cross_g=72 cross_c=72 cross_n=72 at_stop g=[-5.55, -5.06, 2.65] c=[-4.92, -4.6, 1.93] n=[-4.3, -4.14, 1.22]
cs__2073502111743124627__s11__cfg2__true frames=22 cross_g=21 cross_c=None cross_n=None at_stop g=[-10.31, -6.44, -0.77] c=[-8.63, -5.45, -1.42] n=[-6.95, -4.45, -2.06]
cs__5010955154078024127__s11__cfg2__true frames=93 cross_g=92 cross_c=92 cross_n=88 at_stop g=[-4.06, -3.04, -0.69] c=[-3.92, -2.74, -0.75] n=[-3.79, -2.43, -0.81]
cs__common_voice_cs_21259226__s11__cfg2__true frames=49 cross_g=48 cross_c=48 cross_n=None at_stop g=[-7.34, -5.23, 0.24] c=[-7.69, -6.1, -0.55] n=[-8.04, -6.98, -1.34]
cs__common_voice_cs_23651974__s11__cfg2__true frames=60 cross_g=59 cross_c=58 cross_n=58 at_stop g=[-9.4, -1.08, -0.32] c=[-8.87, -0.48, -0.45] n=[-8.33, 0.12, -0.58]
cs__common_voice_cs_23962588__s11__cfg2__true frames=35 cross_g=34 cross_c=34 cross_n=34 at_stop g=[-9.28, -6.29, 2.1] c=[-8.04, -4.93, 1.46] n=[-6.79, -3.57, 0.83]
en__18190151322333920420__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop g=[-6.93, -6.9, 5.73] c=[-7.29, -7.26, 5.85] n=[-7.65, -7.62, 5.97]
hi__86861138351950207__s11__cfg2__true frames=84 cross_g=83 cross_c=83 cross_n=83 at_stop g=[-2.57, -2.37, 6.06] c=[-3.09, -2.91, 5.28] n=[-3.6, -3.44, 4.51]
sw__10465326598446755077__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop g=[-5.38, -5.69, 2.6] c=[-5.84, -6.09, 0.88] n=[-6.31, -6.49, -0.85]
sw__common_voice_sw_29924575__s11__cfg2__true frames=51 cross_g=50 cross_c=50 cross_n=None at_stop g=[-5.41, -2.53, -0.74] c=[-4.86, -2.54, -0.99] n=[-4.3, -2.54, -1.24]
xh__59976144483832243__s11__cfg2__true frames=133 cross_g=132 cross_c=132 cross_n=None at_stop g=[-5.76, -6.34, 0.99] c=[-6.19, -6.74, -0.26] n=[-6.62, -7.15, -1.51]
yo__14277085242229018677__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop g=[-4.02, -4.16, 0.89] c=[-4.54, -4.67, 0.89] n=[-5.06, -5.18, 0.88]
yo__2150408803603130300__s11__cfg2__true frames=343 cross_g=342 cross_c=342 cross_n=342 at_stop g=[-4.97, -3.73, 2.92] c=[-5.23, -4.1, 3.45] n=[-5.49, -4.47, 3.98]
yo__2275489952229408605__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop g=[-4.67, -4.85, 3.12] c=[-4.88, -5.05, 2.79] n=[-5.09, -5.24, 2.47]
yo__4875550219833413819__s11__cfg2__true frames=96 cross_g=95 cross_c=None cross_n=None at_stop g=[-3.37, -2.6, -0.71] c=[-3.77, -2.98, -1.11] n=[-4.17, -3.36, -1.51]
yo__510660473082141163__s11__cfg2__true frames=69 cross_g=68 cross_c=68 cross_n=68 at_stop g=[-4.57, -4.3, 1.01] c=[-4.43, -4.09, 0.54] n=[-4.29, -3.88, 0.06]
yo__5999506952057863736__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop g=[-5.65, -5.26, 4.93] c=[-5.55, -5.32, 4.23] n=[-5.45, -5.39, 3.54]
yo__6252776663411204497__s11__cfg2__true frames=125 cross_g=124 cross_c=124 cross_n=124 at_stop g=[-4.5, -4.5, 4.67] c=[-4.85, -4.89, 4.21] n=[-5.2, -5.28, 3.76]

END OF INPUT
