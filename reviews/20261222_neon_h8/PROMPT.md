# Neon consult: EOS mechanism, TF outcome, H8-lite design (2026-12-22)

You are an independent scientific co-investigator. Read-only: do not
edit, execute, or launch anything. Confirm the END OF INPUT marker and
the file count in your first line. Classify measured facts vs
hypotheses. Answer the five questions at the end; give a ranked
recommendation for the next EOS step and the H8 screen design.

## Measured facts (from receipts inlined below)
E6 CPU diagnostic and TF v1 counterfactual results are in TF_NOTES.md
and E6_REPORT.md. Headline: under teacher forcing the EOS head fires
at reference audio end (stop-gt_len median 0), not at labelled content
end (good 5/34 D3A3000 pt, 4/34 PAR pt); free-running the same items
stop at content end (25/34 good). Logits are spike-like, not ramps.

## FILE 1: reviews/20261222_h8design/DESIGN_H8.md
# EOS intervention design draft — H8-lite vs H2 screen (2026-12-22, DRAFT)

Status: DRAFT for Neon consult + TF branch (§64). No trainer change is
authorised by this document. Evidence base: `reviews/20261222_e6/E6_REPORT.md`
(no linear remaining-content signal in z; head orthogonal to progress
probes; no pre-cutoff drift; stop ~0.2*Tend + 0.5*Lsym) and
`reviews/20261222_neon_eosmech/RECONCILIATION.md` branch rules.

## Branch A (TF fails, H4): H8-lite auxiliary progress supervision

Hypothesis: the backbone does not linearly represent remaining content;
a training-only auxiliary head that must predict remaining frames from
the per-frame backbone state forces that representation to exist where
the (frozen-at-inference) EOS head can read a progress direction.

Design:
- Aux head: linear (1024->1) on the same state z the EOS head reads
  (post out_norm/z_proj), discarded at inference (training-only,
  reversible, zero serving modules — mission constraint).
- Target options (Neon to choose): (a) remaining frames to content end,
  scaled /100, MSE on non-pad frames with labels from the training
  audio alignment (latents length = utterance frames; content end =
  last frame — training utterances are trimmed speech, end label is
  exact by construction, unlike eval labels); (b) normalized progress
  t/T; (c) binary "within last 2 s" classifier. (a) matches the E6
  probe target that failed free-running, making the screen
  discriminating: after aux training, the E6 probe itself is the
  mechanism readout (partial dR2 must become > 0).
- Loss weight lambda: screen {0.1, 1.0} relative to flow loss scale TBD
  from objective3 loss magnitudes (Neon to advise; guardrail = flow
  loss and AR q-form must not degrade beyond D3a seed variance).
- Recipe: D3a-3000-natural frozen recipe from PAR23 (seed23), aux loss
  ON; control = existing D3A3000 seed23 (same parent/seed/recipe, aux
  OFF). Single-seed screen first (~3-4 GPU-h), judged PV/PT panels +
  caps8-style EOS counts + AR q-form/U-form + PT retention guardrails.
- Success (screen): PT premature and PV late both move toward parent
  levels or below 0.10 with guardrails intact AND E6 partial dR2 > 0
  (mechanism + endpoint together; endpoint-only movement without the
  probe signature = inconclusive mechanism, do not promote).
- Falsifier: aux probe learns (dR2 > 0 in-sample style grouped CV) but
  EOS endpoints unchanged -> representation exists but EOS head does
  not use it (head reads orthogonal direction by training, not by
  necessity) -> next branch: joint head+aux training or head refit on
  aux-shaped states. Aux fails to learn even in-sample -> capacity/
  optimization issue, different branch (progress-input architecture).

## Branch B (TF clean, H2-residual): robustness screen

Hypothesis: EOS firing is correct under GT history; free-running drift
(not captured by diagonal-PC Mahalanobis) breaks it. Screen options:
latent-noise injection during training (noise on input latents scaled
like free-run error), or short-rollout (scheduled-sampling) fine-tune
from D3A3000. Neon to rank; both are trainer changes needing their own
preregistration. E6 drift null lowers this branch's prior.

## Questions for Neon
1. Aux target (a)/(b)/(c) and lambda: which is most likely to create a
   head-usable direction without distorting the flow objective?
2. Should the aux head share the EOS head's exact input state z, or a
   deeper/later state? Any risk the aux head learns from text-length
   leakage (encoder sees full IPA upfront — remaining is computable
   from elapsed + total length if length is represented; is that a
   feature or a confound for the endpoint)?
3. Screen size: single seed 3000 vs two seeds 2000 — what endpoint
   effect size is detectable given judged-panel denominators (pt 34,
   pv 90) and D3a seed variance?
4. If aux works, should the aux head be kept as a monitor at inference
   (read-only) or discarded? (Mission prefers discarded; monitor-only
   is still no extra module in the audio path.)
5. Interaction with cumulative acquisition: aux loss during every
   future acquisition step, or only as a one-time consolidation after
   D3a? Cost/benefit for the universal-backbone mission.


## FILE 2: reviews/20261222_e6/E6_REPORT.md
# E6 CPU diagnostic on frozen z-state dumps (2026-12-22)

Script: `e6_diag.py`; results: `e6_results.json`. Arms R1 (PAR), D3A3000,
E4C3000 x panels pt/pv. Pre-end frames only (t < Tend), grouped 5-fold CV
by item, ridge probes. Lsym = IPA chars excluding spaces (proxy for the
CPE symbol count). Prompt length is constant (voice_sec=5) in eval, so
the H5 prompt arm is untestable here. E4 head alignment uses the PAR
head (E4 head npz not relayed); cos values are ~0 in all arms anyway.

## Measured results (consistent across all 6 arm x panel cells)

- Remaining-content probe: R2 from z alone ranges -0.38..0.49; adding z
  beyond covariates (t, Lsym) NEVER helps: partial dR2 in
  [-0.32, +0.03], significantly negative for D3A3000 on both panels
  (pt CI [-0.38,-0.13], pv [-0.58,-0.09]). Elapsed time IS decodable
  from z (R2 0.52-0.71).
- EOS head direction is orthogonal to every progress probe direction:
  |cos| <= 0.05 for elapsed, remaining, and remaining-perp-elapsed.
- Drift: early-stopping items sit CLOSER to the good-item PCA manifold
  near their cutoff (D_M 28-42) than good items near their true end
  (63-65), at every u bin. No pre-cutoff drift elevation.
- Stop-time regression (fired judged items): stop ~ 0.1-0.35 x Tend +
  0.33-0.63 x Lsym; beta_Tend in [-0.91,-0.64] (all CIs exclude 0),
  resid SD 11-20 frames. Stop time compresses true duration strongly
  and scales with symbol count: long items stop prematurely, short
  items late. This accounts for PT premature + PV late in one law.

## Interpretation (branch rules per Neon EOS review)

CPU evidence supports H4 (no generalizable linear remaining-content
representation in z; head reads an orthogonal direction) over H2
(drift root cause not observed). H5 duration compression is measured,
not a separate mechanism candidate at this point: it is the observable
consequence of a stop rule driven by elapsed/symbol-count-like signals
instead of remaining content. H1 (target-end quality) remains untested
by this diagnostic. The 0-training teacher-forced counterfactual is
still the discriminating test between H2-residual and H4 and is queued
as a small GPU diagnostic; an H8-lite auxiliary-progress-supervision
screen is justified only if TF also fails to fire correctly.

## Limits

Linear probes only (nonlinear remaining signal not excluded);
Tend from human reference timing (model pace legitimately varies);
pt probe sets are small (27-34 items); drift metric is diagonal-PC
Mahalanobis, insensitive to low-variance drift directions.


## FILE 3: TF_NOTES.md (sec.64 run, measured)
# TF counterfactual v1 measured results (2026-12-22, sec.64)

Method: evaluator-wrapper (experiments/r9/next/tf_eos.py): GT latents
(Mimi-encoded reference, normalized (raw-emb_mean)/emb_std) fed via
input_linear hook from step 1; EOS silenced (threshold 1e9); exact
logits hook-verified vs evaluator traces; arms verified vs trace
filenames (fail-closed; two smoke failures caught ordering/prompt
bugs before any science). Panels: pt judged 34, seed11 cfg2.

D3A3000 pt: good 5 / early 7 / late 22 (free-run same items: 25/7/1).
PAR23 pt: good 4 / early 7 / late 23. Cross-arm consistent.
stop_frame - gt_len: median 0, p75 0 (fires at reference AUDIO end).
gt_len/Tend median 1.15 (trailing silence + pace).
Logit at Tend-1 (audio clock): TF late median -13.1, TF good -5.7;
free-run good -8.9. Logit is spike-like (flat ~-13..-9, crosses -1
abruptly), not a ramp. TF logit@Tend median -11.5 (6% > -1);
@Tend+12 median -8.2 (12% > -1).
TF vs free-run logit cross-correlation median lag -14.5 frames
(TF delayed; consistent with reference pace + leading silence vs
model pace), corr 0.825.

Interpretation candidates:
(A) Head fires at stream/audio end by training semantics; under GT it
    fires at audio end (incl. trailing silence) -> 'late' vs
    content-end labels. Free-run fires at generated-stream end.
(B) Head cannot read content completion from GT-shaped states (H4).
TF v2 (sec.64b, preregistered, smoke queued): GT truncated at
content end round(end_max*FPS); same classification. If head fires
within the good window after trim -> stream-end tracking (A);
if logits stay flat and firing is late/never -> (B).

E6 (CPU, frozen dumps): no linear remaining-content signal in z
beyond elapsed+length; head orthogonal to progress probes; stop ~
0.2*Tend + 0.5*Lsym. See E6_REPORT.md in bundle.


## FILE 4: upbn/objective3.py lines 90-235 (loss composition excerpt)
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
                 force_null=False, history_noise=0.0, anchor=None, voice_dropout_rows=None):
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
    denominator is 0); with no anchor the returned dict and total are exactly as before."""
    from functools import partial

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
    dim = target.shape[-1]
    out = {"flow": float(flow_loss.detach()), "eos": float(eos_loss.detach()),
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

## Questions
Q1. TF v2 (GT trimmed at content end, sec.64b): does good-window
firing after trim discriminate stream-end tracking (A) from
absent-progress-representation (B)? What endpoint (logit at Tend,
firing latency after trim) is cleanest?
Q2. H8-lite aux target: remaining frames to AUDIO/stream end (training
labels exact) vs remaining to content end vs normalized progress vs
binary last-2s. Which creates a head-usable direction? Lambda scale
relative to flow_loss (magnitudes in excerpt)?
Q3. Leakage: encoder sees full IPA upfront; remaining = f(elapsed,
total length) if length is represented. Is aux-on-z then trivially
learnable without content progress? Does that matter for the EOS
endpoint, or is length+elapsed exactly the missing calibration?
Q4. Screen design: single seed 3000 D3a-recipe+aux vs existing D3A3000
control; endpoints (judged PT premature/PV late, guardrails AR q-form,
PT retention) and detectable effect sizes at n=34/90.
Q5. If aux works: keep aux head as inference monitor or discard?
Mission constraint: single shared backbone, no inference modules.

END OF INPUT
