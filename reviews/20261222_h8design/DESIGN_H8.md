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
