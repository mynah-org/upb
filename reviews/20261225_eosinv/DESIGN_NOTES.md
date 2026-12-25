# Structural EOS interventions — design notes, ranked by discriminating power per cost (2026-12-25)

Status: **ideas and pre-registration sketches only**. Nothing here is
queued, trained, or authorised. Each candidate needs its own
pre-registration, matched control, independent review and owner GO before
any GPU spend (standing rules). Ranking criterion: how decisively a cheap
first test separates the candidate's hypothesis from its rivals, per
GPU-h — not expected final effect size.

## Evidence constraints every candidate must respect

From the record (FINDINGS §§61–66, S71-01, S72-01; PLAN §13.25–13.29):

1. **Frozen probes track acoustics, not the text plan.** M1 (D3A3000,
   PT+DE, linear+MLP, BASE-only and deconfounded): terminal AUC 0.29–0.52
   on suffix/mismatch cells, false-complete ≥0.89 everywhere. Text-side
   cells (acoustics fixed, text perturbed) fail identically — hidden states
   read the fed acoustics (Level I-a falsified on the frozen backbone).
   Warp-cell MAE is clock-collinear by construction and discriminates
   nothing.
2. **Divergence information exists but is not a serving controller.**
   Direct counterfactual classification on terminal h_t: TEXT_MISMATCH
   AUC 0.845 vs length 0.509. Variant-(a) frozen screen: m_hat (divergence)
   terminal AUC 0.95–0.99 on *full* mismatch (suffix cells weak, 0.71–0.72),
   but p_hat (progress) gates fail (post-divergence advance 0.22–0.26 vs
   ≤0.08 gate; max p̂ ≈1.08 vs ≤0.20). Level I-c stays open; Level II
   (learnability under temporal supervision) untouched. **No candidate
   below proposes bolting m_hat/p_hat onto serving** — the preregistered
   BLOCK conditions apply, and a readout that tracks acoustics cannot fix
   a free-running stop by construction.
3. **The EOS head is completion-contingent under teacher forcing, and
   parent≈child there.** TF v3 (§66): firing at Tend+silence 51%/48%
   (pv, D3A/PAR) vs 1% at the 0.5·Tend control; pt 32%/36% vs 7%. Arm
   profiles near-identical — TF/E6 do not explain the PAR→D3A free-run EOS
   difference. §71/§71b: RATE_SLOW fires at warp completion; TRUNC_ONLY
   suppresses past original Tend (Δk3 ≈ −10) — EOS behaves as a
   content-plan × acoustic-end detector *under GT latents*, with
   suppression when content is missing. The failure is in the closed
   loop (free-running states leave the TF manifold), or in what
   acquisition does to free-run trajectories — TF alone cannot see it.
4. **E6:** remaining content is not linearly decodable from free-run z
   beyond elapsed+length (partial dR² ≤ 0 in 5/6 cells); EOS head
   orthogonal to progress probes; early-stoppers show no pre-cutoff drift
   elevation. Supports H4 (absent/weak progress representation) over H2
   (drift-off-manifold) as the *representational* story, while §66 keeps
   the head functionally completion-sensitive under GT. Both can hold:
   the head reads completion cues present in GT acoustics; in free-run
   those cues are self-generated and degraded.
5. **Already falsified / not to re-propose:** global EOS bias/threshold
   cure (falsified, §61 CPU: bias cure falsified, PV late item-persistent
   inherited); duration-weighted replay as EOS prevention (E4 NEGATIVE:
   PT premature 0.238 vs 0.280, within noise); target-end trimming alone
   (§61.3 did not fire: PV late 36% < 40% condition, dominant defect PT
   premature); DELETE-family manipulations (§71: non-convergent,
   derailment at every D); H8-lite auxiliary progress head as first move
   (branch A1 ruled it does not run ahead of the TF result; Level-II (c)
   remains gated on R_oracle ≥0.50 + owner GO).
6. **Gallery phenomenology** (ANALYSIS_existing.md): premature stops are
   confident (strongest finals), late stops split into silent-tail vs
   active-long classes, prompt voice alone flips bands. Any intervention
   claiming success must move the *paired battery rates* (PROTOCOL §5),
   not a logit margin on an offline dump.

NeuTTS reference (ideas only, no code): NeuTTS Mini 1 was audited
2026-12-23 (STATE.md): an explicit START/DUR/END event FSM with a
done-counter — a symbolic duration plan the acoustics never verify; its
licence is incompatible, so only the *design idea* is noted here: an
explicit, supervised duration/plan variable is the structural alternative
to hoping free-run states encode progress (E6 says linearly they don't).
Candidate #3/#4 below are UPB-native ways to supervise exactly that
variable through the existing EOS head, without importing NeuTTS
machinery.

## Ranking summary

| # | candidate | first discriminating test | est. GPU-h (test) | testable tonight? |
|---|---|---|---|---|
| 1 | Free-running-state EOS calibration (gated head refit on child's own free-run states) | diagnose+refit screen on existing checkpoint dumps, free-run validation | 0.6–1.0 | No — needs GPU dump/GEN (existing dumps may allow a CPU-only label/fit screen; validation GEN does not) |
| 2 | Terminal-trajectory retention loss (match parent EOS trajectory over final K frames + stop frame, on retention replay) | matched 500-step arms, battery P1 readout | 3–4 | No — training |
| 3 | Hard-negative incompleteness replay (must-not-fire on truncated/mismatched streams; must-fire after completion+silence) | matched 500-step arms with splice controls | 3–5 | No — training; negative construction is CPU-designable tonight |
| 4 | Functional EOS-trajectory distillation (full-trajectory parent matching on free-run rollouts, periodically regenerated) | matched 1000-step arms | 5–8 | No — training + rollout machinery |

## Candidate 1 — Free-running-state EOS calibration (gated refit)

- **Hypothesis (H1-form):** the linear EOS head (`flow_lm.out_eos`) is
  miscalibrated *for the states the child actually visits in free-run*,
  even though it behaves correctly under teacher forcing (§66). Refitting
  only the head on the child's own head-silenced free-run states, labelled
  from generated audio (the D1 mechanism, `experiments/prosody/eos_repair.py`
  pipeline — diagnose → label → fit → validate → export), restores
  diagnose-clean stopping without touching acoustics.
- **Matched control:** the same checkpoint, same dumps, original head;
  plus a healthy-checkpoint control (the pipeline is documented to be able
  to *harm* a healthy checkpoint — the DE control in the December
  multi-regime runs — so the fitted head must beat the original on the
  pathological arm *and* not degrade the healthy control, under the
  pipeline's own gated validation).
- **Falsifier:** refit head does not improve paired premature/late rates
  on held-out free-run validation (speaker-disjoint from fit states), or
  improves TF margins while free-run rates are unchanged. Either kills
  the head-only route for this checkpoint class. The prior against the
  head-weight form is already substantial and must be stated: head and
  encoder grafts in both directions were inert for caps (polarity follows
  the backbone; double dissociation BB1/BB2 localises the locus to the
  transformer backbone, FINDINGS Lead A), head weights barely moved
  (rel-delta 0.009 @4k), and the child conditional EOS logit is shifted
  down even on identical GT acoustics (mean −0.26) — i.e. the states, not
  the head row, carry the defect in that tested form. Candidate 1 differs
  from the falsified graft claim only in fitting on the child's *own
  free-run* states — which is why it is ranked first as a cheap decisive
  falsifier, not as a likely fix.
- **GPU-h:** dump (head-silenced, PV+PT panels) + validation GEN ≈
  0.6–1.0 (anchored on the 0.6 GPU-h / 25 min EOS-dump-class block);
  label/fit are CPU.
- **Tonight?** No. A CPU-only label/fit *screen* on dumps already on disk
  is possible in principle, but any validation generation needs a worker.
  Tonight-testable: nothing beyond what the M1 forensics already did.

## Candidate 2 — Terminal-trajectory retention loss

- **Hypothesis:** acquisition regresses EOS by drifting the *terminal*
  EOS trajectory (suppression through speech, rise at content end) on
  retention languages, even when bulk acoustics are retained (dual gates
  pass while EOS_PATHOLOGY persists, §62/§63). Anchoring only the terminal
  window — parent EOS logits over the last K frames before content end
  plus the stop frame, on retention replay rows — prevents the regression
  at a fraction of full-trajectory matching cost. This is the
  free-run-aware descendant of §28 parent-anchored EOS-logit matching.
  The §28 record sets a low prior anyone must beat honestly: GT-batch
  anchoring at λ=0.03 rescued PV500 caps at seed 11 (1 vs B3 10,
  p=0.0156, dose-responsive in λ) but **failed seed-23 replication**
  (caps 13 vs seed-11 1, p=0.000977; FINDINGS Lead A, SUPERVISED_TRACK
  §28 addenda). Any anchor claim here therefore requires both seeds
  pre-registered; a single-seed rescue is a known failure mode, not a
  result.
- **Matched control:** exact acquisition recipe, parent, dose (500 steps
  first), anchor weight 0, **both seeds 11 and 23** (the §28 replication
  failure makes single-seed arms inadmissible); secondary control:
  §28-form GT-batch anchor at matched weight (separates "anchoring works"
  from "terminal-window-on-free-run matters").
- **Falsifier:** paired Δpremature/Δlate vs control arm spans 0 at matched
  dose (INCONCLUSIVE ≠ success), or terminal anchoring holds retention
  EOS while TGT premature is unchanged *and* §28-form matches it — then
  the terminal-window specificity claim is dead and only the general
  anchor survives into Candidate 4.
- **GPU-h:** 2 arms × 2 seeds × 500 steps + P1 battery cells (TGT+RET)
  ≈ 3–4 total. Full 3000-step confirmation only if the 500-step screen
  is positive on both seeds with CI excluding 0.
- **Tonight?** No — training. Design is tonight-complete (this note).

## Candidate 3 — Hard-negative incompleteness replay

- **Hypothesis (H4-form):** the head never learns "content remaining ⇒
  do not fire" as a *free-run* invariant because training streams always
  end exactly at content completion (plus trail). Hard negatives —
  audio truncated mid-content with full text (must-not-fire beyond the
  truncation point), text extended past audio (must-not-fire), and
  complete-content-plus-silence (must-fire within K frames) — teach the
  suppression/rise pattern on the states free-run actually visits. This
  directly targets the §71 finding that under GT the head *does*
  suppress when content is missing (TRUNC_ONLY Δk3≈−10): the candidate
  claims that TF suppression does not survive closed loop without
  training on broken streams.
- **Matched control:** same recipe/dose with spliced-stream *counts*
  matched but negatives replaced by ordinary complete rows (compute-matched);
  plus the INDUCTION_PREREG-style killer controls for the negatives
  themselves: zero-splice TEXT_* pairs (negatives built by text
  perturbation with acoustics fixed — no splice artefacts), natural
  room-tone pauses as non-negative controls (a pause is not incompleteness).
- **Falsifier:** battery premature rate unchanged while TF suppression
  margins on the negatives improve (the §66 pattern repeating — TF
  gains that don't transfer closed-loop kill the mechanism claim); or
  splice-artefact control shows equal gains (the negatives taught splice
  detection, not incompleteness).
- **GPU-h:** negative-set construction is CPU (builder owed, reviewed);
  2 matched 500-step arms + dose readout ≈ 3–5.
- **Tonight?** No — training, and the negative builder needs review before
  it touches a training pool. Tonight-testable: the builder design and
  its artefact controls (CPU), which is the part most likely to be wrong.

## Candidate 4 — Functional EOS-trajectory distillation

- **Hypothesis:** matching the parent's full EOS logit *trajectory*
  (speech-region suppression profile + post-end rise) on the child's own
  free-running rollouts, regenerated periodically during acquisition,
  is the sufficient retention signal — stronger than Candidate 2's
  terminal window because mid-utterance suppression drift (near-crossing
  excursions, ANALYSIS §4: max pre-final within 0.1 logit of threshold on
  the worst gallery item) is itself a premature-stop precursor.
- **Matched control:** Candidate 2 arm at matched dose/weight (the
  terminal-only ablation is the control that makes #4 attributable);
  plain recipe arm as absolute reference.
- **Falsifier:** #4 ≈ #2 on paired rates (full trajectory buys nothing —
  stop at #2), or #4 holds EOS retention but degrades acquisition
  (q/dual gates) — then distillation is buying stopping with capability
  and the trade must be priced, not hidden.
- **GPU-h:** rollout regeneration machinery (no existing trainer path —
  new code, new review) + matched 1000-step arms ≈ 5–8 for the
  discriminating test. Highest cost, highest confounding surface.
- **Tonight?** No. This is the last candidate to spend on, and only if
  #2 shows a terminal-window effect that #4 could plausibly extend.


Order is discriminating-power-per-cost for the *first* test, not a claim
about ultimate efficacy: #1 is cheapest and most decisive about the head
hypothesis; #4 is the most general and the least attributable if it works.
