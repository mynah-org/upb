# EOS-by-construction architecture round — coordinator reconciliation

Date: 2026-12-29. Inputs: Helium round-1 design
(`HELIUM_DESIGN.md`, 123,918 bytes; stdout summary in
`HELIUM_ANSWER.txt`), Neon XHigh challenge (`neon/NEON_ANSWER.txt`,
FLAWED/SOUND-WITH-FIXES verdicts), Helium revision
(`HELIUM_REVISION.txt`, point-by-point concessions). Verified against
source by the coordinator; disagreements resolved below.

## What died, and why (all source/mathematics checked)

- **H-v0 (content-velocity ODE + Kalman fusion): WITHDRAWN by Helium.**
  Neon verified: velocity target from `consumed_counts` is a
  zero-inflated spike train (Gaussian NLL miscalibrated); `m_t*` mode
  labels cannot be constructed from consumed counts (CTC blanks occur
  inside vowels/fricatives, not only pauses); `z_cond[t]` is pre-sample
  while the target is through-frame; missing `P_t` propagation; the
  monotone clip ratchets overshoot permanently; the divergence alarm
  measures 1-step innovation, not cumulative drift; `H_tail` could
  certify still-speaking audio as COMPLETE_VERIFIED (fail-open).
  Helium concedes every point and adds: H adds no exit-path capability
  beyond G alone. Coordinator confirms the label facts in
  `upbn/progress_labels.py:19-58` and head inputs in
  `upbn/objective3.py:237,245` (linear on `z_cond.float()`, no `y_t`).
- **I-v1 (queue cross-attention as Pocket migration): WITHDRAWN.**
  Removing `t_emb` destroys the pretrained alignment machinery, shifts
  RoPE positions, keeps CFG voice asymmetry, and still needs G to
  prevent phantom cursor advance. Survives only as clean-room v2
  pretraining (I-v2) plus a 0-param probe (guided-attention
  regularizer on existing SA heads) that must run before I-v2 is even
  considered.

## What survived: M-R2 (converged independently by both reviewers)

- **Tier 1 — C3-R_cap+** (zero backbone changes): capped-remaining-phones
  label `min(L-c,12)/12` (constant end-resolution; fixes the fractional
  label's length scaling Neon identified) **plus** the existing
  fraction head for whole-utterance divergence (Helium gap-2: r_cap
  alone is blind before the last 12 phones); dual-regime hangover
  (short once complete); babble guard **without** ending-head
  precondition (Helium gap-1: ending positives are post-speech silence
  only, so Neon's original babble condition was backwards — corrected
  in both reviews' final form). `out_eos` leaves the stop path
  (Helium gap-5: `out_eos(z_cond)` is NOT a drop-in — threshold is
  calibrated on `z_guided`, cond branch never crossed in 2/18 factorial
  items; removal, not swap).
- **Tier 2 — G-50Hz-v2** (decoupled conjunctive auditor, optional):
  Viterbi-vs-Viterbi LLR, CTC softmax without SIL/GARBAGE (separate VAD
  head), acyclic tracks only, monotonic completion latch, causal
  rolling-buffer STFT, OOV wildcard with downgraded success label.
  Invariant across acquisition forks (audio-space), unlike Tier-1
  probes which need re-probing per fork (Helium gap-7; heads live
  outside EMA — EMA audit finding).

## Coordinator's own measured finding (prototype, this window)

Implementing the Tier-2 DP prototype (`g50_dp.py`) exposed a defect
present in Helium's round-1 G design as well: **in a standard CTC
lattice a skipped phone is free** — the s→s+2 transition lets a phone
vanish at zero cost, so clean-skip omissions are invisible to both
Viterbi LLR and Forward posterior (measured: omission sequence scored
identical to clean, Δ=0.0, before the fix). The prototype prices the
skip (`kappa_skip`, a minimum-duration log-prior) in Viterbi, Forward
and shadow tracks; with it, omission separates (LLR −3.1 vs −1.1) and
the latch's LLR floor blocks certification. `kappa_skip` magnitude is
a LAN calibration item on real references, not a tuned constant.

## Implemented this window (CPU-verified, synthetic-only)

- Controller preset **R** (M-R2 Tier-1): dual-regime `hangover_done=4`,
  `babble_guard_frames=5` → `FAILED_BABBLE`, `pause_budget=19f`
  (Helium's 1.5 s; Gate-0 calibration item), new reasons
  `FAILED_BABBLE`, `COMPLETE_VERIFIED`, `COMPLETE_PARTIAL_OOV_VERIFIED`.
  Legacy presets unchanged (hangover_done=0 default).
- `upbn/progress_labels.capped_remaining` (frame-start, k_cap=12 default).
- `reviews/20261229_arch/g50_dp.py`: acyclic known-text DP (constrained
  Viterbi + matched unconstrained + Forward + shadow repetition),
  monotonic latch with LLR floor, OOV wildcard excluded from LLR,
  downgraded success label. 8 synthetic tests incl. omission
  separation, pause invariance, scripted-vs-unscripted repetition
  handling, post-latch babble monotonicity, NaN fail-closed.
- Suite: 174 passed across arch/C3/preprocess/EMA/budget/objective3.

## NOT verified / deferred

Trained G-50Hz emission network (LAN Tier-2 step, offline falsification
before serving); r_cap <0.6-phone free-running accuracy (never measured
— Tier-1 Step-1 falsifier); Mimi intrinsic buffering lag (impulse test
owed); CPU latency of the DP at 50 Hz (Neon estimate 1.5–4 ms eager vs
Helium <0.5 ms — measure at LAN); I-0 guided-attention probe and I-v2
(clean-room pretraining budget decision, owner-level).
