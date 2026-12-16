# Neon co-investigator reconciliation — 2026-12-16 (E1 locus + §28 + Lead B)

Prompt: `PROMPT_NEON_20261216.md` (8 FILE blocks, 73,471 bytes, END OF INPUT
confirmed in line 1). Raw answer: `NEON_RAW_20261216.txt` (23,446 bytes, rc 0).
Classification per finding: CONFIRMED (adopted, evidence in bundle) /
CONFIRMED+EXTENDED (measured after the bundle was sent) / HYPOTHESIS
(testable, not adopted as fact) / DEVIATION (coordinator decision differs,
stated).

## Q1 — Cross-audit reading: PARTIALLY VALID / INCOMPLETE

- CONFIRMED: discrete labels saturate (parent broken on own trajectories
  46/50); conditional TF logits at the serving threshold are uncalibrated on
  generated trajectories (CFG-guided stopping + roundtrip/countdown offsets).
  Already in the E1 receipt §2.
- CONFIRMED: continuous paired end-margins rescue a real trajectory-independent
  conditional shift (−0.26 on GT) but are insufficient alone.
- HYPOTHESIS (Neon): `l_uncond` may have drifted upward, narrowing the CFG EOS
  contrast so `l_guided` drops more than `l_cond` — invisible to conditional
  margins. Test: guided-logit TF audit (l_cond/l_uncond/l_guided full traces,
  capped-stratified). Adopted as the next EOS measurement; tool extension
  launched 2026-12-16 (subagent, smoke queued by coordinator after).
- HYPOTHESIS (Neon): parent flow loss on Y_c (0.1465 < 0.1592 on Y_p) may be
  diluted by stretched/capped low-variance tail frames — stratify interior vs
  tail before reading Y_c as "in-manifold". Accepted as a reading caveat in
  the E1 receipt addendum; guided audit stratification covers it.

## Q2 — Grafts: HEAD & PARTIAL-ENCODER FALSIFIED; BB table adopted

- CONFIRMED: S1/S2/A2 inertness with S1 seam ≈ 0 (our receipt §1).
- ADOPTED as preregistered reading rule for BB0/BB1/BB2: Neon's 5-case outcome
  table (clean double dissociation / seam failure / 3a / 3b / clean double-null),
  requiring calibrated ΔPER alongside caps. BB0 conservatism (CTRL@2k is 4×
  further from W2; caps 5 vs 2 baseline) accepted: clean BB0 validates seam at
  500 steps; degraded BB0 is an upper bound only.
- CONFIRMED caveat (Neon): unswapped complement in every graft so far —
  `out_norm` (2), `flow_net` (66), parent rows of `cpe.lang_film.w`. If BB is a
  clean double-null, the next graft is the complement (`out_norm`+`flow_net`+
  sliced lang_film) BEFORE any §28 training claim about locus. §28 anchor
  itself is locus-agnostic (gradients flow to whichever module shifts the
  logit), so this caveat gates locus claims, not the anchor arm.

## Q3 — §28 ranking (a) > (b) > (c) > (d): ADOPTED

- (a) parent-anchored EOS-logit matching on replay batches = first arm;
  implementation requirement adopted: match BOTH conditioned and
  unconditioned-dropout passes with the parent's dropout mask (if trainer CFG
  dropout exists — to verify in implementation), λ calibrated so anchor loss
  ≈10–30% of native EOS BCE at step 0, then fixed and recorded.
- (c) bias-only rejected as first arm (symptomatic; S1/S2 falsified head locus;
  premature-stop risk). (d) duration penalty rejected (ill-posed under TF
  flow-matching without rollouts).
- Falsifier adopted verbatim in §28: TF drift eliminated (|Δ|<0.05 cond+guided)
  yet PV500 caps not rescued to gate, or caps pass only with FR/PV@2000
  regression → TF-visible EOS calibration refuted as the cap cause; pivot to
  free-running trajectory dynamics.
- Gate caveat adopted: PV@2000 macro is a regression guard, not a 4000-step
  rescue proof (PV4000 interior failure remains unlocalized; guided-TF on
  B3@4000 queued after the audit tool exists).

## Q4 — Lead B patching: criteria ADOPTED; early evidence EXTENDED

Neon causal-site criteria: (1) directional creation across 0 in mod→host,
(2) monotone α, (3) acoustic/alignment integrity, (4) multi-pair + D1 closure.
Measured AFTER the bundle (n=1 pair): mod→host scores +7.54/+8.42/+8.39/+4.21
at L0/L6/L12/L18 (clean host −1.88, clean mod +4.34) — criterion (1) met at
n=1 with overshoot beyond clean mod; α=0.5 monotone at L0 (4.34→1.77→0.70),
non-monotone at L18 (α0.5 −0.77 vs α1 +1.77) — criterion (2) partial;
(3) integrity unmeasured (non-target PER/duration pending); (4) MP2
(15 pairs × L6/L18 × both directions, per-pair entries) + D1 roundtrip queued.
Seam pattern (symmetric collapse toward 0) NOT observed at n=1. Site-pattern
priority mapping adopted (early-switch / late-only / distributed-prefix /
pure-seam → respective next moves); no architecture conclusion until (3)+(4).

## Q5 — Sequencing: ADOPTED with two stated deviations

- DEVIATION 1: Neon says hold voice claims until a speaker-leakage evaluator
  exists *in STIT*. We built the UPB-side instrument instead
  (`experiments/prosody/speaker_leakage.py`, 25 tests; embedder-agnostic core,
  RawNet3/VERSA recommended adapter, verdicts DESCRIPTIVE_UNCALIBRATED until
  per-language pair_cell calibration). Rationale: §27.1 F6 requires the check,
  not its repository; STIT pin has no speaker evaluator (verified).
- DEVIATION 2 (factual correction): D1 is not CPU-only — the roundtrip is a
  ~0.5 GPU-h entry (queued R1 after a brace-escaping WORKER_EXCEPTION on the
  draft, fixed and format-simulated); extract/calibrate/compare are CPU.
- STOP list adopted: no more discrete conditional-only audits, no more
  out_eos/partial-cpe grafts, no §28 training before BB + guided-TF, no blind
  4k sweeps, nasalization before quantity (panel ready: every cell ≥60/half).

## Not verified by this consultation

Any guided-logit number (tool extension in progress); BB outcomes (running);
MP2/D1 outcomes (queued); trainer-side anchor implementation (not yet written;
needs pure tests + independent source review before training per REVIEW_POLICY).
