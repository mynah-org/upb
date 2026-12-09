# Independent review request — UPB campaign R9, day of 2026-12-09

You are an independent research reviewer. You reviewed this project on 2026-12-06
(`upb/PREVIOUS_NEON_REVIEW_20261206.md`). Today's campaign ("R9") tried to verify your findings, repair the
UPB-native inference and training contract, and test several of your proposed mechanisms. We want your honest,
critical opinion of today's work. Do not confirm our conclusions out of politeness: where the evidence does not
support a statement in our records, say so and cite the file and line.

This directory is a read-only bundle. Read files; do not run, modify or create anything, and do not use the network.

## What is here
- `upb/NEXT_20261209_campaign_R9.md` — the chronological campaign log of today (decisions, results, incidents).
- `upb/NEON_VERIFICATION.md` — our verification of your 2026-12-06 findings.
- `upb/RECOVERY_READOUT.md`, `WAVE1_READOUT.md`, `WAVE2_READOUT.md`, `EOS_INVESTIGATION.md`, `ACQ_READOUT.md` —
  result readouts (historical checkpoint recovery, matched foundation arms flat_v2 / hybrid_v3 / shuffled / atomic,
  end-of-speech cap investigation, Kabyle capability-acquisition screen).
- `upb/STIT_CAPABILITY_MATRIX.md`, `stit/phonetic-backends.md` (see §7 for today's ZIPA / Allophant calibration),
  `stit/src`, `stit/runners`, `stit/tests` — the evaluation toolkit work (STIT) and its new phone-recogniser backends.
- `code/upbn` (trainer / model code), `code/experiments_r9` (today's experiment, evaluation, queue and recovery scripts).
- `upb/GIT_LOG_TODAY.txt`, `stit/GIT_LOG_TODAY.txt`.

Several experiments are still running tonight (hybrid acquisition arms, a longer-dose acquisition arm at 2K/4K steps,
seed-variance runs for the stopping problem, wave-2 atomic arm, reduced-LR recovery forks, REPA arms, rolling
checkpoint smoke). Treat missing results as missing, not as negative.

## What we ask
1. **Verification of your earlier review**: is `NEON_VERIFICATION.md` fair? Which of your findings did we confirm,
   refute or leave untested, and did we misread any?
2. **Scientific validity of today's results**: for each readout, are the conclusions supported? Look for confounds,
   underpowered comparisons, evaluator circularity, selection on invalid evaluations, leaks between prompt and
   target, shared-noise-seed artefacts, and conclusions drawn from teacher-forced loss or aggregate PER alone.
3. **Architecture hypotheses** (schema v3 / hybrid encoder, shuffled control, atomic baseline, compositional
   modifiers, contrastive voice independence, training-only phonetic grounding / REPA): given today's evidence,
   which are worth continuing, which should be dropped, and what is the single most discriminating next experiment
   for each?
4. **Kabyle acquisition**: the uvular stop was not acquired at 1K steps while twin false alarms fell. Is our reading
   right (reduced false alarms alone is not acquisition)? What are the most likely causes and the cheapest tests
   that separate them (dose, encoder vs backbone scope, data, probe validity, label path)?
5. **End-of-speech / cap problem**: critique the investigation and propose what to test next.
6. **Evaluation methodology (STIT)**: critique the calibration design (thresholds, real-speech calibration,
   database vs reference-conditioned inventory for Allophant, prefix segmentation, independence of recognisers
   from SSL-aligned training, OmniASR content check marked UNCALIBRATED). What is still missing before any of these
   cells may gate a scientific claim? Any defects in the code under `stit/`?
7. **Code review** of `code/upbn/train.py` (exact resume, rolling checkpoint) and the recovery tooling
   (`code/experiments_r9/qrecover.py`, `power_recover.sh`): correctness risks, especially anything that could make a
   resumed run silently differ from an uninterrupted one.
8. **Process**: what did we do today that a careful reviewer would object to (gates weakened, verdicts overwritten,
   over-claims, wasted GPU time)? What would you do with the next 24 GPU-hours on two machines?

## Output
A single Markdown report: executive verdict (10 lines), then numbered findings ordered by severity, each with
evidence (file:line), your confidence, and a concrete action. Separate clearly: ERRORS (we are wrong), RISKS
(unproven), AGREEMENTS, and NEW IDEAS. End with a prioritised experiment list for the next 24 hours.
