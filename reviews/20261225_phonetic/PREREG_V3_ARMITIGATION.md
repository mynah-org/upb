# Preregistration v3 amendment — AR replay-protection arm (2026-12-26, revised pre-training)

Written BEFORE any training of this arm. Gates from PREREG_V2 /
DRAFT §4-5 copied unchanged. This amendment corrects its own first
draft (same evening, pre-training): the v2-frozen replay pool
(`replay_pvdeespt_trim.jsonl`, "identical to D3a") contains ZERO
Arabic rows (verified 2026-12-26: 3021 rows over sw/it/cs/pt/de/hi/
en/yo/es/xh). The registered H2 retention legs therefore ran with
no AR replay protection at all, while FS0 (same pool, no donor)
left AR at parent level — donor training without AR anchoring
degrades AR realization dose-dependently (S72-07).

## Hypothesis

AR degradation is an anchoring failure, not dilution of existing
AR replay (there was none) and not pure continuation drift (FS0
intact). Appending AR replay rows (disjoint from the AR retention
panel) to the identical pool restores AR protection at D1000 while
preserving ka ejective gains. Falsifier: AR stays degraded under
AR-protected replay (inherent donor/content conflict), or ka
recall collapses when AR rows enter the pool (share tradeoff).

## Arms (matched pair, single seed 23)

- Parent: SEQSTEP5D3AAR-S23/checkpoint_003000.pt (identical).
- Recipe: identical to KAEJ1 otherwise (VELDIST8, donor-share .25
  for KAEJ2; FS0-analog donor-share 0 for KAEJ2FS0; anchor-vel 1.0 /
  anchor-eos .01; steps 1000; saves 100/250/500/1000 for KAEJ2;
  FS0 saves 1000 only is NOT sufficient — matched saves
  100/250/500/1000 for both, --no-initial-save).
- Replay manifest (new): pvdeespt_trim (3021 rows) + AR train subset
  (deterministic stride sample of ar_train_full_written.jsonl,
  ~360 rows, receipted with sha256/counts; rows disjoint from
  ar_donor/dev.jsonl panel by construction — train file only).
  --replay-languages adds ar. Max-replay-rows 4000 unchanged.
- Donor: staging-ka1/ka_donor.jsonl + receipt (identical, KAEJ2 only).
- Run names: KAEJ2AR2-S23 (donor), KAEJ2FS0AR-S23 (control).

## Readouts and gates (D1000 checkpoints)

- ka panel (ka_panel.jsonl, frozen probes): lab/vel EJ recall
  (v2 leg >= .40 each) + ASP/VOI FA.
- AR panel (ar_donor/dev, seed 11): paired collapse-PER vs parent.
- Mitigation PASS form: AR median dPER <= +.01 (vs +.062 unmitigated,
  S72-07) AND lab+vel EJ recall >= .40 AND gen ASP-FA <= .10 AND
  FS0AR AR median dPER <= +.01 (control sanity).
- Falsifiers: AR recovers, ka recall < .40 (Pareto tradeoff —
  report honestly, no promotion language); AR unchanged (conflict
  hypothesis); FS0AR degrades (pool change itself harmful).

## Envelope

2 trainings ~1.2 GPU-h + ka/AR generations for 2 arms ~0.3 GPU-h;
CPU readouts. Formal budget at preregistration: 224.022/380 used,
155.97 remaining. New screen arm, not seed 2; H2 registered form
still NOT TESTED by this amendment (500-item dual-bulk panels
remain the promotion-path requirement).

## v3.1 tightening (Neon High review 2026-12-26, PROCEED WITH CHANGES)

Review: reviews/20261226_armitigation/ (prompt, raw answer, reconciliation
below in commit history). Pre-training receipts added:

- Sampler law (trainer source upbn/acquire3.py draw_replay + KAEJ1
  config): row-uniform (replay_stratified=False), 6 replay draws/step
  x 1000 steps = 6000 draws. AR expected draws under new pool:
  6000 x 360/3381 ~= 639 (~1.8 epochs over the AR subset).
- Overlap audit (worker CPU 2026-12-26): AR subsample vs ar_donor/dev
  panel AND ar500 manifest — filename overlap 0, normalized-text
  overlap 0, speaker overlap 0 (subsample 62 speakers, dev 34).
  Memorization-by-proximity falsifier closed at file/speaker/text
  level (same corpus domain remains, recorded).
- AR error decomposition corrected to full counters
  (ar_confusion_v2.json; class sums = PER totals exactly). Excess
  errors at D1000: VOWEL +155, STOP +68, PHAR +37, FRIC +18,
  UVULAR +13, LIQ +11, EMPHATIC 0 — broad, vowel-dominant.

Tightened PASS form (all at D1000, sole primary checkpoint;
100/250/500 diagnostics only):
- AR: median dPER vs parent <= +.01 AND vs FS0AR <= +.01 AND
  aggregate dPER (err/ref) vs parent <= +.015. FS0AR vs parent
  < -.015 flags active AR training (masking) -> verdict
  INCONCLUSIVE unless donor-vs-FS0AR <= +.01 also holds.
- ka H1: lab+vel recall >= .40 AND delta vs FS0AR >= +.30 (points;
  cluster-bootstrap CI-lo leg remains open), ASP-FA <= .10,
  VOI-FA <= .10, alignment coverage >= .50 (parent .57) with
  Manski bounds reported.
- Collateral: PT100/DE100/ES100 retention (paired median dPER
  <= +.01 each) + replay-FA on PT/DE/ES generations for KAEJ2;
  EOS cap rate <= .02 and duration-ratio median within +-0.05 of
  parent on AR and ka panels.
- Partial recovery (AR dPER in (+.01,+.03] with ka pass): Pareto
  report only; no share sweep under this amendment.
