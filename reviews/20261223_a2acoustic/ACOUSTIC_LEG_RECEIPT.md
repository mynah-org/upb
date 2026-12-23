# §69/§69b acoustic-realisation leg — receipt (2026-12-23)

CORRIGENDUM 2026-12-23 (ledger S69-04): the CTC/LDA failures recorded
below were caused by a consumer-side viterbi state-encoding bug
(extended-state assumption vs STIT phone-index return), not by
recogniser calibration. Verdicts (INCONCLUSIVE-measurer, no acoustic
claim, sec.70 blocked) stand; stated reasons are SUPERSEDED. Fixed
locally with regression test; rerun = roadmap D0/D1 (DGX tonight).

Question (sec.68 follow-up): does A2 steering, SUPPORTED-directional at the
representation leg (probe_frozen), propagate to the waveform as realised
nasalisation? Locked rule (sec.69): the leg reads only if the measurer
calibrates on clean anchors first; measurer failure -> INCONCLUSIVE-measurer,
no acoustic claim either way. Material: existing wavs only (Gate-0B clean
anchors cfg9101; A2 C9/C2/C1/C3 cfg9201), no new generation, no GPU.

## §69 lv60 CTC contrastive measurer — INCONCLUSIVE-measurer

- Coverage 8/15 scored pairs (6 abstain on unmapped PT nasal phones in the
  lv60 vocab, 1 dropped).
- Calibration FAILED: clean_mod median M < 0 on total-LL and on both span
  variants (0/8 positive). The recogniser is not calibrated for PT nasal
  vowels. Steered-cell contrasts were not used for any selection decision
  (coverage-mechanics amendment total-LL/sign-consistency 75% was locked
  after the first run showed span-empty abstentions, before steered
  contrasts were read).
- Fallback PT grapheme snapshot (xlsr-53-portuguese 634ac655) downloaded and
  rejected: orthographic vocab cannot express the IPA contrast.

## §69b real-speech LDA probe (lv60 L12 segment-mean) — INCONCLUSIVE

Run on dgx1 CPU via cpu.sh (PID 1160702, started 04:05Z, output
`acoustic_probe_out.json`, reproduced locally in this directory):

- Probe training (real PT pool speech, speaker-disjoint hold-out):
  train 1296 segments, held 509. **Held-out AUC = 0.529** (gate >= 0.80
  FAILED). The L12 segment-mean front-end does not linearly separate nasal
  vs oral vowels in real held-out speech — the measurer fails before any
  synthetic-speech question arises. Probe verdict recorded by the script:
  `INCONCLUSIVE-measurer-training` path not taken; decision block below.
- Coverage on generated wavs: 4/15 pairs scored (anchors). Abstentions:
  empty_span 4 per source (same 4 items across all sources), unmapped or
  dropped 7. Decision verdict: **INCONCLUSIVE (INCONCLUSIVE-coverage)**,
  calibration block empty -> no gated readout.
- Descriptive only (NOT a claim; measurer uncalibrated): C1 > C9 in 3/4
  scored pairs; clean_mod > clean_host in 2/4. These values are recorded
  for measurer-development diagnostics and must not be cited as evidence
  of acoustic realisation.

## Leg verdict

**INCONCLUSIVE-measurer.** Both preregistered measurers failed calibration
(CTC contrastive on anchors; LDA probe on held-out real speech). The
acoustic leg therefore does not read SUPPORTED or NEGATIVE, and per the
locked sec.70 condition ("executed only if sec.69/69b SUPPORTED-acoustic")
**sec.70 held-out composition does NOT start**. The sec.68 result stands
exactly as recorded: causal control at the representation (interpolation
inside the trained PT contrast), rung (c) of the claims ladder; acoustic
realisation rung (d) remains untested.

## Decision-rule defects found (Neon consultation #2, adopted)

1. Sec.69's NEGATIVE-acoustic definition (CI95 contains 0 + sign
   consistency < 11/15) violates the house rule that an interval
   containing zero is INCONCLUSIVE, not negative. Corrected in sec.69c:
   NEGATIVE only via an equivalence bound (CI95 upper < 0.20 * G_ac).
2. Sec.69 SUPPORTED lacked an effect-size floor vs the clean-anchor gap
   G_ac and degradation/random-vector negative controls. Corrected in
   sec.69c (>= 0.25 * G_ac floor, muffling + norm-matched random controls,
   non-target-vowel preservation, dual alignment).

## §69c front-end sweep — no front-end locks (2026-12-23)

Sweep on real PT pool speech only (selection blind to steered cells;
`sweep69c.py`, output `sweep69c_out.json` in this directory): layers
{6,8,10,12,16,20} x pooling {mean, centre3}, LDA shrinkage-auto,
speaker-disjoint (md5 speaker hash %3). Locked rule: AUC >= 0.80 overall
AND >= 0.70 per vowel pair (n >= 30 held).

- AUCs: L6 0.579, L8 0.544, L10 0.554, L12 0.529, L16 0.545, L20 0.522
  (mean == centre3 at every layer). Best per-pair AUC 0.629 (L6, pair ɐ).
  **No front-end locks.** Leg remains INCONCLUSIVE-measurer; sec.70 stays
  blocked.
- Diagnosed failure mode: alignment span collapse. Median aligned vowel
  span = 1 frame (p10 = 1), i.e. segment-mean features are single-frame
  CTC-peak samples (mean == centre3 identically); nasal segments are
  58/1805 (3.2%, strong class imbalance); empty-span abstentions 1816,
  align abstentions 138. The bottleneck is the span extraction under
  lv60 CTC peaks on real PT, upstream of pooling/layer choice.
- Per the sec.69c preregistration, the candidate measurer of record is
  now blind human A/B listening on the 15 pairs (separate
  preregistration; execution needs human labelling, not queued tonight).
  A future §69d measurer iteration (peak-window features around the CTC
  peak instead of viterbi spans) is recorded as an option, not executed.

## Next

Sec.69c sweep executed (above): no front-end locked. Next measurer step
is blind human A/B listening on the 15 pairs under its own
preregistration (owner labelling pending), or a future §69d peak-window
front-end. No promotion anywhere; research cells only. The hardened
decide69c rule and scoring script (`acoustic_probe69c.py`) are ready for
whichever measurer calibrates first.
