# §69/§69b acoustic-realisation leg — receipt (2026-12-23)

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

## Next

Sec.69c measurer development on REAL speech only (-layer/pooling sweep,
speaker-disjoint; selection blind to steered cells), preregistered in
SUPERVISED_TRACK sec.69c. If no front-end calibrates, the leg stays
INCONCLUSIVE-measurer and a human-listening measurer (blind A/B on the 15
pairs) becomes the candidate of record. No promotion anywhere; research
cells only.
