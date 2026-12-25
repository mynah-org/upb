# Ejective contrast measurer — status after Neon2 fix pass (2026-12-25 night)

Pipeline: pinned CTC recognizer used ONLY for span localization (collapsed
ids, fixed phone-index Viterbi); measurer = per-place linear probe on
mid-layer SSL hidden states (h16 primary) over span±1 frame. Honest name per
Neon2 Q5: "CTC-localized SSL probe", not recognizer-independent.

## Measured

- Binary EJ-vs-ASP: aspiration shortcut CONFIRMED (hull FA 0.86–0.93,
  cross-place AUC 0.065 inverted). `ka_probe_validate.py`, receipt
  `probe_multiclass_v1/v2` predecessors.
- Per-place multiclass EJ-vs-{ASP,VOI,HULLsame-place}, balanced training,
  DEV-calibrated threshold (FA_ASP<=.05), sentence-disjoint tri-split:
  real-test AUC lab .988 / cor .924 / vel .997; BA .955/.851/.971
  (`probe_multiclass_v3.json`).
- Codec RT tier (probe trained REAL, tested Mimi encode->decode):
  lab AUC .889 lo .831 BA .834 FA_ASP .107; vel AUC .981 lo .965 BA .933
  FA_ASP .125 (h16) / .014 (h20); cor AUC .818 lo .754 BA .699 — cor FAILS
  codec gates (lo>=.80, BA>=.75). FA_ASP at RT exceeds the .05 calibration
  criterion for lab/vel (h16). Receipt `probe_codec_v1.json`.
- Pooled real+RT training: lab RT FA_ASP .107->.036 (recall .64), vel
  .125->.056 (recall .94), cor unchanged FA .082 recall .38. Receipt
  `probe_fixes_v1.json`.
- Hull FA all-contexts (real-trained thresholds): 0.41–0.47 on n=746–1230
  per place — dominated by geminate/cluster contexts + cross-corpus
  channel; primary-context hull FA .125–.182 on n=26 total (underpowered).
  Deployment-relevant hull test = RT hull singleton stops (capture queued)
  + TTS-domain FA on generated PT stops (`tts_fa.py`, running).
- Span diagnostic: recognizer spans median 20 ms (1 frame); burst-fraction
  median 0.25 [IQR 0–0.5] all classes — acoustic battery features computed
  on 1-frame spans are uninformative (AUC ~0.51–0.72); h16 window (±1 frame
  = 60 ms) remains local but coarse. Acoustic corroboration tier NOT
  established; do not cite it.
- Place identity among EJ: 99.4% (h16) — place is separable; laryngeal
  mark is the hard axis.

## Claim ceiling until RT-hull + TTS-FA + SV audit

Marking-level separation of ejectives from same-corpus twins
(sentence-disjoint) is supported for lab/vel; coronal is borderline at
codec tier. Cross-corpus hull validity and speaker-generalization are
UNVERIFIED. No acquisition readout may use this probe as a confirmatory
gate until: (1) RT-hull FA measured, (2) TTS-domain baseline FA measured,
(3) pseudo-speaker audit (SV embeddings) upgrades splits or the ceiling
stays sentence-disjoint PROVISIONAL.

## Next CPU items (queued tonight)

1. RT hull audio (es singleton stops through Mimi) -> FA at frozen
   real-trained thresholds + pooled-trained thresholds.
2. TTS-domain FA on generated PT plain stops (`tts_fa_v1`).
3. SV pseudo-speaker clustering for FLEURS ka (frozen recognizer utterance
   embeddings as interim; ECAPA-class model if downloadable) -> re-score
   worst-class metrics under pseudo-speaker-disjoint split.
