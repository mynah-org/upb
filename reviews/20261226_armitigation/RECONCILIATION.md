# Neon reconciliation (2026-12-26 AR mitigation review)

Verdict: PROCEED WITH CHANGES (marker-confirmed, 2 files).
Accepted and applied in PREREG_V3 v3.1 before training:
- dual AR gate (vs parent AND vs FS0AR, median + aggregate), FS0AR
  improvement-masking flag;
- ka delta vs FS0AR, VOI-FA, coverage parity;
- PT/DE/ES collateral retention + replay-FA legs;
- sampler-law/exposure receipt (row-uniform, ~639 expected AR draws);
- overlap audit (0 filename/text/speaker overlap vs dev + ar500);
- D1000 sole primary checkpoint; partial-recovery stop rule.
Confirmed defect found by Neon arithmetic audit: v1 confusion
decomposition was top-12 truncated (summed +127 of +306); corrected
with full counters (ar_confusion_v2.json) and note corrigendum.
Rejected: none. Unresolved by design: paired cluster-bootstrap
CI-lo leg (ka_readout todo), H2 registered form, recognizer-domain
artifact hypothesis for AR (acoustic spot-checks would be needed;
class-targeted error pattern argues against crude global artifact).
