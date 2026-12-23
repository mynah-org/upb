# Neon consultation #2 — reconciliation (2026-12-23)

Bundle: `BUNDLE.md` (4 files, 21,188 bytes, marker confirmed in answer line
1). Answer: `ANSWER.md` (sanitised copy of `ANSWER_raw.txt`). Read-only
review; Neon grants no GO and none is inferred. Sec.69b result arrived after
the bundle was built (AUC 0.529, INCONCLUSIVE-coverage) and is reconciled
against Neon's Q2 design below.

## Confirmed (adopted)

- Q2 bottleneck ordering: geometry resolved at representation level by A2;
  measurer = immediate blocker; decoder propagation = largest unknown.
  Consistent with sec.69/69b outcomes.
- Sec.69 decision-rule defects (NEGATIVE-by-CI; SUPPORTED without G_ac
  floor/controls). Adopted into sec.69c; recorded in
  `reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md`.
- Sec.70 circularity: calibrating the measurer on B-language generations
  conflates measurer validity with model capability. Adopted: sec.70
  measurer must calibrate on real 3rd-language nasal speech (FR/PL) +
  real B oral speech. Sec.70 stays blocked regardless (leg INCONCLUSIVE).
- Q1 Rank-1 diagnostic (free-run decomposition + TRUNC_ONLY/RATE_SLOW)
  adopted as sec.71b; Q4 verdict (measurement roadmap now, architecture
  only conditionally later) adopted as the working position.

## New correction to sec.66 (confirmed on re-reading the receipt)

Neon flags, and we confirm: in FREEZE_TRUNC, Tend_manip == Tend_orig by
construction, so firing at d_orig ~= 0 with depressed logits does NOT
identify an elapsed-time component; a pure progress x acoustic-silence
detector predicts the same pattern. The sec.66 verdict "mixed
timer+progress, pure timer rejected" is therefore corrected to: **pure
timer rejected (freeze shifts firing +K exactly, both panels);
timer-vs-pure-progress NOT identified by sec.66 cells**; sec.71b
TRUNC_ONLY + RATE_SLOW are the discriminating cells. A corrigendum note is
appended to the sec.66 receipt record in SUPERVISED_TRACK; the sec.66
measured values are unchanged. Ledger S66 findings to be amended
accordingly (see build_ledger edit in the same commit series).

Also confirmed: pv FREEZE_TRUNC vs BASE window rates in the sec.66 receipt
compare 104 tail-sufficient items against the full-panel BASE without the
matched common-sample BASE rate — descriptive rates only, no verdict
rested on that comparison (medians/dlogits used common items via
q2_readout). Noted for sec.71 readout reporting discipline.

## Already known / consistent

- DELETE alignment-derailment reading (pt DELETE failed at Tend_manip too,
  dlogit -10.70) — partially noted in sec.71 context (silence starvation);
  the derailment framing is adopted for sec.71b interpretation.
- "Premature stopping" language for -13.9 frames: the sec.71 prereg text
  already frames free-run decomposition as open (rate vs truncation);
  wording tightened to "early stop vs Tend_GT clock" in sec.71b.

## Rejected with evidence

- Neon Q2 assumes sec.69b might calibrate on clean anchors (design treats
  pending result as open). Measured outcome: held-out real-speech AUC
  0.529 — the L12 segment-mean front-end fails on real speech itself, so
  the hardened sec.69b-with-controls design cannot be executed as posed.
  Sec.69c (front-end sweep on real speech, calibration-first) replaces it.
  This is a measured falsification of the front-end choice, not of the
  hardened decision rule.

## Not verified

- Neon did not read tf_eos.py source (bundle carried receipts/excerpts
  only); its Q1/Q4 mechanism claims rest on receipt numbers, verified
  above against Q2_FINAL_RECEIPT/A2_READOUT_RECEIPT values.
- Sec.71 cells were QUEUED/RUNNING at bundle time; Neon predictions are
  recorded against them neutrally (bundle pre-dates any readout).
