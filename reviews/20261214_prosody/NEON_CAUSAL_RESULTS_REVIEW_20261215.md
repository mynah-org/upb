# Neon High review — completed EMA causal readout

- Reviewer: Antigravity `agy`, model `gemini-4-neon-high`, effort high, plan mode.
- Bundle: preregistration, prior Neon code review, and a sanitized exact-result
  excerpt; 3 files, `85,854` bytes, marker confirmed.
- Raw answer SHA-256: `f3df2b97a1432ad34a98253dc1d524cfea300be19d3ea02d1e6595dc61aaf1a1`.

## Verdict

**Exploratory mechanism signal for boundary presence only; localized
relocation, type specificity and knownness mechanism remain unestablished.**

Neon independently agrees that the strongest result is a causal response to
boundary presence/removal on internal RMS pause diagnostics, provided it stays
at exploration level. It does not support a claim that shifting a boundary
relocates a pause: the negative distance interaction is driven by degradation
at the original site, while the shifted-site distance is slightly worse than
baseline. Type sensitivity is not identifiable for pure minor-to-major rows,
and the mixed stratum confounds internal and final changes.

Neon flags the multi-seed EOS anomaly as the main risk: 18 frame-cap hits and
large trailing-duration shifts at seeds 29/47 dominate aggregate timing. It
also flags the single cap hit in `null_known_true`, the uncalibrated RMS/active
span heuristic, pooled metrics without paired intervals or missing bounds, and
the absence of forced alignment/ASR/phonetic checks from the supplied excerpt.

The review recommends a zero-GPU prerequisite on saved audio: verify the
seed-11 identity inside the multi-seed output, inspect all cap-hit rows, and
run forced word alignment/ASR plus STIT/calibrated VAD on the existing 18
internal-event rows. Its smallest discriminating future GPU probe is a
three-condition early/late/no-internal design across seeds 11/29/47, with
continuous inter-word gaps measured at both target sites.

## Reconciliation

The reviewer’s statement that STIT was absent is **partially correct only for
the review excerpt**: the excerpt deliberately removed bulky per-observation
STIT data. The worker readout itself records six STIT reports, each `PASS`
with exit code 0 and 3,429 observations per single-arm report (10,287 for the
multi-seed baseline). Therefore this is not an operational STIT failure, but
the missing calibration/alignment remains a real scientific limitation.

No Neon recommendation is treated as an authorization or as confirmation.

## Follow-up verification

The recommended zero-GPU seed check was completed after the review. A
worker-CPU audit found 127/127 common seed-11 rows and zero differences in
waveform hash, frames, duration, cap flag or filename. It also enumerated the
cap rows: 10 at seed 29, 8 at seed 47, and 0 at seed 11. Thus the seed/EOS
anomaly is not a seed-11 staging mismatch; its causal mechanism remains open.
