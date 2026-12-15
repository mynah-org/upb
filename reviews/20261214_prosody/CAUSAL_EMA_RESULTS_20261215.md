# EMA causal prosody suite — completed exploratory readout

Date: 2026-12-15. Status: **EXPLORATORY_COMPLETE; no promotion**.

## Operational closure

The first dependent readout attempt is preserved as `NO_RESULT`: the worker had
an older copy of `run_causal_readout.py` and rejected the valid no-event
identity controls under the old contract. This was an operational deployment
failure, not a model verdict. The local tested script was redeployed and its
SHA-256 was checked on `dgx2` before retry:

`bbdd10ce2bc1f7a7b87e16f1dc59576131babbbf90a727ba6b67f971b1593d16`

The retry completed with `EXPLORATORY_COMPLETE`, `control_failures=[]`, and
readout SHA-256
`095501bf113382c8c7931f193afdaa10640b20a783a345a566f94179ff0c9bee` at
`~/upb-runtime/exp/prosody/A1-causal-readout-feb7464a-r1/readout.json` on
`dgx2`. All five generation arms and the multi-seed baseline completed; all
six STIT reports returned `PASS` with exit code 0. No training was launched.

## Measured

- The typed channel is causally active on the modified rows at seed 11: all
  applicable identity controls are sample-identical (`max_abs_diff=0`), with
  109/109 shifted no-op rows, 48/48 type-swap no-event rows, and 49/49
  unknown/null controls unchanged. This establishes an input-conditioned
  waveform response, not human-like prosody.
- Removing internal boundary labels produces a large exploratory RMS signal on
  the 18 internal-event rows: boundary hit rate falls from `0.6389` to `0.1389`
  for `null_known_true` and `0.1944` for `unknown_boundary`. The direct
  `unknown_boundary - null_known_true` contrast has 78 event-bearing rows and
  48 exact no-event controls; all no-event deltas are zero, while event-row
  mean absolute deltas are nonzero. All event-row medians are zero, however.
- Position shifting disrupts the original pause locations but does not show
  directed relocation to the shifted target. The preregistered distance
  interaction is `-0.0584` on 11 paired rows, but the arm is actually farther
  from the shifted target (`0.1024`) than baseline (`0.0933`). The position
  result is therefore not evidence of controllable relocation.
- Type-swap is a weak placebo-like perturbation in the identifiable strata:
  `minor_only` is absent, `major_only` is final-only (`n=61`), and the mixed
  `n=18` stratum confounds internal and final swaps.
- Seed variation is much larger for aggregate timing: seeds 29/47 produce
  18 max-frame hits and about `+0.77–0.83 s` mean duration relative to seed 11.
  This makes pooled duration and EOS conclusions fragile until the seed/EOS
  anomaly is audited.

## Evidence level and limits

This is **exploration**, not confirmation or a publishable result. The STIT
pipeline executed successfully, but the instrument uses an uncalibrated
peak-normalized RMS envelope (`calibrated_vad=false`, `word_alignment=false`)
and the suite has no forced alignment, calibrated VAD, ASR/phonetic fidelity,
confidence intervals, missing-sample bounds, or human listening. One
`null_known_true` output hit the frame cap. The full readout contains STIT
reports; the independent Neon bundle intentionally omitted their bulky
per-observation section, so Neon’s “STIT not verified in the excerpt” is a
review-scope limitation, not evidence that the STIT stage failed.

## CPU follow-up on the EOS anomaly

The saved-output audit was run read-only through the worker CPU wrapper after
verifying the deployed script hash
`97f90231dc33ccf2ef5957ff32eebf71e2b9757b50b832574faeac60098de7de` against
the local revision. The multi-seed seed-11 records match the existing A1 EMA
baseline on all 127 common rows and all checked fields, including waveform
SHA-256, frames, duration, cap flag and filename (`seed11_identity_pass=true`).
The EOS anomaly is therefore not explained by a seed-11 staging mismatch:
seed 29 has 10/127 frame-cap rows (1 cs, 2 xh, 7 yo), seed 47 has 8/127
(1 cs, 1 en, 2 xh, 4 yo), while seed 11 has 0/127. This makes the large
seed-dependent timing variation a real observed property of the saved
generation conditions, although its mechanism (EOS tail, sampling, or another
decoder interaction) remains unresolved.

## Decision

The result supports only the narrow statement that typed internal boundary
presence can affect this A1 generation under the tested decoder and that
removing it often removes an RMS-detected low-energy interval. It does not
establish semantic boundary-type control, localized pause relocation,
boundary-knownness semantics, phonetic preservation, or human-like prosody.
No checkpoint is promoted and no new training is proposed from this readout.

The smallest useful next test is CPU-only forced word alignment/ASR plus
calibrated VAD on the existing cap-hit rows and the 18 internal-event rows. A
future GPU probe should use separated early/late internal boundaries across
seeds 11/29/47 and measure continuous inter-word gaps at both sites.

Independent scientific review: `NEON_CAUSAL_RESULTS_REVIEW_20261215.md`.
