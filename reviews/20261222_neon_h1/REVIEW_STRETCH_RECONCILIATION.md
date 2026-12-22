# Stretch wiring review — reconciliation (2026-12-22 night)

Review: `REVIEW_STRETCH.md` (OpenCode, `opencode/muse-ember-1.1-free#max`,
read-only wrapper; workspace hash unchanged, tools read/grep only).
Verdict: PASS WITH FINDINGS (F1–F10).

## Disposition

- **F1 (fire_during_insert censored→False)** — FIXED. Returns None when the
  insert segment is only partially observed and no fire was seen; True as
  soon as a fire is observed; False only when the full segment was observed.
  Pinned by `test_stretch_endpoint_censoring_kfields`.
- **F2 (mixed run COMPLETE with unapplied items)** — MITIGATED + readout
  discipline. Receipt now carries `n_stretch_unapplied`; traces carry
  `stretch_applied` per item. The paired readout denominator is restricted
  to `stretch_applied` items with Tend_GT ≥ 35 and unclipped; unapplied
  items are never pooled into a manipulation cell. (Failing the whole run
  for unjudged manifest rows would kill legitimate cells: the pv manifest
  has 2 no-speech rows.)
- **F3 (pre-insert identity check not in tf_eos.py)** — BY DESIGN, moved to
  the readout: the paired analysis compares `logits_exact[0..ins]` between
  BASE and each manipulation cell per item (must be exactly equal; report
  max |Δ| and exclude/report any divergent item). The smoke run verifies
  the mechanism empirically.
- **F4 (Tend_GT anchoring by convention)** — RESOLVED by construction:
  `build_items_gt.py` encodes `end_min = end_max = speech_end_s_est`
  (STIT `speech_bounds`, pin 8b9631f) and was verified against the Phase-0
  audit on dgx1: 124/124 judged filenames reproduced exactly (90 pv + 34
  pt, 0 mismatches; `report_pv.json`/`report_pt.json` in
  `~/upb-runtime/exp/nc1/TFEOS-S66/`). `speech_found` is now also carried
  into arm/trace records.
- **F5 (clipped items drift from Tend_GT estimand)** — readout discipline:
  primary denominator excludes clipped items (`trim_requested > tend_eff`),
  as in the v3 trim_frac paired design; clipped counts reported.
- **F6/F7 (test gaps)** — FIXED. Stream assembly extracted to the pure
  `stretch_stream` and pinned (freeze frame identity `gt[ins-1]`, K counts,
  freeze-trunc drops the LAST K tail frames, delete start/length, silence
  block verbatim + missing-block refusal). Plan tests now distinguish
  round-half-even from floor (Tend 54→D14, 51→D13), D from clipped
  `tend_eff` not request, asymmetric-end `ins`, freeze-trunc tail=K+1,
  delete boundary refusal, `logit_silence_k3/k6` clock indices, strictness.
  Suite: 87 passed (stretch + v3 + eos_replay).
- **F8 (stretch_plan not self-validating)** — FIXED: unknown kind and
  wrong frames matrix raise ValueError in the plan layer itself.
- **F9 (legacy n_trim_clipped mis-measures stretch runs)** — FIXED: the
  field now counts only kind-0 arms; stretch clipping is `n_stretch_clipped`.
- **F10 (permissive delete-without-frames, trim-content-end 0)** — ACCEPTED,
  estimand-neutral; noted.

## Deployment

tf_eos.py sha256 `feb16eab…` deployed to dgx1 `~/upb/experiments/r9/next/`
(queue verified idle, no RUNNING entries; hash verified after copy).
dgx2 deliberately NOT updated tonight (Pocket Duplex allocation; no UPB
runs there) — recorded asymmetry, to be closed when dgx2 next hosts UPB work.
