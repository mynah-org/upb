# Neon implementation-review reconciliation — §28 ANCHOR-EOS (2026-12-16)

Prompt `PROMPT_NEON_IMPL_20261216.md` (31,421 bytes, 6 excerpts, marker
confirmed). Raw: `NEON_RAW_IMPL_20261216.txt`. Verdict: **NOT-READY**,
3 blocking + 7 non-blocking + 5 questions. Disposition of each:

## Blocking

- **B1 (calibration autograd graph pinned): CONFIRMED, FIXED.** Calibration
  `native_loss3` call now wrapped in `torch.no_grad()`, loss tensor deleted;
  `model.train(); enc.train()` verified already active (acquire3.py:737)
  before the block. Test suite re-run green (65 tests).
- **B2 (λ calibration contradiction): CONFIRMED, FIXED by rule replacement.**
  Note corrected to λ·ratio semantics; `anchor_eos_weighted_ratio` telemetry
  added (test-pinned hand values); step-0 record demoted to fork-identity
  sanity check. λ no longer smoke-derived: §28 addendum preregisters
  λ=0.0012 from the measured B3@500 drift scale (anchor MSE 0.104, weighted
  EOS denom 0.00057 ⇒ weighted ratio ≈0.22, band λ∈[0.0005,0.0017]).
- **B3 (truncated anchor_terms in bundle): BUNDLE ARTIFACT, verified in
  source.** `objective3.py:186`: `.float()` on both logits,
  `e.sum().clamp_min(1)` present. No code change.

## Non-blocking

- NB1 telemetry schema mixing: FIXED — calibration record now written to
  separate `anchor_calibration.json` (still embedded in results.json).
- NB3 `0.0 * a_z` graph attachment: FIXED — z term added only when
  `z_weight > 0`; EOS-only mode no longer attaches the z graph.
- NB4 NaN/inf weights: FIXED — `math.isfinite` guard.
- NB5 limitation key gating: FIXED — emitted when `use_anchor`.
- NB6 test gaps: PARTIALLY FIXED — weighted-ratio and eos_weight=0 ratio
  tests added (65 green). Negative-weight/donor_share guards are in
  `main()` (monolithic); covered by code inspection + smoke, not unit test.
  Dropout-identity/gradient-flow: pre-existing `test_objective3.py` anchor
  tests (RNG invariance) still green; full new coverage deferred, stated.
- NB2 calibration batch composition: accepted as harmless under the
  fork-identity demotion (B2 fix).
- NB7 uncond anchoring asymmetry: CONFIRMED numerically — B3 defaults
  text_dropout=0.2/voice_dropout=0.2 (acquire3.py:122-123), eos_weight=0.1
  (:134), warmup=100 (:130). ~20% of replay rows anchored in text-dropped
  mode, ~4% both-dropped; donor rows unanchored. Recorded interpretation
  caveat for the §28 falsifier; guided-GT audit showed uncond drift is in
  fact the larger conditional-side shift @500 (−0.475), so dropped-row
  anchoring is not vacuous.

## Questions Q1–Q5 (verified in source)

- Q1: `n_donor` (acquire3.py:640) uses the identical
  `int(round(batch_size * donor_share))` as the guard (:404). [0,1] bound now
  explicitly enforced when anchor is on (added with NB4 fix).
- Q2: `add_language` builds its row on `old.device` (encoder.py, zero/mean —
  no RNG); teacher built at :545-558 before resume RNG restore is moot for
  RNG since construction consumes none. Device-safe.
- Q3: `use_anchor` ⇒ `use_teacher` (:423); `model.train()` at :737 precedes
  calibration (:750); teacher train mode set explicitly (:556). Eval loops
  do not pass anchor (calibration block is training-flow only, step==0).
- Q4: `rng_snapshot/restore` + flow RNG snapshot both wrap calibration and
  the teacher pass (objective3 anchor block); collate order preservation is
  pre-existing trainer behaviour exercised by all arms (unchanged here).
- Q5: B3 config defaults as NB7 above (text/voice dropout 0.2, eos_weight
  0.1, warmup 100); B3 command in `B3_ENTRIES_20261215.json` overrides none.

## Deployment

Fixed files deployed symmetric 2026-12-16: objective3 `615d5e46…`,
acquire3 `232add33…` identical on dgx/dgx2 (sha256 verified post-scp);
workers' prior copies were exactly repo HEAD. 6-step smoke
(`SA-E1-DGX-ANCHORSMOKE`, λ=0.0012) queued on dgx; arm gated on smoke output
read + this reconciliation. Neon verdict is review input, not approval;
training launch remains coordinator decision under §28 gates.
