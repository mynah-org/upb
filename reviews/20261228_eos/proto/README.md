# Prototype: causal evidence-gated monotonic tracker

Synthetic-only reference logic for candidate C
(`../EOS_CANDIDATE_MECHANISMS.md` §4). Not an evaluator, not serving
code, no UPB checkpoints involved.

- `monotonic_tracker.py` — forward-only cursor over target units.
  Advances only on sustained log-margin evidence for the next unit,
  freezes on silence (pause frames consume no stall budget), never
  skips, verifies completion only after the final unit is evidenced,
  flags post-completion differing-class speech as extra. A soft
  forward-filtered distribution is reported as a diagnostic only;
  verdicts come from the hard evidence-gated cursor. Fail-closed on
  empty targets, width mismatches, non-finite input.
- `test_monotonic_tracker.py` — 10 scenarios mirroring the measured
  failure modes: clean completion, silent truncation (must never
  verify), wrong target, pause freeze, missing middle unit
  (suspect, no skip), rate warp, babble tail, weak-margin evidence,
  strict causality (prefix consistency), fail-closed validation.

Run (either):

```
python3 reviews/20261228_eos/proto/test_monotonic_tracker.py
python3 -m pytest -q reviews/20261228_eos/proto/test_monotonic_tracker.py
```

Observed 2026-12-28 (Mac): 10/10 pass both ways.

Limits: posteriors are synthetic templates. Real Mimi-latent emission
quality (RT→GEN collapse, map §2.8) is the open burden and is NOT
addressed here. Repeated-final-unit babble after completion is
indistinguishable at this granularity (needs a duration model).
Budgets/margins are config knobs; no calibration claim is made.
