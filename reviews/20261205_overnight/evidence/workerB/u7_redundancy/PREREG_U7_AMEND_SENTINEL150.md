# U7 sentinel amendment A150 (written 2026-12-04 ≈14:40 UTC, AFTER the original sentinel readout; before any new generation)

## Original result (preserved, unchanged)

- `out/U7S.{txt,json}` is the run U7-S-eval-20261204T141524Z: **NO_GO**.
- Arms a and c reached the bar. Arm b missed it: Kabyle q|k delta d +.364 [−.012, .717].
- That readout used 60 kab_q items. They contained 66 marked q tokens but only **9 plain k tokens**. The false-alarm
  term, and hence the CI of delta d, rests on those 9 tokens, so the CIs on the false-alarm deltas are ±.33.

## Amendment

- **Checkpoints.** The same sentinel checkpoints (step 1500, arms a b c d, base).
- **Items.** The same `eval_items.json`, with the kab_q and ar_q roles extended from 60 to the full 150 items per role.
  - This is the 150-item set already preregistered for the full in-language stage.
  - The first 60 items are regenerated with the same seed 11. Their tokens are the same items as in the original run,
    regenerated, not reused.
- **Scorer and rule.** The same scorer (`u7_score_inlang.py`) and the same readout and GO rule (`u7_readout.py
  sentinel`). Thresholds are unchanged: every core arm needs delta d ≥ .15 with lower 95 % bound > 0, and a false-alarm
  increase ≤ .15.
- **Host panel.** Reused from the original run (`panel_scores.json`). It does not enter the GO rule.

## Outputs, all reported separately

1. `out/U7S_A150.*`: all 150 items. This is the amended decision readout.
2. `out/U7S_A150_fresh.*`: only the 90 items not in the original 60. This is an independent replication on fresh
   items, reported regardless of outcome.
3. The original `out/U7S.*` stays as it is: the first look.

## Statistical caveat

This is a second look after a first look that failed. A GO is accepted only if BOTH of these hold:
- the 150-item readout gives GO;
- the fresh-90 readout has every core arm with delta d ≥ .15 point estimate.

This conjunction is the guard against selecting the look that passes.

A NO_GO, or a mismatch between the two readouts, triggers no full training. It is reported, and the decision goes back
to the coordinator with the independent review's input.

The full-training entries are NOT unlocked automatically by this job. Unlocking them is a separate, recorded
coordinator decision.

All sentinel checkpoints and raw results are preserved.

## Reclassification (2026-12-04 ≈15:45 UTC, before A150 finished; from the independent review)

A150 is reclassified as **EXPLORATORY**, not a decision instrument. Two reasons:
- It is a second look at an expanded version of the same panel after a failed first look, without a sequential
  design.
- Its fresh-90 subset keeps the same q-enriched mixture, so the plain /k/ estimand remains "k co-occurring with q".

The decision instrument for any full training is a standalone, separately preregistered U7S2: fresh disjoint
speakers, plain-only and same-context plain quotas of at least 30–50 independent plain units, token ids kept, and
missingness counted as failure. The original NO_GO (U7S) remains permanent.
