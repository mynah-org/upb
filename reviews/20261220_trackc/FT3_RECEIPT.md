# FT3 scaled falsifier — patch-level receipt (2026-12-20)

Scaled TRIM25P falsifier: 13 aligned pairs, rotation donors
(next pair's capture), L12 alpha 1.0, creation+abolition = 26 cells.
Batch history: FT (staging panel, wrong base set) 24/26 preflight
refusals fail-closed + 2 applied (pair pt__2959_2564_000005);
FT2 (builder panel-replace no-op) 24/24 preflight refusals;
FT3 (capture panel ALL88/panel_items.jsonl) 17 PASS + 7 recorded
refusals by queue label. Builder defect class entered in ledger
follow-up; no generation ran under a wrong panel.

## Patch-level outcomes (patch_run.json audit, this receipt)

Applied COMPLETE (19 cells, frames 113-180, donor_mismatched=true
recorded): both directions for pairs 12865_000009, 2959_000005,
2959_000020, 2959_000024, 4367_000024, 4367_000121, 9217_000005,
9485_000003 (8 pairs); abolition-only 10250_000014, 9351_000077;
creation-only 9217_000031.
Refused FAILED (7 cells, donor exhaustion class, recorded in
patch_failures): 10250_000014 creation, 9217_000031 abolition,
9351_000077 creation, 9485_000004 both, 9485_000019 both.
No 240-frame cap breaches among applied cells (max 180).

## Probe readout (landed 2026-12-20, `ft3_compare.json`)

Mismatched Δprobe_frozen is uniformly −12…−39 (19/19 applied cells
negative, both directions) vs matched Δ mixed (−17…+11; creation
positive on pt__4367_3648_000121 +11.5 and pt__9485_6390_000003
+7.2). Mismatched creation never positive. Verdict: **same
off-manifold collapse pattern as falsifier-1** — third outcome:
donor identity clearly matters (wrong donor destroys the effect;
specificity NOT falsified) but whole-trajectory mismatch is too
destructive to confirm specificity (claims stay PROVISIONAL).
v2 span-only (same-utterance donor) is the decisive successor.
Refused cells (7) counted above, never dropped.

NOT verified: probe deltas (readout pending); any specificity
conclusion.
