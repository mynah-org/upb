# Measures M1-M4: the coordinator's evaluation of the implementing agent's first run (13 December 2026, late)

The run's own reports, code, tests and tables are on the LOCAL branch `measures-20261213` (commit `1d84eb4`, not
pushed: its per-item tables are 4 MB and carry row identifiers — whether they are published, trimmed first, is an
open item). This file is what the next agent must read before using any of those results.

| measure | the run's verdict | evaluation | status to use |
|---|---|---|---|
| **M2 stop forensics** | "ALIGNMENT FAILURE: progress conditioning ahead of trim" (1 SILENT TAIL, 5 STALL, 6 BABBLE of 12 capped items) | **NOT ACCEPTED — do not act on it.** (a) WRONG PANEL: all 500 items are Kabyle (`language: kab`), not the parent-language panels the specification names; the seven capped `G1-RAW` items are a model generating a language it was never trained on, and Yoruba — where the stop failure is known — was not examined. (b) THE CLASSIFICATION RULE IS DEFECTIVE, and the defect is in the specification, not in its execution: "speech after the text's end" had no margin, so items whose estimated speech ends 0.1 s after the last expected phone and is followed by MORE THAN TEN SECONDS of non-speech were classed BABBLE; "final phone not reached" was classed STALL although speech had ended seconds earlier. In the run's own table, in all 12 capped items the estimated speech ends between 0.9 s and 8.8 s of a 19.2 s file. Read with a margin, these are 12 long silent tails — the opposite branch. | M2 as run: INVALID FOR DECISION (kept, not edited). What the table does show, EXPLORATORY: on that Kabyle panel every capped item is a silent tail of 10 s or more after speech has ended. |
| **M1 codec ceiling** | probe: q 0.790 real → 0.688 after the codec round trip (paired interval [−0.130, −0.074]): CEILING; zˤ 0.577 → 0.569 and sˤ 0.124 → 0.113: NO CEILING; overall UNSUPPORTED because the ordinary recogniser fails its validity gates | ACCEPTED as EXPLORATORY, with two remarks. The codec costs q about 13 % of its probe rate: the target for q becomes the round-trip rate (about 0.87 of real speech), and the model's gap to it (120 of 434 against about 227) remains mostly a model gap. The ordinary recogniser's q recall falls from 0.86 to 0.30 through the codec — a much larger effect on an instrument that is not valid for Kabyle; it is a warning that this recogniser is fragile on codec output, which bears on every recogniser-based number for generated audio. sˤ: the probe finds it on only 12 % of REAL tokens — the probe is not valid for sˤ, so every sˤ count of block C1 (19-24 of 57) rests on an instrument that fails on real speech. | q: CEILING (provisional, probe only). zˤ: no ceiling. sˤ: UNSUPPORTED — probe invalid on real speech; this must be carried into the C1 reading. |
| **M3 Swahili confusions** | UNSUPPORTED (the second arm has three truncated items); first arm: shared types +0.057 [0.026, 0.088] on 668 tokens, others +0.012 [−0.060, 0.083] on 84 | ACCEPTED as UNSUPPORTED, and the measure as specified is UNINFORMATIVE: with a threshold of 50 donor tokens, 668 of 752 Swahili tokens are "shared with Kabyle", so the split cannot separate symbol interference from a diffuse loss (the "other" interval spans both). | UNINFORMATIVE as designed. A better split (by measured acoustic distance between the two languages' realisations of a symbol, `PLAN.md` 12.1 d) is a design task, not a rerun. |
| **M4 corpus and speakers** | no speaker above 50 %, no panel speaker in training; clean tokens in the Kabyle donor: q 536, zˤ 164, sˤ 50; corpus attribution UNSUPPORTED (no source field) | ACCEPTED. Flags in force: zˤ and sˤ have fewer than 300 clean tokens (sˤ: 50) — attached to every claim about them. To check before reuse: a mean signal-to-noise of 71.6 dB for a crowd-sourced corpus is implausibly high (gated or denoised audio, or an estimator at its ceiling). | flags as stated; the signal-to-noise figure NOT VERIFIED. |

## What this changes in the branch table (`PLAN.md` 10.2)
- Rows 3-4 (stop): NOT TRIGGERED. M2 is to be re-specified and re-run as **M2b** before either row is used. Fixed
  now, before any rerun: panels = the parent-language panels of the specification (and the Kabyle panels only as a
  separate, labelled stratum); primary measure = energy-based, recogniser-independent — time from the estimated end
  of speech to the end of the file — for EVERY item of every language; classes: SILENT TAIL = estimated speech ends
  at least 2.0 s before the end of a capped file; BABBLE = at least 1.0 s of estimated speech after the last
  expected phone's end; STALL = fewer than 80 % of reference phones recognised AND estimated speech continuing to
  within 1.0 s of the cap; the recogniser-based classes only for languages where the recogniser is valid, others
  UNSUPPORTED; thresholds of the original rule (70 % / 30 %) unchanged. The original M2 outcome stays on record.
- Rows 1-2 (codec): row 1 applies to q with the status PROVISIONAL (probe only): q's target is the round-trip rate;
  no codec question is escalated on this evidence alone. sˤ leaves every gate until a valid probe exists.
- Rows 5-6 (Swahili): NOT TRIGGERED by M3. Block R1's reading and, with the owner's GO, the replay-only arm `C-0`
  remain the way to decide.

## What this says about the handover (the reason this file exists)
The implementing agent executed carefully — fail-closed joins, a self-review with fixes, honest UNSUPPORTED
verdicts — and applied a frozen rule literally. It did not notice that the rule's outcome contradicted its own
table (ten seconds of silence labelled "babble"), nor that the panel was not the one specified. Two rules follow
for every later measure: (1) before a frozen rule is applied, the agent states in one paragraph what the raw table
shows in plain terms; if the rule's outcome contradicts that description, it stops and asks for a scientific
review instead of selecting a branch; (2) the first lines of every report name the panel, the languages and the
item counts actually used, beside those specified. A frozen rule protects against moving thresholds after the
fact; it does not make a mis-specified rule true.
