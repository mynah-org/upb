READ-ONLY PRE-QUEUE REVIEW (no tools; brief and concrete). Three small extensions would be queued tonight on two GPU workers that otherwise go idle after about 19:30 UTC (budget: 42 GPU-hours free; these cost about 5.5 measured hours). All reuse recipes, panels and evaluators that ran today. For each: GO / GO WITH FIXES (list, small) / DO NOT QUEUE (why). Check: is each worth its GPU time NOW given that the scientific review recommended calibrated identity re-scoring (CPU) before new training — is "make sure the audio exists" a sound reason? Are the readings decidable and free of forking paths? Any confound? For (b): is using the amended parent-referenced gate with parent 2's own levels correct, and is dropping the strength sweep acceptable? For the raw panels: is the reading rule sufficient?

===== docs/NEXT_CYCLE.md: Block C1 extensions =====
## Block C1 extensions for the night of 13 December (PRE-REGISTERED before the tables of `PXZS3` / `PXZS4`, of block C1-F and of anything below are opened; nothing below exists)
Both extensions reuse block C1's recipe, panels, evaluator pin and the AMENDED parent-referenced gate G2 (each
parent's own levels on these panels are read and written here before its arms' tables are opened); the registered
gates are reported beside the amended ones wherever both exist. No strength sweep in either (the flat encoder has
no modifier vector; for parent 2 the sweep is not needed to answer the question asked).
**(a) Flat encoder, seeds 3 and 4** — `PFZS3` (seed 20261211), `PFZS4` (seed 20261212), worker 2, block C1-F's
specification with only the seed changed. Why: the hybrid block has four seeds and the flat comparator two; the
hybrid − flat reading would compare a four-seed mean with a two-seed mean. Reading: block C1-F's three readings on
the FOUR-seed flat mean, "neither seed" read as "no seed"; the two-seed reading of C1-F is stated first, as
registered.
**(b) Block C1-P2: a second hybrid parent** — `PYZS1` (seed 20261209), `PYZS2` (seed 20261210), worker 2, block
C1's recipe from the independent hybrid parent **W2-HYBRID-P2** step 8,000 (sha256 `d6dd111c…`, copied from worker 1
and hash-checked before queueing) after a 6-step smoke. Why: every C1 result is seeds of ONE parent; this is the
only inexpensive estimate of parent-to-parent variation for the hybrid architecture. Reading (fixed now), on
held-out zˤ joint at strength 1, 2,000 steps, RAW, gates first:
- **REPLICATES ON A SECOND PARENT**: gates pass in both seeds, zˤ joint two-seed mean ≥ 60 with neither seed
  under 45, lane evidence not required (no sweep) — then "plain supervision produces the held-out pair" is a
  property of two independently trained hybrid parents (still one architecture, one language, one decode).
- **DOES NOT REPLICATE**: zˤ joint < 30 in both seeds with gates passed — the parent-1 result is parent-specific.
- **IN BETWEEN / NOT READABLE**: anything else / a failed gate in a VERIFIED run; stated with the numbers.
sˤ joint is reported beside each, descriptive. Earlier evidence on parent 2 (twin term, zˤ only held out, one
seed): marked 0.78, joint 90 of 150.
**Order of work stays as the scientific review set it**: the calibrated identity re-scoring of the existing
generations comes first on the CPU; these GPU runs only make sure the audio exists when it is done.
**Predictions**: (a) the two extra flat seeds fall in the same reading as the first two; (b) parent 2 REPLICATES
(joint 60-90 in both seeds).
`reviews/20261213_night/specs/spec_w2_c1x.json` (33 entries, about 4.5 h measured).


===== background: the gate amendment and block C1-F =====
### Block C1 — amendment of gate G2, written BEFORE the tables of `PXZS3` / `PXZS4` and of block C1-F are opened (13 December; scientific review `reviews/20261213_c1_gate/`)
**The defect.** G2's bars were taken from the plan's values without checking the parent on these panels. On the
untrained parent: plain s kept 35 of 45 (bar ≥ 36: the parent FAILS it), plain z kept 18 of 24 (bar ≥ 20: fails),
plain s judged marked 6 of 45 (bar ≤ 4: fails), plain z judged marked 5 of 24 (bar ≤ 5: no margin). A preservation
gate above the starting level asks for an improvement; with 45 tokens an arm with no degradation at all fails
"≥ 36" in more than half of the seeds. Only the plain-s bar failed in the open seeds because training happened to
improve the other three.
**What does NOT change.** The registered gates and the registered verdict: the two-seed outcome is NOT READABLE,
and the registered four-seed verdict is NOT READABLE as well (a VERIFIED seed failed a registered gate); the
pass / fail of `PXZS3` / `PXZS4` on the registered bars is reported with it.
**Amended G2 (parent-referenced; a SECOND verdict reported beside the registered one, labelled "post hoc for
seeds 1-2, fixed in advance for seeds 3-4"; the pair `PXZS3` / `PXZS4` is also stated alone, as the prospective
check):**
- preservation of a plain twin, per seed: kept ≥ parent − 5 of 45 for plain s (≥ 30) and ≥ parent − 3 of 24 for
  plain z (≥ 15), AND the exact one-sided McNemar test of a degradation against the parent on the same tokens does
  not reject at 0.05;
- four-seed mean kept ≥ parent − 2.5 for plain s (≥ 32.5) and ≥ parent − 1.5 for plain z (≥ 16.5);
- marking leakage, unchanged in form: plain s judged marked ≤ 4 of 45 and plain z judged marked ≤ 5 of 24 per seed
  (the arms must be at or under the registered bars even though the parent is not: a lost twin must not be a
  spilled modifier);
- G0, G1, G3 unchanged (G3 is an acquisition gate: being far above the parent is its point). The parent's own
  plain-k-judged-q count on the sub-panel is read and stated before G3's twin bar is applied.
- Block C1-F uses the same rule with the FLAT parent's measured levels on these panels, which are read and written
  here BEFORE its tables are opened.
The outcome thresholds (A, B, C1, C2) are untouched. A reading under the amended gate never replaces the
registered one in any summary: both are given.
**Next for this track, by the same review**: before any new training, calibrated identity re-scoring of the
generations that exist (`PXZS1-4`, then `PFZS1-2`, both parents, real speech) — every count above rests on the
exploratory greedy decode, including the 33 of 45 that failed the gate. A second hybrid parent or a 2,000-step
twin partner comes after that, by what the flat comparator shows.

## Block C1-F — the plain joint holdout with the FLAT encoder (PRE-REGISTERED 13 December, before any outcome of block C1 is read; nothing of it exists)
**Why now.** Block C1's written follow-ups name "the same holdout with the flat encoder under plain supervision"
for outcome A, for outcome C1 (swept) and for a four-seed C2 of cause (a): it is the comparator that says whether
whatever plain supervision does for a held-out pair needs the hybrid encoder. It needs no C1 result to be
specified, and worker 2 has no other reviewed Track C work for the night. Under outcome B (no composition) it is
reported as the flat reference of a negative result and decides nothing.
**Arms**: `PFZS1` (seed 20261209), `PFZS2` (seed 20261210), worker 2 — block C1's recipe exactly (`--scope joint
--max-donor-rows 3000 --max-replay-rows 3000 --flow-batch-multiplier 4 --twin-weight 0 --parent-weights ema
--exclude-donor-segments zˤ,sˤ`, 2,000 steps, saved at 1,000 and 2,000, stage `R6P`) from the flat control
anchor **W2-FLAT** step 8,000 (sha256 `43d28723…`, `docs/MODEL_REGISTRY.md`) instead of W2-HYBRID. A 6-step
smoke of the same recipe runs first and the trainings depend on it (the standalone runner has not trained a flat
parent before: if it refuses, the block stops there and nothing is concluded). No strength sweep: the flat
encoder has no modifier vector. Panels, RAW primary as in C1: zˤ, sˤ, ħ / q at 2,000; zˤ, sˤ at 1,000; parent
languages; zˤ on EMA. `reviews/20261213_night/specs/spec_w2_c1f.json`, 17 entries, about 2 h measured.
**Gates** (block C1's G0-G3 at strength 1, same thresholds, each seed): coverage ≥ 0.9 AND the training record
shows 1,218 donor rows removed; at most 8 of 146 zˤ-panel
generations at the cap; plain z judged marked ≤ 5 of 24 and decoded z ≥ 20 of 24, plain s ≤ 4 of 45 and ≥ 36 of
45; the seen q ≥ 40 of 109 with plain k judged q ≤ 2 of 16. A failed gate in a VERIFIED run makes the block NOT
READABLE, stated with the gate (a flat parent that does not acquire the seen q is itself a result about the
recipe, not about composition).
**Reading (fixed now).** Held-out zˤ joint (marked AND decoded z, of 150) and sˤ joint (of 57), two-seed means,
beside block C1's hybrid means on the same panels (four seeds by C1's amendment; its two-seed outcome beside them):
precedence: NOT READABLE is checked first, then the three readings. The 1,000-step panels, the EMA panel and the
parent languages are diagnostic: they trigger no gate and do not alter the 2,000-step RAW reading. sˤ joint is
reported beside every reading and is DESCRIPTIVE here (C1's sˤ thresholds are not mirrored: the readings below
rest on zˤ; a zˤ / sˤ disagreement is named, not classified).
- **FLAT COMPOSES TOO**: zˤ joint ≥ 60 with neither seed under 45 — then block C1's outcome A or C1, if it
  holds, is not a property of the hybrid encoder.
- **FLAT DOES NOT**: zˤ joint < 30 in both seeds — then a hybrid result of 60 or more is tied to the W2-HYBRID
  PARENT (one parent per architecture: not yet an architecture-level claim). Against C1's outcome C1 (hybrid
  composing only at strength 1.25 or 1.5) the comparison is unequal: the flat encoder has no such knob, and C1's
  line "the flat arm swept the same way" cannot be carried out.
- **IN BETWEEN**: anything else; reported, no architectural statement.
The hybrid − flat difference is read only when both blocks pass their gates; each architecture has ONE parent, so
parent-to-parent variance is not estimated (stated with every use). Earlier evidence of the same contrast with the
twin term: flat 7 / 26 / 17 joint against hybrid 80 / 25 / 65 (three seeds, 1,000 steps).
The contrast is flat against hybrid UNDER THE HYBRID-TUNED 2,000-step plain recipe (EMA fork, RAW readout), not
best flat against best hybrid: a flat parent may need other steps to generalise even when it acquires the seen q.
**Prediction**: flat passes the gates and the seen q; held-out zˤ joint 10-35 (FLAT DOES NOT or IN BETWEEN); the
flat arm marks the held-out pair in under 40 of 150.


===== docs/SUPERVISED_TRACK.md 14.2d =====
### 14.2d RAW panels of the curve at 3,000 and 4,000 steps (PRE-REGISTERED 13 December; evaluation only; from the scientific review `reviews/20261213_tracks/`, question 4)
Section 14.1 found that the averaged weights change the reading at 2,000 steps, in opposite directions in the two
seeds. The curve of section 16 was read on EMA only. Whether that reversal persists at the operating regime decides
nothing alone but is the measurement missing for the fork / export rule. Generations: `K0X` (worker 2) and `K0Xb`
(worker 1), RAW weights, steps 3,000 and 4,000: zˤ panel, full q panel, parent languages (12 generations;
`spec_w1_n2r.json`, `spec_w2_n2r.json`). Reading: block 14.1's rules, per arm and panel, raw against the EMA
panels that exist — "EMA CHANGES THE READING" when the gated verdict differs or the paired p < 0.01; the Swahili
change against the anchor is also read on raw weights (the EMA-window check of 16.1's third reading). No promotion
or recipe decision follows from it. Prediction: at 3,000 and 4,000 steps raw and EMA agree on the gated verdict
(both ACQUIRED) and Swahili's loss is the same on raw weights within 0.02.

