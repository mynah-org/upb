# Wave 2 readout (campaign R9), parents

Recipe selected by wave 1 (`W1-DROP`, EMA, cfg 2), admitted pool, matched exposure. One parent per worker:
`W2-HYBRID` (hybrid_v3, worker A) and `W2-FLAT` (flat_v2, worker B). Evaluator `upb-native-eval/2`, panel
`panel_test8.jsonl`, 404 generations per condition at the final step (188 at the half step: a different row
subset, not comparable with the final rows). Mean PER over cs, en, it, sw, xh (registered recogniser).

## Parents, final step (appended 2026-12-09 17:40 UTC)

| parent | weights | cfg 1 | cfg 2 | unseen cfg 2 | cap cfg 1 / cfg 2 | long cfg 1 / cfg 2 | dur ratio cfg 1 / cfg 2 |
|---|---|---:|---:|---:|---|---|---|
| W2-HYBRID | raw | .338 | .257 | .258 | .347 / .176 | .470 / .265 | 1.48 / 1.05 |
| W2-HYBRID | EMA | .336 | .254 | .255 | .158 / .057 | .317 / .116 | 1.27 / 1.00 |
| W2-FLAT | raw | .321 | .254 | .257 | .094 / .052 | .248 / .129 | 1.24 / 1.02 |
| W2-FLAT | EMA | .334 | .253 | .258 | .109 / .045 | .235 / .109 | 1.25 / 1.00 |

Half step, raw, 188 generations: HYBRID cfg 1 .343 / cfg 2 .227; FLAT .329 / .223.

Readings:

1. The two encoders are indistinguishable on the registered score at the selection setting (EMA, cfg 2: .254
   vs .253; per language within .01). No evidence here for or against the v3 schema; the deciding comparisons
   are the shuffled control, the held-out combinations and the acquisition chains.
2. Stopping is the visible difference. HYBRID raw weights run to the frame cap in 17.6 % of cfg 2 generations
   and 34.7 % at cfg 1 (FLAT 5.2 % / 9.4 %); EMA brings HYBRID to 5.7 %, still above the wave-1 baseline
   (about 1 %). Both parents stop worse than the 2,528-row runs: a regression of the larger pool or of the
   longer schedule, to be separated before a parent is called healthy. Capped generations inflate PER through
   insertions, so part of the cfg 1 number is a stopping number.
3. cfg 2 better than cfg 1 by about .08 in every cell; language id (true vs null) no effect (raw, at most
   .008); unseen sentences equal to all sentences.
4. Limits: one seed per parent, one recogniser (an independent readout with ZIPA is available on CPU and not
   yet run on these directories), hi / rw / yo exploratory.
