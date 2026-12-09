# Wave 1: recipe isolation (campaign R9, 2026-12-09)

Four trainings of the `flat_v2` arm (same seed) with trainer revision 2, 32K exposures each on the base
corpus (2,528 rows), one change at a time from the historical recipe; dev readout on 94 rows x 2 seeds (188
generations per cell), true language, last evaluated step. Score = mean PER over cs, en, it, sw, xh (the
languages whose real-speech floor passed in every evaluation). Selection rule fixed before any result existed
(`experiments/r9/v2/select_recipe.py`): lowest admissible score, ties within .01 go to the arm closest to the
historical recipe.

| arm | change from the historical recipe | raw cfg 1 | raw cfg 2 | EMA cfg 1 | EMA cfg 2 |
|---|---|---:|---:|---:|---:|
| W1-REPRO | none (contract repairs only, no dropout) | .301 | .268 | .305 | .257 |
| W1-DROP | + text / voice dropout | .314 | .273 | .309 | **.236** |
| W1-DROPFBM | + dropout + flow-batch multiplier 4 | .344 | .286 | .326 | .270 |
| W1-R9 | + dropout + multiplier 4 + backbone lr 5e-5, batch 16 (2K steps) | .331 | .304 | .322 | .296 |

Selected for wave 2 (both machines agree, worker A adopted worker B's file): **W1-DROP, EMA weights, cfg 2**
(`--batch-size 8 --flow-batch-multiplier 1 --lr-backbone 1e-5 --lr-encoder 5e-4 --lr-min-ratio 1
--weight-decay 0 --recipe old_drop`).

Readings:

1. Conditional dropout helps guided inference: W1-DROP EMA cfg 2 .236 vs W1-REPRO .257 (-.021), and its
   guidance gain is the largest of the eight settings (cfg 2 - cfg 1 = -.073). This is the direct test of
   finding 2.1 and it goes the expected way, with one run per arm (no seed replication: the .021 margin is
   above the .01 tie band of the rule but not a measured confidence interval).
2. cfg 2 beats cfg 1 in all eight (arm, weights) settings, by .026 - .073.
3. EMA helps the two old-recipe arms at cfg 2 (-.011, -.037) and is neutral elsewhere.
4. The flow-batch multiplier and the reference-style recipe are both worse at equal exposure on this corpus
   size. For W1-R9 the dev loss already showed overfitting by 2K steps. Neither is rejected in general: the
   test is 32K exposures on 2,528 rows; the larger pool may change it.
5. W1-REPRO at 4K (.268 raw cfg 2, dev panel) lies in the range of the historical 4K checkpoints (.280 /
   .281, test panel). Different panel and a different encoder arm, so this is a plausibility check of the
   repaired trainer, not a like-for-like reproduction.

Limits: one seed per arm (the same seed in all four); only the `flat_v2` arm was tested; dev panel, 94 rows; hi / rw / yo not decidable; arms were trained with two to three
GPU jobs sharing the machine, which changes speed, not results (resume and RNG audits passed).
