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

## 2026-12-10 09:00 UTC (machine clock) — REPA (SSL alignment) primary readout, INTERIM

W3R-REPA (first worker) against W1-DROP (baseline, relayed) and W3R-SHUF (shuffled-target control, second
worker; its 4K readouts are still running). Mean PER over the five calibrated languages, 188 items, cfg 2 / cfg 1.

| step, weights | DROP | REPA | SHUF |
|---|---|---|---|
| 2K raw | .235 / .332 | .230 / .341 | .238 / .323 |
| 2K EMA | .222 / .289 | .231 / .301 | .225 / .294 |
| 4K raw | .273 / .314 | .250 / .312 | running |
| 4K EMA | .236 / .309 | .246 / .302 | running |

Pre-registered rule: REPA counts only if it beats the shuffled control by at least .02. At 2K it does not in any
of the four cells (-.008, +.006 at cfg 2; +.018, +.007 at cfg 1, REPA worse where positive). Against the
baseline the only difference above .02 is 4K raw cfg 2 (-.023), not present in the EMA weights of the same run
(+.010). Note that the registered recogniser is the alignment teacher, so this readout is biased IN FAVOUR of
REPA and still shows nothing. Status: INCOMPLETE until SHUF 4K; the matched-initialisation zero-weight control
and the secondary outcomes (independent recogniser, unseen sentences) follow. The first start of the secondary
job on the first worker failed in 4 s: that worker's STIT copy carries no recorded commit; the pinned snapshot
(b48ea48) was relayed from the peer into a new directory, the runner falls back to it, first retry queued.

## 2026-12-10 09:15 UTC (machine clock) — REPA: raw-versus-EMA discrepancy, paired per item

Mean utterance PER over the 120 items of the five calibrated languages; paired bootstrap over items (so the
values differ slightly from the pooled table above). SHUF 4K EMA still running.

| cell | REPA - DROP | REPA - SHUF | SHUF - DROP |
|---|---|---|---|
| 2K raw, cfg 2 | -.010 [-.026,+.006] | -.012 [-.030,+.006] | +.002 [-.014,+.016] |
| 2K EMA, cfg 2 | +.009 [-.003,+.021] | +.005 [-.005,+.016] | +.004 [-.008,+.015] |
| 4K raw, cfg 2 | **-.026 [-.041,-.010]** | -.019 [-.037,-.002] | -.006 [-.023,+.010] |
| 4K EMA, cfg 2 | +.004 [-.010,+.019] | pending | pending |
| 2K raw, cfg 1 | +.002 [-.019,+.022] | +.016 [-.006,+.039] | -.015 [-.036,+.006] |
| 2K EMA, cfg 1 | +.008 [-.008,+.024] | +.007 [-.011,+.024] | +.001 |
| 4K raw, cfg 1 | +.002 [-.018,+.022] | -.011 [-.030,+.007] | +.013 |
| 4K EMA, cfg 1 | -.009 [-.026,+.009] | pending | pending |

Raw minus EMA of the same run, cfg 2: DROP +.014 at 2K and **+.034 [+.018,+.050] at 4K**; REPA -.005 and +.005;
SHUF +.011 at 2K. At cfg 1 the gap is at 2K instead (DROP +.038, REPA +.032, SHUF +.023) and gone at 4K.

What this does and does not show.
- The one cell where REPA separates from the baseline (4K raw, cfg 2) is the cell where the BASELINE's raw
  iterate is worse than its own EMA by .034. REPA's raw iterate is not. The difference is located in the
  baseline's raw weights at one step and one guidance scale; it is absent in the EMA weights of both runs, at
  2K, and at cfg 1.
- Against the shuffled control the same cell gives -.019, under the pre-registered .02, with an interval that
  only just excludes zero; the shuffled control itself does not separate from the baseline.
- Explanations still open, none favoured by the data in hand: (a) noise of a single raw iterate (one seed, one
  checkpoint; the raw-EMA gap moves between steps and guidance scales in every arm); (b) an auxiliary loss with
  real targets damping the raw trajectory (optimisation effect); (c) a representation benefit. A representation
  benefit would be expected to survive in the EMA weights and at cfg 1; it does not. This cell alone does NOT
  establish a representation-learning benefit.
- Decides: the matched-initialisation zero-weight control (same code path, weight 0), SHUF 4K EMA, and the
  secondary outcomes with the independent recogniser (the registered one is the alignment teacher). All queued
  or running; no further REPA variant is added.
