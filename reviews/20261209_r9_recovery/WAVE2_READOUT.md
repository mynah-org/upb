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

## Independent recogniser on the parents (appended 2026-12-09 ≈18:10 UTC)

ZIPA small CTC on CPU (`experiments/r9/v2/independent_per.py`; no shared lineage with the registered
recogniser), same 404 generations per condition, EMA, all measured. Mean PER over the languages that pass ZIPA's
own real-speech floor (en, it, sw, xh); absolute values are not comparable with the table above.

| parent | cfg 1 | cfg 2 | en | it | sw | xh (cfg 2) | rw (cfg 2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| W2-HYBRID | .337 | .250 | .274 | .210 | .161 | .354 | .235 |
| W2-FLAT | .334 | .246 | .275 | .202 | .169 | .341 | .218 |

5. The independent recogniser gives the same two readings: HYBRID equals FLAT at cfg 2 (.250 vs .246, per
   language within .014) and cfg 2 is better than cfg 1 by about .09 in both. Reading 1 does not depend on the
   registered recogniser.
6. Against the wave-1 baseline on the same instrument (W1-DROP 4K, EMA, cfg 2: .235 on 188 generations, a
   subset of these rows): the admitted-pool parents are not better (.246 - .250). Different row counts, so this
   is a plausibility check only; Xhosa is the language that moves (.27 -> .34 - .35).

## Independent content readout, W2-FLAT final EMA (OmniASR CTC 1B on CPU; UNCALIBRATED; 2026-12-09 ≈23:00 UTC)

`summaries/independent/content_W2-FLAT_eval_final_ema` (second worker). Character error rate of the generated
audio against the orthographic text (English) or against the same recogniser's transcript of the real recording
(other languages: agreement with real speech through one recogniser, not correctness). Real English recordings
score CER .022 against their text.

| language | reference | cfg 1 CER | cfg 2 CER |
|---|---|---|---|
| en | text | .087 | .040 |
| cs | ASR of real | .088 | .055 |
| sw | ASR of real | .136 | .086 |
| rw | ASR of real | .317 | .172 |
| yo | ASR of real | .263 | .238 |
| hi | ASR of real | .232 | .272 |
| xh | ASR of real | .500 | .299 |
| it | none | not scored | not scored |

Readings: a third instrument, unrelated to the phone recognisers, agrees that cfg 2 is better than cfg 1 for
this parent in six of seven scored languages (Hindi is the exception); English at cfg 2 is close to real speech.
Italian was not scored: the real-recording transcripts are missing for the 28 Italian rows (a gap of this
readout, to fix before it is used for Italian). No threshold is attached to these numbers; they are for paired
differences between systems on identical items.

## 2026-12-10 05:20 UTC — ATOMIC final EMA and the Xhosa-balanced control (W2B)

`v2/summarize_evals.py`, EMA, n=404 per condition, mean PER over cs, en, it, sw, xh.

| run | cfg 2 PER | cfg 1 PER | cap cfg 2 | cap cfg 1 | xh cfg 2 | sw cfg 2 |
|---|---|---|---|---|---|---|
| W2-FLAT | .253 | .334 | .045 | .109 | .414 | .273 |
| W2-HYBRID | .254 | .336 | .057 | .158 | .416 | .271 |
| W2-ATOMIC | .251 | .325 | .072 | .188 | .424 | .254 |
| W2B-FLAT (Xhosa rows ×5) | .252 | .327 | .052 | .111 | .424 | .256 |
| W2T-FLAT (trimmed targets) | .258 | .328 | .002 | .020 | .426 | .278 |

- The three encoders are tied on aggregate PER (.251–.254); no winner is selected from this, as pre-registered.
  They differ on caps (flat lowest, atomic highest); SHUF final EMA is still running.
- **Xhosa dilution: NOT SUPPORTED.** Five times the Xhosa exposure leaves Xhosa PER where it was (.414 → .424 at
  cfg 2, .587 → .579 at cfg 1). The weak Xhosa of wave 2 is not explained by its 3 % share of rows. One seed, one
  recogniser; the ZIPA deletion audit (EOS section 17) suggests a content-loss problem specific to Xhosa at cfg 1.

Correction 2026-12-10 06:55 UTC: the W2B control repeats the same 348 Xhosa rows five times. It refutes "too few
Xhosa exposures"; it does not test "too few distinct Xhosa rows", and the earlier W1 vs W2 Xhosa comparison used
different item sets (12 vs 30). The dilution verdict is narrowed accordingly.

## 2026-12-10 07:12 UTC (machine clock) — shuffled-feature control, final EMA

| run | cfg 2 PER | cfg 1 PER | cap cfg 2 | cap cfg 1 |
|---|---|---|---|---|
| W2-FLAT | .253 | .334 | .045 | .109 |
| W2-HYBRID | .254 | .336 | .057 | .158 |
| W2-ATOMIC | .251 | .325 | .072 | .188 |
| W2-SHUF (features deranged across segments) | .250 | .333 | .064 | .171 |

The control whose phonetic features are a fixed derangement reaches the same PER as the arms with true features.
On seen languages and seen segments, aggregate PER therefore carries NO evidence that the feature structure is
used: any consistent code per segment does as well. The feature hypothesis can only be decided on held-out
segments / combinations (the access and composition tests), not on this readout.
