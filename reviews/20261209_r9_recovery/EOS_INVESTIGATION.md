# Stopping failures of the wave-2 parents (campaign R9)

Question: why do `W2-HYBRID` / `W2-FLAT` run to the frame cap far more often than the wave-1 runs? Procedure
taken from `EOS_PLAYBOOK.md` (D1 / R2h): measure stopping apart from content, screen cheaply on recorded
traces, confirm free-running. Nothing from the old backbone is transferred without a check on this one.

## 1. What is measured (2026-12-09, CPU analyses of the parent readouts)

| observation | evidence |
|---|---|
| At the selection setting (EMA, cfg 2) the caps are Yoruba | FLAT 17 / 18 capped generations are yo; HYBRID 19 / 23. Other languages 0 - 2 of 30 - 60 |
| Raw weights of HYBRID fail more broadly | cfg 2: en 20 / 60, yo 25 / 60, xh 8 / 60; cfg 1: 140 / 404 over all languages. FLAT raw: 21 / 404 at cfg 2 |
| The capped outputs contain the text once, then no speech | independent recogniser (ZIPA) on FLAT EMA cfg 2: recognised / reference phones 1.07 (capped) vs 1.05 (stopped), same PER inside and outside the expected window: a silent tail, not babble. PER is not inflated by these caps |
| The EOS logit comes close and misses | capped items: median peak -2.3 to -2.8 against the threshold -1; 52 - 75 % peak above -3 |
| A threshold shift does not separate | offline replay, grid -1 / -1.5 / -2 / -2.5 / -3 / -3.5: at -2.0 FLAT EMA cfg 2 recovers 6 of 18 caps and stops 18.6 % of all generations more than 0.24 s earlier; at -3.0, 11 of 18 for 39.6 %. Same picture in HYBRID and per language. Screening only (after another stop the trajectory would differ), but no threshold is worth a free-running test |
| The failures are bound to one noise stream | the evaluator seeds each generation with the same integer, so all items of a seed share one noise stream. Yoruba caps, EMA cfg 2: seed 11 1 / 30 (FLAT) and 3 / 30 (HYBRID); seed 29 16 / 30 in both. 14 of 16 capped items are the same in the two parents (8.5 expected if independent) |
| The pool changed the length distribution, not the rate | admitted pool: Yoruba rows median 9.9 s, 31 % above 12 s, max 20 s (base corpus: 5.9 s, max 9.5 s); phones per second unchanged (6.4 vs 6.5): no text / audio mismatch. Italian also long (20 % above 12 s) without caps at cfg 2 |
| The wave-1 baseline does not cap on its Yoruba rows | W1-DROP 4K: 0 / 24, both seeds, but only 12 of the 30 rows |

## 2. Readings

1. It is a late-EOS problem with silent tails (playbook row 1), not a content problem.
2. The lightweight calibration that is cheapest (threshold / bias) is REJECTED by screening on this
   architecture: the logit near the end of capped items is inside the range the logit takes before correct stops.
   The remaining lightweight option is the head refit on free-running states (playbook steps 1 - 5); it needs the
   state dump on the UPB-native evaluator, which does not exist yet.
3. Reported cap rates of this campaign rest on two noise streams. "Yoruba caps 27 %" is the mean of 3 % and 53 %.
   This is an evaluator weakness (correlated failures counted as independent): to become a STIT case, and
   readouts that decide on cap / long rates need more streams or per-item seeds.
4. Open, in order: (a) how much of it is noise-stream luck: `R9b-EOSSEED-{HYBRID,FLAT,DROP}` (8 streams, yo + en,
   EMA cfg 2, queued on the auxiliary lanes); (b) cause in training: long rows carry one EOS positive in up to
   250 frames and the loss is averaged over frames, so the positive's weight shrinks with row length (a
   hypothesis, not measured); test = same recipe with the pool capped at the base corpus' maximum length, or
   with a per-row normalised EOS term, on the flat arm; (c) if (a) confirms a stable excess: state dump + head
   refit on the evaluator, validated free-running on unseen items.

Whatever (a) says, a parent is not called healthy on stopping until its cap rate is measured on more than two
streams.
