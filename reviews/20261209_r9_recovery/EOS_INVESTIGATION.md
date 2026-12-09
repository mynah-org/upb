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

## 3. Seed variance, flat parent (`R9b-EOSSEED-FLAT`, 8 streams, EMA cfg 2, self-split prompts; appended 21:45 UTC)

| language | caps per stream (seed: n of 30) | total |
|---|---|---|
| yo | 3: 7, 5: 8, 7: 8, 11: 1, 13: 8, 17: 8, 23: 2, 29: 16 | 58 / 240 (24 %) |
| en | 5: 1, 13: 1, others 0 | 2 / 240 (0.8 %) |

Yoruba items by number of capped streams (of 8): 14 items never, 8 items once, 7 items six times, 1 item always.

Readings (MEASURED on one parent; hybrid and wave-1 baseline still running):
1. The excess is stable: 24 % over eight streams, close to the 27 % read from two. It is not noise-stream luck,
   so branch (a) of section 2 is answered for this parent.
2. It is neither item-only nor noise-only. Seven items cap in exactly the same six streams (3, 5, 7, 13, 17, 29)
   and stop in 11 and 23; eight other items cap only in stream 29. The failure is a deterministic
   item x stream interaction with two stream classes ("rescuing" 11, 23; "hostile" 29), not independent draws.
3. Not length: the six-stream items span 4 to 16 words and 3.7 to 8.4 s of reference; the never-capping items
   span the same range. This weakens hypothesis (b) (EOS positive diluted on long rows) as the only cause.
4. Each item is prompted with a split of its own recording, so item and voice prompt are confounded here.
   Candidate causes to separate next: the prompt audio (tail, noise, level), the text, or the first noise frames.

Next (bounded): on the flat parent, the 8 high-cap and 8 never-cap Yoruba items x streams {11, 29, 5} with
prompts swapped between the two groups (text fixed, prompt changed, and the reverse). Reading: caps follow the
prompt, the text, or neither. Also the same table for `R9b-EOSSEED-DROP` (does the wave-1 baseline cap on the
same items) and `-HYBRID` when they land. Evaluator consequence stands: a cap rate needs the per-stream table.

## 4. Stop frames are set by the noise stream, not by the text (flat parent, existing traces; appended ≈21:25 UTC)

Read from `R9b-EOSSEED-FLAT/gen/eos_traces.jsonl` and the per-item frame counts (no new generation).

- Within one noise stream, different items stop at the SAME frame indices. Stream 11, Yoruba: 9 of 30 items stop
  at frame 105, 5 at 83, 5 at 132. Stream 23: 9 at 113, 6 at 163, 4 at 104. Stream 3: 9 at 97. Stream 5: 11 at 92.
- The same indices appear in English with other texts and prompts (stream 11: 83, 105, 124; stream 23: 104;
  stream 5: 92; stream 3: 74 and 96).
- Across the items still running, the median EOS logit sits near -3 (Yoruba) or -5 (English) and jumps at those
  frames only (stream 11, frame 105: median -0.9, max 7.2; frame 132: median 3.1). Stream 29 has such frames at
  91 and 119 and then almost none until the cap: the "hostile" stream of section 3 is a stream with few late
  stop opportunities.

Reading (MEASURED pattern, mechanism still a HYPOTHESIS): the stop is not decided by the text being finished.
Each stream offers a few frames at which the EOS logit can cross; an item stops at the first one after it has
finished, and caps when none is left before 240 frames. Longer references (Yoruba: median 9.9 s, about 124
frames) pass the early opportunities, which is why the failure concentrates there and why items cap in the same
streams. The EOS head reads the state after the previous sampled latent was fed back, so the likely path is
"a particular noise draw yields an end-like latent, the next state sees it, EOS fires". That is an upstream
autoregressive property (the decision to end is delegated to the sampler), not a threshold calibration: a
threshold or head refit on the same states would move how often an opportunity crosses, not create a
content-driven stop.

What the factorial (`R9b-EOSFACT-FLAT`, queued; `experiments/r9/eos/`) adds: text x prompt x the same eight
streams on 12 items (every item both text and prompt donor, 2 independent same-language prompts, 2
cross-language prompts), with per-frame EOS logit, latents, the state the EOS head reads and per-layer attention
masses (bos / voice prefix / text / generated, text centre, last text segment). Readings planned, in order:
(1) are the opportunity frames the same for every text and prompt of a stream (noise-set) or do they move with
the prompt; (2) what the fed-back latent looks like at an opportunity (norm, distance to the end-of-utterance
latents of stopped items) against ordinary frames; (3) where the text attention centre is when an item passes
an opportunity without stopping (text not finished = correct refusal; text finished = missed stop);
(4) continuation class after the content ends (silence, repeated vowel, repeated speech, extra content,
incomplete content) with an independent recogniser, validated first on real recordings with constructed tails;
(5) voice-prefix attention mass in layers 6 - 11 at missed stops against correct stops (new hypothesis, not an
established cause; the smoke shows the voice mass rising from about .05 to .2 - .3 exactly in that band).
No threshold change and no head refit until (1) - (4) are read.

Smoke (`R9b-EOSFACT-FLAT-SMOKE`): generation parity with the serving bridge exact (max latent difference 0.0),
recordings complete; the entry is marked FAILED because the wav2vec2 scorer rejects itself on Yoruba (real-speech
floor), which the run script treated as fatal. The script now records the scorer status instead; the failed
smoke entry is kept.

## 5. Training targets: Yoruba ends in much longer silence, and nothing trims it (appended ≈21:40 UTC)

`stit.speech_bounds/0` (energy ESTIMATE, level-independent) on 250 random targets per language of `r9pool7s`:

| language | median duration s | trailing silence median s | p90 | share > 1 s |
|---|---|---|---|---|
| yo | 10.1 | 1.16 | 2.80 | .60 |
| en | 5.7 | 0.77 | 1.81 | .31 |
| hi | 6.7 | 0.76 | 1.24 | .20 |
| xh | 5.8 | 0.60 | 1.12 | .13 |
| cs | 4.1 | 0.59 | 1.30 | .19 |
| it | 10.2 | 0.53 | 1.55 | .20 |
| sw | 3.4 | 0.53 | 1.34 | .22 |

The trainer can trim target edges (`UPB_TRIM_SILENCE`), but no run of this campaign set it. So the EOS positive
of a Yoruba row follows 1 - 3 s of silence whose length the text does not predict (about 15 to 35 frames), and
Italian, equally long, does not. This fits section 4: when the end cannot be predicted from the content, the
model can only stop "at some point during the silence", and the sampler decides when. HYPOTHESIS until tested;
length alone is excluded by Italian (same duration, no excess caps).

Test queued (second worker, after the factorial): `R9b-W2T-FLAT-TRAIN` = W2-FLAT with target edges trimmed
(lead 0.1 s, trail 0.2 s; everything else matched, plus the rolling recovery state), its final EMA readout, and
`R9b-EOSSEED-W2T` on the same eight streams. Prediction if the hypothesis holds: Yoruba caps fall towards the
English rate AND stop frames spread out instead of clustering on stream-specific frames. If caps stay, the
cause is not the target tails and the factorial's upstream readings (attention progress, latent drift) lead.

## 6. Does the trim cut speech? (CPU check on 480 real pool targets, before W2T started; ≈22:20 UTC)

Trainer rule (last 20 ms frame above 5 % of the peak frame RMS, plus a trail margin) against two end estimates:
the last phone of an independent recogniser (ZIPA; CTC times are approximate) and `stit.speech_bounds/0`.

| language | n | median tail removed s | cut before last-phone end | cut before speech-bounds end |
|---|---|---|---|---|
| yo | 120 | 0.90 | 0 | 12 |
| en | 60 | 0.41 | 0 | 5 |
| hi | 60 | 0.40 | 0 | 3 |
| cs | 60 | 0.51 | 0 | 12 |
| it | 60 | 0.33 | 2 | 7 |
| sw | 60 | 0.43 | 2 | 2 |
| xh | 60 | 0.28 | 2 | 1 |

With a 0.2 s trail: by the recogniser, 6 of 480 rows are cut before their last phone ends, all of them quiet
final vowels (worst: 0.2 s of a final vowel lost); final fricatives 0 of 30, stops 0 of 21, nasals 0 of 34.
The energy estimate ends later than the cut in 42 rows (9 %): low-level decay that the 5 % rule does not count.
Limits: few consonant-final rows (the pool languages mostly end in vowels), and a recogniser that misses a weak
final consonant would not report its loss; the energy column is the conservative one.

Decision before the run started: trail margin 0.4 s instead of 0.2 s (queue entry edited with the reason kept).
It covers the observed vowel losses except about 0.05 s in the two worst rows and still removes most of the
Yoruba excess (median tail 1.16 s -> 0.4 s, and above all a FIXED tail instead of an unpredictable one). W2T
readouts must include final-segment checks on generated audio (tail_missing, last-phone recall), not only caps.

## 7. Interaction-residual diagnostic on the raw hybrid parent (`R9b-E2TEST-HYBRID-INTER07`, 22:08 UTC)

Review hypothesis: the hybrid encoder's interaction residual is dropped in training without rescaling, so it is
1 / 0.7 times its training mean in evaluation, and that shift causes the raw-weight caps. Test: derived
checkpoint with the residual x 0.7, same rows, seeds 11 and 29, cfg 2, raw weights.

| | en capped | yo capped |
|---|---|---|
| raw parent | 20/60 | 25/60 |
| raw parent, residual x 0.7 | 19/60 | 26/60 |
| EMA parent | 1/60 | 19/60 |

REFUTED as the cause: no change. The raw-vs-EMA difference in English (20 -> 1) is real and still unexplained;
the encoder's dropout convention stays as trained (changing it would only matter for a retrain).

## 8. Wave-1 baseline on the same eight streams (`R9b-EOSSEED-DROP`, 22:13 UTC): the stop windows are there, the caps are not

| parent (EMA, cfg 2) | yo capped | en capped | yo duration ratio median (share > 1.3) | en duration ratio median (share > 1.3) | en PER |
|---|---|---|---|---|---|
| W1-DROP (base corpus, 32 K exposures) | 1/240 | 0/240 | 1.05 (.25) | 1.02 (.08) | .178 |
| W2-FLAT (pool, 64 K exposures) | 58/240 | 2/240 | 1.18 (.36) | 1.15 (.24) | .175 |

1. The stream-specific stop frames exist in BOTH models, on the same frame indices: stream 11 frame 83 (15 of 30
   Yoruba items in W1-DROP, 5 in W2-FLAT, which more often goes on to 105), stream 5 frame 92 (10 and 11), stream
   17 frame 110 (11 and 13), stream 23 frame 113 (7 and 9), stream 29 frame 119. So the windows are a property
   of the stream that survives our wave-2 training; whether they come from the original parent is what
   `R9b-EOSPARENT-EN` reads. They are not, by themselves, the defect.
2. What wave 2 changed is how often a window is TAKEN: W1-DROP stops at the early ones and lands near the
   reference duration; W2-FLAT lets them pass, overshoots in both languages (English too: ratio 1.15, a quarter of
   the items over 1.3) and caps where no window is left. The defect is "eligibility too late", introduced between
   wave 1 and wave 2, visible in English as lateness and in Yoruba as caps.
3. About 15 - 18 % of the Yoruba items of BOTH models end under 0.8 of the reference duration: early windows may
   also cut content. Not yet read with a content measure; the continuation classes will say.
4. Trailing silence alone does not explain it. The base corpus Yoruba targets (wave 1) also end in long silence
   (median 1.04 s, 54 % over 1 s; `stit.speech_bounds/0` on 250 rows), and W1-DROP stops. What only the pool
   has is long Yoruba rows (median 10.1 s against 6.0 s) with those tails (p90 2.8 s against 2.0 s), at twice the
   exposure. Italian is as long but ends short (median tail 0.39 - 0.53 s) and does not cap. The remaining
   candidates are the combination long row x long tail (the EOS positive is one frame in a frame-averaged loss,
   after a silence of unpredictable length) and exposure. Section 5's hypothesis is weakened, not removed;
   `W2T-FLAT` (fixed 0.4 s tail) still separates the tail part. A per-row EOS term would separate the other;
   not queued (no new arms for now).
