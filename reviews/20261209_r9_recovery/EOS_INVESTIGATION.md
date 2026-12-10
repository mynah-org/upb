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

## 9. Noise intervention (`R9b-EOSNOISE-FLAT`, flat parent EMA cfg 2, 14 items x 17 conditions; 23:15 UTC)

Identity: 14 of 14 items reproduce streams 11 (A) and 29 (B) frame for frame when the noise is composed with no
operation, so the composition is valid. Stop frames of the six Yoruba items that stop in A and cap in B
(four of them stop at 132 in A; `cap` = 240 frames):

| condition | result on the four items stopping at 132 | reading |
|---|---|---|
| A | 132 | |
| B | cap | |
| A until frame 40 or 80, then B | cap | a history from A does not rescue |
| B until frame 40, 80 or 120, then A | 132 | A's window survives 120 frames of foreign history |
| A, only draw 131 replaced | cap | the ONE draw before the stop is necessary |
| A, draws 126 - 130 replaced, 131 kept | 132 | the five draws before it are not |
| B, only A's draw 131 inserted | 132 | that one draw is sufficient inside the hostile stream |
| A delayed by 7 / by 15, advanced by 7 | 139 / 147 / 125 | the window moves with the noise, frame for frame |
| A, the block before the stop copied to frames 24 - 29 | 132 (no early stop) | the same draws do not stop an unfinished text |

EOS logit at frame 132: A +1.9 to +5.0 (one item -0.4, stopping one frame later in the rule), A without draw 131
-3.8 to -4.5, B -4.1 to -4.8, B with A's draw 131 +3.0 to +5.5.

MEASURED, causal within this model:
1. A stop is triggered by a single noise draw: the latent sampled at frame w-1 decides the EOS logit at frame w.
   It is a direct effect of that draw, not of accumulated latent history (foreign histories before it, or the
   five draws before it, change nothing).
2. Eligibility is content-dependent: the same draws at frames 24 - 29, with the text unfinished, do not stop.
   Short "never capped" items also stop at their own frames (38 - 60) in every condition, largely unmoved by the
   interventions: when the text ends early, the stop does not wait for a special draw in the same way.
3. After the content, different items are in the SAME state: their latents at frames 100, 120, 131 of a stream
   correlate 1.0 across items, and stay within 0.14 of their own running mean. The latent right before a stop is
   an outlier of that cloud (distance 0.6 - 1.1, slightly lower norm). In the tail, the text attention centre
   sits near 0.4 and the last text segment gets about 0.002 of the attention: the model is no longer reading the
   end of the text.
4. Voice-prefix attention mass in layers 6 - 11 is the same at the stop frame and ten frames earlier (0.13 - 0.19).
   Nothing in this view supports the K/V hypothesis as a contributor; it stays untested by intervention.

Reading (HYPOTHESIS, consistent with 1 - 3 and with section 8): once the content is done the model emits a
near-deterministic silence and the EOS head stays negative on it; it fires only after a latent that deviates
from that silence, which the sampler produces on rare draws. The wave-1 baseline has the same windows but is
eligible earlier and takes them. So the wave-2 defect is not a mis-set threshold: the state "content finished,
now silent" does not carry a stop by itself, and the stop is left to the sampler. What a remedy must change is
the training signal that ties the stop to the end of content (target tails, the per-row weight of the EOS
positive), which W2T tests on the tail side. An inference-side check that follows directly and needs no
training (not queued: no new arms for now): the cap rate as a function of the sampling temperature in the tail
only; if rare deviating draws are the trigger, a higher tail temperature raises the stop hazard without touching
the content.

## 10. Corrections and additions to section 9; tail-temperature diagnostic queued (2026-12-10 ≈00:10 UTC)

**Correction of section 9, point 3.** "The SAME state" and "correlate 1.0" overstated it. Measured on the four
items that stop at frame 132 (float16 recordings, normalised latent space, pairwise between items):

| frame | mean norm | pairwise L2 (mean / max) | relative to norm | lowest correlation | numerically equal pairs |
|---|---|---|---|---|---|
| 30 (inside the content) | 5.45 | 6.28 / 7.94 | 1.15 | .01 | 0 of 6 |
| 60 | 7.04 | 0.26 / 0.39 | .037 | .9996 | 0 of 6 |
| 100 | 7.06 | 0.18 / 0.25 | .025 | .9994 | 0 of 6 |
| 131 (the draw before the stop) | 6.90 | 0.14 / 0.22 | .021 | .9996 | 0 of 6 |

The post-content latents of different items are close (2 - 4 % of their norm apart), never identical; within one
item the tail moves about 0.13 - 0.16 per frame with a per-dimension spread of 0.02. A common region that the
trajectories enter after the content, with residual item-specific differences: compatible with an attractor,
not yet shown to be one (no perturbation-and-return test).

**Content ends long before the stop.** Verified content-completion frames (two independent estimates within
0.4 s: ZIPA alignment end and `stit.speech_bounds` end; 34 of 48 baseline generations verified, 14 not: nine
transcripts too far from the reference, five disagreements). English controls, clean transcripts (error .04 -
.19): content ends at frames 24 - 63, the stop comes at 46 - 148; e.g. content complete at frame 60 (4.6 s), stop
at 124 (9.9 s). Yoruba items that cap in most streams: content end at frames 28 - 63, stop at 105 - 132 or never.
So the overshoot is silence after the content, also in English. Caveat for Yoruba: recogniser error against the
reference is .4 - .6 even on verified pairs, and the speech of several capped items is much shorter than their
reference recording; whether their content is complete is NOT established by this estimate.

**Queued, bounded, inference only (owner-authorised exception): `R9b-EOSTEMP-FLAT`** (first worker, after the
trimmed parent's chain). Oracle diagnostic, not a stopping mechanism: from the verified content frame on, the
baseline stream's own draws are scaled by 0, 0.5, 1.0 (identity), 1.5, 2.0, on streams 11 and 29, 24 items (six
capped-in-most, six capped-in-one-or-two, six never capped, six English). Predictions are written in the plan
before the run (`eos/build_temp_plan.py`). The same run repeats the single-draw intervention on the 24 items and
with streams 23 and 5 as the stopping stream. Measures to read: EOS logit, cap frequency, post-content duration,
latent norms, L2 to the tail region, temporal variance, tail audio level. Eligibility (content-dependent) and
triggering (noise-dependent) stay separate questions: this run changes only the second.

**Future hypothesis, recorded and NOT launched: a lightweight causal completion detector.** If stopping is
"eligible after the content, then triggered by a draw", the information "content is complete" is probably
already in the model before the trigger: the text attention leaves the last segments, the latents enter the
tail region (norm about 7.1, step size about 0.15, small spread). A small causal read-out on existing hidden
states and latent dynamics (no backbone change) could expose eligibility directly, and a stop rule could use it
instead of waiting for a draw. To be designed only after the English-parent comparison and W2T-FLAT are read;
it would need the same validation as any stop rule (premature-stop rate on unfinished content, per language).
No training arm for it tonight.

## 11. Hybrid parent on eight streams (`R9b-EOSSEED-HYBRID`, EMA cfg 2; 22:56 UTC)

Yoruba 70/240 capped (29 %; per stream 3 to 16), English 10/240 (4 %), duration ratio medians 1.12 and 1.16;
the same stream-specific stop frames as the flat parent and the wave-1 baseline (83, 92, 110, 113, 151).
Against the flat parent (58/240 and 2/240) the hybrid parent stops somewhat worse on the same streams; the
defect is shared by both wave-2 parents and absent from the wave-1 baseline (1/240, 0/240).

## 12. Original English parent on the same rows and streams (`R9b-EOSPARENT-EN`, 23:59 UTC)

30 English rows x 8 streams, cfg 2; the unmodified parent reads the orthographic text, the flat wave-2 parent
reads the phones, same prompts and seeds.

| | capped | duration ratio p10 / median / p90 | distinct stop frames per stream (of 30) | most frequent stop frame per stream | PER (en) |
|---|---|---|---|---|---|
| original parent | 0/240 | .58 / .75 / .88 | 21 - 26 | 2 - 4 items | .172 |
| W2-FLAT | 2/240 | .86 / 1.15 / 1.54 | 15 - 20 | 4 - 9 items | .175 |

The original parent shows NO stream-locked stop frames (its stops spread over 21 - 26 different frames per
stream, the largest group is 2 - 4 items) and ends well before the reference duration at the same recognition
error. Stop frame identical for the same item and seed in both models: 1 of 240. So the seed-locked windows are
NOT inherited from Pocket: they appear with our training, already in the wave-1 baseline (section 8), and
become harmful in wave 2. (Caveat: the parent runs through the serving loop, ours through the recording loop;
both draw one noise vector per frame after the same seeding. The duration ratio is against the target recording
including its silences.)

## 13. Factorial stage S1 (`R9b-EOSFACT-FLAT-S1`, streams 11 and 29, 12 texts x 16 prompts; 23:57 UTC)

Caps in stream 29 (the hostile one), flat parent EMA cfg 2:

| | prompt from H items | from M | from N | independent yo | English |
|---|---|---|---|---|---|
| text from H items | 22/25 | 4/10 | 3/25 | 0/10 | 1/10 |
| text from M items | 10/10 | 3/4 | 1/10 | 0/4 | 0/4 |
| text from N items | 23/25 | 4/10 | 1/25 | 1/10 | 0/10 |

By text group: H 30/80, M 14/32, N 29/80: no text effect. By prompt group: H 55/60, M 11/24, N 5/60,
independent 1/24, English 1/24. In stream 11 the few caps (10/192) are also on H prompts (8) and one English
prompt (2). THE CAP FOLLOWS THE VOICE PROMPT, not the text: texts that never capped cap 23 times in 25 when
given the prompt of an item that did, and the capping texts stop with other prompts. "Item" in sections 3 - 4
meant "prompt": each panel item was prompted with a split of its own recording.

What the capping prompts share (`stit.speech_bounds/0` and frame levels on the 16 prompt recordings):

| prompts | caps in stream 29 (of 12) | RMS level dBFS | peak dBFS |
|---|---|---|---|
| H1, H3, H4, H5 | 12 | -38 to -42 | -28 to -34 |
| H2, M1, M2, N4 | 4 - 7 | -27 to -32 | -18 to -25 |
| N2, I2, X2 | 1 | -29 to -35 | -19 to -26 |
| N1, N3, N5, I1, X1 | 0 | -21 to -28 | -12 to -18 |

The cap count orders with the LEVEL of the voice prompt: the four prompts that cap every time are the quietest
(about 15 dB below the ones that never do); they also start with 0.9 - 1.4 s of silence. Correlational on 16
prompts; level, leading silence, speaker and recording channel are confounded here. The direct test is cheap and
inference-only (the same prompts with their gain changed by +15 / -15 dB and with the leading silence trimmed,
same texts and streams) and is NOT queued: it would be a new arm, and the instruction in force allows only the
temperature diagnostic. Proposed to the owner.

Consequences already clear: (a) the Yoruba "language effect" on stopping is at least partly a prompt effect
(the panel's Yoruba prompts); reported cap rates need the prompt level next to them; (b) the voice prefix does
matter for stopping, so the K/V hypothesis is alive in a broader form (prompt-dependent eligibility), although
attention mass in layers 6 - 11 did not differ at the stop (section 9); (c) stages S2 / S3 add streams but
not this question. Recordings so far: 112 MB.

## 14. Voice-prompt intervention queued (`R9b-EOSPROMPT-FLAT`, owner-authorised, bounded; 2026-12-10 ≈00:40 UTC)

Inference only, flat parent EMA cfg 2, streams 11 and 29, five texts that are not prompt donors (H2, M1, M2, N2,
N4), same noise vectors and settings in every cell. Prompts (`eos/build_prompt_plan.py`, table in
`runs/EOSPROMPT/design/prompt_table.json` on the first worker):

- four difficult prompts (12 of 12 capped in stream 29): original, gain +15 dB, leading silence removed (no gain),
  level normalised (no trimming), trimmed and normalised: the rescue direction;
- four easy prompts (0 of 12): original, gain -15 dB: the failure-induction direction.

What the encoder receives, checked before the run. The serving loop applies NO level normalisation: mono mix,
resample to 24 kHz, first 5 s, Mimi. Measured on those first 5 s: difficult originals have active-speech RMS
-36.3 to -38.6 dBFS (whole-prompt RMS -38.3 to -42.4) and 1.06 - 1.42 s of leading silence; easy originals
-20.7 to -24.0 dBFS active. Normalisation target = median active-speech RMS of the easy prompts (-21.45 dBFS):
effective gains +14.8 to +17.2 dB. No derived file clips (peaks <= -5 dBFS after gain; originals are written
unchanged: a first build had backed one loud original off by 0.7 dB and was set aside). The recording loop logs
the latents Mimi returns for every prompt file (`diag/prompt_latents.jsonl`).

To be read, not only caps: premature stops, content completeness and post-content duration (independent
recogniser and speech bounds), phone error relative to the original-prompt generation of the same text and
stream, similarity to the prompt speaker. Fewer caps with damaged content or a changed voice is not a rescue.

**Hypothesis recorded, nothing launched: voice conditioning may entangle three things.** The same prefix now
appears in three findings: (1) speaker identity (its purpose); (2) access to phonetic capability (2026-12-04:
the Kabyle contrast gate opened with Kabyle voice-prefix states and closed with host ones, layers 6 - 11 a
sufficient intervention site); (3) termination (tonight: caps follow the prompt, ordered by its level). These
need not share a mechanism: (3) may be a level or channel effect of the encoder input that normalisation
removes, while (2) was measured with prompts of different speakers and languages, where level was not
controlled. What to check before any architecture claim, with existing tools: the levels of the prompts used in
the 2026-12-04 voice-gating runs, and whether the Kabyle host-voice readouts of this campaign change when the
prompts are level-matched. No new architecture or training arm for this tonight.

## 15. W2T-FLAT final readout (trimmed targets), 2026-12-10 04:15 UTC

Same recipe as W2-FLAT with `UPB_TRIM_SILENCE=0.1,0.4`, 8K steps, EMA; standard two-seed panel (n=404 per
condition), `v2/summarize_evals.py`.

| run | cfg | mean PER (cs,en,it,sw,xh) | cap | short | long | duration ratio |
|---|---|---|---|---|---|---|
| W2-FLAT | 1 | .334 | .109 | .000 | .235 | 1.25 |
| W2T-FLAT | 1 | .328 | .020 | .017 | .089 | 0.95 |
| W2-FLAT | 2 | .253 | .045 | .000 | .109 | 1.00 |
| W2T-FLAT | 2 | .258 | .002 | .017 | .022 | 0.80 |

MEASURED: caps fall from 18 to 1 of 404 at cfg 2 (44 to 8 at cfg 1) with PER unchanged (.253 vs .258; per-language
differences ≤ .012). New and not yet examined: 7 of 404 generations per condition are now flagged `short`
(none before) and the duration ratio at cfg 2 is .80 (the original English parent: .75). Whether those are
premature stops with lost content is NOT VERIFIED; a cap reduction alone is not accepted as a fix.

Reading against the earlier results: the trailing-silence hypothesis was weakened by the corpus statistics
(section 5), yet removing the trailing silence from the targets removes nearly all caps on these two streams. Both
this and the prompt-level dependence (section 13) can hold: quieter prompts with leading silence and long silent
target tails both move the model toward a state where the stop depends on a single noise draw. The eight-stream
check (`R9b-EOSSEED-W2T`, running) decides whether seed-locked stop frames and the hostile streams are gone, and
the content-completeness check of the short items is owed before W2T is called a corrective mechanism.

## 16. W2T-FLAT on eight noise streams and the short outputs, 2026-12-10 05:00 UTC

`R9b-EOSSEED-W2T` (same panel, seeds, cfg 2, EMA as section 3; 30 items per language and stream):

| model | yo caps (8 streams) | per stream 3, 5, 7, 11, 13, 17, 23, 29 | en caps | most frequent yo stop frame per stream (count of 30) |
|---|---|---|---|---|
| W2-FLAT | 58/240 | 7, 8, 8, 1, 8, 8, 2, 16 | 2/240 | 97 (9), 92 (11), 151 (7), 105 (9), 137 (9), 110 (13), 113 (9), 119 (2) |
| W2T-FLAT | 7/240 | 1, 1, 0, 0, 1, 2, 1, 1 | 2/240 | 35 (4), 63 (3), 64 (3), 67 (3), 137 (2), 63 (3), 51 (2), 40 (2) |

MEASURED: with trimmed training targets the hostile streams are gone (worst stream 16/30 → 1/30) and so are the
seed-locked stop frames (a single frame collected 9–13 of 30 items per stream; now at most 4). Stops happen at
frames 25–67 instead of 90–170, i.e. near the content end found in section 8. Yoruba median duration ratio .67,
English .86 (reference durations include the recordings' silence).

Short outputs of the standard readout (section 15; ratio < .5; ZIPA per item, `v2/independent_per.py`, STIT
8a8dc12): five utterances, the same ones on both seeds.
- cs (1), yo (2): zero or near-zero deletions (0–1 of 15–26 reference phones): complete, short only against a
  reference with long silence. (ZIPA is not floor-valid for cs / yo: deletions are read, not PER.)
- sw (1): 1–4 deletions of 25, many substitutions: not truncated, poor.
- xh (1, the longest Xhosa sentence, 70 reference phones): 33–36 deletions at cfg 2 and 67–68 at cfg 1, in 39–42
  frames where the untrimmed parent used 73–105. This is a PREMATURE STOP with lost content.

So W2T removes the cap mechanism but has at least one verified premature termination on a long sentence. How
frequent truncation is over the panel is being measured with the same recogniser on the untrimmed parent's
generations (deletion rates per language, same items); until then W2T is a strong candidate, not a selected fix.

## 17. Correction to section 16: the Xhosa item is not a W2T truncation, 2026-12-10 05:20 UTC

The same recogniser on the untrimmed parent's generations of the same panel (`zipa_per_W2-FLAT_eval_final_ema`):

| xh item 1398…, deletions of 70 reference phones | cfg 1, seeds 11 / 29 | cfg 2, seeds 11 / 29 |
|---|---|---|
| W2-FLAT (73–105 frames) | 68 / 62 | 39 / 31 |
| W2T-FLAT (39–42 frames at cfg 1) | 68 / 67 | 36 / 33 |

The parent loses the same phones while generating twice as many frames, so the "premature stop with lost content"
verdict of section 16 is WITHDRAWN for this item: its content is missing in both models and the extra frames of
the parent carried no recognised speech. Over the panel, deletion rates per language are unchanged (cfg 2: cs
.014/.014, en .017/.012, hi .016/.016, it .012/.014, rw .034/.034, sw .024/.022, xh .092/.092, yo .025/.020;
cfg 1 xh .290/.288) and items with more than a quarter of their phones deleted are 6 vs 7 of 404, mostly the same
Xhosa sentences.

MEASURED: trimming the targets removes the caps and the seed-locked stops without any measurable increase of
deleted content on this panel and recogniser. Limits: ZIPA's floor is not valid for cs, hi, yo (deletion counts
are still comparable between arms on the same items, PER is not); two streams for the deletion audit; no
listening yet. Separate finding: Xhosa at cfg 1 loses 29 % of its phones in BOTH models.

## 18. Eight-stream deletion audit, W2T-FLAT vs W2-FLAT, 2026-12-10 07:05 UTC (machine clock)

ZIPA per item on the 480 generations of each eight-stream readout (30 items × 8 streams per language, cfg 2, EMA).

| model | en PER (floor-valid) | en deletions | yo deletions (floor not valid) | items with > 25 % phones deleted |
|---|---|---|---|---|
| W2-FLAT | .277 | .016 | .025 | 0/240 en, 0/240 yo |
| W2T-FLAT | .249 | .012 | .022 | 0/240 en, 0/240 yo (one yo item above 15 %) |

MEASURED: on English, where the recogniser is valid, the trimmed-target model has fewer deletions and a lower
PER than its parent over eight streams; no generation in either language loses a quarter of its phones. This
verifies the absence of premature stops for English. For Yoruba the deletion counts agree but the recogniser's
floor fails, so Yoruba completeness still rests on the pending independent content check (OmniASR, paired CER
against the real recording) and on listening (`listening_packs/latest_w2t`).

## 19. Tail-temperature diagnostic (`R9b-EOSTEMP-FLAT`, oracle, 07:03 UTC machine clock)

Flat parent EMA cfg 2; noise scaled only from each item's verified content frame `c` on, same underlying draws;
34 verified (item, stream) pairs (18 on stream 11, 16 on stream 29; 11 English, 23 Yoruba). Identity 24/24;
the pre-content latents are identical to the baseline in 34/34 pairs at every scale.

| tail scale | caps, stream 11 | caps, stream 29 | post-content frames when it stops (median, 11 / 29) | tail latent norm | frame-to-frame variance | tail audio RMS dBFS (11 / 29) | tail peak dBFS (11 / 29) |
|---|---|---|---|---|---|---|---|
| 0 | 10/18 | 8/16 | 101 / 98 | 7.0 | .05–.06 | −69 / −71 | −58 / −57 |
| 0.5 | 12/18 | 10/16 | 32 / 22 | 6.8 | .07–.08 | −70 / −70 | −58 / −57 |
| 1.0 (baseline) | 0/18 | 6/16 | 36 / 19 | 6.4–6.7 | .19–.32 | −69 / −69 | −57 / −56 |
| 1.5 | 0/18 | 0/16 | 24 / 27 | 6.1–6.3 | .64 | −69 / −67 | −56 / −48 |
| 2.0 | 0/18 | 0/16 | 18 / 19 | 6.0 | 1.3–1.7 | −68 / −59 | −56 / −47 |

- **Noise-dependent triggering: CONFIRMED with a dose response.** Caps go 18/34 → 22/34 → 6/34 → 0/34 → 0/34
  as the post-content noise scale goes 0 → 0.5 → 1 → 1.5 → 2; at 1.5 and above every pair stops, within about 20
  frames of the content end. The preceding history is identical, so this is the tail draws alone.
- **A stable silence attractor exists.** The 18 runs that cap at scale 0 end in a fixed point: frame-to-frame
  latent change exactly 0 over the last 20 frames, latent norm 7.3, EOS logit constant at −5.27 (threshold −1).
  With noise the trajectory leaves it: norm falls to 6.0 and frame-to-frame variance rises 25-fold at scale 2.
- **The pre-registered prediction "scale 0 never stops" is REFUTED in part.** 16 of 34 pairs still stop with no
  noise at all, some earlier than their baseline and some about 100 frames after the content. So there is also a
  deterministic route to the stop; the draw is sufficient and, for the pairs that converge to the fixed point,
  necessary, but it is not the only path. Eligibility (content) and trigger (noise) stay distinct: nothing here
  changed the content.
- **Artefacts:** the tail stays below −67 dBFS RMS up to scale 1.5; at scale 2 on stream 29 it rises to −59 dBFS
  with peaks at −47 dBFS (audible check not done). Not a deployable setting; oracle only.
- **Single-draw intervention on more items (24 items, three stopping streams):** giving stream 29 the stopping
  stream's draw at frame w−1 makes 10 of the 12 items that cap in stream 29 stop at exactly the donor stream's
  frame (stream 11); replacing that draw in stream 11 moves or removes the stop in 22 of 24 items. Streams 23
  and 5 as donors (9308–9412) are recorded in `summary.txt`; their own baselines are in the eight-stream run and
  were not re-read here.

## 20. Factorial stage S2 (streams 5 and 23 added; four full streams), 07:14 UTC machine clock

Caps by prompt level group (section 13 grouping: quiet four = H1, H3, H4, H5; loud five = N1, N3, N5, I1, X1):

| stream | quiet four | middle seven | loud five |
|---|---|---|---|
| 5 | 48/48 | 7/84 | 0/60 |
| 11 | 8/48 | 2/84 | 0/60 |
| 23 | 21/48 | 3/84 | 0/60 |
| 29 | 48/48 | 25/84 | 0/60 |
| all | 125/192 | 37/336 | 0/240 |

By text group over everything recorded: H 85/332, M 26/130, N 63/328. The stage-1 finding replicates on two more
streams: the five loudest prompts never cap in 240 generations whatever the text and stream, the four quietest
cap in every generation of the two hostile streams, and the text group does not matter. The prompt sets the
susceptibility and the stream decides whether it is expressed. Level, leading silence, speaker and channel are
still confounded here; `R9b-EOSPROMPT-FLAT` separates them. Stage 3 is held.

## 21. Voice-prompt intervention read (`R9b-EOSPROMPT-FLAT`, PASS 08:35 UTC machine clock)

W2-FLAT final checkpoint, cfg 2, Yoruba, 5 texts x 2 streams (11, 29) x 28 prompt files = 280 generations.
Four quiet "difficult" prompts (active speech about -37 dBFS) in five variants, four loud "easy" prompts
(about -22 dBFS) unchanged and attenuated by 15 dB. Same speaker, channel and samples within a prompt: only the
level and / or the leading silence change.

| prompts | variant | caps | stream 11 | stream 29 |
|---|---|---|---|---|
| difficult | original | 24/40 | 4/20 | 20/20 |
| difficult | leading silence trimmed | 24/40 | 4/20 | 20/20 |
| difficult | gain +15 dB | 10/40 | 0/20 | 10/20 |
| difficult | level-normalised | 6/40 | 0/20 | 6/20 |
| difficult | trimmed + normalised | 2/40 | 0/20 | 2/20 |
| easy | original | 0/40 | 0/20 | 0/20 |
| easy | gain -15 dB | 3/40 | 1/20 | 2/20 |

Paired on the same text, prompt and stream (sign test on discordant pairs): original -> normalised 18 fixed, 0
broken (p = 1e-5); original -> +15 dB 14 / 0 (p = 1e-4); original -> trimmed + normalised 22 / 0 (p < 1e-6);
original -> trimmed 2 / 2; normalised -> trimmed + normalised 5 / 1 (p = .22, not separable); easy original ->
-15 dB 0 fixed, 3 broken (p = .25, not separable).

Readings.
1. **Prompt level is causal for the missing stop.** Raising the level of the same recording, nothing else
   changed, removes three quarters or more of the caps; this is an intervention, not the correlation of
   sections 13 and 20. CONFIRMED on two streams and four prompts.
2. **Leading silence alone does nothing** (24/40 both ways). Together with the level it may help further
   (6/40 -> 2/40) but the difference is not separable at this size.
3. **Level is not the whole susceptibility.** Loud prompts attenuated to the level of the difficult ones cap
   in 3/40, against 24/40 for the difficult ones at the same level: a property of the recording other than
   level (speaker, channel, noise floor: still confounded with each other) carries most of the remaining
   difference. One difficult prompt stays at 4/10 after normalisation while the other three fall to 0-1/10.
4. **No premature stops among the rescued items**: duration ratio of the rescued generations is at least 1.08
   (median 1.71 after normalisation, 1.19 after trim + normalisation), so normalisation alone tends to leave a
   long ending and trimming shortens it. The shortest non-capped outputs of the whole run (ratio .77-.87) are
   in the original and attenuated variants, not in the rescued ones.
5. The prompt latent norm barely moves with level (5.63 -> 5.79 for +15 dB on one prompt): the effect is not a
   simple rescaling of the prompt embedding.

Not measured here: content completeness and phonetic quality (the registered recogniser is INVALID for Yoruba,
real-speech PER .45 against the .40 floor, so its PER — .39 original, .38 normalised, .37 trim + normalised on
non-capped items — is listed and not read), and speaker preservation (no validated tool; listening only).
Status: mechanism finding. Level-normalising and trimming the prompt at serving time is a candidate mitigation
with no inference cost, NOT yet a validated policy: other languages, more prompts and a content check are
missing. The three-way comparison (THREEWAY5) stays HELD until the REPA and shuffled readouts exist.

## 22. W2T-FLAT content check with the independent ASR (OmniASR, CPU; done 09:10 local = 08:10 UTC)

Character error rate of the transcript of the generated audio against the transcript of the real recording (en:
against the text), final EMA checkpoints, same 404 items, cfg 2: W2-FLAT -> W2T-FLAT cs .055 -> .059, en .040 ->
.047, hi .272 -> .249, rw .172 -> .199 (20 items), sw .086 -> .083, xh .299 -> .291, yo .238 -> .229; empty
transcripts 0 in both. cfg 1: xh .500 -> .484 (5 -> 4 empty), yo .263 -> .264. No language shows a content loss
from the trimmed targets beyond what a single seed can separate; Yoruba, the language whose caps fell from
58/240 to 7/240, is unchanged or slightly better. Italian has no reference transcript (not measured). With the
eight-stream deletion audit (section 18) this closes the content-completeness check of W2T-FLAT at screening
level; listening (`listening_packs/latest_w2t`) is still the owner's.
