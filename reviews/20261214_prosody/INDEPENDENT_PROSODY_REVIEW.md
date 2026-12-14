# Independent review: tempo, pauses and prosody of the G1 anchor

Date: 2026-12-14. Role: independent scientific review before the A0 / A1 pair. Nothing was trained, generated or
changed: the measurements below read existing files on the workers at lowest CPU and I/O priority, standard
library only, aggregates only, nothing written there. Implementation is left to the main agent.

Labels: **VERIFIED** = measured or read today; **RECORDED** = stated by an existing report, not re-measured;
**RECALLED** = from memory of the literature or the campaign, not checked today; **HYPOTHESIS** = not tested.

## 1. Verdict

1. **The fast speech is mostly produced at inference by guidance, not by the missing punctuation.** On stored
   renders of the anchor (same checkpoint, same rows, same seeds, each row's own same-speaker prompt), guidance 2
   gives a speech span of 0.87 of the real target and an articulation rate 17 % above it; guidance 1 gives 1.02
   and a rate equal to the real one. Guidance 2 is shorter than guidance 1 in 93 % of 271 pairs. VERIFIED,
   exploratory instrument (section 2).
2. **Guidance also removes pauses**: pauses of 160 ms or more per item are 0.42 in real targets, 0.37 at
   guidance 1 and 0.15 at guidance 2. VERIFIED, same instrument.
3. **A foreign prompt voice, the averaged weights and sampling luck are not needed to explain it**: the effect is
   present with the row's own prompt, equal for raw and averaged weights (0.89 and 0.87), and stable across seeds
   (median max/min span within an item 1.02). VERIFIED.
4. **Boundary tokens from punctuation cannot be the main lever.** They cannot change the articulation rate, and
   in the training audio most real pauses are not at punctuation: 67 % (English) to 88 % (Yoruba) of the
   inter-word gaps of 200 ms or more follow a word with no punctuation. VERIFIED from stored word times.
5. **The A0 / A1 pair, read only at guidance 2, risks a false negative**: whatever pauses A1 learns would be
   squeezed by the same guidance. It should not run before the guidance question is settled, and it must be read
   at more than one guidance value.
6. Two data-side defects are real and independent of the above: the split rule deletes the largest pause of the
   2-5 s window from every training target, and the stop target follows an unpredictable silent tail. They matter
   for complete sentences and for stopping; they do not explain the articulation rate.

Guidance 1 is not a fix by itself: it is RECORDED to cost intelligibility (campaign log of 9 December) and it
raises the cap rate here (51 capped of 404 against 23). The design problem for the next anchor is therefore:
**a model that is intelligible at low guidance, or a guidance that does not extrapolate time.**

## 2. Measurements run today

### 2.1 Generated against real, one instrument for both (worker 1)

Sources: the anchor's stored final evaluation (`runs/W2-HYBRID/eval_final_{ema,raw}/gen/`, 202 rows of the held-out
panel x 2 seeds x guidance 1 and 2, prompt policy `self_split`) and the real target recordings of the same rows.
Instrument: 20 ms RMS frames; active = above the file's 95th-percentile RMS minus 30 dB; speech span = first to
last run of three active frames; pause = inactive run of 160 ms or more inside the span; articulation rate = IPA
phones (stress, length and tone marks not counted) / (span - pauses). The same code read both sides. It is NOT a
calibrated speech detector. Excluded: rows without a split (the reader-corpus rows, 112 renders), capped renders,
40 unreadable or silent files. The panel includes one language outside the anchor's seven.

Averaged weights, all languages (n = 273 at guidance 1, 309 at guidance 2):

| | real | guidance 1 | guidance 2 |
|---|---:|---:|---:|
| speech span, generated / real (paired median) | 1 | 1.025 | 0.870 |
| articulation rate, phones per second (median) | 11.0-11.2 | 10.98 | 12.91 |
| pause share of the span (mean) | 0.035 | 0.028 | 0.012 |
| pauses of 160 ms or more per item (mean) | 0.41 | 0.37 | 0.15 |
| silent tail after speech, seconds (median) | 0.59 | 0.94 | 1.00 |
| total duration, generated / real (median) | 1 | 1.25 | 1.02 |
| capped renders (of 404) | — | 51 | 23 |

Per language at guidance 2 the span ratio is 0.76 (sw, yo), 0.89 (cs, hi), 0.94 (en), 0.97 (xh); at guidance 1 it
is 0.97 to 1.22 for the same six languages. Raw weights: 1.012 at guidance 1, 0.886 at guidance 2. The same picture holds on the separate
stop-forensics panel at guidance 2 (n = 130: span 0.883, rate 13.24 against 11.27, pauses per item 0.12 against
0.36, total duration ratio 1.003).

Two things to notice. First, at guidance 2 the TOTAL duration matches the real one while the speech is 13 %
shorter: the difference becomes silence before the stop. Second, the tail is about 0.4 s longer than real at both
guidance values: stopping late is a separate defect.

### 2.2 The training targets (worker 2, stored word times joined exactly to the pool; 11,012 rows with a split)

- Speaking rate differs by more than a factor of two between corpora: 6.7 phones per second (Yoruba) to 16.0
  (Italian, one corpus), with pause shares from 3 % to 28 %.
- **The split deletes the main pause.** The pause at the split point has median 0.28 s (90th percentile 0.72 s);
  in 41 % of rows it is the widest gap of the whole utterance; at most 0.1 s of it survives at the head of the
  target. Where the orthography has punctuation, the split fell on a punctuated word in 18 % (cs) to 34 % (en) of
  rows, although punctuated positions are about 6 % of word boundaries. The model never sees a clause boundary
  followed by its pause and a restart at the most prominent boundary of the sentence.
- What remains in the targets: 2.1 gaps of 200 ms or more per target on average; 35 % of targets have none
  (84 % for one Czech corpus, 0 % for the Italian reader corpus).
- **Punctuation predicts a pause, but most pauses are elsewhere.** Share of gaps of 200 ms or more after a word:
  no punctuation 7-29 %, minor boundary 37-89 %, major 59-86 %. Counted the other way: of all such gaps, the share
  at unpunctuated positions is about 67 % (en), 86 % (hi), 88 % (yo).
- **Word times cannot place the end of speech.** In four corpora the last word is 2.2 to 4.2 times longer per
  phone than the row's average and ends at the file end: the aligner stretched it over the trailing silence. By
  energy the real tails of the panel are 0.15 to 1.5 s.
- Within a corpus the prompt half and the target half correlate in rate only moderately (0.14 to 0.57), and the
  prompt half is systematically faster than the target half (it has no final lengthening and no tail).
- A target carries 0.5 to 0.95 phones per 80 ms latent frame: one frame is about one phone. A pause shorter than
  two frames is not a distinct event for this model.

### 2.3 Not measured

The prompt-voice effect (no swap exists in stored renders); temperature (every stored render uses 0.3); F0 and
energy range (no tracker was run); complete sentences (the panel targets are post-split fragments, so it
under-represents exactly the pauses the split removed); the foundation's own behaviour under guidance.

## 3. Why guidance would compress time (HYPOTHESIS, with the code facts behind it)

VERIFIED in `scripts/eval_upb_native.py`: the guided vector is `z_null + g * (z_cond - z_null)`, the null branch
receives neither text nor voice (only the start token and the generated audio history), the latent is decoded in
one step from noise scaled by temperature 0.3.

Given the same audio history, an unconditional model is good at one thing: continuing what is already happening
— holding a vowel, staying silent. The conditional model adds "move to the next phone". Extrapolating the
difference with g = 2 over-weights "advance" and subtracts "sustain": steady states and silences are shortened,
which is what the table shows (higher articulation rate AND fewer pauses, both). The same argument predicts
flatter emphasis, since lengthening is one of its carriers; that part is not measured.

Two further facts make the null branch a weak reference. Text and voice are dropped independently at 0.2 in
training (VERIFIED in `upbn/train.py`), so the joint null used at inference is trained on about 4 % of rows; and
guidance removes the voice together with the text, so it also amplifies whatever the prompt contributes.

No external reference is cited for the rate effect: none is recalled with enough confidence. The measurement
above is the evidence.

## 4. Apportioning the causes

Judgment, to be revised by the experiments of section 7:

| candidate | role | evidence |
|---|---|---|
| guidance at 2 | main cause of the articulation rate and of most missing pauses on the panel | VERIFIED 2.1 |
| stop target after an unpredictable tail | late stop, silent tails, caps; not the rate | VERIFIED tails; RECORDED stop forensics |
| split rule | the strongest pause of each sentence absent from targets; no sentence-initial target; likely matters most for complete sentences | VERIFIED 2.2; effect on output HYPOTHESIS |
| missing punctuation | pause PLACEMENT at clause boundaries; cannot explain rate; covers a minority of real pauses | VERIFIED 2.2 |
| prompt voice | plausible rate carrier at natural strength (real correlation 0.14-0.57); not needed for the measured effect | not measured |
| temperature 0.3, one-step decoding | plausible flattening of duration and pitch variance | not measured |
| averaged weights | not a cause | VERIFIED 2.1 |
| IPA representation | no mechanism for rate by itself; relevant only through what it omits (boundaries, rate) | reasoning |
| corpus heterogeneity | a 2.4x spread of real rates that the model must infer from prompt and language | VERIFIED 2.2 |

## 5. Critique of the current proposals

- **"The strongest explanation is the recipe" is not supported for tempo.** At guidance 1 the anchor already
  reproduces the real rate and most pauses with the recipe as it is. The recipe gap is real for clause-boundary
  placement; it is the second problem, not the first.
- **H4 bundles guidance with weight averaging.** They separate cleanly: averaging does nothing, guidance does
  almost everything measured here.
- **The decision rules of A1 fix no guidance value.** A speech-rate ratio band of 0.92-1.08 would be met or
  missed by the choice of guidance alone. Every rule needs "at guidance g" and the pair needs at least two values.
- **Punctuation as the label throws away most of the supervision.** 2,507 rows have no punctuation at all and,
  where it exists, it marks a third or less of the real pauses. The 995 rows withheld for "ambiguous tokens" are a
  further loss that an audio-derived label does not incur.
- **`boundary_known` is necessary but still answers the wrong question.** It distinguishes "no annotation" from
  "no boundary"; it does not tell the model whether the speaker paused. With an audio-derived label there is no
  unannotated row.
- **The proposal keeps the split rule in both arms.** That is right for a matched pair, but then neither arm can
  learn the pause the rule deletes; a positive A1 would be bounded by this and a null A1 partly caused by it.
- **Stage 0 lists "fixed guidance / temperature" probes as exploratory listening.** They deserve to be the first
  measured experiment, with the instrument of 2.1 made reusable and calibrated, before any training GO.
- **Agreed**: fresh matched anchors over a continuation; no inference-time splitting; persist the trim and
  segmenter policy; an independent completion instrument.

## 6. Mechanisms proposed (all keep the shared backbone, the latent rate and streaming)

**G. Guidance that does not extrapolate time (inference only).**
G1: a scale sweep, to find whether an operating point exists with acceptable intelligibility and a rate ratio
near 1. G2: text-only guidance — the null branch keeps the voice and drops only the text. That branch is trained
four times more often than the joint null, and it stops amplifying the prompt. G3: guidance applied to the
component of the difference orthogonal to the conditional vector, or with the norm of the guided vector rescaled
to the conditional one (RECALLED: projected and rescaled guidance are used against over-saturation in image
diffusion; here they are a hypothesis). G4: a scale that depends on the frame, lower where the conditional
branch itself predicts low energy. All four are a few lines in the evaluator and the serving bridge and cost no
training.

**L. A model that needs less guidance (training).** The need for g = 2 is itself the defect. Candidates, each a
single-factor arm: a higher or structured text dropout so the conditional branch is stronger and the text-only
null is well trained; distilling the guided output of the anchor into an unguided student with the DURATION
target taken from real audio (the student learns guided clarity at real tempo); a longer or larger parent.
Only worth a GPU-hour once G has shown what guidance cannot give.

**B. Break lane derived from audio (training, replaces punctuation as the label).** For every word boundary of
every row, a class from the stored word times refined by energy: none, short (160-400 ms), long (over 400 ms).
It becomes a feature on the word-final segment, append-only, with label dropout so the model also runs without
it. At inference the lane is filled from punctuation by a rule or a small text-side predictor, or left empty;
it never needs the audio. Punctuation then becomes a PREDICTOR of breaks, evaluated as such, and the rows
without punctuation are fully used. RECALLED: alignment-derived silence tokens are standard in non-autoregressive
recipes built on forced alignment, and break-index annotation has a long tradition; neither is new, the point is
that it fits this data exactly.

**R. Local rate conditioning (training).** One scalar per utterance — phones per second of the target relative
to its corpus median, binned — fed like the language conditioning, with dropout. It gives the model the 2.4x
spread explicitly instead of through the prompt, gives the user a tempo control, and is a streaming-safe form of
duration information: it is local and known before generation, unlike a total-duration target. RECALLED: binned
speaking rate computed from phones per second is used as a conditioning attribute in description-controlled
systems; total-duration conditioning is how non-autoregressive flow-matching systems fix length, and it is the
part that does not suit streaming. Explicit per-phone durations (a duration predictor in the non-autoregressive
style) would replace the property under study — the backbone timing its own speech — and are not proposed.

**S. A split rule that keeps boundaries (data).** Choose the split among ALL qualifying gaps at random instead
of the widest, and keep the whole gap at the head of the target. Where reader identity exists, add complete
utterances with a prompt from another recording of the same reader, so sentence onsets and full-length
sentences enter the targets. Changes the pool: a new pool with its own receipt, never an edit of the G1 pool.

**E. A stop target that follows speech (data and loss).** Cut the tail at a fixed short margin after the
energy-based end of speech, or label every frame after it as terminal instead of one slot after a silence of
unpredictable length. The end of speech must come from energy: the word times cannot give it (2.2).

**P. Prominence, later.** Stress and tone already reach the encoder. A per-word prominence class from relative
duration, energy and F0 could follow the break lane with the same construction. Not before the measurement of
F0 and energy range shows that emphasis is in fact reduced and by which setting.

### Telling the silences apart

| event | definition from stored data | use |
|---|---|---|
| stop closure, gemination | inactive run under 160 ms (two latent frames), or inside a word | never a break; left to the phone features |
| short break | 160-400 ms between two words | break lane |
| long break | over 400 ms between two words | break lane |
| initial silence | before the first active frame | removed or fixed by the split rule |
| final silence | after the last active frame (energy, not word times) | stop target |

Validation before use: the classes must reproduce the punctuation contrast of 2.2 on the punctuated rows, and
the short class must not be dominated by one aligner or corpus.

## 7. Experiment ladder

Costs are indicative. "Panel" = the 202-row held-out panel, 2 seeds. Generation is inference only but still
needs a queue entry and the owner's consent to the allowance.

**P0. Make the instrument trustworthy (no GPU).** Re-run 2.1 with a calibrated estimator from the measurement
toolkit, add an F0 and energy range, include the reader rows by decoding their recordings. Control: the real
recordings passed through the codec and back must give a ratio of 1 against themselves. Falsifies this review if the guidance-2 span ratio is
0.97 or more under a calibrated instrument.

**P1. Stop traces (no GPU).** The stored `eos_traces.jsonl` of the same renders: lag between the energy end of
speech and the stop; behaviour of the stop logit inside internal pauses. Decides whether mechanism E is needed and
whether pauses and endings are confused. Falsification: lag within one frame of the real tail.

**P2. Guidance and temperature surface (about 0.2 GPU-h).** Guidance 1, 1.25, 1.5, 2 x temperature 0.3, 0.7,
1.0, averaged weights, panel. Read span ratio, pauses, cap rate, phone error where the recogniser is valid.
Outcome A: a point with span ratio 0.95 or more and phone error within a pre-registered margin of guidance 2 —
the tempo complaint is an operating-point choice. Outcome B: no such point — mechanisms G2-G4 and L are needed.
Risk: the recogniser is valid for five languages only.

**P3. Text-only guidance (about 0.1 GPU-h after a small reviewed evaluator option).** Same panel, null branch
with voice kept. Prediction: tempo closer to real than joint guidance at equal scale, intelligibility kept.
Falsification: the same compression — then time compression comes from the text difference itself and only G3-G4
or L remain.

**P4. Prompt-rate swap crossed with guidance (about 0.1 GPU-h).** Slow and fast consented prompts, same text,
guidance 1 and 2. Separates rate copying from guidance; the prediction of section 3 is that guidance amplifies
the prompt's effect. Falsification of rate copying: output rate independent of the prompt at guidance 1.

**P5. The foundation as a control (minutes).** The English foundation on the English rows with its own text
input at guidance 1 and 2. If it compresses equally, the effect is inherited and universal; if not, it was
introduced or enlarged by this training (for instance by the weakly trained joint null).

**P6. Complete sentences (about 0.1 GPU-h).** The 21 complete sentences of the listening pack at the settings
chosen in P2-P3, measured against their real recordings. This is the owner's actual complaint; the panel cannot
show the split-point pause.

Only after P0-P6:

**T1. Screening arms at 2,000 steps (about 0.5 GPU-h each).** Plain control, break lane B, rate scalar R, from
the foundation with the G1 recipe otherwise unchanged; read at two guidance values with break labels filled from
punctuation only (never from the test audio). RECORDED: 2,000-step parents were already readable in the
recovery campaign. Risk: prosody may be learned later than segments; a null at 2,000 steps does not close the
question, a clear positive justifies the 8,000-step pair.
Falsification of B: no gain in pause recall at labelled positions over the control at either guidance value
while the teacher-forced loss on break frames does improve (the label is learned but not used in free running).

**T2. The 8,000-step pair as proposed (about 1.9 GPU-h per arm)**, with the label of the winning screen, both
guidance values fixed in the decision rules, and the punctuation-only arm kept if the comparison between
punctuation and audio-derived breaks is itself of interest.

**T3. Split rule and stop target (S and E) as one further matched arm each**, on a new pool with its own receipt.

## 8. What not to do

- Do not launch A0 / A1 as written before P2-P3: the main measured effect is not a training effect.
- Do not adopt guidance 1 as the fix without the intelligibility and cap numbers.
- Do not use break labels computed from the evaluation audio at inference: that tests the label, not the model.
- Do not treat the word times as the end of speech, or energy runs under two latent frames as pauses.
- Do not add a per-phone duration predictor, per-language prosody heads or inference-time sentence splitting.
- Do not edit the G1 pool; every data change is a new pool with a receipt.

## 9. Open points and limits

- The instrument of 2.1 is uncalibrated; it is the same on both sides, which protects the comparison, not the
  absolute values. Capped renders are excluded, and guidance 1 has more of them.
- Reader-corpus Italian rows are absent from 2.1; the panel has 17 to 59 usable renders per language and setting.
- The mechanism of section 3 is a hypothesis; P3 and P5 are its tests.
- Emphasis was not measured at all.
- The listening packs' guidance and temperature should be recorded next to the owner's impressions; if they were
  made at guidance 2, the impressions and section 2.1 describe the same thing.
