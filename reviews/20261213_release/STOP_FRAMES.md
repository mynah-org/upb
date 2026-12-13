# Stop frames shared across sentences of one seed (observation of 13 December, made while preparing the G1 samples)

**What was seen.** The first listening samples of the release candidate (standalone loader, seed 11) ended at the
same frame for different sentences and languages (frame 63 for five of the first fifteen, frame 90 for five). The
same pattern is in the day's evaluator generations of the parent-language panel (94 sentences, 2 seeds; entries
VERIFIED by the execution audit) — it is not a property of the loader.

**MEASURED** (generations that stopped before the 240-frame cap; "shared" = a frame at which five or more
sentences of the same seed stop):
| system (same 94 sentences, seeds 11 and 29) | most common stop frame, seed 11 | share of generations at a shared frame |
|---|---|---|
| G1, EMA weights (release candidate) | frame 83: 17 of 94 (cs 3, en 3, yo 6, rw 2, hi, sw, xh) | 0.32 (both seeds) |
| G1, raw weights | frame 124: 10 of 85 | not computed as a share; the same clustering |
| G0 (`v0.1.0` encoders over Mixed23), matched panel of 12 December | frame 34: 7 of 93 | 0.13 / 0.12 |
| Mixed23, matched panel of 12 December | frame 93: 5 of 92 | 0.05 / 0.06 |
A plain acquisition arm from G1 shows it too (K0Lb, EMA, Kabyle panel: frame 49 for 13 of 145).

Trailing non-speech (STIT estimate) of the G1-EMA generations: at frames shared by five or more sentences, mean
2.13 s, median 1.7 s (57 generations); at frames shared by fewer than three, mean 1.26 s, median 0.89 s (78).
Inside one shared frame the active speech ends at very different times (frame 83 = 6.6 s: active speech from 2.1 to
4.9 s, trailing from 0 to 4.4 s). STIT flags a premature end in 5 of these 135 generations (2 at shared frames):
the speech is complete, the model then waits.

**Reading (HYPOTHESIS; supported by the seed-specific frames below, mechanism not tested).** Every generation of a seed draws the same noise at the same frame index.
After the speech has ended, G1's stop logit stays below the threshold and crosses it mostly when the frame's noise
favours it — so the stop time is set by the noise sequence, not by the end of the text. This agrees with the
stop-logit traces of `reviews/20261213_ema/` (the post-speech logit rises slowly; a threshold of −4 instead of −1
would remove nearly all cap cases with at most 3 early stops of 146). The earlier models do it far less.

**What follows.**
- Release: stated in the card as the generation's main measured weakness (trailing silence; trim it). It does not
  change the content of the speech. The default threshold stays −1: every number of the card was measured with it.
- Track S: a seed-shared-frame share and the trailing non-speech after a normal stop become stop measurements of
  the promotion gates (section 14 item 3 of `docs/SUPERVISED_TRACK.md`), beside the count at the cap — the count
  at the cap alone called G1's stopping good on six languages. The threshold calibration block (pre-registration
  owed) must report all three, per seed.
- Evidence already in hand for the noise reading: the shared frames are SEED-specific on the same sentences
  (seed 11: frames 83, 59, 124; seed 29: frames 34, 75, 72, 125). What it does not show is why G1 does it more
  than the earlier models (candidates: the stop head's training under the joint objective; the trailing silence
  of the training targets — both are questions of section 14 item 3, not of this release).

## Would a lower stop threshold fix it? (offline replay of the stop-logit traces, 13 December, CPU)
`experiments/nc1/eos_trace_summary.py` on the same VERIFIED generations (parent-language panel, 188 per system):
the threshold can only be lowered offline (nothing exists after the actual stop). "Early" = the stop would come
more than two frames before the end of speech as STIT's level-based estimate places it — an estimate.
| G1, EMA weights | at the cap | would stop early | trailing after a normal stop |
|---|---|---|---|
| threshold −1 (the default, as generated) | 10 | — | 1.59 s |
| −2 | 4 | 3 of 188 | 1.44 s |
| −4 | 0 | 13 of 188 | 0.93 s |
| −6 | 0 | 19 of 188 | 0.57 s |
(raw weights: −2: cap 13, early 7; −4: cap 1, early 25.) Mean stop logit while speech lasts −11.2; in the half
second after its end, mean −6.6, maximum −4.3: after the speech the logit sits well below the threshold.
**Reading**: on the supported languages no single threshold removes the trailing silence without cutting speech
(−4 would cut about 7 % of the generations). The default stays −1 for the preview; −2 is the only lower value
whose predicted cost is small (3 of 188), and it removes little. A fix belongs to training (the stop head), not
to the threshold — an input to section 14 item 3. On the Kabyle panel of an acquisition arm the same replay had
looked better (at most 3 of 146 early at −4): the trade-off depends on the language set.
