### 1. Step A — Calibration of the end-of-speech estimate

**Are the controls and `USABLE` criteria sound and sufficient?**  
No. Four load-bearing gaps weaken the calibration:

1. **Circularity in `CUT`.** Removing "the last 0.2 / 0.4 / 0.8 s of speech" requires knowing where speech ends *independently* of the level-based estimator under test. Cutting from file end merely trims the ~0.65 s trailing silence; cutting from STIT's own endpoint tests the detector against itself. You need an independent speech-end reference (e.g., forced alignment / ASR word-end timestamps or quick manual endpointing on the 94 references).
2. **`NOISE TAIL` is built but omitted from the `USABLE` gate.** Only `SILENT TAIL` (digital zeros—trivial for any energy detector) is gated. G1's trailing non-speech contains decoder floor noise/hiss/room tone; `NOISE TAIL` must be part of the `USABLE` gate.
3. **Metric mismatch via the `OR` clause.** `USABLE` accepts `premature end OR active speech shorter than the intact twin by ≥ 0.3 s`. Downstream, Step B relies on **endpoint timestamp error** (`≤ 2 frames`), whereas Step C relies specifically on the **`STIT premature-end` flag** (with no twin-length check). An `OR` lets a language pass Step A with 0% recall on `premature-end` and still be trusted in Step C. Validate the two signals separately against their downstream roles.
4. **Small-N discretization on the confirmation half.** Splitting ~12 sentences/language into 6 calibration + 6 confirmation makes "≤ 10% of intact items flagged" collapse to **0 of 6** (1 false positive = 16.7% fails). Moreover, 3 tail lengths × 6 sentences (18 items) and 2 cut lengths × 6 sentences (12 items) are clustered by sentence, not independent. Skipping 0.2 s cuts also leaves single-syllable/final-consonant truncations uncalibrated.

**Estimator failures Step A would miss:**
- **Babble, hallucinated syllables, or repeats** in the tail: an energy detector classifies them as active speech, understating trailing non-speech and miscounting trimmed babble as a *false* "early stop".
- **Breath, sighs, or elevated decoder hiss/hum**: shifts the detected speech end late, again inflating false "early stops" and hiding trailing non-speech.
- **Soft final phonemes** (unstressed vowels, final fricatives/plosives below the energy floor): the estimator places speech-end *before* the actual final phoneme, missing real cutoffs (false negatives).
- **Abrupt edit artifact vs. natural model stop**: hard-cutting real audio leaves an unnaturally sharp energy step at EOF (easy for STIT's `premature-end` heuristic to detect), whereas a model stopping early at a word boundary, pause, or gentle energy decay will not produce that step.

**Is editing real audio a valid proxy for model truncation?**  
It is a valid **necessary floor** (an estimator failing on clean edited audio cannot be used), not a sufficient proxy for model truncation because clean hard cuts lack decoder noise floors, prosodic fade-outs, breath/babble tails, and pause-boundary stops.

**One cheap addition:**  
Audit STIT's endpoint and `premature-end` flag directly on **~20–30 existing G1-EMA generations** (stratified: the 5 already-flagged items, the 13 items flagged early at −4 in `STOP_FRAMES.md`, and ~10 random normal stops) using ~20 minutes of human listening/waveform endpointing (or forced alignment). Zero GPU cost, and it directly measures the real-to-model calibration gap and false-early-stop rate on babble/breath/hiss.

---

### 2. Step B — Offline threshold screen

**Are the candidate criteria decidable and adequately conservative?**  
Not cleanly decidable as written, with three concrete issues:

1. **Ambiguous scope and integer cliff on the 2% cap.** Over 4 languages × 12 sentences = 48 generations/seed (96 total), "≤ 2% overall ... and in each seed" means **0 of 48** per seed (0.96) and **≤ 1 of 96** overall (1.92), tightening further if `sw` fails Step A (36/seed, 72 total). State exact integer counts and clarify pooled vs. per-seed scope. (Also note: "caps do not increase" is vacuously true offline since lowering the threshold is monotone.)
2. **Composition bias in mean trailing non-speech.** Lowering the threshold rescues formerly capped generations (which typically have long trailing non-speech) into the "normal stop" pool, distorting the group mean. Measure the `≥ 0.2 s` reduction on the **paired set** of items that stopped normally at −1, and report newly uncapped items separately. Also include the **seed-shared-frame share** required by `STOP_FRAMES.md` (currently omitted from Step B).
3. **Hidden non-evaluated languages & missing tie-breaker.** Gating only on `cs, en, it, sw` leaves the other 4 panel languages (`yo, rw, hi, xh`, where `yo` accounted for 6/17 of frame-83 shared stops) unchecked; report early-stop counts for *all* USABLE panel languages. Add an explicit rule for choosing one candidate if multiple thresholds pass.

**Is "ambiguous items excluded" a bias?**  
Yes—**survivorship/selection bias**. Items with unclear endpoints (quiet endings, babble, already-incomplete speech, or capped items) are precisely the items most susceptible to early stopping. Dropping them biases early-stop rates downward on a razor-thin 1-item gate. Pre-define "ambiguous", set a hard maximum ambiguous rate per language (e.g., > 5% invalidates), and report worst-case bounds counting all ambiguous items as early stops.

**Is the threshold choice a forking path?**  
Yes, in two ways:
1. **Post-hoc grid selection (data peeking).** `STOP_FRAMES.md` already ran replay on these exact 188 traces at −2, −4, −6 and saw −2 yield −0.15 s / 3 early and −4 yield 13 early. Choosing `{−1.5, −2, −2.5, −3}` zooms into an already-observed window on the same data. That is acceptable only if Step B is explicitly treated as an **exploratory screen** and Step C confirms on genuinely out-of-sample data/seeds.
2. **Unresolved selection among 4 correlated thresholds** without a pre-registered tie-breaker.

---

### 3. Step C — Confirmation by generation

**Should confirmation use NEW seeds?**  
**Yes—this is the single biggest methodological flaw in ST1.** Stop frames lock onto seed-specific noise frames (32% at shared frames), and Step B selected the threshold on seeds 11 and 29. Worse, in deterministic generation with the same seed, lowering a pure stop threshold does not alter any frame before the new stop—it reproduces the **exact same audio prefix** truncated at the exact frame Step B already identified. Re-running seeds 11 and 29 therefore tests code determinism, not generalization, and overfits the noise spikes of two seeds. Confirmation must run on **new, held-out seeds** (at least 4–6 new seeds, given high seed-to-seed variance under seed-locked stopping; keep at most one original seed solely as a determinism sanity check, excluded from pass metrics).

**Is the pass rule sufficient to recommend a setting as a documented option?**  
No, for four reasons beyond the seed issue:
1. **Low power and ASR masking at 0.02 WER/CER on 12 sentences.** One clipped final word on 12 sentences can stay under 0.02, and context-aware ASR decoders often hallucinate clipped final syllables/words, hiding real audible truncation.
2. **Weak truncation safeguard and no listening check.** "No new STIT premature-end flag" inherits Step A's unvalidated flag recall (and allows 20% misses at ≥ 0.4 s, with 0.2 s untested). Add a small blinded listening check on the ~10–15 most-shortened / earliest-stopping clips.
3. **Unverified language generalization.** Recommending a general option after ASR-evaluating only 4 languages (possibly 3 if `sw` fails Step A) contradicts `STOP_FRAMES.md`'s own finding that the trade-off depends on the language set. Any documented option must be scoped strictly to evaluated USABLE languages.
4. **Under-specified and mis-gated patience rule.** Patience has no pre-registered `(N, threshold)` grid and is blocked if single-threshold Step B yields no candidate—even though patience specifically targets the single-frame noise spikes that defeat a single threshold. (Also carry over the paired trailing-silence metric and seed-shared-frame share from Step B.)

---

### 4. Leakage into the published preview & cheapest route (A → B → C vs. patience first)

**Can anything in the decision rules leak into `v0.2.0-preview.1` claims?**  
The staged `v0.2.0-preview.1` files and default (`−1`) are properly quarantined by the explicit freeze rule. The remaining leakage risks are subtler:
- **Benchmark contamination:** Tuning (Step B) and confirming (Step C) on the same 94-sentence panel and same 2 seeds used for the preview's model card turns the evaluation benchmark into a dev set, inflating any "next card" comparison of default vs. option.
- **Silent scope creep from `UNSUPPORTED`/unevaluated languages:** Documenting an option as model-wide when `sw` (if unsupported in A) or `yo/rw/hi/xh` (absent from C's ASR check) had no truncation gate lets an untested claim enter the next card.
- **Over-framing a marginal trim:** A 0.2 s drop (1.59 s → ~1.39 s vs. 0.65 s real speech) does not solve trailing silence and should be framed strictly as a minor trim, not a fix.

**Is A → B → C the cheapest route, or should patience be tested first?**  
Keep a **fixed Step A first** (CPU-only; you need a calibrated endpoint check for *any* stopping rule), **but screen patience on CPU alongside Step B rather than deferring it to GPU-only Step C or gating it on single-threshold success.**  
`STOP_FRAMES.md` already shows single-threshold `−2` yields only −0.15 s across the panel, so single-threshold is already marginal. Contrary to Step C's assumption, a patience rule `(τ < −1, N ≥ 2 consecutive frames)` **is largely replayable offline on CPU**: every crossing of `N` consecutive frames above `τ` that occurs *before* the default `−1` stop is 100% observable in the existing traces (giving exact early-stop counts, exact trailing-silence savings on uncensored items, and an exact count of right-censored items that hit `−1` first). The cheapest trustworthy route is: **Fixed Step A (CPU) → Step B screening both single thresholds and a small pre-registered patience grid (e.g., `τ ∈ {−3, −4, −5}`, `N ∈ {2, 3}`) on existing traces (CPU) → Step C on NEW seeds (GPU) for the single best surviving rule (threshold or patience).**

---

### 5. Most informative NEXT experiment after ST1

The highest-value next step is a **training-side diagnostic ablation** that freezes the G1 anchor backbone and retrains *only* the stop head (plus a matched 2,000-step continuation check that isolates stop-head EMA), crossing two factors: **(1) stop supervision** (original file-end BCE vs. class-weighted / multi-frame positive labels anchored to forced-aligned speech end after trimming trailing target silence) and **(2) noise/objective coupling** (feeding the stop head the deterministic pre-noise backbone state vs. the noisy sampled frame, and detaching stop-head updates from slow EMA decay), measuring cap rate, trailing non-speech, seed-shared-frame share, post-speech logit margin, and cross-seed logit variance. Because G1 already separates speech (`−11.2`) from post-speech (`−6.6`) by ~4.6 logits yet fails to cross `−1`, this single cheap experiment cleanly separates three competing causes: if frozen-backbone head retraining eliminates the `−6.6` plateau and collapses the 32% seed-shared-frame share, the backbone already encodes end-of-speech cleanly and the defect is stop-head supervision/calibration—which also explains why slow EMA helps the anchor (denoising sparse 1-frame-per-utterance stop gradients) but hurts 2,000-step continuations (the sparse head lags backbone drift, directly verified by excluding or shortening EMA on the stop head); conversely, if the re-labeled frozen-backbone head stays seed-locked, the cause is upstream noise leakage or joint-objective interference in the backbone, justifying a full joint-training fix rather than a cheap head or data patch.

---

### Verdict per step

- **Step A — `GO WITH FIXES`**
  1. Use an independent speech-end reference (forced alignment/ASR word ends or manual endpoints on the 94 references) to construct `CUT` non-circularly.
  2. Add `NOISE TAIL` recovery to the `USABLE` criterion alongside `SILENT TAIL`.
  3. Split the `OR` clause: validate endpoint accuracy (for Step B) and `premature-end` flag recall/FPR (for Step C) separately.
  4. Resolve the confirmation-half N=6 discretization (`≤ 10%` = 0/6) and sentence-clustering issue (e.g., specify exact integer thresholds, pool/stratify across confirmation items cleanly, and report 0.2 s cuts).
  5. Add a ~20–30 clip endpoint audit on existing G1-EMA outputs to measure the real-to-model calibration gap.

- **Step B — `GO WITH FIXES`**
  1. Label Step B explicitly as an exploratory screen on already-peeked traces, and pre-register a single tie-breaker rule for advancing a candidate.
  2. Replace the ambiguous `≤ 2%` wording with exact integer caps (clarifying pooled vs. per-seed) and report early-stop counts across *all* USABLE panel languages, not only `cs, en, it, sw`.
  3. Compute the `≥ 0.2 s` trailing-silence reduction on the **paired** default-normal-stop subset (reporting newly uncapped items separately), and add the **seed-shared-frame share** from `STOP_FRAMES.md`.
  4. Pre-define "ambiguous", cap the allowable ambiguous fraction per language, and report worst-case bounds treating ambiguous items as early stops.
  5. Add a small pre-registered offline patience grid `(τ, N)` to Step B (reporting right-censored items) so patience can qualify for Step C independently of single-threshold results.

- **Step C — `REDESIGN`**
  1. Confirm on **new, held-out seeds** (at least 4–6 new seeds; do not use the Step B tuning seeds 11 & 29 for pass/fail—keep at most one as a determinism check only).
  2. Pre-register the patience rule's `(N, threshold)` selection and allow it to enter Step C even if no single threshold passes Step B.
  3. Add a quick blinded listening check on the ~10–15 most-shortened / earliest-stopping generations to catch final-word/soft-phoneme cutoffs missed by STIT and smoothed over by ASR.
  4. Use the paired trailing-silence metric and include seed-shared-frame share in the pass/reporting table.
  5. Scope any resulting documented option explicitly to the evaluated USABLE languages (and frame a ~0.2 s reduction accurately as a minor trim, not a resolution of trailing silence).
