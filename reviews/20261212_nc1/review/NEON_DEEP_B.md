# Independent Review — Part B: Model as a Usable Product and Consolidation Strategy

Every statement below is tagged `[EVIDENCE: <section in bundle>]`, `[HYPOTHESIS]`, or `[SPECULATION]`. External literature citations are marked `[UNVERIFIED]` because primary sources cannot be checked in this session.

---

## 1. Can `W2-HYBRID` Already Serve as an Experimental Multilingual IPA-Input TTS Preview?

**Verdict: Not in its current state.** `[EVIDENCE: GENEALOGY §5.9, EVIDENCE ON ANCHOR]` `W2-HYBRID` cannot be published today as a usable preview because no public inference export or runtime loader exists, zero human listening has been conducted, Yoruba (`yo`) fails to stop in 32% of generations, and the sole intelligibility metric is blind on half the advertised languages. `[HYPOTHESIS]` After clearing a ~1.0–1.5 GPU-hour evaluation gate, resolving or quarantining `yo` stopping, verifying weight-redistribution licenses, and shipping a minimal runtime loader, `W2-HYBRID` (EMA weights) can plausibly serve as a tightly scoped **developer/research IPA-input preview** on the languages that pass evaluation—completely independent of the failed/partial held-out composition results.

### What is supported by the bundle
- **Architecture and footprint**: `W2-HYBRID` combines a 316.0 M-parameter Pocket-TTS FlowLM backbone with a 0.86 M-parameter hybrid phonetic encoder (316.9 M total, float32), operating at 12.5 Hz latent frames with a 5 s voice prompt and direct IPA-to-feature conditioning without a text tokenizer `[EVIDENCE: EVIDENCE ON ANCHOR; ARCHITECTURE NOTES]`.
- **Training provenance**: Trained 8,000 steps (batch 8; 64,000 draws over 11,412 rows across `cs, en, hi, it, sw, xh, yo`) from `kyutai/pocket-tts` `english_2026-09_24l` (rev `db04f0e`), with no dependency on legacy EU14/AFR7/Mixed23 checkpoints `[EVIDENCE: EVIDENCE ON ANCHOR; GENEALOGY §2]`.
- **Phone-recognition parity on 4 of 7 languages (EMA weights only)**: Under `wav2vec2-xlsr-53-espeak-cv-ft` (guidance 2, 2 seeds), `cs` (0.224 [0.204, 0.268] vs real floor 0.207), `en` (0.171 [0.153, 0.203] vs 0.202), `it` (0.191 [0.178, 0.202] vs 0.191), and `sw` (0.271 [0.244, 0.345] vs 0.263) sit near or below the real-speech recogniser floor with 0–1 frame caps out of 42–60 generations `[EVIDENCE: EVIDENCE ON ANCHOR]`.
- **EMA necessity**: Raw step-8,000 weights fail stopping heavily (`en` 20/60, `yo` 25/60, `xh` 8/60) despite similar PER; only EMA weights are viable for inference `[EVIDENCE: EVIDENCE ON ANCHOR]`.

### What is NOT measured (or invalid as evidence)
- **Usability / intelligibility on `hi`, `xh`, `yo`, and `rw`**: The recogniser's own real-speech error floor is 0.547 (`hi`), 0.446 (`yo`), 0.366 (`xh`), and 0.484 (`rw`, n=10) `[EVIDENCE: EVIDENCE ON ANCHOR]`. `[HYPOTHESIS]` A phone recogniser that misrecognises 37–55% of real human speech cannot distinguish intelligible synthesis from severe phonetic degradation (e.g., missing Hindi aspiration/retroflexion, mangled Xhosa clicks, or broken Yoruba lexical tone).
- **Zero human perceptual evidence**: Naturalness, intelligibility, prosody, lexical tone, and codec/acoustic artifacts have never been audited by listening `[EVIDENCE: EVIDENCE ON ANCHOR; FINDINGS]`.
- **Voice-cloning fidelity**: Speaker similarity (same-language and cross-language) is unmeasured `[EVIDENCE: EVIDENCE ON ANCHOR]`.
- **Latency, throughput, and memory**: RTF, time-to-first-audio (TTFA), and peak VRAM/RAM on GPU or CPU are unmeasured `[EVIDENCE: EVIDENCE ON ANCHOR]`.
- **Long-form stability**: Nothing beyond the 240-frame (~19.2 s) cap has been tested `[EVIDENCE: EVIDENCE ON ANCHOR]`.
- **Standing against already-published models**: No matched comparison against EU14, AFR7, Mixed23, or the `english24l` foundation exists; `W2-HYBRID` could be strictly worse on overlapping languages `[EVIDENCE: EVIDENCE ON ANCHOR; GENEALOGY §2]`.
- **Inference export, runtime loader, and data redistribution licenses**: The public runtime loader for `UPBEncoder` is not built, and redistribution licenses for the 7 training datasets are not documented in this bundle `[EVIDENCE: GENEALOGY §5.9, §6]`.
- **Recogniser artifact on `en` and `rw`**: `W2-HYBRID` beats the real-speech floor on `en` (0.171 vs 0.202) and untrained `rw` (0.351 vs 0.484 on 10 real items) `[EVIDENCE: EVIDENCE ON ANCHOR]`. `[HYPOTHESIS]` This likely reflects espeak-IPA canonicalization matching `wav2vec2-xlsr-53-espeak-cv-ft` more closely than diverse real speech—or cleaner studio/synthetic acoustics—rather than superhuman intelligibility.

### What would make a preview misleading
- **Advertising "7-language TTS"** while `yo` hits the frame cap in 32% of runs and `hi`/`xh`/`yo` lack a valid intelligibility check `[EVIDENCE: EVIDENCE ON ANCHOR]`.
- **Advertising "zero-shot Kinyarwanda (`rw`)"** based on 20 model generations vs 10 real recordings with a 0.484 recogniser floor and undocumented language-FiLM conditioning `[EVIDENCE: EVIDENCE ON ANCHOR; ARCHITECTURE NOTES]`.
- **Implying UPB scientific claims apply to the preview**: `W2-HYBRID` holds zero acquired Kabyle capabilities, does not separate held-out emphatic pairs (`0.25` marked vs `0.23` plain twin), and uses a low-rank **language FiLM** (it is not language-ID-free) `[EVIDENCE: FINDINGS; ARCHITECTURE NOTES]`.
- **Omitting the missing G2P frontend**: Describing it as "TTS" without foregrounding that users must supply `phonetics_v2`-canonical IPA will produce broken output for anyone supplying raw text or standard Wikipedia/espeak IPA `[EVIDENCE: EVIDENCE ON ANCHOR; ARCHITECTURE NOTES]` `[HYPOTHESIS]`.
- **Implying superiority over EU14/AFR7/Mixed23** before running a matched benchmark `[EVIDENCE: EVIDENCE ON ANCHOR]`.

---

## 2. Minimum Evaluation Set Before Publishing an Experimental Preview

`[HYPOTHESIS]` Every item below is required before publishing `UPB preview 0`. The full pre-release GPU budget across Sections 2, 3, and 4 fits within **~0.90–1.20 GPU-hours** (inside the 1.5 GPU-hour cap), with CPU scoring free.

### 2.1 Intelligibility vs. paired real-speech floor
- **What**: Evaluate `W2-HYBRID` (EMA) on a speaker- and text-disjoint held-out set of 40 unique utterances × 2 seeds = 80 items per trained language (560 items total across 7 languages; optional +40 items on `rw` strictly labeled exploratory), stratified across short (3–7 s) and medium (8–15 s) utterances `[HYPOTHESIS]`. Score with (a) **language-appropriate orthographic ASR** (Whisper large-v3, Radford et al. 2023, *Robust Speech Recognition via Large-Scale Weak Supervision* `[UNVERIFIED]` for `cs, en, hi, it, sw`; MMS-ASR, Pratap et al. 2024, *Scaling Speech Technology to 1,000+ Languages* `[UNVERIFIED]` for `yo, xh, sw, hi, rw`) reporting CER and WER, AND (b) `wav2vec2-xlsr-53-espeak-cv-ft` PER for continuity `[EVIDENCE: EVIDENCE ON ANCHOR]` `[HYPOTHESIS]`.
- **Control / baseline**: The **exact same 40 real human recordings per language** scored by the same ASR/recogniser (paired utterance-level delta `model − real_floor` with 95% speaker-cluster bootstrap CIs, plus decode-failure/coverage rate so unaligned files are never silently dropped, per ledger `OWN-32`) `[EVIDENCE: FINDINGS]` `[HYPOTHESIS]`.
- **Pass / fail threshold ("experimental preview")**:
  - Where paired real-speech ASR CER ≤ 0.15 (valid automated sensor): **pass** if `model CER − real CER ≤ +0.05` absolute (upper 95% CI ≤ +0.08) and coverage ≥ 98% `[HYPOTHESIS]`.
  - Where real-speech ASR CER > 0.15 (weak sensor, likely `yo`/`xh`): automated score is **INCONCLUSIVE**; pass requires proficient/native human intelligibility check on ≥ 15 utterances (≥ 80% rated intelligible with intact lexical tone/clicks) `[HYPOTHESIS]`.
- **Cost**: Included in Core Panel generation below (**0.25 GPU-h** shared across 2.1, 2.2, 2.3; CPU scoring 0 GPU-h) `[HYPOTHESIS]`.
- **Stopping criterion**: Abort preview prep if > 2 of the 7 languages fail the automated threshold by > +0.10 CER `[HYPOTHESIS]`.
- **If not met (model card)**: Move failing languages out of the supported list into "Experimental / Unverified" (or omit from language tags); publish exact paired CER/PER, real floor, CI, and missing-item rate `[HYPOTHESIS]`.

### 2.2 Stopping reliability and truncation control
- **What**: On the 560-item Core Panel **plus** a 40-item 2×2 prompt-stress slice (`−18 dBFS` quiet vs normalized prompt × clean vs 1.5 s trailing silence prompt, directly targeting the causal parent failure mode `[EVIDENCE: FINDINGS]`), measure: (a) 240-frame cap rate, (b) trailing non-speech duration > 1.5 s after last VAD-voiced/aligned phone, and (c) **truncation rate** (loss of final word or ≥ 2 final phones via ASR end-token check + mandatory listening audit of all utterances whose duration is < 0.7× reference or shrinks > 0.3 s) `[HYPOTHESIS]`. Do NOT use the uncalibrated completion classifier that failed on Kabyle `[EVIDENCE: FINDINGS]`.
- **Control / baseline**: Real recordings (duration distribution) and raw-prompt vs normalized/trimmed-prompt paired runs `[EVIDENCE: FINDINGS]` `[HYPOTHESIS]`.
- **Pass / fail threshold**: Cap rate ≤ 5% per advertised language (≤ 3% aggregate); trailing non-speech > 2.0 s ≤ 5%; confirmed truncation ≤ 2% per language; zero systematic early cuts on internal pauses `[HYPOTHESIS]`.
- **Cost**: Included in Core Panel (**0.25 GPU-h** total for 600 short items; see Q4 for fix-specific runs) `[HYPOTHESIS]`.
- **Stopping criterion**: Any language exceeding 10% cap rate or 3% truncation after Q4 mitigation is quarantined from supported languages `[HYPOTHESIS]`.
- **If not met (model card)**: Explicitly report per-language cap rate and truncation rate; document mandatory prompt preprocessing (loudness normalization + trailing-silence trim) and VAD post-trim workaround `[HYPOTHESIS]`.

### 2.3 Speaker similarity (voice cloning fidelity)
- **What**: Score every Core Panel utterance using a frozen speaker-verification encoder (WavLM-Base-Plus-SV, Chen et al. 2022, *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing* `[UNVERIFIED]`, and/or ECAPA-TDNN, Desplanques et al. 2020, *ECAPA-TDNN* `[UNVERIFIED]`) across two prompt regimes: (a) **in-language** (different recording of same speaker) and (b) **cross-language** (e.g., English/Italian 5 s prompts driving all 7 languages), using ≥ 6 speakers (balanced gender) `[HYPOTHESIS]`. Also measure inter-speaker diversity (mean pairwise cosine between outputs driven by *different* prompts on the same text) to catch voice collapse `[HYPOTHESIS]`.
- **Control / baseline**: Same-speaker real-speech ceiling (`prompt vs held-out real utterance of target speaker`) and same-gender different-speaker impostor floor (`prompt vs random other speaker`) `[HYPOTHESIS]`.
- **Pass / fail threshold**: Normalized similarity `(sim − floor) / (ceiling − floor) ≥ 0.65` in-language and `≥ 0.45` cross-language, with inter-speaker diversity clearly below same-speaker similarity (no collapse to a single language-default speaker) `[HYPOTHESIS]`.
- **Cost**: 0 extra GPU-h (scored on Core Panel audio; CPU/lightweight embedding scoring free) `[HYPOTHESIS]`.
- **Stopping criterion**: If cross-language cloning collapses to training-language speakers (`normalized sim < 0.30`), do not block preview—restrict claims to in-language prompting `[HYPOTHESIS]`.
- **If not met (model card)**: Report in-language and cross-language cosine similarity beside ceiling and impostor floor; state plainly that voice cloning drifts toward training speakers cross-lingually `[HYPOTHESIS]`.

### 2.4 Listening pack (human references + legacy baselines)
- **What**: Assemble a deterministic, hashed FLAC listening pack: 10–12 utterances per language stratified by length AND outcome (must include high-CER and frame-cap failures—no cherry-picking), presenting 4 matched conditions per item: (1) real human reference, (2) `W2-HYBRID` EMA, (3) overlapping legacy phoneme baseline(s) (EU14/AFR7/Mixed23), and (4) `english24l` on `en` `[HYPOTHESIS]`. Conduct blind rating (5-point intelligibility + naturalness or paired preference) plus binary defect tags (unintelligible, truncated, trailing noise/babble, wrong voice, metallic artifact, broken tone/clicks) `[HYPOTHESIS]`.
- **Control / baseline**: Real human reference (ceiling) and published legacy models (incumbent baseline) `[EVIDENCE: GENEALOGY §2]` `[HYPOTHESIS]`.
- **Pass / fail threshold**: Owner sign-off across all 7 languages AND ≥ 1 native/proficient rater per language where owner is non-native (mandatory for `hi, sw, xh, yo, cs` if advertised as intelligible); < 15% severe defect rate per advertised language `[HYPOTHESIS]`.
- **Cost**: 0 extra GPU-h (drawn directly from Core Panel and Q3 Legacy Panel); human time only `[HYPOTHESIS]`.
- **Stopping criterion**: Stop release of any language with ≥ 20% unintelligible or catastrophic artifact ratings `[HYPOTHESIS]`.
- **If not met (model card)**: Publish the listening pack (using only redistributable/consented voice prompts!) including failure examples; label any language without native rater sign-off as `"Not verified by native listeners"` `[HYPOTHESIS]`.

### 2.5 Speed, memory, and clean-install export verification
- **What**: Build the inference export + standalone loader (`GENEALOGY §5.9` blocker), install into a fresh environment, and profile 30 utterances (10 short ~3 s, 10 medium ~10 s, 10 long ~18 s) for steady-state RTF, cold-start TTFA, peak GPU VRAM, and peak CPU RAM (plus CPU RTF if CPU inference is documented) `[EVIDENCE: GENEALOGY §5.9]` `[HYPOTHESIS]`. Run a 50-item export-vs-checkpoint parity check (and fp16/bf16 stability check if half-precision is offered) `[HYPOTHESIS]`.
- **Control / baseline**: Training checkpoint `W2-HYBRID/train/checkpoint_008000.pt` (EMA) and `english24l` reference runtime `[EVIDENCE: MODEL REGISTRY]` `[HYPOTHESIS]`.
- **Pass / fail threshold**: Clean install loads without manual patches; export parity within ±0.01 CER/PER and ±2% cap rate (max latent diff documented); GPU RTF < 1.0 `[HYPOTHESIS]`.
- **Cost**: **0.05 GPU-h** (50 parity items + 30 profiling items) `[HYPOTHESIS]`.
- **Stopping criterion**: **Hard release blocker**—do not publish until clean-install export passes parity `[HYPOTHESIS]`.
- **If not met (model card)**: Do not ship broken export; if CPU RTF > 1.0 or fp16 breaks `out_eos`, document "GPU float32 required; CPU RTF = X.Xx" `[HYPOTHESIS]`.

### 2.6 Long utterances (> 19 s)
- **What**: Generate 10 long inputs (20–35 s target duration, cap raised to 500 frames = 40 s) per language (70 items total) `[HYPOTHESIS]`. Measure first-half vs second-half ASR CER, repetition/skip rate, and stopping rate `[HYPOTHESIS]`.
- **Control / baseline**: Short-utterance Core Panel CER of the same model (first-half vs second-half drift) `[HYPOTHESIS]`.
- **Pass / fail threshold**: Direct long-form synthesis is claimed ONLY if `second-half CER − first-half CER ≤ +0.05` and runaway/collapse rate ≤ 10% `[HYPOTHESIS]`. (Given `max_seconds = 20.0` in training `[EVIDENCE: acquire3.py]`, failure above 20 s is expected `[HYPOTHESIS]`.)
- **Cost**: **0.08 GPU-h** (70 long items ≈ 180–210 short-item equivalents) `[HYPOTHESIS]`.
- **Stopping criterion**: Stop after 3 representative languages (`en, it, yo`) if second-half collapse exceeds 30%; document sentence-chunking instead of spending more GPU-h `[HYPOTHESIS]`.
- **If not met (model card)**: State an explicit **maximum single-call length (e.g., ≤ 15 s / 180 frames)** and instruct users to split longer passages at sentence boundaries `[HYPOTHESIS]`.

---

## 3. Fair Comparison with Earlier Models (`EU14`, `AFR7`, `Mixed23`)

### Panel design
- **Overlapping languages**: Determine exact overlap from published configs of `EU14` (`pocket-tts-phonemes-multilang @ 7066fc3`), `AFR7` (`pocket-tts-phonemes-africa @ 8169de4`), and `Mixed23 N@14250` (`ebb705d`) `[EVIDENCE: MODEL REGISTRY]`. `[SPECULATION]` Expected overlap is European subset (`cs, en, it`) for EU14, African subset (`sw, xh, yo`) for AFR7, and most/all 7 for Mixed23, plus `english24l` on `en`.
- **Contamination-free holdout**: Use the exact same 40 utterances/language × 2 seeds from Section 2.1, verified by text-normalization hash and speaker-ID intersection to be absent from **both** `W2-HYBRID`'s 11,412 training rows **and** all legacy training manifests `[HYPOTHESIS]`.
- **Two input protocols to separate frontend from acoustic model**:
  1. **End-to-end product protocol (primary)**: Identical raw orthographic text -> each model's documented native frontend (legacy per-language text table/G2P vs `W2-HYBRID`'s documented text→IPA G2P→`phonetics_v2`) `[HYPOTHESIS]`.
  2. **Matched-IPA diagnostic protocol (secondary, 15 items/lang)**: Gold/shared IPA where legacy frontends accept phoneme input, isolating acoustic-backbone quality from G2P differences `[HYPOTHESIS]`.

### Metrics (all reported as paired utterance-level deltas `W2-HYBRID − Baseline` with 95% cluster-bootstrap CIs)
1. **Orthographic ASR CER/WER** (Whisper / MMS-ASR, NOT espeak-only PER!) on both raw and VAD-trimmed audio `[HYPOTHESIS]`.
2. **Stopping & truncation**: Cap rate, >1.5 s tail rate, and confirmed truncation rate `[HYPOTHESIS]`.
3. **Speaker similarity**: Same WavLM-SV / ECAPA-TDNN cosine similarity against identical 5 s voice prompts (in-language and cross-language) `[HYPOTHESIS]`.
4. **Blind A/B listening preference**: 12 stratified items/language from Section 2.4 `[HYPOTHESIS]`.
5. **Inference cost**: RTF, TTFA, peak VRAM `[HYPOTHESIS]`.

### Confounds that will invalidate the comparison if ignored
1. **Frontend / G2P asymmetry**: Feeding curated gold IPA to `W2-HYBRID` while legacy models run automated G2P on raw text biases heavily toward `W2-HYBRID`; conversely, a buggy ad-hoc G2P penalizes `W2-HYBRID`'s backbone `[HYPOTHESIS]`. Never mix gold IPA for one system with raw text for another.
2. **Espeak-recogniser bias**: `wav2vec2-xlsr-53-espeak-cv-ft` uses espeak conventions `[EVIDENCE: EVIDENCE ON ANCHOR]`. `[HYPOTHESIS]` If `W2-HYBRID`'s IPA is espeak-derived while legacy models use different phoneme tables, free-phone PER will systematically favor `W2-HYBRID`; orthographic ASR avoids this bias.
3. **Inference-stack knobs**: Guidance scale (2 vs legacy default), ODE/flow step count, EOS threshold (`-1` vs legacy), codec version, and prompt loudness/silence preprocessing must be documented and matched where identical, or explicitly labeled as "default serving stack" (product comparison) vs "matched sampler" (ablation) `[EVIDENCE: EVIDENCE ON ANCHOR]` `[HYPOTHESIS]`.
4. **Training data and compute asymmetry**: Legacy models trained 11,000–15,000 steps (`a6@11000`, `N@14250`, `s9@15000`) vs `W2-HYBRID`'s 8,000 steps on 11,412 rows `[EVIDENCE: EVIDENCE ON ANCHOR; GENEALOGY §2]`. This comparison answers *"which artifact is better to use today?"* (product question), **NOT** *"is `UPBEncoder` better than per-language phoneme tables?"* (architectural question).
5. **Non-speech tail distortion**: Comparing raw ASR or speaker similarity when one model produces 10 s of post-speech babble/silence conflates stopping failure with acoustic quality `[HYPOTHESIS]`. Report raw AND VAD-trimmed scores alongside tail rates.
6. **Dataset leakage across eras**: Legacy models (Nov 2026) and `W2-HYBRID` (Dec 2026) may have different train/dev splits `[EVIDENCE: GENEALOGY §2]` `[HYPOTHESIS]`. Deduplicate against all historical manifests.

### Comparison experiment specification
- **What**: Generate overlapping-language Core Panel items on `EU14`, `AFR7`, `Mixed23 N@14250`, and `english24l` (`en` only) (~800–900 short items total across baselines) `[HYPOTHESIS]`.
- **Control / baseline**: `W2-HYBRID` EMA Core Panel (already generated in §2.1) and real-speech floor `[EVIDENCE: EVIDENCE ON ANCHOR]`.
- **Pass / fail criterion**: For `UPB preview 0` (experimental preview, not claiming superiority), no hard beat-legacy gate is required to publish—**provided** any language where `W2-HYBRID` trails the incumbent legacy model by > +0.05 CER or > +5% cap rate is explicitly flagged in the model card (and not claimed as an upgrade) `[HYPOTHESIS]`.
- **Cost**: **0.35 GPU-h** (~800–900 short items; CPU scoring free) `[HYPOTHESIS]`.
- **Stopping criterion**: Stop generating a legacy model if its frontend/runtime cannot be reproduced cleanly within 1 hour of engineering time; log as "not benchmarked (stack unavailable)" rather than running mismatched inputs `[HYPOTHESIS]`.

---

## 4. Yoruba (`yo`) Stopping Failure: Blocker Status, Cheapest Fixes, and Truncation Controls

### Is `yo` (19/60 = 32% at frame cap) a release blocker?
- **YES for advertising `yo` as a supported language in the preview.** `[EVIDENCE: EVIDENCE ON ANCHOR]` Nearly one-third of generations hit the 240-frame (~19.2 s) cap, wasting compute and appending non-speech tails/babble. Shipping that as "supported" destroys preview credibility `[HYPOTHESIS]`.
- **NO for the other 6 languages**, provided `yo` is either fixed to ≤ 5% caps without truncation OR explicitly excluded/quarantined as `"known stopping defect (32% cap rate)"` `[HYPOTHESIS]`.

### Cheapest fixes without retraining acoustics (ordered cheapest -> targeted)
1. **Fix 0 — Prompt preprocessing hygiene (0 weights changed, test FIRST)**:
   - `[EVIDENCE: FINDINGS]` Prompt level and target trailing silence are causally responsible for most parent frame caps.
   - `[HYPOTHESIS]` Normalize every 5 s voice prompt to a fixed loudness (e.g., −20 LUFS / −18 dBFS RMS) and trim trailing prompt silence (> 100 ms) before conditioning. Verify immediately whether `yo` prompt acoustics explain a large fraction of the 19/60 caps.
2. **Fix 1 — Inference-time EOS threshold + consecutive-frame hysteresis + minimum-duration floor (0 weights changed)**:
   - `[EVIDENCE: FINDINGS; ARCHITECTURE NOTES]` `flow_lm.out_eos` is served at threshold `-1`; lowering to `-3` already cut hybrid held-out caps by ~2/3 (`51 -> 16/188`) with unchanged PER and no detected cuts.
   - `[HYPOTHESIS]` A bare lowered threshold risks cutting internal pauses. Instead, apply a **global** rule: stop only when `(a) frame >= alpha * N_segments` (e.g., `alpha ≈ 0.35` frames/segment floor, preventing early spikes) AND `(b) out_eos > tau_low` for `k = 2` or `3` consecutive frames (160–240 ms hysteresis) OR `out_eos > tau_high` (e.g., `0.0`) for 1 frame. Add a safety ceiling `max_frames = min(240, ceil(beta * N_segments + 25))` purely as a runaway backstop (NOT a primary stop mechanism).
   - `[HYPOTHESIS]` Log `out_eos` trajectories on a single pass, select `(tau_low, k)` on a dev subset on CPU (0 GPU-h), then confirm free-running on held-out items.
3. **Fix 2 — Post-hoc linear `out_eos` head refit on free-running states (1,025 params; conditional ONLY if Fix 0 + Fix 1 fail)**:
   - `[EVIDENCE: OBJECTIVES; ARCHITECTURE NOTES]` `flow_lm.out_eos` has only 1,025 parameters.
   - `[HYPOTHESIS]` Do **not** refit solely on teacher-forced states (exposure bias causes free-running trailing tails to drift out-of-distribution). Generate ~200 free-running rollouts across all 7 languages (oversampling `yo`), label post-speech-end frames as `EOS=1` and active-speech + internal-pause frames as `EOS=0` via forced alignment/VAD + human spot-check, fit an L2-regularized logistic head on CPU (keeping backbone & encoder frozen), and save as a derived checkpoint with whole-checkpoint equality proof on all other tensors `[EVIDENCE: ARCHITECTURE NOTES]`.
   - **Why NOT an explicit countdown module**: `[HYPOTHESIS]` A learned countdown adds an extra duration predictor / conditioning pathway, violating UPB's single-model / no-added-modules constraint `[EVIDENCE: OBJECTIVES]` and requiring retraining.

### Mandatory controls so the fix does NOT truncate content
`[EVIDENCE: FINDINGS]` Automated completion classifiers failed calibration on Kabyle (14–24% false-complete on truncated items); therefore, do NOT rely on an uncalibrated completion classifier. Require all five controls:
1. **Paired duration-shrinkage audit**: For every utterance that did NOT cap at `tau = -1`, compare VAD-detected speech-end time before vs after the fix; flag any shrinkage > 250 ms (3 frames) for 100% human listening `[HYPOTHESIS]`.
2. **Final-token retention**: Check via ASR whether the final word (or final ≥ 2 phones) present in the `tau = -1` audio disappears after the fix across ALL 7 languages `[HYPOTHESIS]`.
3. **Internal-pause stress test (hard negatives)**: 25–30 multi-clause utterances with commas, long stops, and deliberate pauses across `en, it, cs, yo`; any early stop at an internal pause is an immediate fail `[HYPOTHESIS]`.
4. **Slow-speaker prompt test**: 15 utterances driven by a deliberately slow-speaking 5 s voice prompt to verify the safety cap / threshold does not clip slow speech `[HYPOTHESIS]`.
5. **Mandatory listening audit**: Listen to 100% of duration-shrinkage flags + 20 random `yo` outputs + 5 random outputs per other language `[HYPOTHESIS]`.

### Experiment specification (`yo` stopping mitigation)
- **Phase 1 (Fix 0 + Fix 1)**:
  - *What*: Run prompt normalization + silence trimming + hysteresis threshold `(tau_low, k)` confirmed free-running on 420 items (60/lang across 7 langs, including the 30 pause-stress + 15 slow-speaker items) `[HYPOTHESIS]`.
  - *Control / baseline*: Unmodified `W2-HYBRID` EMA at `tau = -1`, raw prompts `[EVIDENCE: EVIDENCE ON ANCHOR]`.
  - *Pass / fail*: `yo` cap rate ≤ 5% (down from 32%); all other 6 languages cap rate ≤ 3%; confirmed truncation ≤ 1% globally and ≤ 2% on `yo`; 0% early cuts on pause-stress items; CER/PER delta ≤ +0.005 on all 7 languages `[HYPOTHESIS]`.
  - *Cost*: **0.18 GPU-h** (offline logit sweep on Core Panel is free; 420 free-running confirmation items) `[HYPOTHESIS]`.
  - *Stopping criterion*: If Phase 1 passes, STOP—do not refit `out_eos`. If Phase 1 fails, proceed to Phase 2 `[HYPOTHESIS]`.
- **Phase 2 (Conditional Fix 2 — free-running `out_eos` refit)**:
  - *What*: Collect free-running states on 200 dev utterances (~0.10 GPU-h), fit 1,025-param logistic head on CPU (free), confirm free-running on the 420-item test + control set (~0.18 GPU-h) `[HYPOTHESIS]`.
  - *Control / baseline*: Phase 1 best rule and unmodified `tau = -1` anchor `[HYPOTHESIS]`.
  - *Pass / fail*: Same gate as Phase 1 `[HYPOTHESIS]`.
  - *Cost*: **0.28 GPU-h** (conditional) `[HYPOTHESIS]`.
  - *Stopping criterion*: If Phase 2 also fails to achieve ≤ 5% caps at ≤ 2% truncation, STOP—quarantine `yo` from Preview 0 and defer fixing it to the next training run `[HYPOTHESIS]`.

### Total Extra Evaluation Budget Summary (Sections 2 + 3 + 4)
- Core 7-lang panel + 40 prompt-stress items (600 short items): **0.25 GPU-h**
- Long-utterance probe (70 items) + clean-install export parity & profiling (80 items): **0.13 GPU-h**
- Legacy matched comparison (`EU14`, `AFR7`, `Mixed23`, `english24l`; ~850 short items): **0.35 GPU-h**
- `yo` stopping mitigation Phase 1 (420 items): **0.18 GPU-h** (Phase 2 conditional: **+0.28 GPU-h**)
- **Total: 0.91 GPU-h (Phase 1 sufficient) to 1.19 GPU-h (with Phase 2 refit)** — strictly within the **1.5 GPU-hour** budget, leaving **0.31–0.59 GPU-h** contingency `[HYPOTHESIS]`.

---

## 5. Versioned Release Policy and Criticism of the Draft Roadmap

### What to keep per generation
- **Inference export (immutable public artifact)**: EMA-only `model.safetensors` (explicit dtype), `config.json` (architecture, language FiLM ID map, serving defaults: guidance, ODE steps, EOS rule, prompt preprocessing spec), pinned `phonetics_v2` & `schema_v3` version IDs + golden IPA→feature vector test fixture, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `MODEL_CARD.md` (Mitchell et al. 2019, *Model Cards for Model Reporting* `[UNVERIFIED]`), and `SHA256SUMS` `[HYPOTHESIS]`.
- **Full resumable research anchor (internal)**: Full `checkpoint.pt` (raw + EMA + optimizer + RNG state), git commit SHA of trainer/encoder/schema, SHA256 of parent/foundation weights, immutable train/dev manifests (row IDs, audio hashes, per-source licenses), `train/config.json` SHA256, and both CPU bit-exact AND GPU resume-parity proof `[EVIDENCE: MODEL REGISTRY; FINDINGS]` `[HYPOTHESIS]`.
- **Machine-readable capability & regression matrix (`eval_matrix.json`)**: Per-language and per-contrast metrics (recall, twin false alarm, coverage, missing-token bounds, paired ASR/PER vs real floor, cap/truncation rates, speaker similarity vs ceiling/floor, RTF/VRAM), plus paired deltas vs previous generation on a frozen regression panel `[HYPOTHESIS]`.
- **Listening pack & limitations ledger**: Hashed FLAC pack (with failures), structured rater verdicts, and explicit written list of failed/unverified claims `[HYPOTHESIS]`.

### Numbering experimental previews against earlier public releases
- **Separate repository namespace**: `UPB` replaces per-language text tables with `UPBEncoder` and requires a new runtime loader `[EVIDENCE: GENEALOGY §5.9; ARCHITECTURE NOTES]`. Do **NOT** publish UPB to `pocket-tts-phonemes-multilang` (which already mixes EU14 on `main` and Mixed23 on `v3-wip`/`v3` `[EVIDENCE: GENEALOGY §2]`). Create a dedicated repo (e.g., `upb-tts`) `[HYPOTHESIS]`.
- **Versioning scheme**: Use SemVer with explicit pre-release tags decoupled from legacy `v3-*` numbering `[HYPOTHESIS]`:
  - `v0.1.0-preview.0`: `W2-HYBRID` 7-language IPA preview (zero acquired capabilities).
  - `v0.1.1-preview.0`: Patch to preview 0 (e.g., `out_eos` head refit or export fix; weights changed => new tag).
  - `v0.2.0-preview.0`: First consolidated multi-capability generation (e.g., 7 langs + Kabyle).
  - `v1.0.0`: First model passing all `STABLE_RELEASE` gates.

### Meaning of immutable tags and weight retirement policy
- **Immutable tags**: A published tag + commit SHA + `SHA256SUMS` is **write-once**. Never force-push, re-point, or overwrite weights under an existing tag `[HYPOTHESIS]`. Broken previews are superseded by a new tag and marked `DEPRECATED` in the old model card; only legal/safety takedowns justify removal `[HYPOTHESIS]`.
- **Retirement of local weights**:
  - `EXPERIMENTAL` arms: Retire full checkpoints at campaign consolidation once readouts/logs/hashes are archived and any cited comparison arm is saved as a verified snapshot (`retention.json`) `[EVIDENCE: GENEALOGY §1; MODEL REGISTRY]`.
  - `RESEARCH_ANCHOR`: Retire full optimizer state ONLY AFTER the successor anchor passes all Section 6 regression gates, closes GPU resume verification, and has zero queued jobs referencing the old anchor; retain the old anchor's 1.25 GiB inference export permanently `[HYPOTHESIS]`.
  - `STABLE_RELEASE` / `EXPERIMENTAL_RELEASE`: Keep immutable on Hub + 1 cold local copy; retire duplicates `[EVIDENCE: GENEALOGY §1]` `[HYPOTHESIS]`.

### Concrete criticisms of the draft roadmap (`GENEALOGY_AND_RELEASE_ROADMAP.md`)
1. **Self-contradicting `RESEARCH_ANCHOR` gate (§6 vs `MODEL REGISTRY`)**: §6 requires an internal `RESEARCH_ANCHOR` to have *"retention of the parents' languages measured with power; ledger stage clean; capability replicated on ≥ 2 seeds and ≥ 2 parents"*. Yet `W2-HYBRID` was already designated primary `RESEARCH_ANCHOR` while parent-language preservation is **underpowered (`INCONCLUSIVE`)**, `W2-HYBRID-P2` has only **one** acquisition seed, and stopping/identity/cross-voice are open `[EVIDENCE: MODEL REGISTRY; FINDINGS; GENEALOGY §6]`. Fix: split into `PRE_ACQUISITION_ANCHOR` (gated on base TTS quality, stopping, and resumability) and `CONSOLIDATED_ANCHOR` (gated on multi-capability retention and power).
2. **Missing artifact class for public experimental previews (§1 vs §6)**: §1 defines only `STABLE_RELEASE`, `RESEARCH_ANCHOR`, and `EXPERIMENTAL` (which *"expires at the consolidation"*), yet §6 defines gates for a `Public experimental release` `[EVIDENCE: GENEALOGY §1, §6]`. Once public on the Hub, a preview cannot "expire"—add a 4th binding class `EXPERIMENTAL_RELEASE` (permanent immutable Hub record, deprecated when superseded) `[HYPOTHESIS]`.
3. **No schema / frontend versioning contract**: `UPBEncoder` depends on exact feature indices in `schema_v3.py` and tokenization in `phonetics_v2.py` `[EVIDENCE: ARCHITECTURE NOTES]`. The roadmap hashes `checkpoint.pt` and `config.json` but does not version-pin or test-fixture the IPA→feature mapping `[EVIDENCE: MODEL REGISTRY]`. Any future edit to `schema_v3` will silently corrupt inference of older exported weights `[HYPOTHESIS]`.
4. **Unclosed GPU resume defect (`OWN-14`) ignored in §6**: §6 requires *"full checkpoint resumes (resume smoke)"*, while `FINDINGS.md` explicitly records that GPU-only restoration defects are NOT excluded (`OWN-14`) `[EVIDENCE: FINDINGS; GENEALOGY §6]`. A CPU-only resume check is insufficient to certify a GPU anchor `[HYPOTHESIS]`.
5. **Fragile foundation storage (§2)**: `upb_native/english24l/model.safetensors` is a hard link into the Hugging Face hub cache `[EVIDENCE: GENEALOGY §2; MODEL REGISTRY]`. Relying on manual exclusion of a mutable cache directory risks accidental deletion or mutation by cache tools; copy the pinned `db04f0e` files into an immutable read-only local directory verified by SHA256 `[HYPOTHESIS]`.
6. **Premature "Universal10" framing (§3, §5)**: Scoping a 10-language release target before 7+1 consolidation, stopping restoration, plain-twin preservation, core-lane composition, and existing-dataset licensing are solved invites unfocused expansion `[EVIDENCE: GENEALOGY §5]`. Gate Generation 1 on **7+1 consolidated** first `[HYPOTHESIS]`.
7. **Legacy cleanup (§7) omits frontend/config preservation**: §7 keeps exported weights for `EU14`, `AFR7`, `Mixed23`, `R2@13000`, and `B2@10000`, but does not explicitly verify preservation of the **exact legacy G2P/text-table frontends and inference scripts** needed to run matched comparisons (Section 3) `[EVIDENCE: GENEALOGY §7]`. Weights without runnable frontends are dead bytes `[HYPOTHESIS]`.
8. **Missing rollback / takedown / deprecation procedure**: Nothing in §1 or §6 defines how to handle a published weight file with a discovered license violation, corrupted export, or severe safety issue `[EVIDENCE: GENEALOGY §1, §6]`.
9. **Uncosted §9 roadmap against exhausted GPU authorization**: Only **11.34 GPU-hours** remain in the 80 GPU-hour cumulative cap (68.66 used) `[EVIDENCE: GENEALOGY §9]`, yet §9 lists four multi-run stages without costing stages 2–4 or prioritizing against preview evaluation `[EVIDENCE: GENEALOGY §9]`.

---

## 6. Consolidation Strategy Across Generations

### Why current acquisition arms cannot simply be chained or merged
- Every current capability sits in a separate 1,000-step arm from `W2-HYBRID` EMA, and **every** continuation regresses stopping (up to 21% / 114 of 551 items at cap) `[EVIDENCE: FINDINGS; GENEALOGY §3]`.
- The one-way twin-margin term currently damages **plain twins** (`k` decoded `ɡ` in 26/73; `h` decoded `h` in 0/31 vs parent 60 and 17; `ðˤ|ð` false alarms rise to 14–20/164 vs parent 7) `[EVIDENCE: FINDINGS]`.
- Weight interpolation (`parent -> acquired`) was negative in the tested form, and naive averaging of independent arms is ruled out `[EVIDENCE: FINDINGS; GENEALOGY §5.1]`.

### Soundest route to "Generation N+1": Dual-track strategy (Periodic Joint Consolidation + Controlled Sequential Research)
1. **Production / Anchor Consolidation Track — Joint multi-donor training from the clean anchor (Recommended for Gen N+1)**:
   - `[HYPOTHESIS]` **Near-term (Gen 1 = 7 base langs + Kabyle `{q, ħ, emphatics}`)**: Run a **single joint continuation from `W2-HYBRID` EMA** (1,500–2,500 steps) pooling all validated donor contrasts with stratified 7-language replay (`--replay-stratified`). Joint training avoids compounding EOS drift, EMA lag, and sequential overwriting across hops, while letting the optimizer balance all contrasts and base languages under one stationary distribution `[HYPOTHESIS]`. Note: `acquire3.py` currently accepts only one `--donor-manifest` / `--donor-language` `[EVIDENCE: acquire3.py]`, so multi-donor consolidation requires extending it to weighted multi-donor manifests.
   - `[HYPOTHESIS]` **Major generation jumps (e.g., adding 3+ new languages / Universal10)**: Perform a **clean joint retrain from `english24l`** (8,000–12,000 steps) over all admitted datasets. This removes accumulated continuation debt, fixes `W2-HYBRID`'s small 11,412-row balance and `yo` stopping natively, and keeps every language on equal footing.
2. **Scientific Continual-Learning Track — Sequential acquisition with rehearsal (keep as a testbed, NOT the release vehicle today)**:
   - `[EVIDENCE: OBJECTIVES]` Incremental acquisition with preservation is a core UPB hypothesis (#4). Running a 2-hop sequential chain with donor-1 replay (experience rehearsal, Rolnick et al. 2019, *Experience Replay for Continual Learning* `[UNVERIFIED]`) MUST be tested scientifically to measure whether replay bounds forgetting `[HYPOTHESIS]`.
   - `[HYPOTHESIS]` However, chaining 3+ sequential hops into a shipping checkpoint while even one hop breaks stopping and plain twins will compound failures. Use 1,000-step sequential arms for fast scientific discovery, then **periodically consolidate all validated donors jointly** into the next `RESEARCH_ANCHOR`.
3. **Why NOT distillation or weight merging now**:
   - `[HYPOTHESIS]` Distillation from flawed single-capability teachers (broken stopping, partial `q` at 0.70, degraded plain twins) propagates teacher errors and is unnecessary when you hold the original real speech donor data. Reserve distillation solely for future data-inaccessible donors `[SPECULATION]`.

### Two mandatory trainer fixes BEFORE running consolidation
1. **Prevent plain-twin collateral damage**: `[EVIDENCE: FINDINGS]` Plain `k` and `h` drift under `--twin-margin`. `[HYPOTHESIS]` Before consolidating `{q, ħ, emphatics}`, add a plain-twin preservation term (e.g., stop-gradient or `--anchor-z-weight` specifically on plain-twin utterances, or hinge only on `loss(true)` improvement while anchoring `loss(plain_twin)` to the parent, plus explicit plain-twin rows in the donor batch) and verify `k` and `h` decoding stays within −0.03 of parent.
2. **Fix stopping INSIDE training**: `[HYPOTHESIS]` Continuation breaks `out_eos` likely because `--donor-share 0.5` shifts trailing-silence statistics while `--eos-weight 0.1` is small and `out_eos` is unanchored `[EVIDENCE: acquire3.py; FINDINGS]`. Test `--anchor-eos-weight > 0` (already implemented in `acquire3.py` `[EVIDENCE: acquire3.py]`), matched trailing-silence trimming across donor & replay, and higher `eos_weight` before scaling consolidation.

### Consolidation diagnostic experiment (separate from the 1.5 GPU-h preview budget; drawn from the remaining 11.34 GPU-h cap)
- **What**: 4-arm matched-budget comparison from `W2-HYBRID` EMA (total 2,000 steps each, after applying the twin-anchor and `--anchor-eos-weight` fixes): (A) Joint `{emphatics + q + ħ}` (2k steps); (B) Sequential `emphatics (1k) -> q+ħ (1k)` WITH donor-1 replay; (C) Sequential `emphatics (1k) -> q+ħ (1k)` WITHOUT donor-1 replay; (D) Replay-only 2k-step control `[HYPOTHESIS]`.
- **Control / baseline**: `W2-HYBRID` anchor, single-capability seen arms, and Arm D (replay-only 2k) `[EVIDENCE: FINDINGS]` `[HYPOTHESIS]`.
- **Pass / fail criterion**: Consolidated arm achieves calibrated identity `q vs k ≥ 0.65`, `zˤ` marked+base ≥ 0.75 (≥ 90% of single-arm levels), plain-twin false alarm ≤ anchor + 0.03, plain-twin identity (`k, h, z, s, ð`) within −0.05 of anchor, 7-lang cap rate ≤ 5%, and 7-lang paired CER/PER delta ≤ +0.02 vs anchor `[HYPOTHESIS]`.
- **Cost**: **~3.0–3.5 GPU-h** (four 2k-step runs + full panel readouts) `[HYPOTHESIS]`.
- **Stopping criterion**: Abort after Arm A + Arm D (~1.5 GPU-h) if Joint (A) still degrades stopping > 8% or loses plain `k`/`h` identity > 0.08—fix the objective before running sequential arms B/C `[HYPOTHESIS]`.

### Regression gates Generation N+1 must pass before retiring Generation N's experimental weights
1. **Powered base-language non-inferiority**: On a frozen panel (≥ 80 items/lang × ≥ 2 seeds), upper 95% CI of `(Gen N+1 − Gen N)` CER/WER and PER ≤ +0.015 on **every** Gen N language (formal non-inferiority bound, NOT "CI contains zero" `[EVIDENCE: FINDINGS]`) `[HYPOTHESIS]`.
2. **Full retention of prior acquired capabilities AND plain twins**: Every prior capability re-measured with calibrated identity + marking probes: lower 95% CI of target recall delta ≥ −0.03, upper 95% CI of twin false-alarm delta ≤ +0.02, AND plain-twin identity drop ≤ 0.03 `[HYPOTHESIS]`.
3. **Stopping & truncation gate**: Cap rate ≤ 5% on every supported + newly added language, truncation ≤ 2%, and no cap-rate regression > +1% on any Gen N language `[HYPOTHESIS]`.
4. **Speaker similarity & cross-voice parity**: In-language and cross-language cosine similarity delta ≥ −0.02 vs Gen N `[HYPOTHESIS]`.
5. **Clean-install export & latency parity**: Export matches checkpoint; GPU RTF and peak VRAM within +5% of Gen N `[HYPOTHESIS]`.
6. **Blind listening sign-off**: Paired A/B vs Gen N on frozen listening pack achieves ≥ 50% win+tie per language with zero new systemic artifacts `[HYPOTHESIS]`.
7. **Reproducibility & ledger integrity**: Both CPU bit-exact and GPU resume smoke pass (`OWN-14` closed); zero open critical ledger findings `[EVIDENCE: FINDINGS]` `[HYPOTHESIS]`.

---

## 7. Unlisted Risks

1. **Unverified redistribution licenses for the EXISTING 7 languages and upstream foundation**: `GENEALOGY §5.7` flags licensing for the *three future languages*, and §6 lists licensing generically, but nothing in the bundle confirms that all 11,412 rows of `W2-HYBRID` (across `cs, en, hi, it, sw, xh, yo`) and `kyutai/pocket-tts` (`english_2026-09_24l`) legally permit public weight redistribution (e.g., CC-BY-NC, CC-BY-SA share-alike, or restricted corpora) `[EVIDENCE: EVIDENCE ON ANCHOR; GENEALOGY §5.7, §6]` `[HYPOTHESIS]`.
2. **Voice-cloning misuse, speaker consent, and provenance**: `W2-HYBRID` clones arbitrary voices from a 5 s audio prompt `[EVIDENCE: EVIDENCE ON ANCHOR]`, yet neither `FINDINGS.md` nor the roadmap addresses non-consensual voice impersonation, acceptable-use terms, watermarking/provenance, or speaker-consent rights for real reference voices distributed in a public listening pack `[EVIDENCE: GENEALOGY §6]` `[HYPOTHESIS]`.
3. **IPA dialect / Unicode normalization fragility at inference**: With no text tokenizer, external users feeding IPA from espeak-ng, Epitran, or Wikipedia will introduce Unicode mismatches (NFC vs NFD, `g` vs `ɡ`, tie-bars, diacritic ordering, Chao tone letters vs diacritics, stress marks) `[EVIDENCE: EVIDENCE ON ANCHOR; ARCHITECTURE NOTES]`. `[HYPOTHESIS]` Unmapped tokens silently route to the `unknown` lane of `schema_v3`, causing silent synthesis failure unless a strict input validator/normalizer and reference G2P pipeline are shipped.
4. **Undocumented language-FiLM behavior for OOD / mismatched inputs**: `UPBEncoder` applies a low-rank language FiLM `[EVIDENCE: ARCHITECTURE NOTES]`, yet the bundle never specifies what FiLM ID was used for untrained `rw` or what external users should pass for unseen languages `[EVIDENCE: EVIDENCE ON ANCHOR]`. `[HYPOTHESIS]` Wrong or arbitrary FiLM selection silently injects foreign accent/phonotactics.
5. **Single-recogniser Goodharting**: Heavy reliance on `wav2vec2-xlsr-53-espeak-cv-ft` (and pair probes built on it) risks optimizing models toward recogniser quirks—already hinted at by `en` (0.171 < 0.202 real floor) and `rw` (0.351 < 0.484) `[EVIDENCE: EVIDENCE ON ANCHOR]` `[HYPOTHESIS]`.
6. **Lexical-tone blindness**: Segmental PER and standard ASR do not reliably score tonal minimal pairs in `yo` (or `rw`), creating a high risk of publishing fluent-sounding tonal gibberish if native listening is skipped `[EVIDENCE: EVIDENCE ON ANCHOR]` `[HYPOTHESIS]`.
7. **Small-corpus memorization & speaker-language entanglement**: 64,000 draws over 11,412 rows (~5.6 epochs average, likely far higher on smaller languages) risks memorizing individual training speakers or clips—causing cross-language voice prompts to collapse to a memorized language-specific speaker and creating minor verbatim-memorization risk `[EVIDENCE: EVIDENCE ON ANCHOR]` `[SPECULATION]`.
8. **Half-precision (`fp16`/`bf16`) and cross-hardware numerical instability**: `W2-HYBRID` is float32, and its `out_eos` head is already sensitive enough that raw vs EMA flips `en` caps from 1/60 to 20/60 `[EVIDENCE: EVIDENCE ON ANCHOR]`. `[HYPOTHESIS]` Users casting to `fp16`/`bf16` or running on MPS/CPU/ONNX may trigger catastrophic stopping regressions or ODE divergence unless tested and bounded.
9. **Evaluator and schema drift (benchmark rot)**: If `phonetics_v2`, `schema_v3`, or scorer scripts evolve without version-pinning immutable evaluation harnesses, Generation N+1 numbers will not be comparable to Generation N `[HYPOTHESIS]`.
10. **GPU budget exhaustion prior to scientific closure**: With 68.66 of 80 GPU-hours spent (11.34 remaining) `[EVIDENCE: GENEALOGY §9]`, splitting budget across preview evaluation, legacy comparisons, `yo` stopping, consolidation diagnostics, and identity/core-lane work without strict kill gates risks ending with neither a shipped preview nor a validated consolidation recipe `[HYPOTHESIS]`.

---

## One-Page Proposal: UPB Preview 0 (`v0.1.0-preview.0`)

*(Plain-sentence model card draft. Provenance tags are included at sentence end for review traceability and removed upon publication; bracketed placeholders `<...>` are filled strictly from the completed Section 2–4 evaluation before release.)*

### UPB Preview 0 (`v0.1.0-preview.0`) — Model Card Draft

#### What it is
UPB Preview 0 is an experimental, open-research multilingual text-to-speech model that takes International Phonetic Alphabet (IPA) segment sequences and a 5-second voice prompt as input and synthesizes speech `[EVIDENCE: EVIDENCE ON ANCHOR; ARCHITECTURE NOTES]`. It pairs a 316.0 M-parameter Pocket-TTS flow-matching language model backbone (24 transformer layers, 12.5 Hz codec latents) with a 0.86 M-parameter UPB hybrid phonetic encoder (`UPBEncoder`, float32), replacing per-language text token tables with a 129-feature phonetic representation (`schema_v3`) and a low-rank language FiLM `[EVIDENCE: EVIDENCE ON ANCHOR; ARCHITECTURE NOTES]`. The weights are the step-8,000 EMA checkpoint (`W2-HYBRID`), fine-tuned from `kyutai/pocket-tts` (`english_2026-09_24l`, revision `db04f0e`) on 11,412 utterances across seven languages: Czech (`cs`), English (`en`), Hindi (`hi`), Italian (`it`), Swahili (`sw`), Xhosa (`xh`), and Yoruba (`yo`) `[EVIDENCE: EVIDENCE ON ANCHOR; MODEL REGISTRY]`. It is an early **research preview** of the shared phonetic backbone interface, published under its own immutable tag (`v0.1.0-preview.0`) separately from the earlier `pocket-tts-phonemes-*` models `[HYPOTHESIS]`.

#### What it claims
- **IPA-conditioned synthesis on passing preview languages**: On the subset of the seven trained languages that pass pre-release intelligibility and stopping gates (`<list passing languages; quarantine failing ones>`), the model synthesizes short utterances (up to 15 seconds) from `phonetics_v2`-formatted IPA and a preprocessed 5-second voice prompt `[EVIDENCE: EVIDENCE ON ANCHOR]` `[HYPOTHESIS]`.
- **Transparent, paired benchmark measurements**: Every supported language is reported with paired orthographic ASR error and free-phone PER against the real-speech floor on identical held-out sentences, 95% confidence intervals, frame-cap and truncation rates, speaker similarity against real same-speaker ceilings and impostor floors, and GPU/CPU real-time factor and peak memory `[HYPOTHESIS]`.
- **Auditable listening pack and legacy comparison**: A hashed listening pack containing real references, UPB Preview 0 outputs (including failure cases), and matched comparisons against overlapping earlier models (`EU14`, `AFR7`, `Mixed23`) is published alongside the weights `[HYPOTHESIS]`.
- **Reproducible inference**: The exported `safetensors` artifact loads cleanly in the documented runtime with verified parity to the research checkpoint and documented SHA256 hashes `[HYPOTHESIS]`.

#### What it does not claim
- **No text-to-IPA frontend**: This release contains no text tokenizer or grapheme-to-phoneme converter; users must convert text to `phonetics_v2`-compatible IPA, and unrecognized symbols fall into an unknown feature lane that degrades output `[EVIDENCE: EVIDENCE ON ANCHOR; ARCHITECTURE NOTES]` `[HYPOTHESIS]`.
- **No continual learning or acquired languages**: This checkpoint is the seven-language pre-acquisition anchor; it does **not** include Kabyle or any incrementally acquired phonetic contrasts, and no checkpoint in the UPB line yet consolidates multiple acquired capabilities `[EVIDENCE: EVIDENCE ON ANCHOR; FINDINGS; GENEALOGY §3]`.
- **No held-out phonetic composition or zero-shot languages**: This preview does not demonstrate zero-shot synthesis of untrained languages (such as Kinyarwanda) or reliable composition of unseen phonemes or places of articulation `[EVIDENCE: EVIDENCE ON ANCHOR; FINDINGS]`.
- **No language-ID independence**: Conditioning uses a learned low-rank language FiLM; passing an unsupported or mismatched language ID is undefined `[EVIDENCE: ARCHITECTURE NOTES]` `[HYPOTHESIS]`.
- **No long-form synthesis**: Training is capped at 20 seconds and generation at 240 latent frames (~19.2 seconds); utterances longer than ~15 seconds must be split at sentence boundaries `[EVIDENCE: EVIDENCE ON ANCHOR; acquire3.py]` `[HYPOTHESIS]`.
- **No superiority over earlier releases unless measured**: UPB Preview 0 is not claimed to outperform `EU14`, `AFR7`, `Mixed23`, or the English foundation; per-language wins and losses are reported directly in the benchmark table `[EVIDENCE: EVIDENCE ON ANCHOR]` `[HYPOTHESIS]`.
- **Known limits on stopping, tone, and cross-language cloning**: Any language whose stopping failure rate exceeds 5% (historically `yo` at 32% prior to mitigation) or lacks native-speaker intelligibility/tone verification is explicitly marked degraded or unverified; voice prompts require loudness normalization and trailing-silence trimming, and cross-language speaker fidelity is bounded by the reported similarity scores `[EVIDENCE: EVIDENCE ON ANCHOR; FINDINGS]` `[HYPOTHESIS]`.
- **Not production-ready; responsible use**: This model is for research and evaluation only; impersonating individuals or cloning voices without explicit consent is prohibited `[HYPOTHESIS]`.

---

*Not verified in this review*: Raw audio samples, source code beyond the excerpt of `upbn/acquire3.py` in Bundle B, dataset redistribution licenses, `kyutai/pocket-tts` upstream license terms, exact language rosters/configs of `EU14`/`AFR7`/`Mixed23`, and external literature citations (all marked `[UNVERIFIED]`).
