You are an independent reviewer (role: Neon, high effort) of a research and development STRATEGY. Be critical and concrete; the owner wants to know whether recent work over-emphasised a hard research question and under-explored the ordinary route. Do not be agreeable. Separate clearly (E) what follows from the evidence given, (H) hypotheses, (S) speculation, and cite the research literature you rely on by author / year / title (say when you are unsure a reference exists; do not invent citations).

PROJECT. A phoneme-conditioned flow-matching TTS (Pocket-TTS-style: 24-layer causal transformer giving conditioning vectors per 12.5 Hz codec frame to a flow head; 316 M parameters; voice cloning from a 5 s prompt). "UPB" replaces the text tokenizer by a small phonetic FEATURE encoder (articulatory features + modifiers + a low-rank language FiLM; 0.86 M parameters). The current anchor "G1 / W2-HYBRID" was trained from an open English foundation on 7 languages (22.3 h, 8,000 steps, batch 8). Earlier "legacy" models (EU14, AFR7, Mixed21/23) were built by staged supervised multilingual training with a tokenizer on IPA. Recent weeks went into "Track C": held-out composition (can a pharyngealised consonant never trained be produced from its features), sequential acquisition with a twin-contrast term, evaluator calibration. Findings so far: marking of held-out emphatics by the hybrid encoder is established, realised identity is not (one seed of three at the control's level); the twin-contrast term damages the plain twin; sequential acquisition A then B loses part of A (89 of 150 against 110) while B then A does not (116) — one seed, replication running; the evaluator for the second capability failed its own control. A corrected objective (detached twin + anchors) is proposed and not yet run.

THE OWNER'S NEW DIRECTION (verbatim core): "Zero-shot composition of unseen phonemes remains an important research objective, but it must not be a prerequisite for improving and releasing a useful multilingual model. The practical objective is one shared backbone that progressively acquires new phonetic, linguistic and prosodic capabilities through inexpensive incremental training, while preserving previously validated capabilities. ... Core hypothesis: the existing English foundation may already contain many reusable acoustic primitives. A relatively small amount of high-quality, phonetically diverse speech may be sufficient to teach the model new phonetic and linguistic capabilities." Requirements: plain supervised baseline with balanced replay and NO twin term; data budgets from small targeted sets to about 10 h; learning curves at 250-2000 steps; compare against the corrected experimental objectives without assuming extra complexity is needed; a persistent Phonetic Replay Bank; a model-agnostic data analysis / selection toolkit (STIT) that selects speech under an audio-hour budget by phonetic coverage, contrasts, context, speaker diversity, prosody, alignment confidence, quality, redundancy, historical weaknesses and regression risk; phonetic-aware replay against ordinary balanced replay under matched compute; generational promotion gates; one consolidated backbone (no per-language models, no mandatory adapters); immutable generation anchors; zero-shot composition continues in parallel and is re-tested on each generation. Remaining GPU budget of the current authorisation: about 4 GPU-hours (one training of 1,000 steps = 0.25 GPU-hours on one of two single-GPU workers), so the first experiments must be the cheapest decisive ones.

YOUR TASKS (answer each, numbered):
1. VERDICT ON THE DIAGNOSIS. From the historical table and the recent findings: has the project over-emphasised held-out composition and under-explored ordinary supervised expansion? What evidence in the table supports or contradicts the "small amount of diverse speech suffices" hypothesis? What is NOT known that the table seems to say?
2. LITERATURE. What does the research on continual / incremental learning for TTS and multilingual TTS, low-resource language adaptation of pretrained TTS (few hours or minutes of data), replay / rehearsal and regularisation methods (EWC, LwF / distillation, experience replay, parameter isolation), data selection for speech (phonetic coverage / submodular selection, active learning), and catastrophic forgetting in flow-matching / diffusion / codec-LM TTS say that is relevant here? Which results transfer to a 316 M flow-matching model with a feature encoder, which do not? Be explicit about uncertainty.
3. THE BASELINE RECIPE (section 3 of the document). Is "half new speech, half stratified replay, no twin term, joint scope, 1,000 steps at the acquisition learning rates" the right plain baseline? What would you change (learning rate for a 22 h-trained anchor, replay ratio, EMA, which modules train, warm-up, language row initialisation)? Name the single most likely way this baseline fails and how the pilot would show it.
4. THE PILOT (section 4). Are the arms matched and sufficient? Is French the right first language (and MLS the right corpus) for the question? Is the dose design (1 h / 3 h / 10 h at fixed steps, exposure differing) confounded, and how would you separate unique hours from repeated exposure within about 1.6 GPU-hours? Are the rules and thresholds defensible with 60 sentences and one seed? What is the cheapest decisive experiment if only FOUR trainings can be afforded — list them in order.
5. SELECTION AND THE REPLAY BANK (section 5). How should phonetic-coverage selection be defined so that the comparison with reader-balanced random selection is fair (same hours, same readers, same duration distribution)? What objective (phones, diphones, feature bundles, rare contrasts, context) and what algorithm? What does the literature say about when coverage selection helps? How should a compact replay bank be built and validated, and how large must it be for 7 → 8+ languages?
6. PROMOTION GATES (section 6). Missing gates, gates that cannot be measured with the project's current evaluators, and the order in which you would build the missing measurements. How should retention be tested with power across generations without the evaluation cost growing linearly?
7. RISKS AND FAILURE MODES of the strategy as a whole (e.g. stopping regressions that the legacy line showed, capacity dilution, the language FiLM, speaker leakage between languages, evaluator circularity, promotion of a generation on a weak evaluator, licence drift).
8. INTERACTION OF THE TWO TRACKS. Should the corrected twin objective be tested inside Track S or kept separate? What would make you stop Track C? What periodic test links them?
9. THE CHEAPEST DECISIVE NEXT STEPS: an ordered list of at most six experiments or analyses with their cost in GPU-hours or CPU-only, and what each decides.
10. Anything in the document that is wrong, overstated or missing.

=== DOCUMENT UNDER REVIEW (docs/SUPERVISED_TRACK.md) ===
# Track S: supervised continual learning and generational consolidation (owner's direction, 2026-12-12)

Status: **STRATEGY, written before any run of this track.** Independent review: `reviews/20261212_track_s/`.
This document is the canonical description of the track; `PLAN.md` and `STATE.md` point here.

## 1. Two primary tracks, judged apart
| | Track S — supervised model evolution (this document) | Track C — compositionality and mechanisms |
|---|---|---|
| question | does a small amount of real, well-chosen speech teach the shared backbone a new language or sound, cheaply, without losing what it had? | can a sound never heard be produced from its features; what in the model carries that |
| method | ordinary flow-matching training on real new speech + balanced replay; no twin term, no new loss or module unless a matched comparison shows it is needed | held-out segments, sequential acquisition, causal interventions (`docs/NEXT_CYCLE.md`, `docs/OBJECTIVE_R6.md`) |
| output | promoted GENERATIONS of one shared checkpoint, each releasable | findings; objectives and encoders that Track S may adopt after a matched test |
| success does not depend on | Track C | Track S |
Zero-shot composition is NOT a prerequisite for promoting or releasing a supervised improvement. Track C is kept
and is re-tested on each promoted generation (does broader supervised coverage improve unseen combinations?).
One consolidated backbone: no per-language models, no mandatory inference adapters.

## 2. What the history says (recovered from the records, not from memory)
Source: the training record of the phoneme line (`docs/phoneme-tts-training.md` of the runtime repository, sections
1.1-1.6, 3.2-3.10: VERIFIED / MEASURED entries) and this repository's registry. Steps alone say nothing: the legacy
trainer used batch 32, the UPB-native one batch 8.
| model | start | languages | unique audio | optimizer steps × batch = rows drawn | passes over the data | text input | result (its own evaluation) |
|---|---|---|---|---|---|---|---|
| EU14 (`s9@15000`) | Kyutai English 24-layer | 14, added in 9 stages of 1-3 languages | about 170 h (it 21, es 17.5, fr 20, de 20, en 5.4, nl 13, pt 3.9, pl 9, cs 11, ru 15, tr 12, et 11, hi 5, ko 5.6) | 15,000 × 32 = 480 k | about 8 on average (it 155 k draws on 5.8 k rows: 27; pt 6.4 k on 0.9 k: 7) | Unigram tokenizer on IPA, table reset at the first stage | WER native macro .145 against real .09: usable in all 14; ko, hi weakest |
| AFR7 (`a6@11000`) | `s3@5000` (it es fr de) | 7 African, in 6 stages | about 100 h (sw 28, lg 20, rw 20, ha 9, zu 8, yo 7.5, am 7) | 6,000 × 32 = 192 k after the fork | sw 73 k draws / 15 k rows: 5; am 35 k / 2 k: 17 | same | WER clone macro .395 against real .29; yo weakest |
| Mixed21 best (`R2@13000`) | EU14-type parent, AFR at 70 % of samples, then deficit-aware sampling | 21 in one model | 269 h union | 13,000 × 32 = 416 k (+ ancestry) | — | frontend 2 | EU native .144 (= EU14), AFR .371 (better than AFR7): a single model matched both specialists |
| Mixed23 (`N@14250`) | `R2@13000` + xh, sn at 15 % each | 23 | + about 1 h each of xh, sn in the clean pool | 1,250 × 32 = 40 k | — | frontend 2, table 4,006 | published (`v3-mixed23-n-14250`); G0's backbone |
| UPB G1 (W2-HYBRID) | Kyutai English 24-layer | 7 (cs en hi it sw xh yo) | **22.3 h**, 11,412 rows | 8,000 × 8 = **64 k** | 5.6 | UPB feature encoder (0.86 M parameters), no tokenizer | at the recogniser's real-speech floor on cs en it sw; hi xh yo weakly evaluated; yo stopping fails |
| Kabyle arms on G1 | W2-HYBRID | + 1 | 3,000 rows (about 3 h, not measured here) of 9,793 | 1,000 × 8, half donor = 4 k donor rows | 1.3 | same, + twin term | emphatics marked and identified at the real-speech level (zˤ 110-129 of 150, real 132) in 16 GPU-minutes; q partial; plain twins damaged by the twin term; stopping regressed |
Readings (E = from the records, H = hypothesis):
- (E) The practical multilingual models of this project were all built by SUPERVISED, staged expansion with replay
  of earlier languages by mixing; it worked for 23 languages, with known costs (stopping, weakest languages).
- (E) G1 reached the evaluator's floor on four languages with 22 h and 64 k rows drawn — 7.5 times fewer draws than
  EU14 used for 14 languages (34 k per language against 9 k per language): the same order per language, not a
  proof of better data efficiency (different evaluators, different language sets).
- (E) A new language's marked consonants were acquired on G1 from about 3 h in 1,000 steps. That arm used the twin
  term; **no arm without it exists**: whether plain supervised training acquires them as well is the first
  question of this track, and it is cheap.
- (H) The English foundation already holds most acoustic primitives; a few hours of diverse speech per new
  language may suffice. Testable by the dose curve of section 4.
- (E) What the history does NOT give: unique-hours dose curves (every stage used all the data it had), retention
  measured with power, speaker preservation, a matched comparison across generations.

## 3. Baseline recipe of Track S (deliberately plain)
From the immutable anchor W2-HYBRID (EMA weights), with the existing trainer and NO new code:
`acquire3` joint scope, flow-matching objective + stop loss, `--twin-weight 0` (no contrast pass at all), new
speech at half of each batch and parent-language replay stratified over the seven languages at the other half,
learning rates and warm-up of the acquisition recipe, checkpoints at 250 / 500 / 1,000 (and 2,000 where the curve
has not flattened). The new language gets a language row in the encoder; nothing else changes.
A corrected experimental objective (revision 6) enters Track S only through a matched comparison against this
baseline (same data, steps, seed): section 4, arm X.

## 4. First pilot: data dose and selection on one new language (prepared; runs after cycle NC1, within the budget)
**Language**: French — not one of the seven, with sounds G1 never trained (nasal vowels, front rounded vowels,
uvular fricative), Multilingual LibriSpeech (CC BY 4.0, 141 readers, about 20 h with IPA on the workers), the
recogniser's real-speech floor measurable. Held out first: a calibration / evaluation split by READER (no reader
of the evaluation panel is in any training subset).
| arm | new speech (unique) | selection | what it answers |
|---|---|---|---|
| S0 | none (replay only) | — | drift of the anchor by continuation alone; the zero of every curve |
| R1 | 1 h | random rows, reader-balanced | the plain baseline at the smallest dose |
| P1 | 1 h | phonetic-coverage selection (section 5) | does selection help at equal hours? (the only selection contrast of the first round) |
| R3 | 3 h | random | dose |
| R10 | 10 h | random | dose (run only if R3 is clearly better than R1 at 1,000 steps: sequential rule) |
| X | as the best of the above | + revision-6 terms or the old twin term | is the extra objective needed? (only after its own pilot passed) |
Matched: seed, steps, learning-rate schedule, batch composition (replay exposure is IDENTICAL across arms: same
replay rows drawn), evaluation panels. Unique hours and repeated exposure are reported separately: 1,000 steps draw
4,000 new-speech rows, i.e. about 5.5 passes over 1 h, 1.8 over 3 h, 0.55 over 10 h.
Readouts at 250 / 500 / 1,000 steps: French phone error rate against the real-speech floor of the same recogniser
(60 held-out sentences, two seeds); the seven parent languages on the preservation panel (188 generations) with
generations at the cap; plain-twin and Kabyle panels are not relevant here. After the best arm is known: speaker
similarity and a short listening pack.
Rules (fixed before any run):
1. **Acquired**: French error rate within 0.05 of the real-speech floor (as cs en it sw are in G1).
2. **Retained**: no calibrated parent language worse than the anchor by more than 0.05, and S0 says how much of
   any loss is continuation drift.
3. **Stopping**: generations at the cap not above the anchor's by more than 5 of 188.
4. **Selection helps** only if P1 beats R1 by more than the difference between two seeds of R1 (a second R1 seed is
   run before the claim); otherwise "no advantage shown".
5. **Sequential stopping**: if R1 already meets rule 1 at 500 steps, R10 is not run and the next question is a
   second language or a smaller dose (20 min), not more of the same.
Cost: S0, R1, P1, R3 = four trainings of about 0.25 GPU-hours with three short readouts each: about 1.6 GPU-hours.

## 5. Replay bank and coverage engine (responsibilities)
- **STIT** (model-agnostic toolkit; reusable for any corpus and model) owns the ANALYSIS: phone and feature
  coverage of a manifest, rare contrasts, context (neighbour) diversity, speaker and duration spread, alignment
  confidence and recording quality where measured, redundancy, and **objective-driven selection under an audio-hour
  budget** (`stit select`: greedy coverage per second with speaker caps; the same corpus gives different subsets
  for different objectives). Calibration and held-out evaluation rows are excluded from selection by construction.
  Existing pieces to extend, not replace: `stit phonemes`, `stit.inventory`, `stit.coverage_loss`, `stit.atlas`,
  `stit.partitions`. Built incrementally, driven by the pilot's needs; no new framework.
- **UPB** owns the BANKS as versioned manifests with hashes: the *acquisition bank* (candidate new speech per
  language with its licence record) and the *Phonetic Replay Bank* (a compact, fixed set per promoted generation
  that covers every supported language's inventory, its validated contrasts, plain twins, long and short
  utterances, and the items of past regressions). First version: the current stratified parent pool; the
  phonetic-aware version is compared with it under matched compute before it replaces it.
- **mynah-s2s** consumes promoted generations only as published releases (`docs/ECOSYSTEM.md`).

## 6. Generational promotion gates (a generation is promoted only if all are met or the gap is stated on its card)
| gate | measured by |
|---|---|
| acquisition of the new capabilities | error rate against the real-speech floor per new language; calibrated identity rules for new sounds where a rule exists (else UNSUPPORTED, stated) |
| retention of earlier capabilities | the same panels as the previous generation, paired; acquired contrasts by the joint identity reading |
| existing languages and plain twins | preservation panel per language; plain-twin identity where calibrated |
| naturalness and speaker preservation | listening pack with human references; speaker similarity (STIT direct runner) |
| stopping and long utterances | generations at the cap per language; a long-utterance set |
| inference and deployment | inference export equal to the anchor's EMA; standalone loader parity; speed and memory not worse than the previous generation |
Each promoted generation has: an immutable full resumable anchor, an inference export, its training manifests and
hashes, an updated capability matrix (`docs/MODEL_CAPABILITY.md`) and a registry row (`docs/MODEL_REGISTRY.md`,
`docs/RELEASE_REGISTRY.md`). It becomes the parent of the next cycle. A public release still needs the owner's
approval of the exact files.

## 7. Data candidates beyond the seven languages (licence checked at dataset AND subset level before use)
On the workers today, with IPA: Multilingual LibriSpeech fr, es, de (about 20 h each, CC BY 4.0), the 23-language
clean pool (0.2-1.2 h per language; FLEURS CC BY 4.0, Common Voice 17 CC0). Candidates to verify, not yet used:
other FLEURS languages (CC BY 4.0), other Common Voice languages (CC0), MLS nl pt pl. Not usable without a
licence review: anything non-commercial or share-alike. A candidate enters the acquisition bank only with its
licence record (as `releases/v0.2.0-preview.1/DATA_LICENCES.md`).

## 8. Open questions this track must answer first
1. Does plain supervised training acquire a new language's sounds on G1 as the twin-term arms did (French pilot;
   and a Kabyle arm without the twin term, read on the existing panels)?
2. How many unique hours are needed, and does repeated exposure of 1 h substitute for more hours?
3. Does phonetic selection beat reader-balanced random selection at equal hours?
4. What does one expansion cost in retention and stopping, and does a compact replay bank hold it?

=== HISTORICAL RECORD, VERBATIM EXCERPTS (training record of the legacy phoneme line) ===
## 1. Historical training methodology

### 1.1 Base model, architecture, trainer

| item | value | status |
|---|---|---|
| base | `kyutai/pocket-tts`, `languages/english_2026-09_24l` (CC-BY-4.0), HF snapshot `db04f0e…` | VERIFIED (model.yaml of every stage) |
| model | Pocket TTS FlowLM, 24 layers, on Mimi latents (12.5 frames/s, 32 dims); about 316.0M trainable parameters with the 4006-row text table | VERIFIED (trainer `build_models`, CPU load check) |
| objective | the trainer's flow objective (LSD flow loss) + EOS loss, EMA of weights (decay 0.999) | VERIFIED (resolved `run/args.yaml`) |
| trainer | Kyutai's Pocket TTS training code as vendored in `AfriSpeech/africa-tts` (MIT), commit `b4508ae`, unmodified | VERIFIED (clean tree, identical file hashes on both training hosts, equal to upstream HEAD at audit time) |
| text input | IPA, tokenized by a SentencePiece Unigram model with 4000 pieces and byte fallback (`recipes/africa/tokenizer/ipa_sp4000.json` of africa-tts) | VERIFIED |
| text table | reset (random) at the first stage from the English base (`reset_text_embedding`), then inherited by every later stage through the checkpoint | VERIFIED (row cosine ≥ 0.9998 across stages) |

Environment (VERIFIED): pocket-tts 4.0.1, torch 2.13.0 with CUDA 13.0, tokenizers 0.22.2, safetensors 0.8.0,
sphn 0.2.1, Python 3.12, bf16, one GPU. Phonemes from espeak-ng 1.51 through phonemizer 3.6.0, and from our rule
tables for zu, yo, ha, lg and rw (section 2). The pinned versions are in `labs/phoneme_tts/pyproject.toml`.

Common training arguments of every historical stage and of V3/V3m/B2 (VERIFIED, resolved `run/args.yaml`):
- batch 32, gradient accumulation 1, one GPU, so samples = 32 × steps;
- seed 42, two loader processes, two length buckets;
- maximum duration 30 s, voice prompt 5 s;
- text and voice dropout and CFG as in AfricaTTS's `finetune_africa_ipa.yaml`;
- precomputed latents (`data.precompute: true`), `freeze_head: false`;
- checkpoint, validation and samples every 1000 steps (some later runs every 500).

The resolved arguments of the stages differ only in data paths, `max_steps`, `optim.lr`, tokenizer path / `n_bins`
and frequencies.

### 1.3 Stage table

"cum" is the cumulative number of optimizer updates in the lineage. "fresh" means the trainer logged "no optimizer
state": a new AdamW at the stage start, with the model weights and EMA resumed.

| stage | parent | steps | cum | LR (warmup) | optimizer | data added (unique utterances / hours) | IPA |
|---|---|---|---|---|---|---|---|
| s1 | base | 2000 | 2000 | 2e-4 (1000) | fresh | it MLS 3451 / 14.2 h, 65 readers | frontend 1, no stress |
| s2 | s1@2000 | 2000 | 4000 | 2e-4 | fresh | es MLS 4211 / 17.5 h, 86 readers | f1 |
| s3 | s2@4000 | 1000 | 5000 | 2e-4 | fresh | fr MLS 4832 / 20 h, 138 r.; de MLS 4856 / 20 h, 116 r. | f1 |
| s4 | s3@5000 | 2000 | 7000 | 2e-4 | fresh | en FLEURS 1939 / 5.4 h; nl 1789, pt 933, pl 504 (MLS) | f1 |
| s5 | s4@7000 | 1000 | 8000 | 5e-5 | fresh | FLEURS it +2382, nl +2284, pl +2239; weights it/en/pl 2, nl 1.5 | f1 |
| s6 | s5@8000 | 3000 | 11000 | 2e-4 | fresh | FLEURS cs ru tr et hi ko (1.6–2.2k utterances, 5–6 h each) | f1 |
| s7 | s6@11000 | 1000 | 12000 | 5e-5 | fresh | CV17 cs ru tr et; weights et/ko 2, cs/ru/tr/hi 1.5 | f1 |
| s8 | s7@12000 | 1500 | 13500 | 5e-5 | fresh | same rows, IPA with ˈ ˌ | f1 + stress |
| s9 | s8@13500 | 1500 | 15000 | 5e-5 | fresh | same | f1 + stress |
| a1 | s3@5000 | 500 | 5500 | 2e-4 | fresh | sw FLEURS 2073 / 8.2 h | f1, no stress |
| a2 | a1@5500 | 1000 | 6500 | 2e-4 | fresh | am FLEURS 2057 / 7.0 h | f1 |
| a3 | a2@6500 | 1500 | 8000 | 2e-4 | fresh | zu 1776 / 8.2 h, yo 1886 / 7.5 h, ha 2368 / 8.9 h (FLEURS; africa-g2p IPA) | f1 |
| a4 | a3@8000 | 500 | 8500 | 5e-5 | fresh | weights sw/am 1.5 | f1 |
| a5 | a4@8500 | 1500 | 10000 | 2e-4 | fresh | CV17 lg 11587 / 20 h, rw 13495 / 19.9 h, sw +12881 | f1 |
| a6 | a5@10000 | 1000 | 11000 | 5e-5 | fresh | weights am/ha/yo/zu 2 | f1 |

- Low-LR share: s9 lineage 5000 of 15000 steps; a6 lineage 1500 of 11000.
- Code revisions: s1 `4fda710`, s4 `35930d2`, a1 `35930d2`, a2 `ba18adc`, a3 `f8eb0eb`, a4 `7e820ac`, a5 `612dd77`,
  a6 `8a7d1e4`. NOT RECOVERABLE for s2, s3 and s5–s9: the snapshot names are known, the commits are not.
- Sampling weights are applied by repeating manifest lines (`recipe.weighted`).
  - The trainer samples lines uniformly: it shuffles once per epoch, and each loader process reads every second line.
  - A weight above 1 adds copies of a line; a weight below 1 keeps each line with that probability.

**Exposure** (rows drawn; replayed with the trainer's rule, one start per stage checked against a log):

| | it | es | fr | de | en | nl | pt | pl | cs | ru | tr | et | hi | ko |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s9 lineage | 155k | 72k | 42k | 42k | 21k | 30k | 6.4k | 23k | 17k | 21k | 20k | 17k | 6.4k | 7.8k |

| | sw | am | zu | yo | ha | lg | rw |
|---|---|---|---|---|---|---|---|
| a6 lineage (AFR stages) | 73.5k | 34.6k | 14.2k | 15.1k | 19.0k | 16.5k | 19.1k |

Totals: s9 480k samples; a6 352k, of which 160k were in the EU ancestor (it 99k, es 43k, fr 9k, de 9k). These are
replayed counts: the historical stages had no in-training counter, but their logs show 0 skipped rows.

### 1.4 Data

- **Sources:**
  - Multilingual LibriSpeech (CC-BY-4.0): it, es, fr, de, nl, pt, pl, with reader ids in the file names;
  - FLEURS train (CC-BY-4.0): en, cs, et, hi, ko, ru, tr, extra it/nl/pl, and sw, am, zu, yo, ha;
  - Common Voice 17 (CC0): cs, ru, tr, et, lg, rw, and extra sw.
- **Synthetic audio:** none (VERIFIED by scanning every manifest's audio paths).
- **Speaker cap:** MLS readers are capped at 15 min each (`prepare_mls.py --per-speaker-min`). FLEURS and Common
  Voice manifests carry no speaker id, so the cap is NOT VERIFIED there.
- **Preparation:** `prepare_{mls,fleurs,cv}.py` → word timestamps (`omni_align.py`, CTC forced alignment) →
  `ipa_words.py` (IPA per word) → precomputed latents (the trainer's precompute; Mimi hash `29335a05`).
- **Unique data per language** (the Mixed21 union; VERIFIED, `stage_inventory.py`, utterances / hours):

| lang | utt | h | source | lang | utt | h | source |
|---|---|---|---|---|---|---|---|
| it | 5833 | 21.1 | MLS 65 readers + FLEURS | ko | 1679 | 5.6 | FLEURS |
| es | 4211 | 17.5 | MLS 86 readers | sw | 14954 | 28.2 | CV17 + FLEURS |
| fr | 4832 | 20.0 | MLS 138 readers | am | 2057 | 7.0 | FLEURS |
| de | 4856 | 20.0 | MLS 116 readers | zu | 1776 | 8.2 | FLEURS |
| en | 1939 | 5.4 | FLEURS | yo | 1886 | 7.5 | FLEURS |
| nl | 4073 | 13.3 | MLS + FLEURS | ha | 2368 | 8.9 | FLEURS |
| pt | 933 | 3.9 | MLS | lg | 11587 | 20.0 | CV17 |
| pl | 2743 | 9.1 | MLS + FLEURS | rw | 13495 | 19.9 | CV17 |
| cs | 5971 | 11.1 | CV17 + FLEURS | | | | |
| ru | 8158 | 15.0 | CV17 + FLEURS | | | | |
| tr | 7844 | 11.9 | CV17 + FLEURS | | | | |
| et | 4897 | 10.9 | CV17 + FLEURS | | | | |
| hi | 1641 | 5.0 | FLEURS | | | | |

Total: 107,733 unique utterances, 269.4 h.
### 1.6 Historical evaluation (full, MEASURED)

FLEURS test sentences, ASR = Omni CTC v2 3B. WER / CER per language.
- EU14: 30 sentences per language, a fixed native voice and a clone voice.
- AFR7: 100 sentences per language, clone voice only.
- "real" = the ASR on the real recordings of the same sentences: the floor of the measure.

| lang | real | s9 native | s9 clone | | lang | real | a6 clone |
|---|---|---|---|---|---|---|---|
| it | .029 / .010 | .064 / .018 | .066 / .015 | | sw | .102 / .026 | .212 / .084 |
| es | .031 / .011 | .051 / .019 | .075 / .026 | | am | .235 / .042 | .400 / .147 |
| fr | .107 / .026 | .109 / .039 | .158 / .051 | | zu | .255 / .042 | .407 / .083 |
| de | .051 / .010 | .084 / .013 | .092 / .024 | | yo | .458 / .172 | .557 / .211 |
| en | .090 / .041 | .098 / .042 | .283 / .183 | | ha | .182 / .052 | .261 / .059 |
| nl | .081 / .019 | .137 / .035 | .217 / .062 | | lg | .433 / .062 | .461 / .084 |
| pt | .052 / .016 | .130 / .052 | .131 / .053 | | rw | .378 / .103 | .464 / .134 |
| pl | .092 / .019 | .128 / .047 | .218 / .060 | | | | |
| cs | .085 / .018 | .083 / .019 | .177 / .047 | | | | |
| ru | .098 / .017 | .137 / .030 | .173 / .041 | | | | |
| tr | .129 / .029 | .189 / .027 | .226 / .048 | | | | |
| et | .125 / .012 | .183 / .026 | .325 / .078 | | | | |
| hi | .173 / .083 | .231 / .079 | .189 / .091 | | | | |
| ko | .209 / .063 | .408 / .178 | .346 / .139 | | | | |

- Macro averages: s9 native .145 / .045; a6 clone .395 / .115. a6's Amharic CER on a transliterated transcript is
  ≈ .08 (see 6.4).
- Known limitations of the published models:
  - ko and hi are the weakest EU languages;
  - English with a cloned voice is much worse than with the native voice;
  - yo is the weakest African language, and its tones are only partly realised (section 2.6);
  - the model has no number normaliser (digits must be expanded before the TTS).
- Model-card inaccuracies found by the audit (VERIFIED):
  - AFR card: the ancestor saw MLS it/es/fr/de only, not FLEURS; the African FLEURS sets are 7–9 h, not ~10 h.
  - EU card: en is FLEURS, not MLS; es/fr/de/pt have no FLEURS rows in s9.

---

## 3. Unified V3 Mixed21 training

### 3.1 Objective

One compact model, all 21 languages, with per-language WER/CER at or below s9 (EU14) and a6 (AFR7), better
phonemic fidelity, and voice cloning preserved. Aggregates are not enough: every language counts.

### 3.2 Dataset and weighting

- `combine_manifests.py` joins the EU14 and AFR7 latent manifests:
  - no re-encoding; latents are linked;
  - the sampling duplicates of the earlier recipes are removed;
  - new weights are applied with `recipe.weighted`.
- Frontend 2 everywhere and tokenizer `ipa_sp4000_v3`.
- **Mixed21 manifest** (V3m): 135,960 lines, 107,733 unique utterances, 356.6 effective hours.
  - Weights are about (20/h)^0.5 with a minimum of 1, then floors from earlier evidence:
    it 1.5, es 1.07, fr 1, de 1, en 2, nl 1.23, pt 2.25, pl 1.5, cs 1.34, ru 1.15, tr 1.3, et 1.5, hi 2, ko 2;
    sw 1, am 2, ha 2, yo 2, zu 2, lg 1, rw 1.
  - Samples are about 41 % African.
- **data_b70** (B2): the same rows, every EU line kept (EU × 1) and the African weights × 3.311. That gives 265,852
  lines and 70.0 % African samples.
  - Do not use the earlier `data_a70`. It scaled EU by 0.511, which drops 32 % of the unique EU utterances because a
    weight below 1 subsamples lines.

### 3.3 Two strategies

| | V3m (from base) | B2 (progressive) |
|---|---|---|
| start | Pocket base `english_2026-09_24l`, text table reset | EU-B@1000 (frontend-2 EU14 model from s9) with the table grown 4000 → 4006 (B@0) |
| data | Mixed21 (AFR ≈ 41 %) | data_b70 (AFR 70 %) |
| optimizer | AdamW from step 0, restored at every resume; EMA restored | fresh AdamW + EMA at step 0, then restored at every resume |
| LR | 2e-4 constant, warmup 1000 | 2e-4 constant, warmup 100 |
| config | `v3a2/smoke.yaml` (paths of the first V3 run, `max_steps` per segment) | `v3B2_b70/smoke.yaml` |
| first gate | data gate PASS, 135,960 lines, 21/21 forward finite | data gate PASS, 265,852 lines, 21/21 forward finite |

Both resume with the trainer's auto-resume from `run/`: weights, EMA, step and the optimizer sidecar. The LR is
stateless and constant, with no re-warmup. Each job checks the resume point and that the optimizer was not
re-created (section 5.3).

### 3.4 Actual exposure (VERIFIED, counted inside the training loop)

| arm | steps | samples | AFR share | per language (samples) |
|---|---|---|---|---|
| V3m | 0 → 8000 | 256,000 | 41.3 % | sw 28154 rw 25297 lg 21790 ha 8869 am 7849 yo 7119 zu 6607; tr 19184 ru 17847 it 16530 cs 14818 et 13855 nl 9547 de 9207 fr 9155 es 8409 pl 7698 en 7376 ko 6376 hi 6206 pt 4107 |
| B2 | 0 → 7000 | 224,000 | 70.0 % | sw 41876 rw 37728 lg 32279 ha 13082 am 11424 yo 10518 zu 9860; tr 8618 ru 7845 it 7272 cs 6694 et 6334 nl 4198 fr 4067 de 4045 es 3784 pl 3488 en 3326 ko 2849 hi 2875 pt 1838 |
| V3m | 0 → 10000 | 320,000 | 41.3 % | sw 35128 rw 31611 lg 27230 ha 11148 am 9765 yo 8927 zu 8277; tr 24090 ru 22275 it 20644 cs 18531 et 17308 nl 11920 de 11476 fr 11453 es 10499 pl 9688 en 9173 ko 7969 hi 7779 pt 5109 |
| B2 | 0 → 10000 | 320,000 | 70.0 % | sw 59829 rw 53867 lg 46250 ha 18740 am 16288 yo 14999 zu 14023; tr 12368 ru 11251 it 10462 cs 9516 et 9033 nl 6023 fr 5856 de 5765 es 5398 pl 4906 en 4674 ko 4097 hi 4018 pt 2637 |

B2's EU knowledge also comes from its ancestry: 480k samples of the s9 lineage plus EU-B's 1000 steps.

### 3.10 Full evaluation of R2@13000 (MEASURED, corrected scoring) — best fully evaluated checkpoint

Same texts, voices, ASR and scoring; s9, a6 and B2@10000 audio reused (sha256 content verified, 12/12) and
re-transcribed in the same directory. Completeness PASS (attempted = rows = audio + failed for every tag).

| | s9@15000 / a6@11000 | B2@10000 | R2@13000 | R2@13000 vs incumbent (better / same / worse) |
|---|---|---|---|---|
| EU native, macro WER / CER | .145 / .045 | .162 / .054 | **.144 / .047** | 3 / 9 / 2 |
| EU clone, macro WER / CER | .191 / .066 | .182 / .060 | **.182 / .062** | 3 / 11 / 0 |
| AFR clone, macro WER / CER | .395 / .116 | .386 / .114 | **.371 / .104** | 2 / 5 / 0 |
| am CER transliterated | .084 | .068 | **.059** | real .021 |

- Better than s9: nl, pt, tr native; nl, pl, et clone. Worse: hi native (.306 vs .231), cs native (.117 vs .083).
- Better than a6: zu (WER .302 vs .407), lg (.417 vs .461, below the real-audio WER .433). rw within the margin on
  WER (.499 vs .470) but worse on CER (.171 vs .143).
- Gold pairs (direction): it geminate .75 (s9 .58), it diphthong .68 (.50), tr stress margin .75 (.60), nl stress
  margin .62 (.71). Contrast bench: section 3.11.6.

### 3.11 Training methodology analysis (consolidated 2026-11-25)

Labels: **ESTABLISHED** = measured on the full evaluation or verified in artifacts; **OBSERVED** = measured on the
light set only (10 sentences per language); **HYPOTHESIS** = not yet tested by a controlled comparison.

#### 3.11.1 Checkpoint ancestry and chronology (valid Mixed21 work)

```
Pocket base english_2026-09_24l
├─ s1 … s9@15000 (EU14, progressive, frontend 1) ─ EU-B@1000 (frontend 2, 5e-5) ─ B@0 (table 4000 → 4006, no training)
│                                                                                   └─ B2 0 → 10000 (Mixed21 AFR70, 2e-4)
│                                                                                       ├─ R1 10000 → 11000 → 12000 (AFR70, 5e-5)
│                                                                                       └─ R2 10000 → 13000 (deficit AFR60, 5e-5)
│                                                                                           └─ R3 13000 → 15000 (R2 + rw restored, 5e-5)
├─ s3@5000 ─ a1 … a6@11000 (AFR7, progressive, frontend 1)
└─ V3m 0 → 10000 (Mixed21 AFR41 from the base, 2e-4; PAUSED)
```

| date | stage | from | steps | LR | data (AFR share) | optimizer | result (best evaluation) |
|---|---|---|---|---|---|---|---|
| 11-24 | V3 "Mixed21" | base | 0 → 15000 | 2e-4 | Mixed21, but every AFR row skipped | from 0 | INVALID as mixed (section 4.1) |
| 11-25 | V3m | base | 0 → 10000 | 2e-4 | Mixed21 (41 %) | from 0, restored | light: best at 8000, plateau at 10000 |
| 11-25 | B2 | B@0 | 0 → 10000 | 2e-4 | data_b70 (70 %) | fresh at 0, restored | full @7000 and @10000 (sections 3.6, 3.9) |
| 11-25 | R1 | B2@10000 | 10000 → 12000 | 5e-5 | data_b70 (70 %) | restored | light @11000, @12000 (no gain over @11000) |
| 11-25 | R2 | B2@10000 | 10000 → 13000 | 5e-5 | data_r2def (60 %) | restored | **full @13000** (section 3.10) |
| 11-25 | R3 | R2@13000 | 13000 → 15000 | 5e-5 | data_r3rw (61 %) | restored | light @14000, @15000; full AFR @15000: worse than R2 (section 3.10.1) |

Cumulative optimizer updates: s9@15000 15,000 (nine fresh optimizers); a6@11000 11,000 (5,000 inherited);
B2@10000 26,000 (15,000 s9 lineage + 1,000 EU-B + 10,000; fresh optimizer at B@0); R2@13000 29,000; R1@12000
28,000; R3@15000 31,000; V3m@10000 10,000. Low-LR (5e-5) updates: s9 lineage 5,000; a6 lineage 1,500; R2@13000
lineage 5,000 (s9) + 1,000 (EU-B) + 3,000 (R2); R3@15000 adds 2,000.

R3 13000-15000 (counted, 64,000 samples): rw 10.8k, sw 9.5k, lg 7.2k, ha 4.4k, am 2.5k, yo 2.8k, zu 2.2k; ru 3.5k,
tr 3.7k, it 2.7k, et 2.6k, cs 1.9k, de 1.5k, es 1.4k, hi 1.2k, ko 1.2k, nl 1.2k, fr 1.1k, pl 1.0k, en 1.0k, pt 0.5k
(AFR share .617). R1 10000-12000 (counted): AFR share .699, same per-language shares as B2.

#### 3.11.2 Per-language samples, including inherited stages

"Counted" = in the training loop (consumption hook, VERIFIED). "Replayed" = the trainer's sampling rule on CPU with
0 skipped rows in the stage logs (historical stages and EU-B had no in-loop counter; s9 values rounded).

| lang | s9 lineage (replayed) | EU-B 0-1000 (replayed) | B2 0-10000 (counted) | R2 10000-13000 (counted) | **R2@13000 lineage total** | s9@15000 total | a6@11000 AFR stages | V3m@10000 (counted, from base) |
|---|---|---|---|---|---|---|---|---|
| it | 155.0k | 4.1k | 10.5k | 4.3k | **173.8k** | 155.0k | 0 | 20.6k |
| es | 72.0k | 1.5k | 5.4k | 2.0k | **80.9k** | 72.0k | 0 | 10.5k |
| fr | 42.0k | 1.7k | 5.9k | 1.8k | **51.4k** | 42.0k | 0 | 11.5k |
| de | 42.0k | 1.8k | 5.8k | 2.3k | **51.8k** | 42.0k | 0 | 11.5k |
| en | 21.0k | 1.4k | 4.7k | 1.5k | **28.5k** | 21.0k | 0 | 9.2k |

=== CURRENT STATE OF THE UPB-NATIVE ANCHOR AS A TTS (capability evidence) ===
EXISTING EVIDENCE ON THE ANCHOR AS AN ORDINARY TTS MODEL (W2-HYBRID, step 8,000, EMA weights; standard evaluation of 2026-12-10)
Architecture: Pocket-TTS-style flow language model backbone (24-layer transformer 302.1 M parameters, flow net 9.8 M, conditioner 4.1 M; total backbone 316.0 M) + UPB hybrid phonetic encoder 0.86 M parameters; float32; input = IPA segments -> feature vectors (no text tokenizer at inference); voice prompt 5 s; 12.5 Hz latent frames, cap 240 frames.
Training of the anchor: 8,000 steps, batch 8, 11,412 rows, languages cs, en, hi, it, sw, xh, yo (7), from the open English 24-layer foundation. Kabyle exists only in separate 1,000-step acquisition arms. rw (Kinyarwanda) is NOT a training language (zero-shot row of the evaluation).
Phone error rate by free phone recognition (wav2vec2-xlsr-53-espeak-cv-ft), guidance 2, two seeds; "real floor" = the same recogniser on real recordings of the language:
 language | model PER [95% CI over utterances] | real-speech floor | utterances | generations at the frame cap
 cs | 0.224 [0.204, 0.268] | 0.207 | 46 | 0
 en | 0.171 [0.153, 0.203] | 0.202 | 60 | 1
 hi | 0.524 [0.507, 0.544] | 0.547 | 60 | 1
 it | 0.191 [0.178, 0.202] | 0.191 | 56 | 0
 sw | 0.271 [0.244, 0.345] | 0.263 | 42 | 0
 xh | 0.416 [0.355, 0.473] | 0.366 | 60 | 2
 yo | 0.441 [0.407, 0.460] | 0.446 | 60 | 19 (0.32)
 rw (untrained) | 0.351 [0.298, 0.391] | 0.484 (10 utterances) | 20 | 0
Raw (non-EMA) weights of the same step: similar PER, many more generations at the cap (en 20 of 60, yo 25, xh 8).
After a 1,000-step Kabyle acquisition every arm's stopping regresses (up to 21 % of generations at the cap), mostly a non-speech tail after complete content.
NOT MEASURED for this model: naturalness / listening scores, speaker similarity of cloned voices, real-time factor and memory, utterances longer than about 19 s, a matched comparison with the earlier EU14 / AFR7 / Mixed23 phoneme models (different inference stack; no common panel was run).

=== ACQUISITION TRAINER OPTIONS (acquire3.py, argument list) ===
def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--parent-weights", choices=("raw", "ema"), default="ema")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--pocket-root", type=Path, required=True)
    p.add_argument("--donor-manifest", type=Path, required=True)
    p.add_argument("--donor-dev-manifest", type=Path, required=True)
    p.add_argument("--donor-language", required=True)
    p.add_argument("--allow-existing-language", action="store_true",
                   help="continue from a parent that already has the donor language (consolidation stage); "
                        "without it such a parent is refused")
    p.add_argument("--init-language-from", default="")
    p.add_argument("--replay-manifest", type=Path, required=True)
    p.add_argument("--replay-dev-manifest", type=Path, required=True)
    p.add_argument("--replay-languages", default="en,it,hi,xh,yo,sw,cs")
    p.add_argument("--exclude-donor-segments", default="")
    p.add_argument("--atomic-add-donor-segments", action="store_true",
                   help="atomic encoder only: give every segment of the donor rows USED for training (after --exclude-donor-segments and the row cap) "
                        "its own vocabulary row, copied from <unk>; an excluded (held-out) segment stays <unk>")
    p.add_argument("--max-donor-rows", type=int, default=0)
    p.add_argument("--max-replay-rows", type=int, default=0)
    p.add_argument("--max-dev-rows", type=int, default=0, help="0 = the full dev sets (200 donor rows, all replay rows); "
                   "a small number only for preflights on the CPU")
    p.add_argument("--replay-stratified", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scope", choices=("encoder", "selective", "joint"), required=True)
    p.add_argument("--selective-layers", default="", help="transformer layers trained in the selective scope")
    p.add_argument("--selective-modules", default="out_eos",
                   help=f"backbone modules trained in the selective scope, from {sorted(MODULES)}")
    p.add_argument("--freeze-modules", default="", help=f"modules kept frozen in the joint scope, from {sorted(MODULES)}")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--donor-share", type=float, default=0.5)
    p.add_argument("--contrast-batch", type=int, default=4)
    p.add_argument("--twin-pairs", default="q:k,ħ:h,ðˤ:ð,zˤ:z,tˤ:t,sˤ:s,rˤ:r")
    p.add_argument("--twin-weight", type=float, default=0.0)
    p.add_argument("--twin-margin", type=float, default=0.05)
    p.add_argument("--twin-frame-frac", type=float, default=0.0, help="0 = every frame; else the top share per row")
    p.add_argument("--anchor-z-weight", type=float, default=0.0)
    p.add_argument("--anchor-eos-weight", type=float, default=0.0)
    p.add_argument("--history-noise", type=float, default=0.0, help="std of noise on the teacher-forced history (normalised latents)")
    p.add_argument("--flow-batch-multiplier", type=int, default=1)
    p.add_argument("--text-dropout", type=float, default=0.2)
    p.add_argument("--voice-dropout", type=float, default=0.2)
    p.add_argument("--donor-voice-dropout", type=float, default=-1.0,
                   help="voice dropout of donor rows, in the main batch and in the contrast pass; "
                        "negative = same as --voice-dropout (replay rows always use --voice-dropout)")
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--lr-encoder", type=float, default=2e-4)
    p.add_argument("--lr-min-ratio", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--eos-weight", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", default="250,500,1000")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--eval-seed", type=int, default=424242)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--prompt-seconds", type=float, default=5.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--stop-at", type=int, default=0)
    p.add_argument("--no-initial-save", action="store_true")
    p.add_argument("--recipe", default="acq3")
    return p.parse_args(argv)


