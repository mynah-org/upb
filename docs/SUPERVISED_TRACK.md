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
Matched: seed, steps, learning-rate schedule, evaluation panels. **CORRECTED after the review (section 10)**: the
replay rows drawn are NOT identical across arms with the trainer as it is (donor and replay draws share one random
stream), and the exposure figures first written here were wrong by a factor of three — the French recordings
average 14.9 s (242 rows per hour), so 4,000 new-speech draws are about 16.5 passes over 1 h, 5.5 over 3 h and
1.65 over 10 h.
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

## 9. First run of the track: `K0`, Kabyle without the twin term (pre-registered 2026-12-12, before the run)
The independent review (`reviews/20261212_track_s/NEON_REVIEW.md`) named this as the cheapest decisive experiment:
Kabyle has a twin-term arm to be matched with and calibrated evaluators; French has neither. `K0` = the seen arm's
recipe from W2-HYBRID with EVERY Kabyle row and `--twin-weight 0` (no contrast pass): joint scope, 1,000 steps,
3,000 donor rows, 3,000 replay rows, flow-batch multiplier 4, seed 20261209, the acquisition learning rates as
they are (constant: the review's recipe changes are NOT applied here, so that the only difference from the seen
arm is the twin term). Trainer revision 5, stage `NC1` gate. Controls that exist: the parent, the seen arm
(three seeds on the zˤ panel), A-only / B-only of cycle NC1. About 0.4 GPU-hours with its readouts.
Readouts: zˤ and sˤ panels, the ħ sub-panel (q by the calibrated rule, plain h and k), the parent-language
preservation panel with generations at the cap per language.
Rules:
1. **Emphatics without the twin term**: joint zˤ (marked AND decoded z, of 150) ≥ 100 → ACQUIRED, the twin term is
   not needed for them; ≤ 49 (parent 31 + 18) → NOT acquired; PARTIAL between. Seen arm: 112 / 100 / 118.
2. **Plain twins**: plain h decoded h ≥ 12 of 31 (parent 17; seen arm 0) and plain z decoded z ≥ 20 of 24.
3. **q**: share judged q by the one-against-the-rest rule on the sub-panel's 110 tokens, against the seen arm's
   0.36 and the parent's 0.02; ≥ 0.26 → q did not need the twin term either; ≤ 0.12 → q needs more than plain
   supervision at this dose (reported, with what the recogniser decodes instead).
4. **Stopping and parent languages**: generations at the cap per panel and per parent language against the anchor
   and the twin-term arms; phone error rate per calibrated parent language against the anchor (worse by more than
   0.05 = DEGRADED; 24 utterances per language: a coarse bar, stated).
Predictions (recorded before the run): (i) the emphatics are ACQUIRED without the twin term — the encoder gives
them their own modifier and the audio is real; (ii) plain h and plain z are preserved; (iii) q is lower than in
the seen arm; (iv) stopping regresses as in every continuation — it is not the twin term's doing.
Whatever the outcome it is the baseline every objective of Track C must beat in a matched run before it enters
Track S.

## 10. Independent review (Neon, high effort, 2026-12-12) and what changes
Full text and prompt: `reviews/20261212_track_s/`; every finding with its disposition: `RECONCILIATION.md` there.
The reviewer read the trainer and the records; it ran nothing. Agreement is not validation.
**Its verdict on the diagnosis**: yes — no plain supervised acquisition run existed on the UPB-native anchor while
weeks went into held-out composition; and the anchor itself was never validated as an ordinary TTS beyond a weak
recogniser. **Its limit on the hypothesis**: the legacy record supports "1-3 h may suffice for languages close to
those already in the model", not for distant ones — every legacy language with 4-8 h except English kept a large
gap to its real-speech floor (pt +0.08, ko +0.20, am +0.17, zu +0.15 in word error rate), and cloned voices were
much worse than native ones even at 10-20 h.
Accepted changes to this document:
1. **Order of experiments** (replaces the order of section 4): `K0` (section 9, running) → `S0` replay-only
   (does the recipe itself drift or break stopping?) → French `R1` → one conditional arm (a stabilised recipe if
   stopping regressed; `R3` if `R1` fails; a smaller dose or a distant language if `R1` already passes). Coverage
   selection (`P1`) is tested only where a CPU check shows headroom (random 1 h may already cover the diphones).
2. **Recipe facts verified in the code** (they hold for every acquisition arm so far, twin term or not):
   the EMA restarts on a fork — the decay at step 1 is 2/11, so the arm's EMA forgets the parent's EMA at once and
   averages only its own last steps (decay 0.965 at step 250, 0.991 at step 1,000); the learning rate is constant
   (no cool-down) by default; the encoder's shared parameters train at 20 times the backbone's rate; donor and
   replay draws share one random stream. `K0` keeps all of this on purpose (matched to the seen arm). A
   **stabilised recipe** — cool-down (`--lr-min-ratio 0.1`), lower encoder rate, the replay anchor
   (`--anchor-z-weight`, `--anchor-eos-weight`), history noise — is a general continual-learning tool, belongs to
   Track S, and is tested as its own arm against `K0` / `S0`, not mixed into them. The EMA restart needs a trainer
   change (a new revision) and is recorded in the ledger.
3. **French pilot design**: a reader cap (20-25 readers with about 10 utterances each, so every row has a prompt
   from another utterance of its reader), rows longer than 20 s counted before launch, checkpoints at 250 / 333 /
   500 / 750 / 1,000 so that equal PASSES can be compared (R1 at 333 against R3 at 1,000) beside equal compute.
4. **Rules**: at least 100 held-out sentences and a paired bootstrap; a per-phone reading of the sounds new to the
   model (front rounded vowels, uvular fricative, nasal vowels), not only the overall error rate; stopping judged
   PER LANGUAGE; retention compared with the previous generation AND with G1 (no ratchet); a language whose
   real-speech floor on the recogniser exceeds 0.30 is UNCALIBRATED, never "at the floor" (hi, xh, yo today);
   selection is claimed only on a paired interval plus a practical margin, confirmed on a second seed of both arms.
5. **Gates added to section 6**: cross-lingual voice cloning in both directions; per-phone confusion of new
   sounds; cumulative drift against G1; trailing silence and duration ratio below the cap; a fail-closed evaluator
   calibration gate; automated leakage and licence checks per manifest; a null-language sanity check. Retention is
   tested in two tiers: teacher-forced dev losses and a small canary panel for every arm, the full paired panel
   once per promoted generation.
6. **Before a generation is built on G1**: the anchor audit the review asks for — the legacy line's word-error
   recogniser on the seven languages (the present phone recogniser is blind on three), speaker similarity, trailing
   silence, a short listening pack — and the open defect of yo stopping. The matched panel against Mixed23 and
   generation 0 is the first part of it (running).
7. **Track C's corrected objective stays in Track C** until plain supervision is shown to fail on a real contrast
   AND the corrected objective beats it on target recall and twin false alarms without costs. A composition probe
   (inference only) is run once on every promoted generation.
Not accepted as written: none rejected; two are deferred with reasons in the reconciliation (a benchmark of the
feature encoder against the legacy tokenizer under supervised expansion; a versioned G2P contract across
languages) — both are real gaps, neither fits the remaining budget of this authorisation.

## 11. French, first round: `FS0`, `FR1`, `FP1` (pre-registered 2026-12-12, before any of the three runs)
Built on CPU by `experiments/s1/build_dose.py` with STIT `04d042e` (`stit.select`): 125 training readers, 16 held-out
readers; evaluation panel 100 sentences of the held-out readers (no reader, row or text of it in any training
subset: checked by the builder). Subsets, each 24 readers × at most 150 s, rows of 2-20 s:
| subset | rows | hours | phones covered (of the pool's) | phones with fewer than 5 tokens | contexts (ordered phone pairs) |
|---|---|---|---|---|---|
| `R1` random (one seeded draw per reader) | 238 | 0.97 | 66, 7 missing | 13 | 1,145 |
| `P1` coverage-selected, same readers, cap and seconds | 235 | 0.97 | 73, none missing | 9 | **1,433** |
| `R3` random, 72 readers (contains `R1`) | 722 | 2.92 | 72, 7 missing | 10 | 1,437 |
CPU finding before any training: at equal hours, readers and duration profile the selected hour covers 25 % more
contexts than the random hour — as many as three random hours. Selection therefore HAS headroom at 1 h on this
corpus (the review expected it might not); whether that helps a model is what `FP1` against `FR1` tests.
Arms, all from W2-HYBRID (EMA), plain objective (`--twin-weight 0`), joint scope, 1,000 steps, seed 20261209,
checkpoints at 500 and 1,000, trainer revision 6 with its options off (bit-identical to revision 5), stage `R6P`,
each donor manifest with its licence receipt (Multilingual LibriSpeech French, CC BY 4.0, recorded):
`FS0` = no new speech in the batch (replay only; the French row exists and stays untrained) — the zero of the
curve and the recipe's own drift; `FR1` = half of each batch from `R1`; `FP1` = half from `P1`.
1,000 steps draw 4,000 new-speech rows: about 17 passes over one hour.
Readouts: French panel (100 sentences × seeds 11 and 29) at 500 and 1,000 steps, phone error rate against the
recogniser's real-speech floor on the same 100 recordings; the parent-language preservation panel at 1,000 steps
with generations at the cap per language. About 1.35 GPU-hours for the three arms.
Rules:
1. **Calibration first**: if the recogniser's real-speech floor on the French panel exceeds 0.30, French is
   UNCALIBRATED and rules 2 and 4 give no verdict.
2. **Acquired**: `FR1` (or `FP1`) within 0.05 of the floor at 1,000 steps, AND better than `FS0` by at least 0.05
   (otherwise the model already read French without French speech and nothing was acquired by the data).
3. **Retained / stopping**: against `FS0` and against the anchor — no calibrated parent language (cs, en, it, sw)
   worse by more than 0.05; generations at the cap per language not more than 2 above `FS0`'s. French's own cap
   rate is reported.
4. **Selection**: paired bootstrap over the 100 sentences of the error-rate difference `FP1` − `FR1`; "selection
   helps" only if the 95 % interval excludes zero AND the difference is at least 0.02, and then only after a
   second seed of BOTH arms; otherwise "no advantage shown at 1 h" (which is not "no effect").
5. **Next arm by the sequential rule**: `FR1` fails rule 2 → `R3`; passes at 500 steps already → a smaller dose
   (20 min) or a distant language, not more French.
Not measured in this round (stated): the sounds new to the model one by one (needs a calibrated rule per sound),
speaker similarity and cross-lingual cloning, listening.
Predictions: (i) `FS0` reads French far above the floor (by 0.15 or more); (ii) `FR1` meets rule 2 at 1,000 steps;
(iii) `FP1` is not worse than `FR1` and the difference stays under the margin of rule 4; (iv) stopping is worse in
`FR1` / `FP1` than in `FS0` (the French rows are long: median 14.7 s against the parent pool's 4-6 s).

### 11.1 Exposure, not only presence (computed on CPU with STIT `5883062`, before any French readout)
The owner asked that sufficient exposure be measured beside unique contexts. Contexts by number of examples in each
subset, and the share of the pool's context TOKENS whose type the subset holds:
| subset | hours | contexts ≥ 1 | ≥ 2 | ≥ 5 | ≥ 10 | token share | phones with ≥ 5 / ≥ 20 tokens |
|---|---|---|---|---|---|---|---|
| `R1` random | 0.97 | 1,145 | 865 | 629 | 473 | 0.986 | 53 / 38 |
| `P1` selected | 0.97 | 1,433 | 1,018 | 659 | 481 | 0.994 | 64 / 43 |
| `R3` random | 2.92 | 1,437 | 1,127 | 849 | 685 | 0.995 | 62 / 47 |
| `P3` selected | 2.92 | 1,904 | 1,482 | 976 | 740 | 1.000 | 73 / 58 |
Reading: the selected hour equals three random hours in context TYPES (1,433 against 1,437) but not in exposure —
at five examples or more it has 659 contexts against the random hour's 629 (+5 %) and the three hours' 849. What
selection adds at one hour is mostly contexts seen once or twice and rare phones brought above five tokens
(64 against 53); the frequent contexts, which carry 98.6 % of what is spoken, are already in the random hour.
Expectation recorded before the readouts: on the overall error rate the selected hour gains little (prediction
iii stands); a gain, if any, should show on RARE phones and contexts, which the overall rate hides. The readout
therefore reports the error rate on the tokens of rare phones (fewer than 20 tokens in `R1`) beside the overall one.
Dataset properties and outcomes are recorded together in `docs/DATA_OUTCOMES.md` (one row per trained subset).

### 11.2 Selection profiles compared on CPU (next iteration; the running round is NOT changed)
STIT `2c0efc7` adds selection PROFILES — a few settings each, not a quality score: `breadth` (context types, the
selector used for `P1`), `depth` (a target of five examples per context, twenty per phone, then almost nothing),
`balanced` (targets with distinct speakers inside each), `rare_floor` (every phone to twenty examples first),
`retention` (protect named units). On the whole French training pool (125 readers, 150 s cap per reader, rows of
2-20 s, evaluation readers excluded), random = mean of five seeds (`reviews/20261212_track_s/selection_curves_fr.json`):
| budget | method | context types | contexts ≥ 2 | ≥ 5 | ≥ 10 | phones | phones ≥ 20 | readers |
|---|---|---|---|---|---|---|---|---|
| 20 min | random | 841 | 624 | 418 | 269 | 58 | 33 | 50 |
| | breadth | 1,247 | 794 | 461 | 283 | 78 | 35 | 42 |
| | depth | 1,159 | 825 | **548** | 309 | 65 | 37 | 32 |
| | rare_floor | 1,224 | 873 | 470 | 291 | 68 | 37 | 39 |
| 60 min | random | 1,141 | 867 | 630 | 486 | 69 | 37 | 80 |
| | breadth | **1,703** | 1,134 | 693 | 504 | 80 | 49 | 78 |
| | depth | 1,525 | 1,182 | **813** | 530 | 75 | 52 | 70 |
| | rare_floor | 1,620 | **1,267** | 712 | 517 | 77 | 52 | 77 |
| 180 min | random | 1,455 | 1,157 | 859 | 695 | 74 | 47 | 109 |
| | breadth | 1,980 | 1,556 | 1,002 | 754 | 80 | 61 | 104 |
| | depth | 1,850 | 1,487 | **1,126** | 757 | 77 | 62 | 102 |
What the statistics say (and only the statistics): breadth and depth are different objectives — at one hour
breadth holds 49 % more context types than random and 10 % more contexts with five examples; depth holds 34 % more
types and **29 % more contexts with five examples, close to three random hours (813 against 859)**. At ten examples
every profile is within 9 % of random: frequent contexts cannot be bought by selection. Selected subsets use
fewer readers at 20 minutes (32-42 against 50): a diversity cost to watch. The extra phones of the breadth profile
(80 against 69) include very rare symbols that may be transcription artefacts — a quality pre-filter belongs
before a breadth selection (the review's point).
**Next selection arm, proposed, not queued**: `FD1` = one hour by the `depth` profile on the SAME 24 readers, cap
and seconds as `R1` / `P1`, trained and read exactly as they are. It tests whether exposure depth, rather than
type breadth, is the property that predicts acquisition; it is added only after `FR1` / `FP1` are read, so that
the first comparison stays as pre-registered. A retention-profile replay bank is a separate experiment (section 5).

## 12. `K0s`: the stabilised recipe as a bundle, on Kabyle (pre-registered 2026-12-12 17:45 UTC, before `K0`'s preservation panel is read)
Every continuation read so far regressed stopping, and the review named four recipe facts that favour drift
(section 10.2). `K0s` = `K0` (all Kabyle rows, no twin term, seed 20261209, 1,000 steps) with three general
continual-learning changes at once: learning-rate cool-down to a tenth (`--lr-min-ratio 0.1`), the encoder at
5e-5 instead of 2e-4 (`--lr-encoder 5e-5`), and the function-space anchor of the replay rows to the parent
(`--anchor-z-weight 0.5 --anchor-eos-weight 0.2`). It is a BUNDLE on purpose: if it changes nothing there is nothing
to ablate; if it helps, the three parts are separated afterwards. Trainer revision 6, options of revision 6 off.
Rules against `K0` (same panels):
1. **Stopping**: generations at the cap on the preservation panel, per language, not above the anchor's by more
   than 2 in any calibrated language and lower than `K0`'s in total → the bundle helps stopping.
2. **Acquisition kept**: joint zˤ ≥ 100 (as `K0` must show first); if `K0s` loses the acquisition (< 100 while `K0`
   ≥ 100) the bundle is too conservative at 1,000 steps (the lower encoder rate is the first suspect).
3. **Parent languages**: no calibrated language worse than the anchor by more than 0.05.
Predictions: (i) stopping improves against `K0`; (ii) the emphatics are still acquired but with a lower joint count
than `K0` (slower encoder); (iii) parent error rates equal to the anchor's within 0.02.

### 11.3 After the code review of 2026-12-13 (retrospective impact on this round; the running arms are unchanged)
The selector that chose `P1` scored repeated units inside a row as first examples (fixed in STIT `65d8864`,
selector version 2). Measured on CPU: the corrected selector, with the same readers, cap, seconds and exclusions,
shares **223 of `P1`'s 235 rows** and gives the same coverage (1,438 context types against 1,433; 654 against 659
with five examples). `P1` therefore stands as "one hour selected for coverage (selector version 1)": VALID for the
comparison, with its measured properties as tabled. No training row of `R1`, `P1`, `R3` has the text of an
evaluation or development sentence (checked). The curves of section 11.2 are SUPERSEDED by
`reviews/20261212_track_s/selection_curves_fr_v2.json` (corrected selector, held-out texts excluded as well as
readers): same conclusions — at one hour, context types random 1,143 / breadth 1,703 / depth 1,531; contexts with
five examples 637 / 696 / 828; three random hours 865.

## 13. `K0L`: plain supervision with twice the steps (pre-registered 2026-12-12 18:10 UTC, after `K0`, before `K0b` / `K0s` are read)
`K0` acquired the emphatics PARTIALLY in 1,000 steps (joint zˤ 85: the base as good as with the twin term, the
marking lower), and cycle NC1 showed that q and the emphatics both grow with exposure (C_A: 110 → 130 with 1,000
more steps). `K0L` = `K0` with `--steps 2000` (same rows, seed, rates; no twin term): is the gap to the twin-term
arm a matter of exposure? About 0.5 GPU-hours with its readouts.
Rules: (1) joint zˤ ≥ 100 at 2,000 steps → plain supervision ACQUIRES the emphatics given the exposure, and the twin
term is not needed for them (the default recipe of Track S is then plain); 86-99 → still PARTIAL; ≤ 85 → more
steps do not help. (2) plain h decoded h ≥ 12 of 31 and plain z ≥ 20 of 24 (twins stay preserved). (3) q judged q
against `K0`'s 0.23 (reported; ≥ 0.36, the twin-term arm's level, would say q is exposure-limited too).
(4) generations at the cap on the Kabyle panels and the preservation panel against `K0`'s (33 of 146; 22 of 188):
reported — more steps are expected to make stopping WORSE, which is the cost to weigh.
Predictions: (i) joint zˤ reaches 100; (ii) twins preserved; (iii) q rises above 0.30; (iv) stopping is worse than
`K0`'s.

### 13.1 `K0Lb`: second seed of `K0L`, and the full q panel of `K0L` (pre-registered 2026-12-12, committed 21:42 UTC, after `K0L`'s Kabyle panels were read, before its preservation panel)
`K0L` met rule 1 in one seed (joint zˤ 108; readout section 31). One seed is not a finding. `K0Lb` = `K0L` with
seed 20261210 and nothing else changed (plain objective, 2,000 steps, the same rows; trainer revision 6 with its
options off, stage `R6P`). Readouts: zˤ, sˤ, ħ panels, the FULL q panel (73 plain k), the preservation panel; and
the full q panel of `K0L` itself (generation only, no training). About 0.9 GPU-hours together.
Rules (the thresholds of section 13, unchanged):
1. **Replication**: joint zˤ ≥ 100 in `K0Lb` → plain supervision at 2,000 steps ACQUIRES the emphatics in two
   seeds and is the default recipe of Track S; 86-99 → PARTIAL in one seed of two, the statement of section 31
   stays "one seed"; ≤ 85 → NOT replicated.
2. **Twins**: plain h ≥ 12 of 31, plain z ≥ 20 of 24; on the full q panel plain k decoded k ≥ 45 of 73 and plain k
   judged q ≤ 4 of 73 (the bars of `docs/OBJECTIVE_R6.md` section 5, so that plain supervision is read by the
   same rule as the contrast arms), in both `K0L` and `K0Lb`.
3. **q**: judged q on the full panel (434) with the false alarm beside it, d' reported; ≥ 0.32 with rule 2 met →
   plain supervision meets the acquisition bar that neither revision-6 arm met together with its twin rules.
4. **Stopping and parent languages**: at the cap per panel and per parent language; a calibrated parent language
   worse than the anchor by more than 0.05 = DEGRADED; more than 2 at the cap above the anchor in a calibrated
   language = stopping regressed.
Predictions: (i) joint zˤ ≥ 100 again; (ii) twins preserved on every panel; (iii) q ≥ 0.32 on the full panel with
plain k judged q ≤ 4; (iv) no parent language degraded; stopping on the preservation panel worse than the
anchor's (as in every continuation so far) but under `K0`'s 22 of 188.
If rules 1-3 hold in both seeds, the next step of Track S is the G2 design (`PLAN.md`, S6) with plain supervision,
reviewed before it runs; no contrast term enters Track S without the matched comparison of section 9.
**Amendment of 12 December, after an independent review and BEFORE any readout of `K0Lb` or of `K0L`'s full q
panel (the rules above are not changed):** (a) rule 2's bars on plain k sit at the level of real speech (47 of 73
decoded k, 4 of 73 judged q): each verdict is reported as written and beside real speech with its interval;
(b) the verdicts are on raw weights — an EMA readout through the same path is owed before they are used for a
recipe decision; (c) "exposure explains the gap to the twin term" is NOT concluded from rules 1-3: it needs the
matched comparisons of readout section 31.4; (d) passing is necessary, not sufficient, for a consolidated run.

## 14. Direction after the reviews of 12-13 December (owner's decisions, 2026-12-12 night; what must exist before a consolidated run)
**Provisional default of the track: plain supervised flow training with replay.** No further contrastive-loss
development here unless evidence shows a specific need (the conditions are written in
`reviews/20261213_track_allocation/NEON.md`, section 2: plain supervision fails or plateaus, targeted exposure does
not close the gap, and a matched two-seed comparison on EMA weights shows a win with the plain twins intact).
"Provisional": `K0L` is one seed on raw weights (readout 31, 31.4); `K0Lb` and the full q panel are being read.
**Order of work — CPU and existing artifacts before any new training:**
1. *Raw against EMA on existing checkpoints*, through ONE generation path: the anchor, `K0`, `K0b`, `K0L`, `K0Lb`,
   one French arm, on the Kabyle panels and the parent-language panel. Until then no statement about stopping or
   about promotion uses the numbers of readout sections 29-32 (all raw).
2. *EMA semantics, to be WRITTEN before any consolidated run and reviewed*: (a) fork — the EMA of an arm restarts
   at a fork (`min(decay, (1 + step) / (10 + step))`: 0.18 at step 1, ledger D12-20), so a 1,000-step arm's EMA
   averages roughly its last hundred steps and forgets the parent's; (b) continuation — whether a fork continues the
   parent's EMA, and with which decay; a FIXED decay is not adopted blindly: at 0.999 a 1,000-step arm's EMA would
   still be about 37 % parent (0.999^1000), which changes what "the arm" is — the choice is made from a measured
   comparison on existing checkpoints or a short calibrated run, not by default; (c) evaluation — which weights
   every readout uses, stated in its table; (d) export — the weights a promoted generation ships, equal to the
   weights its gates were measured on.
3. *Stopping, measured before it is treated* (ledger D13-20; `reviews/20261213_eos/`): the stop loss averages over
   all frames (about 50 non-stop frames to one stop frame for 4-second rows, about 186 to one for 15-second French
   rows) and long donor rows shift the stop prior. First: log the positive and the negative part of the stop loss
   apart (trainer revision 7, no change of training), and measure with STIT — premature termination, excessive
   duration, truncation, trailing silence — on real speech first, then on the arms. NO positive-class weight is
   introduced without a calibrated experiment (one factor, matched control, stated prediction).
4. *Promotion gates rewritten* (ledger D13-18): no pass by "the gap is stated on its card"; an uncalibrated
   language is UNSUPPORTED — it blocks a claim about that language, it is never a silent pass; identity by a rule
   with the three gates of the verdict tool (coverage, twin false alarm, twin preservation), never a count alone;
   stopping by the calibrated metric set, on the export weights.
**G2**, when the above exists: a practical STAGED JOINT EXPANSION from the immutable G1 anchor — verified French
and Kabyle data with their receipts, replay of the parent languages, plain objective, one run, reviewed before it
starts, promoted only if every gate passes. It is NOT described as rehearsal-free continual learning: sequential
acquisition loses the earlier capability partially in two seeds and rehearsal keeps it (readout 29.1-29.2).

### 14.1 Raw against EMA on existing checkpoints (PRE-REGISTERED 2026-12-13, before any generation; diagnostic only)
**Question.** Every readout of sections 29-35 used the RAW weights. Does any conclusion change on the EMA weights —
the weights an arm hands to a fork (`--parent-weights ema`) and the weights an export would ship?
**What runs** (no training; specifications `reviews/20261213_ema/specs/`; step `read` / `gen` / `preserve` /
`gen-lang` of `experiments/nc1/run.sh` with `UPB_GEN_WEIGHTS=ema`, which only adds the pinned evaluator's own
`--weights ema` and requires an output arm named `*-EMA`): same checkpoints, panels, seeds, guidance and scorer as
the raw readouts.
| checkpoints | panels | worker |
|---|---|---|
| anchor `W2-HYBRID` step 8,000, RAW (`G1-RAW`) and EMA (`G1-EMA`), evaluator encoder `16ceef2` | z, s, h, q, parent languages | 1 |
| `K0Lb` (2,000 steps), `K0` (1,000) | z, s, h, q, parent languages | 1 |
| `FR3` (500, 1,000 steps), `FS0` (1,000) | French panel; parent languages for `FR3` | 1 |
| `K0L` (2,000), `K0b` (1,000), `AB6n` (1,000, revision 6 stage 2) | z, s, h, q, parent languages | 2 |
| `K0s` (1,000) | z, s, h, parent languages | 2 |
| `B6d` (1,000, revision 6 stage 1) | z, h, q | 2 |

The anchor is read on BOTH weights through this path because every arm forked from its EMA and the parent row of
readout 32 came from another path. `K0` had no raw q panel: it is generated here as the raw partner (`K0-RAW-QX`,
into `K0/gen_qx`). Every non-anchor entry pins the evaluator bundle's encoder revision (`c89b99e`; the three files of the `upbn`
package that the evaluator loads are byte-identical at every revision the raw partners recorded, and the
evaluator's own source-identity check decides. CORRECTED 13 December by the execution audit: the first wording
said the whole package was identical at every such revision; at one of them, used for `K0`'s zˤ, sˤ and ħ panels,
two TRAINER files differ — not loaded by the evaluator, whose declared and hashed sources are equal on both sides). The four Kabyle panels have the same SHA-256 on both workers
(checked before queueing); each step fails unless the evaluator's record names the weights the step asked for.
**What the EMA of an arm is here** (ledger D12-20; decay `min(0.999, (1 + step) / (10 + step))`; at a fork the
shadow STARTS from the weights loaded from the parent — its EMA for every arm here — and is then averaged from
step 0, it does not continue the parent's own EMA): the decay is 0.982 at step 500, 0.991 at 1,000, 0.9955 at
2,000 — a window of roughly 55 / 110 / 220 steps; the starting weights' share is below 1e-15 by step 500. The
anchor's own EMA at step 8,000 runs at 0.9989 (about 900 steps) under a decaying learning rate, the arms' under a
constant one. The EMA covers every trainable tensor, the phonetic encoder included (the evaluator overlays
`model.*` and `cpe.*` and refuses a tensor without a counterpart): an "EMA readout" is the joint EMA of encoder
and trainable backbone; the two are not separated by this design.
**Limits fixed before the files exist.** One checkpoint per recipe and seed. The Kabyle panels have ONE generation
seed (11): a raw-against-EMA difference on them mixes a weight effect with the sampling path, so only PAIRED
tests on the same items are used (below) and no size of an EMA effect is stated from one panel. The raw partners
of the arms were generated earlier from the same checkpoints, panels (hashes above), evaluator bytes and seed;
`G1-RAW` / `G1-EMA` are both generated now. Windows of 55-220 steps restarted at a constant rate say nothing about
a consolidated run of thousands of steps or about a continued parent EMA.
**Predictions.** (i) No joint verdict of the gated tool changes between raw and EMA for any arm and panel.
(ii) Paired, per arm and panel, on the binary outcome of each panel's rule (zˤ / sˤ joint token; ħ, q judged as
the marked segment; plain twin kept): no exact McNemar test reaches p < 0.01. (iii) Stopping: summed over the
arms, generations at the frame cap on EMA are not more than on raw by more than 5 on the parent-language panels
(188 per arm) — whether they are FEWER is open. (iv) French, `FR3` only: 1,000 steps stays worse than 500 on EMA,
and `FR3` stays better than `FS0` at 1,000. (v) Anchor: raw and EMA agree on the parent-language panel within 2
generations at the cap per language.
**Reading rules.** (a) The table gives, per arm and panel: raw, EMA, the gated verdict on each, the paired
discordant counts (raw only / EMA only) and the exact two-sided McNemar p. (b) **"EMA CHANGES THE READING"** for
an arm and panel when the gated verdict differs, OR when p < 0.01; and for a panel across arms when the
discordant counts pooled over the arms give p < 0.01 or every arm moves in the same direction with at least six
arms (sign test p = 0.031 — reported as a TREND, not as a change, below six). The affected statements of readouts
29-35 are then re-stated on EMA weights before they are used anywhere. (c) French: phone error rate per sentence
is paired (same sentence, same seed); the paired bootstrap interval of the difference (10,000 resamples of
sentences) excluding zero = a change. (d) Parent languages: per language, generations at the cap and the
recogniser error, paired by item and seed; 12 rows per language decide nothing alone — only the sum over
languages is read against prediction (iii), and a language is named only if it moves by more than 2 at the cap.
(e) If nothing is flagged: "no verdict change and no paired difference detected on these checkpoints and panels"
— NOT equivalence; later readouts use EMA (the fork and export weights) with the weights named in each table,
and the raw readouts remain provisional as they are. (f) Joint verdicts use the gated tool
(`experiments/nc1/verdicts.py`), never a count alone. (g) No promotion, stopping claim or recipe decision follows
from this diagnostic. (h) A failed or refused generation is reported as missing, never replaced by its raw
partner; rows missing from one side are dropped from the paired test and counted in the table.
Review before queueing: two independent reviewers (reports and reconciliation: `reviews/20261213_ema/`).

### 14.1 FORMAL READING (13 December, 12:25 UTC; tables `reviews/20261213_ema/tables/formal/`)
Scope: the Kabyle panels (pair probe and greedy base decode — the registered measures; calibrated identity is not
tested here, independent review finding 07) and the parent-language panels. The generations are VERIFIED entries
of the execution audit; the chain's scoring ended complete for the Kabyle panels. The parent-language table was
missing because the paired tool refused "partial" recognition readouts (fixed, re-run: `ema_paired_pv_*`).
**OWED: the gated verdict per arm on each side (rule f: `verdicts.py`), and the French pairs (rule c: the EMA
French recognitions are not scored yet).** "First" = raw, "second" = EMA below.
**(b) EMA CHANGES THE READING (paired p < 0.01)** for:
| arm, contrast, outcome | raw | EMA | discordant raw-only / EMA-only | p |
|---|---|---|---|---|
| `K0L` zˤ joint (of 150) | 108 | **86** | 29 / 7 | 0.0003 |
| `K0L` zˤ marked | 121 | 107 | 18 / 4 | 0.0043 |
| `K0L` plain k kept (of 72) | 51 | 40 | 12 / 1 | 0.0034 |
| `K0b` q marked (of 430) | 144 | 119 | 51 / 26 | 0.0059 |
| `AB6n` q marked (of 433) | 353 | 378 | 24 / 49 | 0.0046 (EMA higher) |
| `B6d` zˤ identity (of 150) | 119 | 131 | 3 / 15 | 0.0075 (EMA higher) |
| anchor G1, q marked (of 432; q is not a sound of the anchor) | 78 | 39 | 55 / 16 | < 0.0001 (fewer spurious marks) |
Pooled over the arms: zˤ marked p 0.0019 and q marked p 0.0005 (EMA marks LESS); zˤ joint p 0.023, q joint p
0.013 (under 0.05, not under the rule's 0.01); no outcome moves in the same direction in six arms with a sign test
under 0.05. Not flagged: `K0Lb` zˤ joint 92 → 101 (p 0.15), `K0` 85 → 69 (p 0.023), `K0b` 72 → 71.
**Consequences (rule b: the statements of readouts 29-35 are restated on EMA before they are used):**
- zˤ joint on EMA: 1,000 steps 69 / 71 (`K0` / `K0b`), 2,000 steps **86 / 101** (`K0L` / `K0Lb`). "More steps
  help" holds on EMA in both seeds (+17, +30). The LEVEL does not: the raw headline "108 and 92, bar of 100 met in
  one seed" becomes "86 and 101, bar met in one seed — the OTHER seed". Neither weight set gives a two-seed pass.
- `K0L`'s EMA weights damage the plain k twin (40 of 72 kept against 51): a twin cost that the raw reading did
  not show.
- The direction of the raw / EMA difference is not constant across arms (`K0L` loses 22 joint tokens, `K0Lb`
  gains 9): the weights to fork from and to export cannot be chosen by a rule of thumb — section 14 item 2 stays
  open, and every later readout names its weights.
**(d) Parent languages** (94 sentences × 2 seeds; error = mean per sentence; EMA against raw):
| arm | error, all languages | error, calibrated languages | at the cap EMA / raw |
|---|---|---|---|
| anchor G1 | +0.009 [−0.003, 0.021] | 0.250 against 0.244: +0.006 [−0.007, 0.020] | **10 / 34** (sentences better 23, worse 2; p 0.00002); calibrated 2 / 22 |
| `K0` | −0.005 [−0.019, 0.008] | +0.003 [−0.013, 0.018] | 21 / 22 |
| `K0L` | −0.003 [−0.013, 0.006] | −0.003 [−0.013, 0.007] | **20 / 9** (worse 10, better 1; p 0.012) |
| `K0Lb` | −0.007 [−0.017, 0.002] | −0.013 [−0.025, −0.0002] | 9 / 6 |
Phone error does not differ between raw and EMA in any arm beyond one interval that barely excludes zero
(`K0Lb`, calibrated, EMA better by 0.013). Stopping does: the anchor's EMA stops far better than its raw weights,
`K0L`'s EMA stops worse — the reversal of section 14.2c, now with its paired test.
**For the release** (G1): raw and EMA have the same automatic phone error (difference +0.006, interval −0.007 to
+0.020 on the calibrated languages) and EMA stops better: the selection of the EMA weights stands, now with the
error table that the release review asked for.

### 14.2 Where the raw-against-EMA difference sits (PRE-REGISTERED 2026-12-13, after the first PARTIAL look at 14.1's generations and before its formal readout; diagnostic only)
**What was seen, and how** (descriptive, two arms, not the reading of 14.1): the EMA generations of `K0L` and
`K0b` are longer on every panel and stop at the frame cap more often. STIT's audio observations on the zˤ panel
of `K0L` (146 sentences, `stit regress`, exploratory; manifest by `experiments/nc1/stit_manifest.py`): active
speech 1.93 s against 1.98 s, seconds per phone 0.072 against 0.074, leading silence 0.69 s on both — and trailing
non-speech 1.10 s on raw against 2.69 s on EMA (1.05 against 1.66 s on the 135 sentences where neither stopped at
the cap). The EMA weights say the same thing at the same rate and STOP LATER. Raw to EMA distance per group of
tensors (`experiments/r9/next/derive_weights_mix.py --report`, same checkpoint): the phonetic encoder's tensors
1.6-6.4 % (context blocks 2.5-2.7 %, output projection 2.5 %), the backbone 0.2-0.4 %, the stop head 0.04 %.
**Question.** Which part carries the later stop: the encoder (trained at 2e-4, twenty times the backbone's rate,
constant), the backbone, or the stop head?
**What runs** (worker 2, checkpoint `K0L` step 2,000; three diagnostic files written on CPU by
`derive_weights_mix.py`, each = the RAW weights with the EMA values of one part; evaluated on RAW weights — the
mix is in the file — on the zˤ panel, evaluator revision pinned; specification
`reviews/20261213_ema/specs/spec_w2_mix.json`): `K0L-MIXenc` (encoder from EMA), `K0L-MIXbb` (trainable backbone
from EMA, stop head included), `K0L-MIXeos` (stop head only). About 0.6 GPU-hours as estimated, 25 minutes as measured.
**Measure and rule.** Per mix, on the 146 sentences paired with `K0L` raw and `K0L-EMA`: mean trailing non-speech
(STIT `trail_s_est`) and generations at the cap. A part CARRIES the effect if its mix's mean trailing time is nearer
to the EMA's than to the raw's AND the paired sign test of trailing time against raw has p < 0.01; it DOES NOT if
nearer to raw with p ≥ 0.01; otherwise PARTLY. If no single part carries it and the encoder and backbone mixes are
both PARTLY, the effect is reported as an interaction, not assigned.
**Predictions.** `K0L-MIXenc` CARRIES (mean trailing ≥ 2.0 s, at least 6 at the cap); `K0L-MIXbb` DOES NOT or
PARTLY (≤ 1.5 s); `K0L-MIXeos` DOES NOT (within 0.1 s of raw, 0 at the cap).
**What does not follow.** One checkpoint, one panel, one seed. A localisation is not a mechanism: "the averaged
encoder" could be a lag, the average of a noisy constant-rate path, or both; the choice of fork and export
weights (section 14, item 2) needs the formal readout of 14.1 and a matched test of the candidate fix (a lower or
decaying encoder rate, a longer or continued average), not this diagnostic.

### 14.2b Two more readings of existing weights before any new training (PRE-REGISTERED 2026-12-13, commit time 08:35 UTC; evaluation only)
Asked for by the independent review of block E1 (`reviews/20261213_e1/`), which refused that block as premature:
existing files first. Diagnostic files by `experiments/r9/next/derive_weights_mix.py`, evaluated on RAW weights on
the zˤ panel with the pinned revision, read by the STIT stop table (trailing time, at the cap) against `K0L` raw
and `K0L-EMA`. Worker 2; specification `reviews/20261213_ema/specs/spec_w2_probe.json`; about 0.3 GPU-hours measured.
1. **The line from raw to EMA** (`K0L`, step 2,000; every averaged tensor at raw + α (EMA − raw)): α = 0.25, 0.5,
   0.75 (`K0L-A025`, `-A050`, `-A075`; α = 0 and 1 exist). Is the later stop proportional to α (a drift along the
   line) or does it appear at a threshold?
2. **A plain mean of raw weights** of one run: `K0X` at 2,000, 3,000 and 4,000 steps averaged (`K0X-AVG`), beside
   the three raw checkpoints themselves on the same panel (`K0X2k`, `K0X3k`, `K0X4k`). If each raw checkpoint
   stops early and their mean stops late, averaging itself — any averaging of this constant-rate path, not the
   EMA's schedule — moves the weights off what the model computes at any single step.
**Rules.** (1) LINEAR if the mean trailing time at α = 0.5 lies within 0.25 s of the midpoint of raw and EMA and
the three points are monotone; THRESHOLD if two neighbouring points differ by more than 60 % of the whole raw-to-EMA
difference; else CURVED (reported with the points). (2) AVERAGING DAMAGES if the mean's trailing time exceeds the
LARGEST of the three raw checkpoints' by 0.5 s or more with a paired sign test p < 0.01 against each; DOES NOT if
it lies within 0.25 s of their range; else UNCLEAR. Cap counts beside every number; means also over the sentences
where no system stopped at the cap.
**Predictions.** (i) monotone and CURVED or LINEAR, not a threshold; (ii) AVERAGING DAMAGES (the three raw
checkpoints stop within 0.4 s of each other, at most 3 of 146 at the cap each; their mean stops at least 0.5 s later).
**What does not follow.** One run, one panel, one seed; a mean of three points 1,000 steps apart is far coarser
than the EMA's window; nothing here separates the encoder from the backbone (that is 14.2's three mixes).

### 14.2c Observation: G1's stop frame partly follows the seed (13 December; `reviews/20261213_release/STOP_FRAMES.md`)
MEASURED on VERIFIED generations: 32 % of G1-EMA's normally stopped generations of the parent-language panel end at
a frame shared by five or more sentences of the same seed (G0 13 %, Mixed23 5 %, same sentences); those carry a
median 1.7 s of trailing non-speech against 0.9 s; the shared frames differ between seeds. The count at the cap
alone did not see this. **Consequence for item 3 (stopping) and item 4 (gates): a stop gate reports three numbers
per seed — generations at the cap, trailing non-speech after a normal stop against real recordings, and the share
of generations at a seed-shared frame.** The threshold calibration (pre-registration owed) is read on all three.

### 14.2d RAW panels of the curve at 3,000 and 4,000 steps (PRE-REGISTERED 13 December; evaluation only; from the scientific review `reviews/20261213_tracks/`, question 4)
Section 14.1 found that the averaged weights change the reading at 2,000 steps, in opposite directions in the two
seeds. The curve of section 16 was read on EMA only. Whether that reversal persists at the operating regime decides
nothing alone but is the measurement missing for the fork / export rule. Generations: `K0X` (worker 2) and `K0Xb`
(worker 1), RAW weights, steps 3,000 and 4,000: zˤ panel, full q panel, parent languages (12 generations;
`spec_w1_n2r.json`, `spec_w2_n2r.json`). Reading: block 14.1's rules, per arm and panel, raw against the EMA
panels that exist — "EMA CHANGES THE READING" when the gated verdict differs or the paired p < 0.01; the Swahili
change against the anchor is also read on raw weights (the EMA-window check of 16.1's third reading). No promotion
or recipe decision follows from it.
Amended after the pre-queue review, before queueing: (1) ONE primary paired outcome per panel — zˤ panel: joint
(marked AND decoded z); q panel: joint; parent languages: generations at the cap summed over the languages (sign
test over sentences) — the other outcomes of the tables are reported and trigger nothing. (2) Summary over the
eight primary Kabyle cells (2 seeds × 2 steps × 2 panels): the number of gated-verdict flips, the number of
within-verdict shifts at p < 0.01, and whether the two seeds move in the SAME direction (at 2,000 steps they
moved in opposite directions). (3) Swahili: the change against the anchor on RAW weights (raw arm against the
anchor's RAW panel) beside the EMA value; "the EMA window is not the cause" if the two differ by at most 0.02 in
both seeds. Same evaluator pin, panels and worker as the EMA panels of each arm (the specifications reuse their
paths).
Prediction: at 3,000 and 4,000 steps raw and EMA agree on the gated verdict (both ACQUIRED) and Swahili's loss is
the same on raw weights within 0.02.

### 14.2e Block ST1: can a stop setting at inference shorten G1's trailing non-speech without cutting speech? (PRE-REGISTERED 13 December; CPU on existing files first; nothing of it is run)
**NOT TO BE RUN AS WRITTEN — the scientific review (`reviews/20261213_st1/`) found the calibration step circular and
the confirmation step unable to generalise (same seeds). Version 2 is owed with the changes listed in that
reconciliation; the text below is kept as the reviewed version 1.**
**What is known** (`reviews/20261213_release/STOP_FRAMES.md`, replay re-run with per-item accounting): on the
parent-language panel of the anchor's EMA weights every one of 178 normal stops is reproduced by the saved traces;
after a normal stop 1.59 s of non-speech remain on average (real recordings about 0.65 s); a lower threshold trades
caps for early stops (−2: 4 at the cap, 3 predicted early; −4: 0 and 13). The level-based end-of-speech estimate
that defines "early" is NOT calibrated: STIT's completion checks rejected about half of complete Kabyle examples in
an earlier test (`FINDINGS.md`).
**Step A — calibrate the end-of-speech estimate (CPU, real recordings).** On the real recordings of the panel's
sentences (the 94 references, speaker-disjoint from nothing: they are references, not model output) build controls
by editing audio only: INTACT; CUT (the last 0.2 / 0.4 / 0.8 s of speech removed); SILENT TAIL (0.5 / 1 / 2 s of
digital silence appended); NOISE TAIL (the recording's own background appended). Run `stit observe-audio` and the
project's trailing estimate on all. Calibration half / confirmation half by sentence, per language. The estimate is
USABLE for a language if on the confirmation half: the appended tail is recovered within 0.16 s (two frames) in at
least 90 % of the silent-tail items, and a cut of 0.4 s or more is flagged (premature end or active speech shorter
than the intact twin by ≥ 0.3 s) in at least 80 % of the items with at most 10 % of the intact items flagged.
A language that fails is UNSUPPORTED for step B (no early-stop count is quoted for it).
**Step B — offline threshold screen (CPU, existing traces; only for languages USABLE in A).** Thresholds −1.5,
−2, −2.5, −3 (only lowering is observable offline), per language and seed, with `eos_trace_summary.py` (complete
joins required; ambiguous items excluded and counted). A threshold is a CANDIDATE if, over the evaluated
languages (cs, en, it, sw) together and in each seed: generations at the cap do not increase; predicted early
stops are at most 1 of the language's 24 generations and at most 2 % overall; mean trailing non-speech after a
normal stop falls by at least 0.2 s. The five suspected incomplete generations are listed with what each threshold
does to them.
**Step C — confirmation by generation (GPU, about 10 minutes per setting; queued only if B yields a candidate, and
after a review).** The panel regenerated at the candidate threshold with the same seeds; pass = recognition error
per evaluated language not worse than the default by more than 0.02 (paired, sentences), no new STIT premature-end
flag on a language USABLE in A, caps not higher, trailing non-speech lower by at least 0.2 s. A patience rule
(stop after N consecutive frames above a lower threshold) is a second candidate of step C only: it cannot be
replayed offline in full (the default run ends at the first crossing).
**Decisions written now.** No candidate in B, or C fails → the default (−1) stays in every release and the
weakness is a training-side question (the stop head; section 14 item 3) — block E1 stays refused as written.
C passes → the setting is DOCUMENTED as an option in the next card with these numbers; the default of the
published `v0.2.0-preview.1` does not change (its files are staged and approved as they are).
**Limits**: energy-based estimates; four languages; 12 sentences per language; edited real audio is not model
audio (a model's truncation may not look like a clean cut). **Prediction**: step A passes for it, cs, en and is
borderline for sw; step B yields −1.5 or −2 as a candidate with a gain near the 0.2 s bar; no setting brings
the trailing non-speech under 1 s.

### 14.3 Block E1: does a learning-rate cool-down make the averaged weights stop like the raw ones? (PRE-REGISTERED 2026-12-13, before the formal readout of 14.1 and before any arm exists; NOT queued until reviewed)
**REFUSED AS WRITTEN by the independent review (`reviews/20261213_e1/NEON.md`, 13 December; nothing of it was
queued):** the cosine to a tenth lowers the learning-rate integral by about 45 % and cools both parameter groups,
so a late stop could not be told from under-training nor the encoder from the backbone; its predicted outcomes
(PARTLY, BETWEEN) had no branch in the decision; the thresholds are on a mean that a few generations at the cap
move by 0.2-0.3 s; and existing files had not been read first (the three mixes of 14.2, the stop-logit traces the
evaluator writes, interpolation and averaging of existing weights: 14.2b). The text below is kept as the record
of what was proposed. A redesign follows the readings of 14.2 / 14.2b: a cool-down that preserves the integral
(late, or a short continuation from `K0L` / `K0Lb`), an encoder-only decay if the mixes point at the encoder,
rules on the cap count and on untrimmed AND cap-free trailing time, a complete decision table.
**What is known when this is written** (STIT stop tables on the zˤ panel, 146 sentences, raw against EMA of one
checkpoint each; `reviews/20261213_ema/tables/stop_*`; descriptive, five arms of worker 2):
| arm | learning rate | trailing non-speech, raw → EMA (s) | at the cap, raw → EMA | active speech raw → EMA (s) |
|---|---|---|---|---|
| `K0L` (plain, 2,000) | constant | 1.10 → 2.69 (+1.58, p 3e-20) | 0 → 11 | 1.93 → 1.98 |
| `K0b` (plain, 1,000) | constant | 1.47 → 2.50 (+1.03, p 2e-18) | 3 → 9 | 2.06 → 1.98 |
| `AB6n` (detached twin, stage 2) | constant | 0.80 → 1.69 (+0.89, p 4e-29) | 0 → 4 | 1.98 → 1.92 |
| `B6d` (detached twin, stage 1) | constant | 1.10 → 2.07 (+0.97, p 5e-18) | 0 → 4 | 1.90 → 1.99 |
| `K0s` (cosine to 0.1, encoder rate 5e-5, anchors on conditioning and stop) | decaying | 2.80 → 2.33 (−0.47, p 0.013) | 10 → 5 | 2.01 → 2.02 |
| REAL recordings of the same sentences | — | 0.65 (leading 0.66; active 2.38) | — | — |

Four constant-rate arms: the EMA speaks the same amount and stops about a second later than the raw weights, and
further from real speech (0.65 s). In the one arm with a decaying rate the difference is gone — but its RAW
weights stop as late as the others' EMA, and that arm also anchored its stop logits to the parent's (which stops
late on Kabyle), so it cannot say whether the cool-down or the anchor did it.
**Question.** With the cool-down ALONE: do raw and EMA weights stop alike, and where — near the constant-rate raw
weights (about 1.1 s, close to real speech) or near their EMA (about 2.5 s)? And what does the cool-down cost in
acquisition? The answer chooses between two readings: (a) the EMA of a constant-rate run is a poor average (the
encoder, trained twenty times faster, moves too much inside the window) and a cool-down repairs it; (b) stopping
close to real speech is a property of the un-averaged constant-rate endpoint only, and every smoother set of
weights stops late — then the stop head needs its own treatment (section 14 item 3) and the cool-down is no fix.
**Arms** (plain; `K0L`'s recipe, rows, 2,000 steps, from the anchor's EMA; trainer revision 6, stage `R6P`; ONE
option added each): `K0Lc` (seed 20261209) and `K0Lcb` (seed 20261210): `--lr-min-ratio 0.1` (both rates follow a
cosine from full to a tenth over the run); `K0Le` (seed 20261209): `--lr-encoder 5e-5` (the encoder's rate a
quarter of the default, constant). Partners: `K0L`, `K0Lb` (raw and EMA readouts exist).
**Readouts**, raw AND EMA of the 2,000-step checkpoint: zˤ panel, full q panel, parent languages; the STIT stop
table on the zˤ panel (`experiments/nc1/stit_manifest.py`, `stit regress`, `stit_stop_summary.py`). About 4.7
GPU-hours as estimated.
**Rules.** (1) GAP: per arm, EMA against raw trailing time on the zˤ panel, paired by sentence — CLOSED if the
mean change is under 0.25 s in absolute value AND at the cap differs by at most 2; OPEN if the change is 0.5 s
or more with p < 0.01; else PARTLY. The cool-down "closes the gap" only if CLOSED in both seeds. (2) LEVEL, where
the gap is closed: NEAR RAW if both weights have mean trailing time ≤ 1.5 s and at most 3 of 146 at the cap;
LATE if both are ≥ 2.0 s; else BETWEEN. (3) COST, each arm against its same-seed partner, raw against raw and EMA
against EMA, paired on tokens (McNemar): joint zˤ and q judged q — a LOSS is p < 0.05 downwards; plain k judged
q ≤ 4 of 73 reported. (4) Parent languages: at the cap summed over 188, raw and EMA, beside the partners'.
**What each outcome means for section 14 item 2** (written now): CLOSED + NEAR RAW with no LOSS in both seeds →
the consolidated recipe uses the cool-down and reads, forks and exports EMA; CLOSED + LATE → reading (b): the
averaged or cooled weights stop late whatever the schedule, the cool-down is not adopted for stopping, and the
next step is the stop head (class-split loss, threshold calibration at inference on these checkpoints); OPEN →
the encoder's rate is not the lever, see `K0Le` and the mixes of 14.2; a LOSS with the gap closed → the cost is
stated and the choice goes to the owner. `K0Le` alone decides nothing (one seed): it says whether the encoder's
rate by itself moves the gap.
**Predictions.** (i) `K0Lc` and `K0Lcb`: gap CLOSED or PARTLY (change under 0.5 s); (ii) level BETWEEN or LATE —
the raw weights of the cooled arms stop later than `K0L`'s raw (≥ 1.5 s); (iii) no LOSS on joint zˤ, q judged q
lower by less than 0.05; (iv) `K0Le`: gap smaller than `K0L`'s (+1.58 s) by at least half.
**What does not follow.** One panel for stopping (the parent-language panel is 12 sentences a language); two
seeds for one arm, one for the other; the frame cap and an energy estimate of trailing time, not a listening
test; nothing about a consolidated run of thousands of steps or a continued parent EMA.

## 15. What the structured encoder is worth: a three-arm matched comparison (DESIGNED and recorded; NOT launched)
The track so far shows that supervised training with replay works — which the earlier tokenizer-based generations
already showed. Whether the structured phonetic encoder gives data efficiency, retention or an advantage on new
phonemes beyond ordinary fine-tuning of the foundation is NOT established (adversarial review, finding U-28).
**Arms** (same foundation weights, same parent data, same trainer revision, batch, prompts, seeds):
- **U** — the structured hybrid encoder (articulatory features, modifier lane, context blocks, language FiLM);
- **A** — an atomic segment encoder: one learned vector per segment, with the SAME context blocks and language
  conditioning (separates featural structure from segment granularity and from the conditioning);
- **T** — the legacy IPA Unigram tokenizer with its embedding table (the lineage of the earlier generations).
**Fairness conditions**: each arm trains its own parent on the same pool; a two-point learning-rate check of the
front end per arm before the comparison is locked (a sparse table and a dense projection do not want the same
rate); expansions from each arm's own parent with the plain objective, two seeds.
**Probes**: (i) a close language at low dose — French 1 h and 3 h from the LOCKED manifests of round 1, read at
250 / 500 / 1,000 steps (equal compute and equal passes); (ii) a distant language with new phonemes — Kabyle 3 h,
2,000 steps, the emphatics, q and their plain twins by the gated identity rule.
**Evaluation**: export (EMA) weights; phone error rate and calibrated identity; a word-error recogniser on every
parent language including the ones the phone recogniser cannot calibrate; speaker similarity; the stopping metric
set; latency and memory.
**Decision rule (to be fixed with numbers before the run)**: the structured encoder justifies itself in this track
only if it beats T (and A) in two seeds by a paired-bootstrap margin on at least one of — French error at 1 h,
identity of the new Kabyle contrasts at equal steps, steps or data needed to reach a fixed level, parent retention
and stopping — without regressing speaker similarity or latency. A tie is a result: the track then keeps the
simplest front end that serves the runtime.
**Before its budget is fixed**: recover from the records the actual data exposure and compute of the historical
parents (hours, steps, passes per language; `docs/GENEALOGY_AND_RELEASE_ROADMAP.md`, the campaign's run records) —
write NOT RECOVERABLE where they cannot be. **Not launched** until the trainer and evaluation contracts above are
stable (trainer revision 7 pinned, EMA semantics written, the stopping metrics calibrated): three parents trained on
a moving trainer would have to be trained again.
## 16. Block N2: the plain learning curve in two seeds and a fully plain sequential chain (PRE-REGISTERED 2026-12-13; version 2, after two independent reviews; nothing of it had run)
Version 1 of this section (commit `0ec0c07`: arms `AB0`, `K0X`, `K0W`, `T6L`) was reviewed before anything was
queued and NOT run: both reviewers refused it (`reviews/20261213_n2/`: a plain second stage from a twin-trained
parent does not test plain retention; `T6L` was neither equal exposure nor outside the revision-6 moratorium;
three rules needed more joint zˤ tokens than real speech reads; the readouts were on raw weights against section
14.1). This version replaces it.
**Arms** — all plain (`--twin-weight 0`), trainer of revision 6 as pinned (stage `R6P`), from the anchor's EMA
unless stated, every option that the partners recorded pinned in the specification
(`reviews/20261213_n2/specs/`): `--scope joint --max-donor-rows 3000 --max-replay-rows 3000
--flow-batch-multiplier 4 --parent-weights ema`, no `--replay-stratified`, learning rates, warm-up and EMA decay
at their defaults (constant rate: `--lr-min-ratio 1.0`), as `K0` / `K0L` recorded in their `config.json`.
| arm | worker | recipe | partner | question |
|---|---|---|---|---|
| `K0X` | 2 | `K0L`'s recipe and seed (20261209) to **4,000 steps**, saved at 2,000 / 3,000 / 4,000 | `K0` (1,000), `K0L` (2,000): same seed, same worker as `K0L` | does plain supervision keep improving on the same 3,000 rows — on q, sˤ and zˤ marking, which are far under real speech — or has it reached a plateau? |
| `K0Xb` | 1 | the same with seed 20261210 | `K0b` (1,000), `K0Lb` (2,000): same seed, same worker as `K0Lb` | the second seed of the curve: no statement about a plateau or a climb from one seed |
| `A0` | 2 | stage 1 of a plain chain: 2,000 steps on the rows WITHOUT q, ħ, ʕ (`--exclude-donor-segments q,ħ,ʕ`: 3,443 of 9,793 rows remain, 2,649 of them hold a pharyngealised consonant, 583 hold zˤ — string counts on the manifest; the cap keeps 3,000) | `K0L` (all segments, same steps); the anchor | does a plain stage acquire the pharyngealised consonants with q and ħ never seen? |
| `A0B0` | 2 | stage 2, **queued only if rule 4 admits it**: seed 20261209, 2,000 steps from the EMA of `A0`'s step-2,000 checkpoint, on the rows without the pharyngealised consonants (`--exclude-donor-segments ðˤ,tˤ,rˤ,zˤ,sˤ --allow-existing-language`), saved at 1,000 / 2,000 | `A0` (its own start) | plain sequential retention: is what `A0` acquired kept through a plain second stage that teaches q? |

Not in this block, with the reason: `K0W` (every admitted Kabyle row: the manifest has 9,793 rows and the cap
takes the first 3,000 in SHA-256 order of the file name — a pseudo-random subset, not a head; so the contrast is
real, 0.8 passes against 2.7) waits for the curve: it is run at the step count where repetition binds, if one
does. The twin-term arm at 2,000 steps and the plain arm with the twin arm's targeted draws (readout 31.4: M1,
M2) stay owed together — M1 alone cannot separate the loss from its extra draws, and M2 needs a trainer option
(revision 7). `AB0` (a plain second stage from the twin-trained `A`) is dropped.
**Weights and panels.** Readouts on **EMA** weights (section 14.1 (e); the partners' EMA readouts are made by the
diagnostic of 14.1: `K0-EMA`, `K0b-EMA`, `K0L-EMA`, `K0Lb-EMA`, `G1-EMA`), through the step of 14.1, evaluator
revision pinned. Final checkpoints (`K0X` / `K0Xb` at 4,000, `A0`, `A0B0` at 2,000): zˤ, sˤ, ħ, full q,
parent languages. Intermediate saves (3,000; `A0B0` at 1,000): zˤ, full q, parent languages. Step 2,000 of the
curve arms: a CPU comparison of the weights with `K0L` / `K0Lb` first (same recipe, seed and worker; the step
count enters neither the learning rate, which is constant, nor the EMA decay, nor the draws); bitwise equal → the
partner's panels ARE step 2,000 and nothing is generated; not equal → the largest absolute and relative
differences are reported and step 2,000 is generated on zˤ, sˤ, full q and parent languages (arms
`K0X2k-EMA`, `K0Xb2k-EMA`; the intermediate arms are `K0X3k-EMA`, `K0Xb3k-EMA`, the finals `K0X4k-EMA`,
`K0Xb4k-EMA`, `A0-EMA`, `A0B0-EMA`; step 3,000 has no sˤ panel and is reported for zˤ, q and stopping only). Raw generations are added only where 14.1
reports "EMA CHANGES THE READING" for the partner. Estimate: training 1.7 GPU-hours (`K0X`, `K0Xb` 0.66 each
by `K0L`'s measured time, `A0` 0.33), generation 4.5, `A0B0` with its panels 1.8: 8 of the 48 that remain.
**Metrics** (every one with real speech beside it; never joint zˤ alone, which `K0L` already reads at 108 of the
121 real speech reads): **q recall** on the full panel (434 tokens; real speech 0.965) and **J = q recall − plain k
judged q** (73 tokens; bounded, defined at zero false alarms — d' is reported, not used in a rule: one plain-k
token moves it by 0.3); **sˤ joint** (57; real 39); **zˤ marked** and **joint** (150; real 139, 121); plain twins
(k judged q ≤ 4 of 73; plain k decoded k and plain z, h beside real speech with intervals, as the amendment of
13.1); generations at the frame cap, summed over the parent languages (188) and per Kabyle panel; alignment
coverage and the tokens missing from one side of every paired test.
**Rules.** Every comparison between two readouts of the same panel is PAIRED on the same tokens
(`experiments/nc1/paired_weights.py`: discordant counts, exact McNemar); joint verdicts by the gated tool with
the plan `experiments/nc1/plan_n2.json` (coverage ≥ 0.9; plain z judged marked in at most 0.2084 of the SCORED
plain z, i.e. 5 of 24 when all are scored — the anchor's own level; plain z decoded z in at least 0.8333 of those
read, 20 of 24 — the bar of section 13.1) — a gated `TWIN_DAMAGED` or `INCONCLUSIVE` overrides any count below.
The tool's control row (an arm that trained Kabyle without the pharyngealised consonants) is `B` of cycle NC1,
from its existing RAW readout (joint 5 of 150): it validates the evaluator, it is not an arm of this block, and
the bands "≤ 23" below are 5 + 18 by the tool's own rule. For `A0B0` only the tool's `TWIN_DAMAGED` /
`INCONCLUSIVE` bind; its retention label is rule 5's.
1. **Curve, per metric, steps 2,000 → 4,000**: CLIMBING if BOTH seeds move up, each with p < 0.05, or pooled
   p < 0.01 with the same sign in both; FALLING the same downwards; otherwise NOT SHOWN. A plateau is never
   concluded from "not shown", and this block has no rule that states one. Step 3,000 is reported between them.
2. **Consequence for section 14 (when a contrast term may re-enter Track S)**: its first condition — "plain
   supervision fails or plateaus" — is MET for q only if q recall is not CLIMBING and stays under 0.80 at 4,000
   steps in both seeds; NOT MET if q is CLIMBING, or reaches 0.80 in both seeds; UNDECIDED otherwise. Either way nothing re-enters on this block alone (the
   other two conditions are untested).
3. **Stopping against steps**: parent-language generations at the cap at 2,000 / 3,000 / 4,000 per seed; "worse
   with steps" only if 4,000 exceeds 2,000 by more than 5 in both seeds; the paired sign test per sentence beside it.
4. **`A0`, and the admission of `A0B0`**: by the gated tool, joint zˤ ≥ 100 ACQUIRED, 24-99 PARTIAL, ≤ 23 NOT
   ACQUIRED. `A0B0` is queued only if `A0` reads joint zˤ ≥ 86 with the twin gates OK and coverage met (below
   that there is too little to retain: reported, the chain stops). Reported for `A0`: q recall and plain k (q
   was never seen: the level of an arm without q), plain h.
5. **`A0B0`, retention**: counted only if stage 2 happened — q recall ≥ 0.32 AND above `A0`'s on the paired
   tokens with p < 0.01 AND plain k judged q ≤ 4 of 73. Then, on the zˤ tokens paired with `A0`: **RETAINED** if
   the joint outcome shows no loss (p ≥ 0.05) and the count is within 13 of `A0`'s; **PARTLY FORGOTTEN** if the
   loss has p < 0.05; in between NOT SHOWN. The absolute bar (≥ 100) is reported beside it, not used. ħ has no
   supported evaluator: plain h is a twin reading only.
6. One seed for the chain: every statement about it is "one seed"; a second seed is queued only by a new entry here.
   **Entry of 13 December (commit time 08:36 UTC; before `A0` has finished training; nothing of the chain is read):** the
   second seed of stage 1, `A0b` — `A0`'s recipe with seed 20261210, worker 1 — is queued with the same panels on
   EMA AND on raw weights (the raw side because the first look at 14.1 shows the two weight sets stopping
   differently; the rules above are read on EMA, raw beside it). Rule 4 is applied to each seed by itself; a
   second stage for `A0b` is admitted by the same rule. Reason for adding it now: the independent review of the
   withdrawn block E1 ranked it the best training use of the time that block would have taken, and stage 1 does
   not depend on the open question of the fork weights (it forks from the anchor, like every arm so far).
**Predictions** (bands disjoint from their alternatives): (i) q recall CLIMBING, by at least 0.05 in each seed;
(ii) sˤ joint up by at least 3 in each seed but not CLIMBING by rule 1 (57 tokens); (iii) zˤ joint NOT SHOWN,
within 13 of the 2,000-step value in each seed; (iv) plain k judged q ≤ 4 of 73 at 4,000 in both seeds;
(v) stopping NOT worse with steps by rule 3; (vi) the 2,000-step weights are NOT bitwise equal to `K0L` /
`K0Lb` (GPU kernels are not deterministic) but the panels of step 2,000 are within the paired noise of the
partner's (no McNemar p < 0.05); (vii) `A0`: joint zˤ 86-118, admitted; q recall under 0.15; (viii) `A0B0`:
stage 2 happens (q recall ≥ 0.40) and zˤ is PARTLY FORGOTTEN by rule 5 (a loss with p < 0.05).
**What does not follow.** No recipe decision and no promotion; no "exposure explains the gap" (M1 and M2 are not
run); nothing about more rows (`K0W`), about a consolidated run, or about revision 6; a plateau on 3,000 rows is
not a plateau of plain supervision; "RETAINED" in one seed with 150 tokens is not rehearsal-free continual
learning; no stopping claim beyond the frame cap on these panels; the EMA window grows with the
step (about 220 steps at 2,000, 450 at 4,000: the decay depends on the step only), so a curve read on EMA
weights mixes exposure with the length of the average — a raw readout at 4,000 is added if the curve moves.
**Stopping rule of the block:** a failed gate, launcher refusal or budget refusal stops that arm only; nothing is
re-queued with changed options without a new entry in this section.

### 16.1 Block N2 — first reading (13 December, 12:30 UTC; EMA weights; zˤ panel only; the rest of the block is still being scored)
Generations and trainings behind these numbers are VERIFIED entries of the execution audit on both workers (run at
12:28 UTC). Table `n2_zx_20261213T120141Z.json` on worker 1; gated verdicts by `verdicts.py` with the plan, the
control row `B` taken from its existing raw readout of cycle NC1 as the block prescribes (joint 5 of 150, twin
22 of 24 kept: evaluator SUPPORTED). All arms: 150 of 150 targets and 24 of 24 twins scored.
| arm (EMA) | steps | zˤ joint of 150 | plain z judged marked / kept (of 24) | gated verdict |
|---|---|---|---|---|
| `K0X` (seed 1) | 3,000 / 4,000 | 116 / 110 | 0 / 24 · 0 / 24 | ACQUIRED, twin OK (both) |
| `K0Xb` (seed 2) | 3,000 / 4,000 | 121 / 117 | 0 / 24 · 1 / 24 | ACQUIRED, twin OK (both) |
| `A0` (stage 1 of the chain; q, ħ, ʕ never seen) | 2,000 | 113 | 2 / 24 | ACQUIRED, twin OK |
| for reference: `K0L` / `K0Lb` (EMA, 14.1) | 2,000 | 86 / 101 | — | — |
| real recordings | — | 121 | 1 / 24 | — |
**What this shows (PRELIMINARY until the block's own rules are applied to the full tables):** at 3,000 and 4,000
steps both seeds pass the bar of 100 on the EMA weights with intact twins — the first two-seed pass of plain
supervision on this contrast, at the level of real speech (121). Rule 1 (the curve 2,000 → 4,000, paired) is NOT
applied yet: the 2,000-step EMA panels of `K0X` exist on worker 2 and those of `K0Xb` were queued at 12:17 UTC;
"plateau" is not stated (3,000 is above 4,000 in both seeds by 4-6 tokens: reported, no rule reads it).
OWED: q (rule 2), stopping against steps (rule 3), sˤ, parent languages, the paired tests.
**Rule 4 applied: `A0B0` is ADMITTED** (`A0`: gated ACQUIRED, joint 113 ≥ 86, twin OK, coverage met). Queued on
worker 2 at 12:29 UTC as `SA-n2-A0B0-*` (specification `reviews/20261213_n2/specs/spec_w2_n2_a0b0.json`, written
from the block's table: `A0`'s EMA at step 2,000 — checkpoint hash equal to its training's index — 2,000 steps,
`--exclude-donor-segments ðˤ,tˤ,rˤ,zˤ,sˤ --allow-existing-language`, saved at 1,000 and 2,000; EMA panels as the
block lists them). **Second seed (13:48 UTC):** `A0b` — chain `n2b.DONE`, entries VERIFIED, gated verdict ACQUIRED
(joint 110 of 150, plain z 1 of 24 marked and 23 kept, coverage full; verdict computed from an export of `main`,
whose plan holds the arm, with the control row merged as above). Rule 4 admits its second stage: `A0bB0`, the
specification of `A0B0` with `A0b`'s step-2,000 EMA as parent and `A0b`'s seed (20261210; the block's table gave
the seed of the first chain only: stated), queued on worker 1 (`spec_w1_n2_a0bb0.json`).

**Second reading (12:43 UTC; the chain ended `n2.DONE`: every entry passed, every table exists; EMA weights; counts
from the tables, the block's PAIRED rules 1-3 still need the 2,000-step panels — chain `upb-n2k-readout`).**
| measure (EMA) | `K0X` 3,000 / 4,000 | `K0Xb` 3,000 / 4,000 | reference |
|---|---|---|---|
| q marked AND decoded q (of 434; 433 scored) | 81 / **120** | 93 / **121** | real 261, parent 0; 2,000 steps (`K0L` / `K0Lb`, EMA, 14.1): 61 / 55 |
| q judged marked | 290 / 327 | 290 / 330 | real 426 |
| plain k judged q / decoded k (of 73) | 2, 1 / 43, 45 | 0, 0 / 44, 46 | real 0 / 47 |
| sˤ joint at 4,000 (of 57) | 37 | 39 | **real 39**; parent 8 |
| parent languages at the cap (of 188) | 16 / 12 | 12 / 10 | anchor EMA 10; `K0L` / `K0Lb` EMA at 2,000: 20 / 9 |
| Swahili phone error | 0.293 / **0.340** | 0.306 / **0.331** | anchor EMA 0.261 (floor 0.298) |
| Czech, English, Italian phone error at 4,000 | 0.252, 0.209, 0.190 | 0.220, 0.214, 0.193 | anchor 0.211, 0.206, 0.173 |
What the counts show (PRELIMINARY, unpaired): q keeps rising from 3,000 to 4,000 steps in both seeds (about +30 to
+40 tokens) and is still under half of real speech; sˤ reaches the level of real recordings at 4,000; stopping on
the parent languages is not worse at 4,000 than the anchor's on these weights. **A retention cost appears with
steps: Swahili's error rises by 0.07-0.08 over the anchor at 4,000 steps in BOTH seeds (above the 0.05 margin used
elsewhere), about 0.03-0.045 at 3,000; Czech +0.04 in one seed.** The replay pool is fixed at 3,000 rows while
the steps double: a longer run re-reads the same replay. For a consolidated generation this argues for 3,000
rather than 4,000 steps OR a larger replay share — to be decided on the paired tables and on the French curve, not
on this reading. The paired parent-language table against the anchor (`paired_recognition.py`) is OWED.

**Third reading (paired parent languages and the replay pool; table `n2_paired_pv_*` on worker 1, sentences as
units, EMA against the anchor's EMA; scientific review `reviews/20261213_tracks/`).**
| Swahili, change of the per-sentence error against the anchor [95 % interval] | 2,000 steps | 3,000 | 4,000 |
|---|---|---|---|
| seed 1 (`K0L` / `K0X`) | +0.030 [−0.025, 0.085] | +0.031 [−0.000, 0.062] | **+0.086 [0.034, 0.137]** |
| seed 2 (`K0Lb` / `K0Xb`) | +0.018 [−0.015, 0.050] | +0.046 [0.015, 0.077] | **+0.083 [0.022, 0.145]** |
| stage 1 of the chain (`A0`, no q / ħ / ʕ rows) | +0.048 [−0.024, 0.121] | — | — |
Other calibrated languages at 4,000: Czech +0.033 [0.006, 0.061] in seed 1 and +0.006 in seed 2; Italian +0.014 and
+0.020 [0.009, 0.031]; English −0.002 and −0.000. All calibrated languages together: +0.028 [0.012, 0.045] and
+0.028 [0.011, 0.047] at 4,000; +0.009 and +0.019 at 3,000. **MEASURED: at 4,000 steps Swahili is worse than the
anchor in both seeds, by more than the 0.05 margin, with intervals that exclude zero; at 3,000 the point estimates
are under the margin and one interval excludes zero.** 3,000 steps is the only read point that passes zˤ in both
seeds and keeps every calibrated language under the margin — a PROVISIONAL ceiling for this recipe, not a step
count for a joint run (the reviewer's wording, adopted).
**The replay pool** (recorded in every training configuration): 2,997 rows, NOT stratified — sw 623, cs 602, en 523,
it 425, hi 376, yo 303, xh 145. Swahili has the LARGEST share of the pool and degrades most: "too little Swahili
replay" is REJECTED as the cause. What remains (ranked by the review): the same replay re-read as the steps double
(16,000 draws over 2,997 rows at 4,000 steps); interference from Kabyle (both languages have Common Voice rows);
the recogniser. The French curve is the free discriminating check: if Swahili also loses 0.06-0.08 at 4,000 steps
under a FRENCH donor, the cause is donor-independent (steps over a fixed pool); if not, it is Kabyle-specific.

### 16.2 Block N2, amendment: a third seed of the curve (PRE-REGISTERED 13 December, after the first reading 16.1 of the zˤ panel on EMA and before q, stopping, sˤ and the paired rules are read; nothing of it exists)
**Why.** 16.1 is the first two-seed pass of plain supervision on the emphatic (both seeds ACQUIRED at 3,000 and
4,000 steps on EMA), and the 2,000-step reading changed with the weights and split by seed (86 / 101, section
14.1). The step count of a consolidated generation will rest on this curve; two seeds of one parent are thin for
that, and a third seed costs one training.
**Arm**: `K0Xc` — `K0Xb`'s specification with seed 20261211 and nothing else changed (worker 1; 4,000 steps, saved
at 2,000 / 3,000 / 4,000; EMA panels as the block lists them, the 2,000-step panels included);
`reviews/20261213_night/specs/spec_w1_n2c.json`, 13 entries, about 1.6 h by today's measured times.
**Reading (fixed now; the block's rules 1-3 are unchanged and are first stated on the two registered seeds).**
(a) The two-seed reading of the block stands as registered. (b) Three-seed statement, same gates and thresholds by
the gated tool: "ACQUIRED at step t in all three seeds" or the count of seeds that are, per step; rule 1's
CLIMBING / FALLING for three seeds needs all three with the same sign and each p < 0.05, or pooled p < 0.01 with
the same sign in all three; otherwise NOT SHOWN. (c) A VERIFIED run that fails a twin or coverage gate is stated
with its gate; it is never dropped. (d) It was added after seeing 16.1: it is a replication of a favourable
first reading, and is labelled so wherever it is quoted.
(e) Amended after the pre-queue review (`reviews/20261213_night/RECONCILIATION.md`, second part), before queueing:
`K0Xc` is ALSO stated on its own, as the out-of-sample check of the prediction below (it passes or fails it) —
the two earlier seeds were seen before it was specified. Three-seed rule 1: the block's step pair 2,000 → 4,000
only, each seed's paired test as registered, pooled = one McNemar on the tokens of the three seeds together, and
a strictly non-zero change of the same sign in all three; a seed that fails coverage makes the three-seed rule 1
NOT READABLE (the two-seed reading stands). Rules 2 (q) and 3 (stopping) for three seeds: the block's conditions
required in all three seeds, else UNDECIDED / not "worse with steps". **3,000 against 4,000 stays descriptive: no
rule reads it, and "peaks at 3,000" is not concluded from this block.** Everything here is three seeds of ONE
parent (W2-HYBRID), EMA weights.
**Prediction**: `K0Xc` is ACQUIRED with intact twins at 3,000 and 4,000 steps (joint 105-125) and is under 100 or
split at 2,000.

## 17. Block F2: the French learning curve at three hours, 4,000 steps, two seeds (PRE-REGISTERED 2026-12-13, before any of its entries is queued; no French readout at more than 1,000 steps exists)
**Why this, now.** A consolidated generation (G2) trains Kabyle and French in ONE run. Kabyle needs steps: plain
supervision marks the emphatics far better at 2,000 than at 1,000 (`K0L` against `K0`). French, with ONE hour, was
acquired at 500 steps and was WORSE at 1,000 in all four one-hour arms (`FINDINGS.md`). Nothing says what French
does at 2,000-4,000 steps, nor whether three hours behave like one. The step count of G2 cannot be chosen without
it. This block is the French counterpart of block N2 (section 16), with the same structure.
**Arms** (no new code; `FR3`'s recipe exactly — anchor W2-HYBRID EMA, `--scope joint --max-donor-rows 100000
--max-replay-rows 3000 --flow-batch-multiplier 4 --twin-weight 0 --parent-weights ema`, stage `R6P`, donor `R3`
= 722 rows, 2.92 h, 72 readers, licence receipt recorded — with `--steps 4000 --save-every
500,1000,2000,3000,4000`): `FX3` (seed 20261209: the seed of `FR3`, so its first 1,000 steps repeat `FR3`) and
`FX3b` (seed 20261210). 4,000 steps draw 16,000 French rows: about 22 passes over the three hours (one hour at
1,000 steps: 17 passes — the same order of exposure per row is reached near step 3,000).
**Generations** (pinned evaluator; RAW weights primary, as in the French round): the French panel (100 held-out
sentences × seeds 11 and 29) at 500, 1,000, 2,000 and 4,000 steps; on EMA at 2,000 and 4,000; the parent-language
panel at 2,000 and 4,000 (raw) and at 4,000 (EMA). Step 3,000 is kept for a later reading and is not generated
now. Specification `reviews/20261213_night/specs/spec_w1_f2.json` (20 entries, 5.3 GPU-hours as estimated;
generations have taken a third to a half of their estimates today).
**Measurements**: French phone error rate against the recogniser's real-speech floor on the same 100 recordings
(0.178; calibrated: rule 1 of section 11 holds); differences between steps PAIRED by sentence and seed (STIT
paired interval); per calibrated parent language (cs, en, it, sw) the error against the anchor's; the three stop
numbers of section 14.2c per panel and seed (generations at the cap, trailing non-speech after a normal stop,
share at a seed-shared frame). Every generation enters a table only if its entry is VERIFIED by the execution
audit.
**Rules** (amended after the pre-queue review, `reviews/20261213_night/`, BEFORE anything was queued; the two
training seeds must agree for a verdict, otherwise rule 4's row 5 applies):
0. **Definitions.** PER(t) of an arm = French phone error over the 200 generations of step t (100 sentences ×
   evaluation seeds 11 and 29). Intervals: 95 %, paired bootstrap over the **100 sentences** (the two evaluation
   seeds averaged per sentence). SUSTAINED(t): PER(t) ≤ floor + 0.05. DEGRADES: PER(4,000) − min(PER(500),
   PER(1,000), PER(2,000)) ≥ 0.03 with an interval excluding zero. Step 3,000 is saved, not generated; a later
   generation of it is exploratory.
1. **`FX3` against `FR3` at 500 and 1,000 steps: descriptive only.** Same seed and recipe, but `FR3` was a
   1,000-step run and a save inside a longer run is not a matched run; the difference is reported and changes no
   threshold.
2. **French guard on stopping**: a step with more than 20 of 200 French generations at the frame cap is not
   admissible whatever its error (`FR3` at 1,000 steps: 8; the replay-only control: 1).
3. **RETAINED(t)**, on RAW weights against the anchor's EMA panel of 13 December (the run starts from those
   weights, so this is the change from step 0): no calibrated parent language (cs, en, it, sw) worse by more than
   0.05 in error, and per calibrated language at most 2 more generations at the cap than the anchor's EMA (cs 0,
   en 1, it 0, sw 0 of 24). The anchor's raw counts, the uncalibrated languages and the three stop numbers of
   14.2c are reported beside it and decide nothing.
4. **What it decides for G2** (the first row that holds; ADMISSIBLE(t) = SUSTAINED(t) and RETAINED(t) and rule 2
   at t):
   | row | condition | consequence |
   |---|---|---|
   | 1 | not SUSTAINED(2,000) | the languages need different exposure: the next block designs a schedule (French rows capped per step or added late), not a longer joint run |
   | 2 | SUSTAINED(2,000) but not ADMISSIBLE(2,000) | retention or stopping fails at 2,000: a 2,000-step consolidated run is NOT admissible on this recipe; replay and stop are revisited first |
   | 3 | ADMISSIBLE(2,000), and at 4,000 not ADMISSIBLE or DEGRADES | a consolidated run is admissible at 2,000 steps, not beyond |
   | 4 | ADMISSIBLE at 2,000 and at 4,000, no DEGRADES | admissible up to 4,000 steps on these counts |
   | 5 | the two training seeds fall in different rows | the row with the SMALLER admissible step count is taken, and the split is stated; no third seed is queued automatically |
**Execution record, 13 December** (design unchanged). (1) The first dispatch (`SA-f2-*`, 11:58 UTC) failed at once:
the specification wrote `$HOME` in the donor variables and the queue tool expanded it in arguments only; the
donor guard refused the literal path, nothing was produced (independent review, finding 02; fixed with tests).
(2) Re-rendered on the worker with absolute paths as `SA-f2r1-*`; `FX3` trains on worker 1 since 12:08 UTC.
(3) The second seed `FX3b` was moved to worker 2 (`SA-f2w2-*`, specification `spec_w2_f2b.json`; its worker-1
entries are SKIPPED with the reason recorded in the queue): same recipe and data — manifests, receipt and anchor
hash-equal on both workers, every audio path present — so the two seeds end about two hours sooner. The two
seeds therefore ran on different workers (same machine model and software): stated as a limit of the block.
**What it is not**: one language, one data draw, two seeds, one recogniser; no listening; French trained ALONE
with replay — the joint run with Kabyle can differ: here every step draws French rows and the schedule is 4,000 steps long, so the block measures French under MORE exposure than a consolidated run would give it (an upper bound of the stress, not a simulation of G2). It promotes nothing and no French checkpoint becomes a
release candidate (`docs/RELEASE_PROCESS.md`).
**Predictions, before any file exists**: (i) `FX3` reproduces `FR3` within 0.03; (ii) with three hours the error
at 1,000 is NOT worse than at 500 by 0.03 (the one-hour arms were), and French is SUSTAINED at 2,000; (iii) at
4,000 French degrades slightly (0.01-0.04) and stays within 0.05 of the floor; (iv) parents are retained on
error at both steps, and stopping on raw weights is worse at 4,000 than at 2,000; (v) the share of generations at
a seed-shared frame does not fall below the anchor's 0.32.

### 17.1 Reading additions to block F2 (13 December, from the scientific review `reviews/20261213_tracks/`; written before any F2 table exists; the runs are unchanged)
- **Step 3,000 is generated** (French panel and parent languages, raw, both seeds: `spec_w1_f2c.json`,
  `spec_w2_f2c.json`): the Kabyle curve's only admissible point is 3,000 steps and the five-row table reads 2,000
  and 4,000. It is reported between them with the same definitions (SUSTAINED, RETAINED, the French guard); the
  table's rows are not changed — a statement about 3,000 is an ADDITION labelled as such.
- **Swahili under a French donor** is read at 2,000, 3,000 and 4,000 steps against the anchor, paired by sentence,
  beside the Kabyle curve's values (+0.03 / +0.03-0.05 / +0.08): the donor-independence check of section 16.1.
- The degradation rule's minimum over earlier steps is recomputed inside each bootstrap draw (owed in the tool;
  until then DEGRADES is reported with each pairwise comparison and labelled approximate).
- What the table can NOT give for a joint Kabyle + French run: the share of each donor per step, and whether the
  admissible step counts of two single-donor curves combine. A joint run needs its own smoke that both languages
  enter the updates (multi-language donor admission is not implemented: section 14 and the independent review).

## 18. Block R1: does a larger replay pool remove the retention cost of a longer run? (PRE-REGISTERED 13 December from the scientific review `reviews/20261213_tracks/NEON.md`, question 3; before any of its entries exists)
**Why.** Section 16.1: 4,000 steps buy q (about +30 to +40 tokens over 3,000) and cost Swahili (+0.08). The pool
of 2,997 replay rows is read about 5.3 times in 4,000 steps. The parsimonious test comes first: MORE rows, drawn by
the same untargeted sampler. A targeted pool (better-chosen rows at the same size) is a second block that is
written only if this one fails — it needs a selection rule frozen from an audit that does not exist yet.
**Arms** (worker 1, Track S): `RM1` (seed 20261209) and `RM2` (seed 20261210) — `K0X` / `K0Xb`'s specification
exactly, with `--max-replay-rows 100000` (the whole pool: 11,412 rows, read about 1.4 times in 4,000 steps; shares
cs 17.4 %, en 15.9 %, hi 13.3 %, it 17.5 %, sw 17.5 %, xh 3.0 %, yo 15.2 % against the capped pool's 20.1, 17.5,
12.5, 14.2, 20.8, 4.8, 10.1) and nothing else changed; saved at 3,000 and 4,000. Baseline, no new training:
`K0X` / `K0Xb` at 3,000 and 4,000 (same seeds, same worker for seed 2).
**Generations (EMA, pinned evaluator)**: at 4,000 — parent languages, zˤ, full q, sˤ; at 3,000 — parent languages
and zˤ. `reviews/20261213_night/specs/spec_w1_r1.json`.
**PASS of an arm at 4,000 steps, required in BOTH seeds** (the review's rule): (a) Swahili: change against the
anchor ≤ +0.05 AND a paired improvement over the same seed's `K0X` / `K0Xb` at 4,000 of at least 0.025 with a 95 %
interval excluding zero (sentences as units); (b) Czech, English, Italian each ≤ +0.05 against the anchor and at
most 2 more generations at the cap per calibrated language than the anchor's EMA; (c) zˤ ACQUIRED with intact
twins by the gated tool, and q (marked and decoded) not below the same seed's 4,000-step baseline by a paired test
at p < 0.05, plain k judged q ≤ 4 of 73.
**Decision** (written now): PASS → a consolidated run may use the whole replay pool and 4,000 steps on these
counts, and the targeted-replay block is NOT written. FAIL on (a) with (b) and (c) met → pool size is not the
cause: the targeted block is designed next (per-language floor, speaker coverage, the phones that carry the
Swahili errors — from a confusion audit first). FAIL on (c) → more replay costs acquisition at equal steps:
stay at 3,000 steps with the capped pool. Seeds split → the smaller claim, stated.
**Limits**: one donor language, one parent, two seeds, EMA, one recogniser, 12 Swahili sentences × 2 evaluation
seeds; the two arms change the pool's SIZE and its language SHARES together (shares listed above): a pass does not
say which of the two did it.
**Prediction**: Swahili's loss at 4,000 falls to +0.02-0.05 (PASS on (a) in at least one seed, borderline in the
other); zˤ stays ACQUIRED; q is not lower.

## 19. Block ST2: do trimmed training targets repair the stop? (PRE-REGISTERED 13 December, before any of its entries exists; from `PLAN.md` 6.1)
> **STATUS: REFUSED AS WRITTEN by the scientific review, 13 December — NOT QUEUED, no entry exists.** Reasons and the
> successor design (forensics first, then a from-scratch test whose null refutes): `PLAN.md` 6.9 and
> `reviews/20261213_direction/`. The text below is kept as written.
**Why.** The anchor and every arm were trained on targets whose trailing non-speech was not trimmed (measured on a
sample: mean 0.3-1.2 s per language, up to 8 s; `PLAN.md` 6.1), although the earlier model line's playbook names
exactly this as the cause of long tails and gives the remedy. The trim exists in the trainer's caching
(`UPB_TRIM_SILENCE="lead_s,trail_s"`: energy-based, applied in memory to every TARGET — donor and replay — never to
a prompt) and was simply not set.
**Arms** (worker 1; no new code): `KT1` (seed 20261209) and `KT2` (seed 20261210) = the recipe of `K0L` / `K0Lb`
exactly (2,000 steps, joint scope, 3,000 donor and 3,000 replay rows, plain objective, parent G1's EMA, stage
`R6P`) with the environment `UPB_TRIM_SILENCE=0.10,0.15` (the playbook's values). Partners, no new training: `K0L`
(seed 20261209, worker 2) and `K0Lb` (seed 20261210, worker 1), untrimmed. **Proof that the trim was active**
(the configuration does not record the variable): the recorded `donor_seconds` of `KT1` / `KT2` must be lower than
the partners' 10,985 s by at least 1,500 s (Kabyle rows carry about 1.2 s of edges each); if not, the arm is NOT
a trimmed arm and the block is void.
**Generations** (pinned evaluator): parent languages and the zˤ panel, on EMA and on RAW weights (the partners have
both). `reviews/20261213_night/specs/spec_w1_st2.json`; about 1 GPU-hour.
**Measures**: on the parent-language panel, per seed and weights — generations at the cap; trailing non-speech
after a normal stop (STIT), paired by item with the partner; the share of generations at a seed-shared frame; the
same per language for Yoruba; phone error per calibrated language against the partner; on the zˤ panel — joint
count against the partner (paired) and generations at the cap.
**Rules.** STOP REPAIRED (both seeds, EMA weights; raw reported beside): mean trailing non-speech after a normal
stop lower than the partner's by at least 0.3 s with a 95 % interval over sentences excluding zero, AND
generations at the cap not higher than the partner's by more than 2, AND the seed-shared-frame share not higher.
NO EFFECT: the trailing difference's interval contains zero in both seeds. Otherwise MIXED, stated. COST: zˤ
joint lower than the partner with a paired p < 0.05, or a calibrated parent language worse by more than 0.05 —
reported with the verdict, it does not change it.
**What each outcome means (written now).** STOP REPAIRED → the data contract is restored for every later training
(the variable is set in the environment of the launcher and RECORDED in the configuration: an engineering item);
a replay-only trimmed continuation of G1 is designed as a stop repair for the next preview; the threshold
calibration (ST1) is dropped unless the repair is partial. NO EFFECT → 2,000 trimmed steps do not undo what 8,000
untrimmed steps taught: this does NOT refute the hypothesis for a model trained trimmed from the start; the test
then moves into the union retrain of `PLAN.md` 6.4 (trimmed against untrimmed), and ST1 version 2 stays.
**Limits**: two seeds, one donor language, a short continuation of a model trained untrimmed; the trim is
energy-based (quiet final consonants may be cut by 0.15 s of margin: the phone error of the calibrated languages
and the zˤ joint count are the guards); 12 sentences per language.
**Prediction**: STOP REPAIRED in both seeds (trailing lower by 0.4-0.9 s); Yoruba at the cap falls from 7 to at
most 3; acquisition unchanged.

### 19.1 Verification of the block's premises (13 December, after the refusal; for whoever writes its successor)
- **Latent cache**: VERIFIED none. `upbn/acquire3.py` builds `cache = partial(cache_audio_rows, …)` and calls it on
  donor, donor development, replay and replay development rows at every start; `trim_edges` runs inside it on the
  TARGET only. Consequences: nothing to invalidate; BUT development losses of a trimmed and an untrimmed arm are
  computed on different targets and must not be compared; and the variable is recorded nowhere — the successor
  must write it into the configuration and log trimmed seconds per role and per edge before any arm is trusted.
- **Final phones**: MEASURED (540 sampled targets, `PLAN.md` 6.10): the cut precedes STIT's speech end by more
  than 0.05 s in 18 % of clips. NOT MEASURED: which final phones are lost (the sample script's phone-class split
  is invalid — its manner names did not match the table). Owed before any trimmed training: a forced-alignment
  check of the last phone on 50 donor + 50 replay clips, voiceless stops and fricatives first, and margins chosen
  so that fewer than 2 % of clips are cut before the aligned end.
- **Comparability of the controls**: the partners named (`K0L` on worker 2, `K0Lb` on worker 1) differ from the
  trimmed arms in worker as well as in trimming for one seed, and each pair shares a seed but the seeds' stop
  counts differ by 20 against 9 — a same-seed, same-worker untrimmed partner is required (retrain it; 25 minutes).
- **Constant learning rate** (VERIFIED in every configuration, `lr_min_ratio` 1.0) is a second untested recipe
  variable that acts on stopping; the successor crosses it with the trim (`PLAN.md` 6.9, step 2).

## 20. Probe ZS1: what does the anchor do with languages it never saw? (PRE-REGISTERED 13 December, before any of its entries exists; owner's request; generation only, no training)
**Genealogy, as verified.** VERIFIED: the three parents (`W2-HYBRID` = G1, `W2-HYBRID-P2`, `W2-FLAT`) start from the
English foundation (`docs/MODEL_REGISTRY.md`, "Foundation") and were trained for 8,000 steps on one manifest of seven
languages (cs en hi it sw xh yo; configuration `train_manifest`, `parent: None`); none of the 464 rows of the probe
is in that manifest (file names). NOT VERIFIED: what the foundation's own training data contained beyond English
(its publisher describes it as English) — a language that the foundation heard would look like transfer here.
VERIFIED: generation passes the language to the model, and an unknown language becomes the NULL language
(`--unknown-language null`): the sixteen unseen languages are all generated under the same null condition.
**Panel** (worker 1: `~/upb-runtime/exp/zs1/panel.jsonl`, built by a text-only inventory, `inventory.json` beside
it): the 464 development rows of the 23-language clean pool, each reference phone labelled against the anchor's
training inventory (151 segment types, 4,003 within-word bigrams, 48 of 87 feature values active): **S** = segment
type seen in training; **C** = unseen type, every feature value it carries seen on other segments (a NEW
COMBINATION: ɨ, y, ø, β, ɯ, kʼ, nasal vowels); **F** = carries a feature value never active in training (a NEW
FEATURE VALUE: palatalised consonants, ɫ, ç, implosives, labialised sibilants). Three natural groups: seven
TRAINED languages (control: all S); UNSEEN languages made of seen phones (zu, lg 100 % S; ha, es, rw ≥ 97 %):
pure cross-language transfer; unseen languages with C phones (am 16 %, pt, fr, ko, pl, nl, de, et, tr) and with F
phones (ru 16 %, sn, pl).
**Entries** (`reviews/20261213_night/specs/spec_w1_zs1.json`; EMA weights, one seed, each row's own prompt, pinned
evaluator; about 0.9 GPU-hours): `ZS1H-EMA` (G1), `ZS1H2-EMA` (second hybrid parent), `ZS1F-EMA` (flat parent).
**Measures** (the implementing agent builds them as a STIT capability: alignment of recognised to reference
phones, one outcome per reference token): phone error per language for the GENERATED audio and for the row's REAL
audio (the floor, same recogniser); per token class (S / C / F) and per segment type, generated and real; within
class S, tokens in a bigram unseen in training against the others.
**Readability.** A language is read only if the recogniser passes its real-speech floor there (the existing
rule); a segment type of class C or F is read only with at least 20 tokens and at least 50 % correct on REAL speech,
otherwise UNSUPPORTED for that type — never a model failure.
**Readings (written before any audio exists).**
- *T, cross-language transfer*: gap = error(generated) − error(real), per language. Over the readable unseen
  languages of the all-S group against the readable trained languages: GOOD if the median gap is within 0.05 of the
  trained median, PARTIAL within 0.15, POOR beyond. A generated error BELOW the real one is reported as a sign that
  the floor is not a floor (clean synthetic speech against noisy recordings), not as success.
- *Sequence novelty*: within class S, error on tokens of unseen bigrams minus error on seen ones, per language
  (reported; no threshold).
- *C, new combinations — the architecture's claim on real languages*: per readable type and pooled, error of the
  hybrid parents against the flat parent on the SAME tokens (paired, sentences as clusters). SUPPORTED if both
  hybrid parents are lower than the flat by at least 0.10 with a 95 % interval excluding zero; NO ADVANTAGE if both
  intervals lie within ±0.05; otherwise UNDECIDED. Negative control: the same difference on class S must lie within
  ±0.05, or the parents are not comparable and the C reading is void.
- *F, new feature values*: descriptive (what the recogniser hears instead); no claim.
**Status of any result**: EXPLORATORY (one seed, at most 24 sentences per language, automatic transcriptions, one
recogniser, own-voice prompts, null language). It decides which confirmatory experiment is worth its cost: a
SUPPORTED C reading motivates the true core-lane held-out cell (`PLAN.md` 6.9, step 4); NO ADVANTAGE on C removes
the product argument for the hybrid encoder on unseen sounds and leaves only the modifier-transfer result.
**Predictions**: T PARTIAL overall, GOOD for the Bantu pair (zu, lg); sequence novelty costs little; C: hybrid
better than flat on vowels (ɨ, y, ø), no difference on β; F: both fail towards the plain base.

### 20.1 Amendment to ZS1's rules (13 December, after the scientific review and BEFORE any of its audio exists; `reviews/20261213_architecture/`, Part B)
1. Class C is split from the encoder's code, not by judgement: **C-mod** (the hybrid encoder writes the type through
   a modifier on a seen base: nasal vowels, ejectives) and **C-core** (only core feature values: y, ø, ɨ, ɯ, β).
   The composition reading SUPPORTED is taken on C-core only, macro-averaged over readable types, with at least two
   types supporting individually; C-mod is reported apart as modifier transfer.
2. Before any table: record from the code what each parent's encoder does with a symbol it never trained (the flat
   parent's fallback to a base, an unknown row, or a split into characters) — it decides what "flat" means here.
   Outcomes per token are four-way: exact type / nearest seen type / other substitution / deletion, with no
   diacritic stripping or symbol merging in the alignment. SUPPORTED also needs an absolute floor: the hybrid's
   exact-type rate at least 0.25 (or 0.30 × the real-speech rate), and above its rate of emitting that type where
   the nearest seen type was asked.
3. The negative control is taken on class S tokens of the UNSEEN languages only (same null language), and the
   headline number is the difference of differences (C minus same-language S, hybrid minus flat). Any SUPPORTED is
   PROVISIONAL: one flat parent.
4. A type is readable with at least 20 tokens in at least 5 different words and 5 sentences, and real-speech
   precision AND recall of at least 0.50. Types that occur in English are flagged and left out of the headline
   C-core count (the foundation heard them). Caps per parent are reported, with a second reading without capped
   items.
5. Reading T is unchanged; note beside it that an own-voice prompt carries the language.

## 21. Block JT1: is the Swahili loss an artefact of SEQUENTIAL acquisition? (DESIGN of 13 December — not pre-registered until its launcher exists and the design is reviewed; nothing queued)
> **STATUS: REDESIGN required by the scientific review (13 December) — do NOT pre-register as written.** Reasons: the
> chain's trainer draws four flow samples per step, the anchor's one, so the joint arms below have half the chain's
> compute and `JT-0` a quarter of the continuation's; the DRIFT rule is inverted (drift would show in ALL arms);
> capped replay and the trainer itself differ between the two sides; the 12-sentence panel cannot resolve 0.03
> from 0.05. **First arm instead: `C-0`** — a continuation of G1 in the CHAIN's trainer with the chain's 2,997-row
> replay pool, four flow draws, 4,000 steps and NO Kabyle rows (about 1.5 GPU-hours with panels), after measure M3
> and block R1's reading (`PLAN.md` 10.2, rows 5-6). Corrected rules for any later joint arm: matched flow draws,
> panel version 2, DRIFT = `JT-0` loses ≥ 0.05 AND the joint arms differ from `JT-0` by less than 0.03,
> INTERFERENCE needs Kabyle acquired (zˤ joint ≥ 100) and is read as joint minus `JT-0`. The text below is kept.
**Question.** `K0X` / `K0Xb` (G1 + 4,000 steps on 3,000 Kabyle and 3,000 replay rows) acquire Kabyle and lose 0.08
of Swahili phone accuracy. Three explanations predict different things when Kabyle is learned JOINTLY: (i)
forgetting from sequential training — no loss in a joint run; (ii) interference (shared symbols with other
realisations, or two Common Voice corpora) — the same loss in a joint run; (iii) drift from 4,000 further steps at
a constant learning rate — the loss also WITHOUT Kabyle.
**Arms** (all: the anchor's own trainer, recipe `old_drop`, encoder `hybrid_v3`, batch 8, the same seed as G1, from
the foundation, untrimmed — the anchor's contract, so that only the question varies):
| arm | data | steps (saves) | answers |
|---|---|---|---|
| `JT-U` | the anchor's 11,412 rows + the 2,999 Kabyle donor rows of `K0Xb` (its recorded selection), uniform over rows | 12,000 (8,000; 10,000; 12,000) | joint at the sequential chain's total of 8,000 + 4,000 steps |
| `JT-M` | the same, Kabyle rows repeated so that Kabyle's share of exposures equals the chain's (chain: half of each batch of 4,000 steps × 8 × 4 flow draws; compute the share from both configurations and record it) | 12,000 | joint at matched Kabyle exposure |
| `JT-0` | the anchor's rows only: G1 RESUMED from step 8,000 to 12,000 (valid because the learning rate is constant) | +4,000 | drift without Kabyle |
Sequential side, existing: `K0Xb`, `K0Xc` at 4,000 (EMA). Compute: steps are matched; per-step cost differs (the
continuation draws four flow samples per step): report wall-clock GPU time and exposures for every arm beside the
steps, and read at the joint arm's 8,000 / 10,000 / 12,000 so that a compute-matched point exists whichever
measure is taken. About 6 GPU-hours with panels (two 12,000-step runs at about 100 steps per minute, one of 4,000).
**Readout** (EMA and raw; panel version 2 if it exists, else the current panels, stated): Swahili and the other
calibrated parent languages, paired by sentence against G1-EMA; the Kabyle panels (zˤ joint, q, sˤ); caps.
**Decision rules (to be frozen at pre-registration).** Swahili loss = paired difference to G1-EMA.
- SEQUENTIAL ARTEFACT: both joint arms lose less than 0.03 with intervals excluding the chain's 0.08, `JT-0` loses
  less than 0.03, and zˤ joint is at least 100 of 150 → generations are retrains (`PLAN.md` A5).
- INTERFERENCE: the joint arms lose 0.05 or more and `JT-0` does not → the cause is in the data or the symbols:
  Swahili confusions by "phone shared with Kabyle", corpus audit; replay engineering cannot fix it.
- DRIFT: `JT-0` alone loses 0.05 or more → the loss is not about Kabyle at all: learning-rate decay first.
- Anything else: MIXED, with the three numbers. One seed: every outcome is EXPLORATORY and the winner is repeated
  on a second seed before a method is changed.
**Implementing agent, before pre-registration**: find the anchor's launcher (the run directory's recorded sources
and `experiments/r9/v3/`), prove it by reproducing G1's first 250 steps bit for bit against the saved
`checkpoint_000250.pt`; build the two manifests with receipts; confirm that resume of the anchor run is supported
by its trainer revision; isolate every arm's directory; then a scientific review of this section.

## 22. Block B1-REPLAY-TITRATION: the cheapest acquisition point, and what replay composition does to stability (PRE-REGISTERED 2026-12-15, coordinator takeover; design by Neon High co-investigator, `reviews/20261215_research/NEON_T1_DESIGN_20261215.md` + reconciliation)

**Question.** French acquisition is already complete at 500 steps (PER 0.104 vs parent 0.351, real floor 0.178),
unchanged at 2k, and significantly degraded at 4k in both seeds, in RAW and EMA (Gate-0, §22.1). What is the
minimum-cost acquisition point (100/250/500 steps), and does replay *composition* (not donor share: both arms
run the trainer default `--donor-share 0.5`, so French exposure per step is identical by construction) change
the stability/retention outcome at equal exposure? B1 is a mechanism block, not a search for a per-language
recipe: its checkpoints are the substrate for cumulative acquisition (B2) and for the universal-backbone
programme (language profiles for in-hull capabilities; backbone training only for missing ones).

### 22.1 Gate-0 evidence this block is conditioned on (2026-12-15, exploratory/provisional)

- RAW French: FX3 0.100/0.106/0.188 and FX3b 0.107/0.122/0.162 at 500/2k/4k (caps 0–1); RAW ≈ EMA at 500,
  RAW worse by 4k (FX3 paired Δ +0.039, sign p≈1.7e-5) → overexposure lives in the weights; EMA averaging is
  not the root cause. Receipts: `R0_PARENT_RETENTION_20261215.md` + worker paired files.
- Parent-panel retention (panel_test8, seed 29, 12 units/language): FX3-500 calibrated Δ −0.0094
  CI [−0.0226, +0.0030] (intact); FX3-4k calibrated Δ +0.0207 CI [+0.0066, +0.0340] (outside the +0.015 gate
  bound below). K0L-2k retention PER intact but caps 20 vs parent 10. Small panel: intervals are wide and
  EOS counts noisy; nothing here promotes a checkpoint.
- STIT CPU forensics: generations run *faster* than real speech (10.2–10.9 vs 8.27 phones/active-s), RMS level
  drifts up with exposure (−27.1 → −23.4 dBFS, 500→4k, both seeds), parent trail 1.09 s improves to
  0.58–0.82 s in continuations. Hypothesis only.
- Adaptation rule from the Neon design, evaluated on Gate-0: switch Arm B to a cosine-LR variant **only if**
  FX3-4k preserved all parents within +0.015 AND both RAW+EMA collapsed on French. Gate-0 fails the first
  clause (calibrated Δ +0.0207), so Arm B stays identical-LR replay composition. Recorded; not re-decided later.

### 22.2 Arms (one variable: replay pool composition)

Parent for every arm: W2-HYBRID EMA step 8,000 (`0eedf70c…`), trainer revision 6 via `run.sh train`
(`UPB_GATE_STAGE=R6P`), `--scope joint --twin-weight 0 --parent-weights ema --flow-batch-multiplier 4`.
Donor (both arms, identical): MLS-French manifest `fr_dose/R3.jsonl` (722 rows, SHA-256 `c9a10496…`,
licence CC BY 4.0 recorded in its worker receipt; dev `89beaaf0…`). No new donor data enters B1.

- **CTRL-PLAIN:** exact historical FX3 recipe — `--max-donor-rows 100000 --max-replay-rows 3000`
  (replay subset by filename-hash order, natural language proportions), donor-share default 0.5.
- **BAL-UNIFORM:** identical except `--max-replay-rows 2436 --replay-stratified` (quota 348/language:
  uniform 1/7 replay pool over cs/en/hi/it/sw/xh/yo from the same replay manifest), donor-share default 0.5.

Seeds 11 and 23 (stage-gated, §22.3). Runs to 4,000 steps with `--save-every 100,250,500,1000,2000,4000
--no-initial-save`. A 6-step `run.sh smoke` per arm (seed 11) precedes any training entry; smoke output files
are read before launch (exit 0 is not a pass).

### 22.3 Adaptive stages and decision points (budget discipline)

Charged estimates use entry `UPB_STAGE_ESTIMATE_H` (train 1.3 h per 4k run at the historical rate; generation
0.3 h FR panel, 0.15 h parent panel). The block stops spending as soon as its hypothesis is decided; unused
budget is not carried into bigger runs.

- **Stage 1 (seed 11 pair):** train CTRL-11 (dgx) and BAL-11 (dgx2) to 4k in parallel. While training, no
  further training is queued. After each run completes, evaluate in this order: FR EMA at 100/250/500/1k/**4k**
  (FR EMA 2k only if 1k intact and 4k degraded, to bracket onset), FR RAW at 500/4k, parent-panel EMA at
  500/4k, plus the direct paired **BAL − CTRL** contrasts (FR EMA 4k, FR RAW 4k, parent-panel 4k).
  **Decision D1** (both arms' Stage-1 readouts + Gate-0):
  - Acquisition-cost finding stands if 100 or 250 steps already reach the §22.4 acquisition gate zone
    (paired Δ vs W2 ≤ −0.18 with CI excluding −0.15, duration ratio in [0.80, 1.25]) — then the *minimum-cost*
    question is answered at that step and Stage 2 trains only to confirm stability/retention at that point,
    not to chase 4k.
  - Replay effect exists if BAL and CTRL separate at equal steps (= equal French exposure, donor-share 0.5):
    BAL non-degrading 500→4k (CI upper Δ ≤ +0.010, EOS within gates) while CTRL degrades → Stage 2 proceeds
    with BAL as the recipe carried into B2; CTRL seed 23 is **skipped** (hypothesis decided, budget saved).
  - If both arms degrade identically **by 4k (or earlier)**, replay composition is falsified as the stabiliser:
    skip seed 23, go to B2-B (schedule/EOS) design instead of spending Stage 2.
  - **Split outcome (pre-registered):** if both arms degrade similarly on French at 4k but BAL significantly
    outperforms CTRL on parent retention at 4k (direct paired contrast), conclude uniform replay protects
    retention while French 4k needs early stopping / B2-B; adopt BAL replay composition for B2 with the
    Stage-1 operating point t\*, and do not claim the 4k French problem solved.
- **Stage 2 (conditional):** seed 23 pair, launched only if D1 leaves the replay question open (arms not
  separated and not both collapsed). Hard sub-ceiling for B1: 30 GPU-h charged. Realistic Stage-1 spend:
  2 trains (2×1.3) + 18 eval generations (FR 12×0.3 + parent 4×0.15 ≈ 4.8) + smokes ≈ 7.5–8.5 GPU-h;
  worst case with Stage 2 ≈ 15–17 GPU-h. Evaluation order may skip 1k/2k FR EMA when 500 and 4k already
  decide the bracket (saves ~0.6 GPU-h).

### 22.4 Evaluation contract and gates (fail closed; every contrast recall + twin false alarm)

Panels: frozen French n=100 (seed 11, cfg 2) for the titration curve; panel_test8 parent panel (seed 29) for
retention; codec round-trip + `stit.identity.calibrate` cells required per language/contrast — a cell that
fails calibration is INCONCLUSIVE and excluded from pass arithmetic (never a model pass/fail). French Rule-2
cells: at least two speaker-disjoint calibrated contrasts (front-rounded/unrounded and nasal/oral), target
recall and twin FA with coverage and missing=attempted bounds.

- **Acquisition at operating point t\*:** paired ΔPER (candidate − W2) point ≤ −0.18 and CI upper < −0.15;
  effective-speech duration (ratio of means, `stit.speech_bounds`) vs W2 in [0.85, 1.15] and ≥ 0.70 vs real
  (the W2 anchor itself sits at 0.767 vs real, so a [0.80, 1.25] vs-real gate would falsely reject every
  historical arm — amended on Neon review before launch); French contrast recall ≥ 0.70 (or ≥ +0.40 over W2)
  AND twin FA ≤ 0.05 (CI upper ≤ 0.10); alignment coverage ≥ 0.95.
- **Retention (panel_test8, 12 units/language — gates sized to that power):** calibrated macro-aggregate
  paired ΔPER CI upper ≤ +0.015 and point ≤ +0.008 vs W2; per language: point ≤ +0.025 and CI lower ≤ +0.010,
  with any CI lower > 0 flagged as significant degradation. (A per-language CI-upper ≤ +0.015 gate at n=12
  units is undecidable — amended before launch, not weakened after results.)
- **EOS/tail:** French panel cap rate ≤ 3% and paired increase vs W2 ≤ +1 item/100; parent panel gated on
  paired cap delta vs W2 (≤ +2 items), not an absolute rate (W2 itself caps 10/188 there); SILENT TAIL /
  premature-end increase ≤ +2 pp on the French panel; no significant `ctc_tail` insertion increase vs W2 or
  vs t=500.
- **Stability:** ΔPER(4k − 500) point ≤ +0.005 AND CI upper ≤ +0.015 on RAW and EMA without EOS regression,
  at equal steps (equal exposure by construction, `--donor-share 0.5` passed explicitly in both arms and
  logged from the arm configs); plus the direct paired BAL − CTRL contrasts of §22.3.

### 22.5 Status and prohibitions

B1 checkpoints are **NON-PROMOTABLE** diagnostics until the French/Kabyle upstream dataset receipts are closed
to the `AGENTS.md` dataset contract (worker receipts exist for the FR donor; repo-level receipt + KB donor
receipt are pending CPU closure tasks). No checkpoint from B1 becomes a release or a B2 parent by virtue of
passing a gate alone: B2 (SEQ-FR-KAB or SCHEDULE-EOS-FIX, ≤30 GPU-h) triggers only on the §22.3/D1 reading,
was designed by Neon High, and needs its own gate check at that point. Replay-by-contrast/trait/context
variants are *successors* to B1's composition control, not B1 arms. Nothing of this section authorises
publication; HF releases remain owner-GO.

### 22.6 Amendment record (2026-12-15, before any B1 training; Neon PASS-WITH-FIXES)

Neon High reviewed this section (`NEON_B1_PREREG_20261215.md` when returned; verdict PASS-WITH-FIXES for
Stage-1 after smokes). Four gate/eval defects were fixed above *before* launch (mandatory FR EMA 4k eval,
W2-anchored duration gate, decidable panel_test8 retention/EOS gates, direct BAL−CTRL contrasts + split
outcome + realistic Stage-1 budget 7.5–8.5 GPU-h). Arms, parent, donor and LR are unchanged; CTRL keeps the
historical `--max-replay-rows 3000` verbatim as the replication control (the 3000-vs-2436 pool-size difference
is the documented price of that clone, not a hidden confound), and both arms now pass `--donor-share 0.5`
explicitly (smoke configs already recorded 0.5 by default). Donor-share *titration* (0.10–0.25 vs 0.50) is
explicitly **not** tested by B1 and stays on the table for B2-B.

0-GPU-h preflights, all recorded at takeover: replay manifest `r9pool7s/train.jsonl` SHA-256 `44005561…`
identical on both workers (11,412 rows); CTRL-3000 composition by language cs602/en523/hi376/it428/sw623/
xh145/yo303 (trainer-filtered 2997 rows) vs BAL-2436 exactly 348/language — the manipulation is real; FR
donor (722 rows, 72 speakers) vs eval panel (100 rows, 16 speakers): **speaker, filename and text overlap
all 0**; smoke-vs-FX3 config diff contains only smoke-intended values (steps/warmup/seed/caps/save/eval),
with batch 8, flow multiplier 4, EMA decay 0.999, donor_share 0.5, LR backbone 1e-5 / encoder 2e-4 identical;
worker `upbn/encoder.py` SHA-256 `e01aa348…` on both workers (the `e58f996` generation pin for B1
checkpoints, matching the FX family); `--save-every` comma lists are proven by the historical FX3
checkpoints at exactly 500/1000/2000/3000/4000, and RAW+EMA keys verified in FX3-500. Both 6-step smokes
PASS with outputs read (checkpoint-000006 produced, parent hash `0eedf70c…`, cleanup COMPLETE). Stage-1
training (CTRL-11 on dgx, BAL-11 on dgx2) launches only after this amendment is committed.

## 23. Block CFG-EOS: why guidance holds the stop gate (PRE-REGISTERED 2026-12-15; inference-only, parallel to B1; design by Neon High, `reviews/20261215_research/NEON_CFG_INVESTIGATION_20261215.md`)

**Phenomenon.** FX3-500 EMA, French n=100, seed 11: cfg=2.0 → PER 0.104, caps 1/100; cfg=1.0 → PER 0.168,
caps 54/100. Decomposition (`CFG1_VS_CFG2_DECOMP_20261215.md`): penalty is intrinsic (completed-both
del 198 vs 102, sub 424 vs 282), truncation tail-del 82 vs 1 is a minority component, capped audio is long
but phone-poor, guided EOS crosses (+0.91) where cond-only capped traces sit at −6.14. Stage-0 STIT bounds:
cfg=1 generations are slower and quieter than real (7.37 phones/active-s, −32.7 dBFS, trail bimodal),
speaker-clustered caps. Implementation facts: at cfg=1 the evaluator drops the unconditional row entirely;
`out_eos` is affine in z, so `eos_guided = eos_uncond + cfg·(eos_cond − eos_uncond)` at fixed history;
`out_norm` precedes CFG (guided-z norm inflation candidate); text/voice dropout are independent in
`objective3.py` (voice-only unconditional row is in-distribution).

**Hypotheses (ranked, falsifiable).** H-Direct: contrastive EOS boost at cfg=2 masks weak cond-only EOS
calibration (Δeos<0 mid-utterance protects pauses, >0 at end triggers stop) plus M-A narrow-peak/absorbing
post-end attractor. H-Indirect: unguided flow conditioning drifts the autoregressive trajectory (duration
stretch, deletions) so clean end states are never reached. H-SharedAxis: French 4k degradation is the
opposite pole — exposure grows ‖z_cond−z_uncond‖, fixed cfg=2 over-extrapolates (insertions +47–62%, RMS
+3.7 dB). B1 continues unaffected; this block authorises no training and no serving-threshold change.

**Stage 1 — tomography + 2×2 factorial (≤0.25 GPU-h, after the diagnostic script passes its pure tests).**
New diagnostic script (separate from the pinned evaluator, which is never edited) logging per frame:
`eos_cond`, `eos_uncond`, `eos_guided`, Δeos, ‖z_cond‖/‖z_uncond‖/‖z_guided‖/‖z_cond−z_uncond‖, cos,
‖x_lat‖ and step velocity; +8 shadow frames past any crossing; R=2 forced for logging with a 2-item
R=1-vs-R=2 parity check at cfg=1 (bf16 tolerance, identical caps/PER) before any mechanism claim.
Items: 28 stratified from the frozen panel by the Stage-0 rules (8 clean post-end caps, 8 high-deletion
caps, 6 stretched completions, 5 controls, 1 high-insertion cap; named examples in the Neon review).
Passes per item: TF (teacher-forced real Mimi latents), C22, C11 (R=2 logged), C21 (`cfg_flow=2,cfg_eos=1`),
C12 (`cfg_flow=1,cfg_eos=2`), all seed 11; plus TF+C22 on 10 items at FX3-2k/4k for ‖Δz‖ drift.
Decision matrix as in the Neon review §3 (direct vs indirect vs hybrid M-A/M-B patterns).

**Stage 2 — targeted margin arms (≤0.45 GPU-h, gated on Stage 1).** Full panel (n=100, seed 11), at most
five arms: coupled cfg 1.35 and 1.60; the best Stage-1 decoupled arm (`cfg_flow≈1.5, cfg_eos=2`), z-rescale
(φ=0.5, EOS input unchanged), or text-only unconditional row (feasibility verified above); `FX3-4k @ cfg=1.5`
as the shared-axis falsifier; cfg=1/temp=0.05 only if Stage 1 implicates flow noise. Candidate acceptance
(exploratory, non-promoting): caps ≤2/100, zero added premature truncations (tail_del +≤1 item), paired
ΔPER CI upper ≤+0.015 vs cfg=2 with duration/RMS closer to real. Stop rule: no arm passing → stop; escalate
to training-side calibration/distillation design, do not tune further by sweep.

**Stage 3 (only on a Stage-2 pass, ≤0.25 GPU-h):** multi-seed {11,29,47} robustness of the winning arm +
one cross-language panel + honest efficiency benchmark (`RTF_ref` = wall / real-reference duration,
quality-gated comparisons, B=1 and batched regimes; any cfg≠1 keeps R=2 — no per-step saving claimed).
Total block ceiling 0.95 GPU-h. Every cell that fails recogniser/codec calibration is INCONCLUSIVE
(Xhosa clicks are acoustically inspected, never PER-judged).

## 24. Block B2 (CONDITIONAL — designed 2026-12-15, NOT launched; executes only on the §22.3 D1 reading)

Trigger recap (Neon T1 design, §22.3): **B2-A SEQ-FR-KAB** iff B1 finds a stable operating point (recipe\*,
t\*) passing French acquisition + parent retention + EOS gates; **B2-B SCHEDULE-EOS-FIX** iff both B1 arms
degrade by 4k at equal exposure while preserving parents. Split outcome (both French-degrade, BAL protects
retention) goes to B2-A with BAL replay and t\* as the operating point, without claiming 4k solved. If D1 is
inconclusive on retention power grounds, B2 does not launch until the retention panel is enlarged (CPU/GPU
generation-only, panel_test8 at more rows/language — a Stage-2.5 eval prep, not new training).

**B2-A design (cumulative acquisition, the UPB100-shaped test).** Parent: the winning B1 checkpoint at t\*
(both seeds if Stage-2 ran, else seed 11), EMA basis for the fork as in all continuations so far, recorded
exact SHA. Donor: Kabyle `kab_train.jsonl` (Common Voice 17 Kabyle, CC0 recorded in the K0L worker receipt;
tarball hash gap carried as labelled limitation, pool NON-PROMOTABLE until closed), `--max-donor-rows 3000`
as K0L. Replay: G1 pool **plus French** — implementation ticket before launch: (i) build a merged replay
manifest (r9pool7s 11,412 rows + FR donor R3 722 rows tagged `fr`) with its own receipt/hash on both workers,
(ii) add a `UPB_REPLAY_MANIFEST` override to `standalone/run_train.sh` (default unchanged), deployed
symmetrically and smoke-verified; replay languages then `en,it,hi,xh,yo,sw,cs,fr`, `--replay-stratified`
with quota by the §22 BAL rule over 8 languages. Steps 2,000, checkpoints 250/500/1000/2000, RAW+EMA evals;
extend to 4k only if 2k still improves q with zero French/parent/EOS regression. Gates: Kabyle q recall
≥0.55 with k-FA ≤0.05 (CI ≤0.10), coverage ≥0.95 (zˤ only if its cell calibrates); French retention paired
ΔPER CI upper ≤+0.015 vs FR(t\*) and contrast recall drop ≤0.05; G1 retention and EOS as §22.4. Budget
≤30 GPU-h hard sub-ceiling including evals; expected ~10–14.

**B2-B design (only on its trigger).** BAL recipe with cosine LR decay to 0.1× (warmup unchanged), 2 seeds,
checkpoints 100/250/500/1k/2k, identical gates; donor-share titration (0.25 vs 0.5) is the pre-registered
alternative arm if D1 shows exposure-count rather than schedule as the binding variable — pick exactly one
at B2 preregistration time from the D1 numbers, recorded there before any run.

**Tamil (separate conditional track, not B2).** B11/TAE2 stay diagnostics (LoRA/head-refit artefacts, no
full-backbone parent). A Tamil cumulative cell enters only after: (a) B11 short-item failure stratification
by speaker × length is reproduced from generation artifacts (locate-first task, STATE next-actions), and
(b) a full-backbone Tamil donor pool receipt exists. Until then Tamil informs EOS/short-utterance science
only. No section of §24 authorises a run by itself: each branch needs its trigger reading, a committed
entry (this section completed with the D1 numbers), smokes read, and — for training — the standing
Neon-validation requirement.

### 24.1 B2-B completion (2026-12-15, after B1 D1; the schedule arm)

**D1 trigger reading (recorded numbers).** B1 Stage-1 (seed 11, both arms):
French degradation 500→4k in both arms (corpus +0.034 CTRL / +0.044 BAL;
BAL−CTRL paired +0.0050 ns @500, +0.0205 ns @4k); parent-panel retention
@4k FAIL in both arms (macro CTRL +0.0204 [+0.003,+0.037], BAL +0.0339
[+0.015,+0.053]); calibrated caps @500 FAIL in both (Δ+9 CTRL, Δ+6 BAL vs
W2). Replay composition is therefore falsified as the stabiliser and the
split-outcome cell is not met (BAL retention is worse, not better, at 4k).
Seed-23 is skipped per §22.3. The surviving common-cause candidate for
*both* French degradation and retention/cap erosion is the constant-LR
schedule itself (lr_min_ratio=1.0, zero weight decay, 22 epochs over the
722-row donor pool at 4k) — hence B2-B, not B2-A, executes next. Donor-share
titration (0.25) is the named fallback if the schedule arm also degrades
identically; it is not run in parallel.

**Arm (single variable vs CTRL-11).** `B2B-SCHED-11`: byte-identical to
CTRL-11 (same parent, donor R3 722 rows, replay subset 3000, donor-share
0.5 explicit, seed 11, batch/flow-multiplier, 4,000 steps, saves
100/250/500/1k/2k/4k) except `--lr-min-ratio 0.1` (trainer cosine decay
after warmup 100, `upbn/train.py:165`). Paired control = existing CTRL-11
checkpoints, so the comparison is rescue-vs-identical-baseline at equal
seed and exposure. One seed first (adaptive; Neon-validated 2026-12-15,
PASS-WITH-FIXES — fixes applied here before launch). **D2 is a three-way
rule** (panel_test8 macro CIs straddle the +0.015 bound at n=60 even for a
clean rescue, so the direct paired contrast carries the decision):
- *Implicated → seed-23 confirmation:* FR 4k−500 passes on RAW+EMA (point
  ≤+0.005, CI-upper ≤+0.015) AND direct paired B2B−CTRL @4k improves FR
  (CI-upper <0) AND PV4000 macro point ≤+0.008 without FAIL (vs-W2
  INCONCLUSIVE acceptable only with direct paired B2B−CTRL PV4000 point
  ≤−0.010 and CI-upper <0; optionally a second panel_test8 seed first) AND
  @4k caps pass. Seed-23 then confirms **within-arm gates** (no CTRL-23
  exists — stated explicitly, no paired claim).
- *Falsified at this dose → stop B2-B:* FR 4k−500 degrades (CI-lower >0 or
  point ≥+0.020 on RAW or EMA) with B2B−CTRL @4k CI crossing 0, OR PV4000
  retention macro still FAILs (CI-lower >0, point >+0.015). Next variable
  is donor-share/EOS under a new preregistration, not a silent extension.
- *Partial:* conditional CTRL-11@2k evaluation (FR EMA + PV EMA, 0.45 GPU-h,
  checkpoint already on disk) separates LR-integral shrinkage (B2B@4k
  integrated LR 2,196 ≈ CTRL@2k 1,951 peak-step units) from terminal
  annealing (B2B@4k ≫ CTRL@2k), and brackets onset if 1k is intact but 4k
  degraded. D2 gates on **@4k caps**; PV500 caps are logged as trajectory
  only (at 500 steps B2B LR is 99.2% of CTRL — it cannot fix PV500 caps).
Budget: smoke 0.05 + train 1.3 + evals (FR EMA 500/4k + FR RAW 500/4k +
PV EMA 500/4k = 1.50 charged; FR EMA 1k only if bracketing is needed)
≈ 3.1 GPU-h for seed 11; hard ceiling for B2-B: **8.0 GPU-h** (seed-11
sub-cap 4.0), covering the conditional seed-23 confirmation + CTRL@2k
evaluation. Gates: §22.4 as amended, evaluated with
`retention_curves.py` against W2 (FR) and W2-PV parents, plus the direct
paired B2B−CTRL contrast at 4k (the decision statistic). Status:
NON-PROMOTABLE diagnostics (FR donor receipt closed on workers, KB/TA
receipts still open; B2-B trains on FR donor only). Launch requires:
this section committed (done), 6-step smoke read **with the decay branch
actually exercised** (`run.sh smoke` appends `--warmup 2`, so lr_min_ratio
bites within the 6 steps; verified directly on a 6-step run_train.sh probe
by inspecting `optimizer.param_groups` — backbone lr ≈1e-6, encoder ≈2e-5
at step 6 — while the 4,000-step entry keeps warmup 100), the exact
CTRL-11 RAW@4k and PV4000 cap baselines recorded from Stage-1 receipts,
and Neon validation of this completion (PASS-WITH-FIXES 2026-12-15, fixes
applied in this amendment). No other B2 branch runs in parallel.

## 25. Block B3-DONORSHARE: donor dose as the remaining exposure variable (DESIGN 2026-12-15, HELD — not launched; requires Neon validation of this section first)

**Why this variable, why now.** B1 falsified replay composition; B2-B falsified
cosine decay to 0.1 at 4,000 steps (§24.1, D2 readout
`reviews/20261215_research/B2B_D2_READOUT_20261215.md`). Split-loss on both B1
arms shows the surviving mechanism in loss space: at 500 steps
`RETENTION_PRESERVED_ACQUISITION`, at 4,000 `DONOR_MEMORISATION` (train flow
≈0.29→0.19 down, dev flow ≈0.29→0.34 up) with parent teacher-forced loss
improving — i.e. the 722-row donor pool is memorised (≈22 donor passes at
batch 8 / share 0.5 / 4,000 steps) while free-running retention degrades.
Donor dose is the last untested exposure variable in the §24.1 named fallback.

**Arm (single variable vs CTRL-11).** `B3-DONOR25-11`: byte-identical to
CTRL-11 except `--donor-share 0.25`. Invariants (Neon F1/F6, verified against
the CTRL-11 train config on dgx): parent W2-HYBRID EMA `0eedf70c…`, encoder
`e01aa348…`, donor R3 722 rows (`c9a10496…`), replay subset 3000
**unstratified** (filename-hash order, 2,997 rows, `44005561…` — CTRL-11 never
used `--replay-stratified`; only BAL-11 did), `--scope joint --twin-weight 0
--parent-weights ema --flow-batch-multiplier 4 --max-donor-rows 100000
--max-replay-rows 3000`, seed 11, batch 8, constant LR (backbone 1e-5 /
encoder 2e-4, warmup 100, EMA 0.999), 4,000 steps, saves
100/250/500/1k/2k/4k. At share 0.25 the sampler draws exactly 2 donor + 6
replay rows/step (`n_donor = round(8×0.25)`, `upbn/acquire3.py`), and the
flow loss is a flat mean over masked frames of all batch rows
(`vec.mean()`, `upbn/objective3.py`), so donor gradient weight falls to its
frame share (~25%) — recorded here per Neon F6. Honest scope (Neon Q1): B3@4k
tests **3:1 replay:donor at 11.1 donor passes** against equal steps
(CTRL@4k, 22.2 passes) and equal donor draws (CTRL@2k, 11.1 passes, 1:1);
it does not test rescue of 22 passes. One seed first (adaptive, as B1/B2-B).

**Stage 0 (unconditional, before/alongside B3-11; Neon F2).** CTRL-11@2k —
already on disk, 8,000 donor draws = B3@4k's dose — evaluated on FR EMA,
FR RAW, PV EMA + split-loss (EMA). This fixes the 11.1-pass baseline so a
B3@4k result cannot be a trivial half-clock delay (Gate-0 FX3@2k was already
clean vs W2 on FR PER).
**Evals (seed 11).** FR EMA 500/**1000**/4k, FR RAW at t_min and 4k
(mandatory before *Implicated* can fire; Neon F3 — §22.4 requires RAW+EMA),
PV EMA 500/4k (retention_curves vs W2 / W2-PV, §22.4 gates as amended);
direct paired B3−CTRL @4k FR EMA and PV4000 (decision statistics);
within-arm FR stability vs the trough `t_min = argmin_{500,1000}` (Neon F3);
split-loss on B3@{500,1000,4000} + CTRL@2k (Neon F4 — the mechanism readout
motivating this block must be measured on the arm itself).

**D3 three-way rule** (D2 thresholds, anchor fixed per Neon F2/F3):
- *Implicated → seed-23 confirmation (within-arm gates only; no CTRL-23
  exists; any direct paired claim stays n=1 seed):* FR(4k)−FR(t_min) passes
  (point ≤+0.005, CI-upper ≤+0.015) on EMA **and** RAW, with acquisition at
  t_min itself non-inferior to CTRL@500 (paired point ≤+0.015 — a trough
  that was never acquired cannot pass stability); direct paired B3−CTRL @4k
  FR CI-upper <0; B3@4k must **beat CTRL@2k** (Stage-0), not merely mirror a
  clean CTRL@2k — mirroring it is *dose-delay only* (skip seed-23; stopping
  CTRL at 2k matches B3@4k at half the cost); PV4000 macro point ≤+0.008
  without FAIL (vs-W2 INCONCLUSIVE acceptable only with direct paired
  PV4000 point ≤−0.010 and CI-upper <0; borderline PV4000 may run a second
  panel_test8 seed first); @4k caps pass (FR Δ≤+1, PV calibrated Δ≤+2).
- *Falsified at this dose → stop the exposure line:* FR(4k)−FR(t_min)
  degrades (CI-lower >0 or point ≥+0.020) with B3−CTRL @4k CI crossing 0,
  OR PV4000 macro still FAILs (CI-lower >0, point >+0.015), OR both B3@4k
  and CTRL@2k fail their stability/retention gates (11 passes already
  fails). Caps-only PV4000 failure (PER passes, caps Δ>+2) routes to the
  EOS side and never triggers seed-23. Next variable is then EOS-side
  (CFG line §23 / training-side EOS calibration) under its own design —
  not more dose sweeping. If halving dose only delays the same curve,
  t*=500 stands and effort moves to data-side titration (unique
  minutes × steps frontier, `acquisition_cost.py` grouping fields).
- *Partial:* everything else (including PV4000 point >+0.015 with
  CI-lower ≤0 — power-limited; resolve with a second panel_test8 seed
  before any *Implicated* reading). Stage-0 CTRL@2k is already measured
  unconditionally, so *Partial* reads dose-vs-steps from the Stage-0 cell:
  B3@4k fails while CTRL@2k passes → step-count/replay-overexposure drift.

**Budget (Neon F5):** Stage-0 (CTRL@2k FR EMA/RAW + PV EMA + split-loss
≈0.75) + seed-11 (smoke 0.05 + train 1.30 + FR EMA 500/1k/4k 0.90 + FR RAW
t_min/4k 0.60 + PV EMA 500/4k 0.30 + split-loss ~0.10 ≈ 3.5–3.7 total);
Stage-0+seed-11 sub-cap **4.0 GPU-h**; hard B3 ceiling **7.0 GPU-h**
(conditional seed-23 within-arm confirmation ≈2.8). Status: NON-PROMOTABLE
diagnostics, PROVISIONAL PER-only (Rule-2 contrast cells and codec closure
still open, as B1/B2-B). Recorded baselines: CTRL-11 PV4000 calibrated caps
= **2** (vs W2 2) from `b1_d1_pv.json`. **Launch requires:** this section
committed with Neon PASS-WITH-FIXES applied (done — fixes F1–F6 above);
preflight read in source: sampler 2+6 split, flat frame-mean loss, wrapper
`--donor-share` passthrough (verified 2026-12-15 evening); 6-step smoke
read with actual `donor_rows_per_step=2` / `replay_rows_per_step=6` in its
config and smoke-vs-CTRL config diff = donor_share only; donor/replay
manifest hashes identical to B1's; budget guard COMPLETE. No other training
branch runs in parallel; CFG Stage-2 (§23, inference-only) may complete
alongside since it trains nothing.

## 26. Block E1-EOS-CAUSAL: locate the free-running EOS/retention drift before any new loss (DESIGN 2026-12-16, HELD pending Neon validation; DGX1)

**Phenomenon to explain (measured across B1/B2-B/B3).** Parent-panel (PV)
free-running retention degrades by 4k steps (macro ≈+0.020…+0.025 FAIL)
while teacher-forced parent loss improves or stays flat; PV500 caps fail
in every arm at 500 steps (Δ+6…+9 calibrated caps vs W2) even where PV500
PER passes; French acquisition is real by 500 steps. Halving donor dose
removes the TF memorisation pattern without rescuing PV4000 (D3, causal
scope corrected). Four candidate loci, deliberately separated here:
- **H1 stop-head alteration:** the EOS head (`out_eos`) itself drifts with
  steps, shifting logit calibration on otherwise intact inputs.
- **H2 input-representation drift:** encoder/backbone conditioning (z)
  drifts in norm/direction, so an intact head reads out-of-distribution
  inputs (the tomography ‖Δz‖/norm-inflation observations live here).
- **H3 TF/free-running mismatch (exposure bias):** teacher-forced metrics
  are blind to autoregressive compounding; identical TF behaviour coexists
  with diverging free-running trajectories.
- **H4 acoustic-trajectory deterioration:** flow sampling itself degrades
  (duration/RMS/phone-density drift) independently of the stop decision.

**Stage A0 — reuse first (CPU, zero GPU).** `artifact_index.py` inventories
(both workers, done 2026-12-16: dgx 572 runs/282 recognitions, dgx2 274/36);
`eos_temporal_stress.py` over existing PV500/PV4000 recognitions (CTRL/B2B/B3
+ CTRL@2k); `weight_delta.py` parent→child per arm grouped (EOS head /
encoder / backbone norms and cosines at 500/2k/4k); `exposure_replay.py`
expected passes per arm from saved configs. No generation in A0; its output
selects which Stage-A arms are worth GPU time.

**Stage A1 — EOS-head transplant (H1).** Derived copy of CTRL@4000 (and
B3@4000) with the parent W2 `out_eos` head weights transplanted (donor
checkpoint never modified; derived file + parity control: identity
transplant child→child must reproduce the child readout). Generate PV4000
(+PV500) panels, score caps/PER/macro vs W2. Restoration ⇒ H1 supported.
**Stage A2 — conditioning transplant (H2).** Mixed checkpoints: child
backbone+head with parent encoder, and parent backbone+head with child
encoder (weight mixing via the existing derive/merge tooling, construction
recorded verbatim). Same PV panels. The 2×2 (head × conditioning source)
with A1 separates H1 from H2.
**Stage A3 — prefix-rollout probe (H3).** Force k ground-truth Mimi frames
from real PV targets, release free-running for m frames; measure EOS-logit
and latent divergence vs horizon m for parent vs child. Divergence growth
from an identical TF start ⇒ H3 component quantified. Runner is new code:
pure tests + one smoke entry read before the measured run (pattern of
`cfg_tomography.py`).
**Stage A4 — TF EOS audit.** Per-language teacher-forced EOS loss/margin on
PV-slice items (existing split-loss slices extended to PV languages),
parent vs child at 500/2k/4k. H1/H2 predict TF-EOS degradation somewhere;
H3 predicts TF-EOS intact while A3 diverges.

**Decision table (primary: PV4000 macro + caps; guard: FR PER regression
≤+0.01 vs the unmodified child).** Head transplant rescues caps/macro →
H1 locus. Encoder-swap rescues → H2. Neither rescues but A3 diverges from
identical prefixes → H3 dominant. TF-EOS (A4) degrades in the rescued
configuration's locus → corroborates. Mixed outcomes are reported as
mixed; no single-cause claim without its intervention. **Stage B**
(training-side EOS calibration / stop-head regularisation / scheduled
sampling — choice follows the locus) is a separate preregistration (§28)
written only after Stage A readout. Budget Stage A: A0 CPU 0; A1/A2 ≈0.6
GPU-h; A3 smoke+run ≈0.5; A4 CPU/GPU-minutes ≈0.1; **total ≤1.5 GPU-h**,
DGX1, under the 380 envelope (guard COMPLETE before queueing). Launch
requires: this section Neon-validated, each new runner smoke-read on ONE
entry first, derived checkpoints as new files with equality/parity proofs,
no parent checkpoint ever overwritten.

## 27. Block D1-DIAG: complementary diagnostics on DGX2 (DESIGN 2026-12-16, HELD pending Neon validation; zero training)

Four inference/CPU diagnostics that unblock measurement for §26 and for
composition claims, each independently gated; none trains anything.

- **D1 codec ceiling (CPU, 0 GPU-h).** Real panel audio → Mimi
  encode/decode → roundtripped WAVs (`codec_ceiling.py`); `identity_calib`
  calibrate on real vs roundtripped (FR donor + PV subsets); report
  threshold/AUC/balanced-accuracy deltas per symbol. Closes the
  "real recordings only (no codec condition)" limit before any probe is
  trusted on generated (codec-passed) audio. Fail-closed: a symbol whose
  calibrated rule does not survive the codec is marked codec-fragile and
  excluded from later gates.
- **D2 voice-invariance panels (GPU ≈0.5).** `challenge_generator.py
  prompt_pairs`: French donor contrast rows × {donor-language,
  parent-language, unseen-speaker} prompts (unseen speakers disjoint by
  construction, fail-closed). Generate + score on dgx2; report per-contrast
  prompt gap (donor-prompt vs parent-prompt recall, twin FA) via the
  calibrated identity readout where D1 permits, else PER-by-condition
  descriptive. This is the control that separates a reusable phonetic
  representation from donor-speaker/prompt entanglement.
- **D3 activation capture → patching (GPU ≈0.6, staged).** Observational
  capture first (`activation_capture.py`: encoder output, conditioning,
  backbone layers × flow timesteps, pre-EOS; matched host/mod pairs,
  parent vs child) analysed with `activation_analysis.py` contrast-Δ
  alignment (including Δ-vs-host angles). Causal patching (backbone sites,
  `intervene.py` marker/quarantine pattern extended beyond the encoder)
  only if capture discriminates a locus; patching runner is separate code
  + smoke + review. Feeds §26 H2/H3 localisation as its DGX2 complement.
- **D4 zero-shot compositional holdout (GPU ≈0.4).** Existing checkpoints
  only (W2, CTRL/B3@500/1k, K0L): `unseen_combos` panels (host×modifier
  combos absent from a stated training manifest) + synthetic-IPA strata
  labelled diagnostic-only. Read per-combo recall/FA into
  `capability_atlas.py` rows (evidence grades, not verdicts) to measure
  current compositional transfer before any composition training design.
  Trait-general measurer gaps (which traits have calibrated joint probes
  beyond pharyngealisation) are inventoried in
  `reviews/20261216_measurers/` and reviewed with Neon alongside §26.

Budget DGX2: **≤1.5 GPU-h** total (D1 CPU-only), guard COMPLETE per stage.
Launch requires: this section Neon-validated; D1 runner deployed symmetric
and smoke-read (CPU) before D2/D4 scoring relies on it; D3 capture runner
one-entry smoke read before the measured run; panel manifests hashed and
recorded. FR remains a testbed throughout: no diagnostic here promotes a
checkpoint, a language, or a serving change.

### 26.1 Amendments after Neon validation + Stage A0 (2026-12-16; supersedes Stage-A ordering above)

Neon verdict on §26 as first written: **FAIL for GPU stages** (A0 PASS-WITH-FIXES);
on §27: PASS-WITH-FIXES (`reviews/20261216_measurers/NEON_EOS27_RAW_20261216.txt`
+ reconciliation). Stage A0 is complete (zero GPU) and changes the design:

- **Two phenomena, separated.** PV500 caps (23–24/188 every arm, 18 items
  identical across CTRL/B2B/B3, hyp/ref≈1, tail_ins≈0: clean-ending caps,
  EOS did not fire) are the EOS target — tested at **500 steps** (B3@500:
  caps 10 vs 2 calibrated, macro clean, minimal seam drift), not @4000
  (caps 3 vs 2, no power). PV4000 macro failure (+0.025) decomposes
  (A0 receipt) into interior substitutions/deletions/insertions
  (B3@4000 vs W2: sub +102, ins +95, del +79; sw del +48 with tail_del −2)
  with tail deletions a minority (+40 tokens) — EOS-head grafts on @4000
  are **not** the primary macro-PER test.
- **F1 A0 hard gate (done):** decomposition, cap taxonomy + cross-arm
  overlap, weight trajectories incl. targeted `out_eos` tensors (rel-delta
  0.0094 @4k vs encoder group 0.151 — head barely moved), per-language
  replay passes (epoch-cycled sampler ⇒ passes are uniform across
  languages within an arm; the sw/xh smaller-pool hypothesis is refuted
  for unstratified CTRL/B3 subsets). RAW-vs-EMA PV500 caps remain
  unmeasured (no RAW PV generations exist — a Stage-A candidate, §26 A1b).
- **F2 targets:** PV500 caps → B3@500 (+CTRL@500 control); PV4000 macro →
  B3@4000 via cross-trajectory audit (below), not head grafts. Duplicate
  CTRL@4000 grafts dropped.
- **F3 seam controls (mandatory before any transplant reading):** S1
  CTRL@2000 seam-compatibility control (graft W2 head/encoder into the
  PV-clean CTRL@2k; degradation there measures seam penalty directly);
  S2 reverse transplant (W2 + child head must reproduce the child failure
  polarity); S3 zero-seam H1 tests first — scalar EOS-bias shift Δb and
  affine logit calibration at inference, plus Procrustes-aligned frozen
  probe `H_p(R·h_c)`. Module boundaries verified in checkpoint keys:
  `cpe.*` encoder (36), `model.flow_lm.transformer.*` backbone (192),
  `model.flow_lm.flow_net.*` flow head (66), `out_eos` (2), `out_norm` (2);
  conditioning is prefix self-attention (objective3 assemble), so routing
  capture (§27 D3) targets prefix-attention mass. A rescue failure without
  S1–S3 controls is uninterpretable and must not be read as H3.
- **F4 cross-trajectory audit replaces naive A3:** teacher-force both
  models (W2, child) on {GT, Y_W2, Y_child} PV trajectories: EOS logits
  ℓ_p/ℓ_c on all three + parent flow-loss OOD score ℒ_p(·) (timing-invariant).
  Reading: ℓ_c broken on GT/Y_p ⇒ H1/H2; ℓ_p also fails on Y_c ⇒ H4;
  only ℓ_c(Y_c) fails ⇒ pure H3. Prefix-rollout (end-anchored Δ∈{1,3,8,20,T},
  paired noise) secondary, with dual nulls W2 **and CTRL@2000**, statistics
  = stop-time error, ℒ_p growth, norm/cursor growth; H3 falsifiers:
  zero-horizon failure at Δ=1, or failure already at 5-frame horizon.
- **Revised budget:** A0 0; S3 bias scan + A1@500 grafts+controls ≈0.5;
  cross-trajectory (TF evals, cheap) ≈0.3; rollout if needed ≈0.4;
  **≤1.5 GPU-h unchanged**, DGX1. Stage B (§28) still follows the locus.

### 27.1 Amendments after Neon validation (2026-12-16)

- **F5 D1 three regimes + tiers:** Real→Real, Real→Codec (real-calibrated
  probe on roundtripped), Codec→Codec (codec-calibrated, speaker-disjoint).
  Codec path must be the exact inference Mimi path (verify continuous vs
  RVQ at smoke). Gates: AUC ≥0.90, BA ≥0.85, target recall ≥0.80, twin
  FA ≤0.15 (ΔFA ≤+0.05), ΔAUC ≥−0.05, alignment coverage ≥95%.
  Tiers: `QUOTABLE` (Real→Codec passes) / `CODEC_CALIBRATED` (only
  Codec→Codec) / `CODEC_FRAGILE` (excluded from confirmatory gates).
- **F6 D2 disentangling:** conditions read as seen-donor-speaker (donor),
  unseen-donor-speaker, unseen-parent-speaker (parent, cross-language);
  per-condition caps/duration/coverage reported beside PER. A
  **speaker-leakage check** (sim(gen,prompt) vs sim(gen, donor voices)) is
  required before any voice-invariance claim — no packaged speaker
  evaluator exists in STIT/UPB today, so D2 readouts stay descriptive
  (PER-by-condition) until that instrument is built; covert
  voice-switching would otherwise pass a prompt-gap test. W2 baseline
  generation deferred (descriptive first pass).
- **F7 D3 attention routing from the start:** capture per-frame attention
  cursor (center-of-mass over prefix positions), entropy, final-token
  mass, and target-token mass/value-norm (prefix self-attention verified
  in `upbn/objective3` assemble) alongside layer activations; capture both
  TF and free-running trajectories on A0 failing-vs-clean PV500 cap items;
  patching (when reached) validates same-checkpoint counterfactuals before
  cross-checkpoint grafts. D3 runs parallel to D1 (no D1 dependency).
- **F8 D4 union check:** unseen-combo absence verified against the union
  of parent+donor training manifests (fail-closed file construction);
  combos without a D1-closed joint probe are `DIAGNOSTIC/EXPLORATORY`
  only — no composition verdict. Trait-general priorities (Neon Q7):
  nasalization first (French/Portuguese-type panels, oral twins excluding
  nasal-adjacent contexts, coda-insertion guard), quantity/gemination
  second (split vowel/consonant, rate-normalized, phrase-position
  stratified), both gated through D1; PER/marking-only claims forbidden
  meanwhile (§27 D4 readouts are atlas evidence rows, not verdicts).

## 28. Stage B (training-side EOS): parent-anchored EOS-logit matching (PREREGISTERED 2026-12-16, HELD)

Design source: Neon co-investigator consultation 2026-12-16
(`reviews/20261216_eos28/`, ranking (a)>(b)>(c)>(d) adopted in reconciliation).
Launch order is binding: BB0/BB1/BB2 grafts + guided-logit TF audit read out
FIRST; trainer implementation with pure tests + independent source review
(REVIEW_POLICY) before any training entry; one 6-step smoke read before the arm.

- **Arm ANCHOR-EOS (first matched training arm):** B3 recipe exactly
  (parent W2, donor share 0.25 replay mix, seed 11, LR/steps as B3) PLUS one
  added term: on replay batches only, match the child's conditional EOS logit
  trace to the frozen parent's on the same inputs (same dropout mask; if the
  trainer's CFG/text-voice dropout pass exists, anchor BOTH conditioned and
  unconditioned passes so `l_uncond` cannot drift up and defeat `l_guided`).
  `λ` fixed by a stated calibration at the smoke: anchor loss ≈10–30% of the
  native EOS BCE at step 0, recorded; no mid-run tuning. Checkpoints
  500/2000 (4000 only if gates pass at 2000 and a separate decision is recorded).
- **Matched control:** B3 seed-11 existing checkpoints (500/2000/4000 exist;
  no retrain). Same panels/seeds for scoring.
- **Acceptance gates (all required):** (i) PV500 calibrated caps vs W2:
  Δcaps ≤ +2 AND material drop vs B3@500 (10 caps); (ii) FR guard: ΔPER vs
  CTRL@2000 within +0.01 (paired CI); (iii) PV@2000 macro-PER regression
  guard: CI upper ≤ +0.015 vs W2 (the §22 retention bound) — a guard, NOT a
  PV4000 rescue proof; (iv) TF anchor success measured: paired end-margin
  |Δ| < 0.05 vs parent on GT for cond (and guided once the audit exists).
- **Falsifier (Neon):** TF drift eliminated per (iv) yet gate (i) fails, or
  (i) passes only by regressing (ii)/(iii) → TF-visible EOS-calibration drift
  refuted as the PV500-cap cause; pivot to free-running trajectory dynamics
  (prefix-rollout / stretch), no λ escalation. If TF drift is NOT reduced,
  the arm is INCONCLUSIVE (under-weighted/conflicted), not a refutation.
- **Budget:** implementation + smoke ≈0.3 GPU-h; arm to 2000 steps ≈2–3 GPU-h
  (estimate from B3 realised rates, re-read guard before queueing). PV4000
  interior failure stays a separate localisation question (guided-TF on
  B3@4000) — no 4000-step arm is authorised by this section.
- **λ calibration addendum (2026-12-16, Neon impl-review B2):** the step-0
  record is a fork-identity sanity check only (student ≡ parent ⇒ anchor ≈ 0
  by construction) and smoke steps 1–6 cannot calibrate λ (warmup-suppressed,
  quadratic in drift). λ is instead set from the measured drift scale at the
  target horizon: anchor_eos MSE between B3@500 and W2 conditional EOS logits
  on GT panel traces = 0.104 (median 0.096); native EOS BCE at step ~500 from
  B3 telemetry ≈ 0.0057 with eos_weight 0.1 (weighted denominator 0.00057).
  λ = 0.0012 ⇒ weighted ratio λ·anchor_eos/(eos_weight·eos) ≈ 0.22 at the
  B3@500 drift scale (band 0.1–0.3 ⇒ λ ∈ [0.0005, 0.0017]). Recorded before
  the arm; gate (iv) verifies the drift actually shrinks (else INCONCLUSIVE).
  Smoke READ CLEAN 2026-12-16 (`SA-E1-DGX-ANCHORSMOKE`, dgx
  `_smoke/ANCHOREOS-SMOKE.20261216T082349Z`): fork-identity anchor_eos = 0.0,
  weighted ratios steps 3–5 ∈ [0.13, 0.24] at λ=0.0012, config limitation
  keys present. Arm ANCHOREOS25-11 (2000 steps) + PV500/PV2000/FR2000 evals
  queued on dgx behind it.
- **Replication addendum (2026-12-16, after XL2K gates):** seed-23 replication
  of the λ=0.03 recipe (2000-step schedule, checkpoints 500/2000, PV500/PV2000
  evals) on dgx2, plus the guided-logit audit of XL2K@500 on dgx. Replication
  success = PV500 caps ≤3 vs W2 ≤2±multi-seed variation with FR/PV guards
  clean; failure = caps back at B3 level (≥8) → §28 rescue is seed-specific,
  no operating-point claim. **READ OUT 2026-12-16: FAILURE — seed-23 PV500
  caps 13 vs W2 2 (11 worse/0 better vs seed-11 XL2K, p=0.000977), PV2000
  caps 12; PER clean both.** The λ=0.03 rescue does not replicate across
  seed; §28 stands as a seed-11 result only. No B3-seed23 control exists
  (skipped by design in B1–B3); comparison is vs W2 caps and the seed-11 arm.
- **Extension addendum (2026-12-16, after seed-23 failure):** (a) matched
  control B3 recipe seed 23 (no anchor), 500 steps + PV500 eval — without it
  the seed-23 anchor result has no baseline (caps ≥8 could be anchor-inert or
  anchor-partial vs an unknown seed-23 level). (b) ANCHORXL@4000: λ=0.03,
  4000-step schedule, checkpoints 2000/4000, gates = PV4000 macro-PER CI
  upper ≤ +0.015 vs W2 (the §22 retention bound that B3/CTRL/B2B all fail at
  +0.020…+0.025) AND FR@4000 Δ vs B3@4000 within +0.01. A pass would extend
  the anchor claim to the interior macro failure; a fail closes the anchor
  line for retention (caps-only, seed-11 phenomenon).
## 29. FR-WARM-CPE@500 (PREREGISTERED 2026-12-16 per Neon consultation #2 Q5; stage ANCHOR28 trainer)

Hypothesis: the 500-step PV500 cap spike (10–13 caps every arm/seed) is a
step-0 conditioning shock — unfreezing all 192 backbone tensors simultaneously
with the new `fr` lang_film row. Two-phase arm, ordinary flow-matching only:
Phase 1 (150 steps, `--scope encoder`: only `cpe.*` trains, backbone = parent
exactly) → save ckpt150; Phase 2 (350 steps, `--scope joint`, parent = ckpt150
EMA; LR schedule/warmup restart is a recorded deviation) → ckpt500.
Seeds **11 (dgx) and 23 (dgx2)** mandatory. Controls (zero-cost, existing):
B3@500 s11/s23, W2. Evals per seed: PV500 + FR at ckpt150 and ckpt500;
nasalisation via the 3 D1-QUOTABLE French probes on generated FR audio.

Gates (both seeds, ≥2 gen seeds at readout):
(i) PV500 caps ≤4 on both seeds AND ≥50% below paired B3@500, PV macro
CI-upper ≤+0.015 vs W2; (ii) FR PER ≤ B3@500+0.01 paired AND nasalisation
recall ≥0.80 / twin FA ≤0.15 on all 3 contrasts; (iii) leakage NO_LEAKAGE
on donor/unseen prompts (existing RawNet3 instrument).
Falsifier: ckpt150 caps ≤3 (expected, backbone untouched) yet ckpt500 caps
≥8 on either seed → not a step-0 shock; → backbone-LR attenuation / Q2-Q3
mechanisms. ckpt150 FR/nasalisation strong + caps clean = lightweight
language-profile evidence (encoder-only acquisition path).

Stopped by this decision: 4000-step runs (until PV4000 localized), §28
anchor tuning/multi-seed, single-seed claims, Tamil gated training,
Kabyle macro-gated training (recogniser floor invalid).

**Readout (2026-12-16):** ckpt150 caps at W2 level both seeds (2 vs 2,
macro ns) but FR PER 0.332 (encoder-only 150 steps acquires little).
ckpt500: caps s11 **5** (vs B3 10), s23 **2** (vs B3 13) — stabilization
real but gate (i) strict fail at s11 (>4); FR PER **+0.024 (s11) / +0.020
(s23)** vs B3@500 both CI>0 → gate (ii) FAIL both seeds. Warmstart trades
French acquisition for cap stability; not adopted as-is. Step-0-shock
falsifier (ckpt500 ≥8) not met — shock contributes, but phase-2 still
reintroduces instability at s11 and costs FR quality (only 350 joint steps).

## 30. LRBB03 backbone-LR attenuation (PREREGISTERED 2026-12-16; stage ANCHOR28)

Rationale: macro+caps locus = transformer backbone (§19-20); warmstart
stabilized caps at FR cost (§18/29 readout). Cheapest backbone-side
discriminant: B3 recipe with `--lr-backbone 3e-6` (0.3× default 1e-5;
encoder LR unchanged), seeds 11 (dgx) + 23 (dgx2), 2000-step schedule,
checkpoints 500/2000. Gates (both seeds): PV500 caps ≤4; PV2000 macro
CI-upper ≤+0.015 vs W2; FR500 PER ≤ B3@500+0.01 paired. Falsifier: caps
and macro unchanged vs B3 → drift direction, not magnitude, is causal;
→ stop LR tuning, pivot to trajectory/cursor mechanisms. Cursor COM
kinematics on existing captures was non-discriminating (§18 receipt §21:
skip_frac 0, entropy identical W2/B3@500/B3@4000).

## 31. ES-ACQ + DE-ACQ: first non-French cheap acquisitions (PREREGISTERED 2026-12-16 night; stage ANCHOR28)

Mission thread (owner, 2026-12-16): verify the French cheap-acquisition
result on other languages, one near + one far, from parent W2-HYBRID EMA
(`0eedf70c…`). Design basis: `reviews/20261216_night_acq/REPORT.md`
(measured pools) + Neon #3 Q3 (`reviews/20261216_neon3/`). Pools: MLS via
`experiments/s1/build_dose.py`; ES needs a deduplicated source (273 dup
paths in v3a; deduped copy hashed, v3a untouched); DE builds directly
(R1+R2 only — R3 impossible under current eligibility for both).
Historical phoneme-line IPA route declared explicitly (FR precedent; NOT
MIT-verified; no silent substitution). Licence: MLS CC BY 4.0 recorded in
build receipts (FR pattern).

Recipe (matched to B3, single donor variable): joint scope, `--donor-share
0.25`, twin 0, parent-weights ema, 500 steps, `--save-every 100,250,500`,
seeds 11 (dgx) + 23 (dgx2) after symmetric hash-verified deployment of
`es_dose`/`de_dose` (donor, eval, dev, REPORT, RECEIPT) on both workers.
Controls per language: W2 zero-shot on the new 100-row panel (cfg2, gen
seeds 11+29; real-speech floor measured CPU on the same 100 recordings
first — floor >0.30 ⇒ panel UNCALIBRATED, fail closed) and FS0-analog
replay-only (`--donor-share 0`, same parent/steps/seeds).
- **ES (near):** ZS1 zero-shot PER 0.132 is already at the real floor
  (0.146, 16 utts) — global PER is a non-inferiority guard only (paired
  Δ ≤ +0.01 point, CI excludes +0.05, and must beat FS0-analog). Primary
  cells (calibrate CPU on real speech first; uncalibrated ⇒ INCONCLUSIVE):
  `ɾ|r` intervocalic and lenition `β|b, ð|d, ɣ|ɡ`; recall ≥0.70 or
  ≥+0.40 over W2, twin FA ≤0.05. If W2/FS0 already passes cells ⇒ ACCESS
  finding, no acquisition claim. New content is combinatorial (inventory
  §2), not new segments (only `β` unseen in ZS1 inventory).
- **DE (far):** primary cell `ç|x` (ç: 14,125 tokens vs 0 in parent pool);
  acquisition gate = PER within 0.05 of the new panel floor AND paired
  improvement vs W2 (CI excludes 0) AND vs FS0-analog; ç recall ≥0.70 (or
  ≥+0.40 over W2), x FA ≤0.05, coverage ≥0.95. Vowel length (65,125 `ː`)
  has no validated instrument ⇒ any length claim INCONCLUSIVE; final
  devoicing label-categorical only until a voicing probe is calibrated.
- **Retention (both):** PV500 EMA @500 (and @250 if @500 fails): macro
  CI-upper ≤ +0.015 vs W2 on calibrated languages, calibrated caps ≤4
  (reported with late-stop trail>5s rate via `speech_bounds`, CPU).
  Duration ratio vs W2 in [0.85, 1.15].
- **Cost accounting:** per language record step-to-criterion t*∈{100,250,
  500}, train GPU-h (loop elapsed + charged), donor rows/hours/tokens
  seen, ‖Δθ_cpe‖ vs ‖Δθ_backbone‖. Realised estimate ≈1.1 GPU-h/language
  (inventory §4.3); charged precedent ≈8.5 — declare per entry, re-read
  guard before queueing.
- **Promotion:** a checkpoint becomes a cumulative parent only if
  retention-clean at t* on BOTH seeds + acquisition gate + contrast cell
  (where calibrated) + complete dataset/IPA receipt. A target-PER gain
  alone never promotes.
- **Falsifiers:** ES cells fail at 500 both seeds while PER stays at
  floor ⇒ near-language access is superficial (labels without contrasts);
  DE PER not within 0.05 of floor at 500 ⇒ MLS-row DE is not a 500-step
  acquisition at this recipe (dose/steps question, not a backbone claim).

## 32. BB-INTERP: backbone-only parent↔child interpolation (PREREGISTERED 2026-12-16 night; inference-only)

Design: Neon #3 Q1 Rank I1 + `reviews/20261216_night_eos/REPORT.md` §2.
Tool: `experiments/prosody/blend_subset.py` (alpha = donor/parent weight
on `model.flow_lm.transformer.*` only; endpoints must be tensor-equal to
B3@500 (α=0) and to the BB1 graft (α=1) — worker smoke before generations).
Grid α∈{0.25,0.5,0.75} into B3@500 seeds 11+23 (child cpe/flow_net kept);
endpoints already measured on PV (BB1/B3); add FR500 on α=0 (BB1) — the
missing cell (how much FR lives in backbone vs cpe/flow_net).
Gates (both seeds, α* candidate): PV500 calibrated caps ≤4; PV2000 macro
CI-upper ≤+0.015 vs W2 (run PV2000/FR2000 at α* only); FR500 ΔPER ≤+0.01
vs unmodified B3@500 paired; late-stop rate ≤ W2+3pp (CPU `speech_bounds`).
Falsifier: no α achieves caps ≤4 without FR Δ>+0.015 ⇒ FR adaptation and
PV drift collinear in backbone space; isotropic shrinkage/L2-SP cannot
solve it alone (→ T3 length-matched donor / directional anchors). A clean
Pareto knee elevates L2-SP to next training arm (r8, separate review).
Also queued under this section: layer-subset grafts I2 (W2 L18–23 vs
L0–17 into B3@500 both seeds + CTRL@2k seam control; §receipt dose curve
machinery reused via `derive_transplant` patterns per layer block).

## 33. DOSE-ISO: why DE caps 1/0 but FR-B3 caps 10/13? (PREREGISTERED 2026-12-16 night-2; stage ANCHOR28)

Night-1 §31 readout (`reviews/20261216_night/RECEIPT.md`): at 500 steps,
DE acquisition PV500 caps 1/0 and ES 4/5, vs FR-B3 (R3 donor) 10/13.
Confounded candidates: unique donor hours (DE/ES R1 ≈1 h vs FR R3 ≈3 h),
passes over donor (1000 draws @500: R1 ≈4.2 passes, R3 ≈1.4), phonetic
content (FR nasal/front-rounded novelty), row duration (all MLS ≈14.8 s
median — near-identical, so duration alone is an unlikely explanation).

Crossed dose arms (B3 recipe otherwise identical, share 0.25, joint,
500 steps, saves 100/250/500, eval target@250/500 + PV500@500):
- **FRA-R1**: FR donor = R1 (238 rows, 0.97 h), seeds 11 (dgx) + 23 (dgx2).
  Prediction if DOSE drives caps: PV500 caps ≤4 both seeds (vs R3 10/13).
  Falsifier: caps ≥8 ⇒ content/language mechanism, dose refuted at 1h.
- **DEA-R2**: DE donor = R2 (484 rows, ≈2 h), seeds 11 (dgx2) + 23 (dgx).
  Prediction if DOSE drives caps: caps rise vs R1 (1/0) toward FR levels.
  Falsifier: caps stay ≤2 ⇒ DE content is intrinsically gentle.
Exposure accounting per arm: donor draws, unique rows/hours, passes,
‖Δθ‖ per module at 500 (from checkpoints, CPU weight_delta/receipts).
DE is the positive control (acquisition proven, retention clean at R1).

## 34. SEQ-DEES: cumulative sequential acquisition test (PREREGISTERED 2026-12-16 night-2; research arm, NOT a promoted parent)

Mission test: W2 → DE@500 (checkpoint `DEACQ-S11` EMA, PER 0.079) → ES R1
500 steps (saves 100/250/500), seed 11 on dgx. This checkpoint was NOT
promoted under §31 (retention CI + ç cell pending) — SEQ is a research
arm testing cumulativity, labelled as such; its parent is frozen.
Gates (reported, not promotion): ES@500 vs ES zero-shot/FS0 (§31 cells
pending calibration — PER only tonight); DE@500 retention ΔPER ≤+0.01
paired vs DEACQ-S11@500 with CI; PV500 macro/caps as §31. Falsifier:
DE retention Δ>+0.03 CI>0 at ES@500 ⇒ second acquisition erases the
first (cumulative building fails at this recipe/dose).

## 35. T3-FRAG: fragment/self-split FR donor (PREREGISTERED 2026-12-17 night-2; stage ANCHOR28; Neon #4 Q3 contract)

Pre-check (inference-only, this night): B3@500 on the 98-item FR-frag
panel (3–6 s suffixes, self_split prompts, trough cuts from data_N
words[]): PER 0.154 caps 8/98 vs W2 0.353 caps 1/98; full-panel B3@500
PER 0.105 caps ~1/100. Fragment conditioning alone reproduces a PV-like
cap elevation for B3 but not the full PV500 phenomenon (parent-language
fragments, caps 10/13) — partial contributor.

Arm: B3 recipe identical except donor = FRAG manifest built from FR R3
source recordings: suffix target 3–6 s by words[] times, cut gap ≥0.10 s,
cut at speech_bounds trough, prompt = preceding words same recording
(self_split, G1-matched bundle; length+prompt confounded by design —
Neon T3-self_split arm). Seeds 11 (dgx) + 23 (dgx2), 500 steps saves
100/250/500. Evals: FR500 full @500, FR-frag @500, PV500 @500.
Falsifiers (Neon #4 Q3): falsified-as-driver if T3 shows no increase in
FR500 late-stop/p90-trail over B3 (Δ≤+2pp, Δp90≤+0.5 s) at matched PER;
falsified-as-required if T3 retains B3 FR500 internal-pause scale
(median max-gap ≥0.85× B3). PER-material degradation ⇒ INCONCLUSIVE.
Donor receipt: derived-pool receipt with source hashes, slice rule,
abstain counts (reproducibility contract; R3 untouched).

## 36. DOSE-X: hours × speakers × content (PREREGISTERED 2026-12-17; stage ANCHOR28)

§33 result: FR R1 (24 spk, 1 h) caps 4/3 vs FR R3 (72 spk, 3 h) 10/13;
DE R2 (48 spk, 2 h) caps 1/1 unchanged from R1. Corpus comparison
(night-3, CPU): durations/pause proxies near-identical across donors;
speakers FR-R3 72 vs DE-R2 48; FR utterances end in nasal vowels 16%
(a segment class absent from the parent pool); DE phones/s denser
(12.8 vs 10.0) yet caps low. Crossed arms (B3 recipe, 500 steps):
- **FR72-1H**: FR donor = R3 rows capped at 3 rows/speaker (72 spk,
  ≈1 h, ≈216 rows). Caps ≥8 ⇒ speaker diversity/identity load drives
  caps; caps ≤4 ⇒ unique hours/content mass drives them.
- **DE3H**: DE donor = all 62 training readers, ≈175 s each (≈3 h,
  ≈744 rows; build_dose R3 impossible at cap 150 s — custom receipted
  build, eval readers from de_dose REPORT excluded). Caps ≥8 ⇒ hours
  threshold between 2–3 h is language-independent; caps ≤2 ⇒ FR content
  (nasal-final load etc.), not hours, is the driver.
Evals: target@500 + PV500@500 both seeds where feasible (s11+s23;
partitioned dgx2-first while dgx disk gate is recovered).

## 37. SEQREP: phonetic-capability replay for sequential preservation (PREREGISTERED 2026-12-17 per Neon #5 Q2 Rank 1; stage ANCHOR28)

Mandatory pre-checks done: §34 SEQ replay manifest = r9pool7s only ⇒ DE
share in replay was 0%. Arm: parent DEACQ-S11@500 (EMA), donor ES R1
share 0.25 (exact §34), 500 steps, replay manifest = mixed file built
deterministically: 70% PV pool rows + 30% DE capability pool (DE train
rows containing ç/x plus speaker-stratified general DE R1/R2 rows; 0 eval
rows), `--max-replay-rows 3000` as control. Control = SEQDEESR-S11 (§34).
Gates (Neon): DE retention ΔPER ≤+0.015 (CI-upper ≤+0.020); ç recall
≥0.95 / x FA ≤0.05 (QUOTABLE cell incl. codec tier); ES PER ≤0.095;
PV macro CI-upper ≤+0.020 and caps ≤3. Screen s11 first; s23 confirm
only if pass. Falsifier: DE Δ>+0.020 ⇒ plain-LSD capability replay
insufficient → Rank 2 selective distillation (same manifest).

## 38. T3-C1/C2: matched-seconds controls (PREREGISTERED 2026-12-17 per Neon #5 Q3; stage ANCHOR28)

T3 frag donor exposes ~1/3 donor-seconds/step of B3 (5.0 s vs 14.7 s rows
at equal draws). Complementary pair (s11 screens, B3 recipe otherwise):
- **T3-C1 (full-utterance, seconds-matched down)**: FR R3 donor,
  `--donor-share 0.0833` (≈333 draws × 14.7 s ≈ frag 1000 × 5 s), 500 steps.
  Replay share rises (declared confound).
- **T3-C2 (fragment, seconds-matched up)**: T3 frag donor,
  `--donor-share 0.75` (3000 draws × 5 s ≈ B3 donor-seconds). Replay
  share falls (declared confound).
Decision matrix per Neon #5 Q3 (caps/PER patterns → seconds-confound vs
fragment-structure vs intrinsic-cost). Evals: FR500 full, FR-frag, PV500.

## 39. PT-ACQ: Portuguese R1 acquisition (PREREGISTERED 2026-12-17 per Neon #5 Q5; stage ANCHOR28)

PT is the next informative language: valid floor (0.223-0.229), W2
zero-shot 0.367 (caps 3/100), nasal vowels shared with FR (caps-content
cross-check), Romance stops/rhotics shared with ES. Donor: custom build
(build_dose eligibility yields 0 training readers on the recipe_eu pt
pool): 196 rows / 28 speakers / 0.81 h, eval readers excluded per
pt_dose REPORT, receipted (CC0 recorded). Recipe B3-like (share 0.25,
500 steps, saves 100/250/500), seeds 11+23 on dgx2, FS0-analog control
s11. Evals: PT@100/250/500, PV500@500. Gates: PT PER within 0.05 of
floor AND paired vs zero-shot/FS0 CI<0; retention §31 bounds; caps
reported with late-stop (speech_bounds). Promotion blocked until nasal
contrast cell calibrated (CPU, follow-up) — PER alone never promotes.
Anchor-transfer Stage-1 (FR_R1/DE_R1/W2 → PT dense checkpoints) runs
only if Stage-0 direct FR-vs-DE paired screen supports it.

## 40. SEQENC: encoder-freeze sequential step (PREREGISTERED 2026-12-17; stage ANCHOR28)

Phase A gradient audit at SEQ checkpoint (Neon #5 Q4): backbone
DE-vs-ES gradient cosines ≈0 in all L0–23 bands (PCGrad stays dead);
**encoder_cpe cosine −0.167** — the only substantial conflict.
Arm: exact §34 SEQ recipe (parent DEACQ-S11@500 EMA, ES R1 donor share
0.25, default PV replay, 500 steps, seed 11, dgx) except
`--lr-encoder 0` (encoder frozen). Hypothesis: encoder drift during the
ES step drives DE retention loss (diffuse subs, §7 decomposition).
Gates: DE retention ΔPER ≤+0.0185 (≥50% cut vs SEQ +0.0372) AND ES PER
≤0.095 AND PV caps ≤4. Falsifier: DE Δ unchanged ⇒ backbone drift alone
→ Rank-2 distillation / ARCH-03 preconditioning decision.

## 41. SEQANCHOR + FRNAS ablation (PREREGISTERED 2026-12-17; stage ANCHOR28)

SEQENC (§40) falsified: encoder freeze cuts DE retention loss only
+0.0372→+0.0324 (gate ≤+0.0185) despite encoder gradient cosine −0.167.
- **SEQANCHOR**: exact SEQREP arm (DE parent, ES donor, mixed capability
  replay) + existing §28 parent-anchored EOS-logit matching on replay
  rows (`--anchor-eos-weight 0.01`, `--anchor-z-weight 0` — anchor eos
  only; r7 machinery, no new code). Gates as §37. Falsifier: DE Δ still
  >+0.020 ⇒ existing anchor insufficient → velocity distillation (r8).
- **FRNAS**: FR donor = R3 rows whose final segment is NOT a nasalized
  vowel (608 rows, 0% nasal-final vs R3 16%), B3 recipe otherwise, seeds
  11+23. Control = B3 (16% nasal-final, caps 10/13). If caps ≤4 ⇒
  nasal-final load causally drives caps (with PT caps 11/12 convergent).
  Donor receipt: filtered-R3 manifest (rows verbatim from R3).

## 42. PT-ANCHOR Stage-1: matched-parent transfer test (PREREGISTERED 2026-12-17 per Neon #5 Q5; stage ANCHOR28)

Stage-0 screen (zero-shot PT PER by parent@500, paired): W2 0.364,
FR_R1 0.376 (Δ vs W2 +0.012 ns), DE_R1 0.399 (Δ +0.034 CI>0), ES 0.404;
direct FR-vs-DE −0.0223 CI [−0.035,−0.009] — screen criterion met
(magnitude ≥0.020, CI<0) though FR parent remains worse than W2.
Stage-1 causal arms (s11, PT R1 donor, saves 50/100/200/350/500):
W2→PT (dgx), DE_R1@500→PT (dgx), FR_R1@500→PT (dgx2). Metrics: PT PER
@100 (primary), steps-to-80%-gain S*, PT@500, PV500 caps@500.
Supported iff FR-parent beats DE-parent by ≥0.015 PT PER @100 (CI<0)
OR S* cut ≥40%, without PV caps >4. Falsified if FR≈DE within ±0.005
at 100 and 500 (generic warmup only).

## 43. D1-SCREEN: EOS-head refit on UPB-native B3@500 (PREREGISTERED 2026-12-17; inference-only + derived checkpoint)

Historical D1 (Mixed21, Nov 2026; `reviews/20261217_eosrepair/`): refit
only the linear EOS head by logistic regression on the checkpoint's own
free-running CFG-combined states (L2 1e-3 to original head, conservative
audio-derived labels, bias shift calibrated on a separate split) →
caps .196/.149→0 with zero acoustic-weight changes. Tools ported
2026-12-11 but never run on UPB-native. Screen here:
1. Head-silenced dumps of B3@500 (EMA) on PV panel, seeds 11+29.
2. Content-end labelling (eos_label_dump, ctc_prefix) + fit
   (eos_fit_adapter, D1 tool unchanged, L2 1e-3 fixed a priori) with
   speaker-split fit/replay/confirm; offline replay screen first.
3. Derived checkpoint (head swap only, equality proof) → free-running
   PV500 gen. Gates: calibrated caps ≤4 (B3@500 = 10), macro Δ vs B3
   within ±0.015 (head-only ⇒ PER guard), FR500 spot PER unchanged ±0.01.
Falsifier: offline replay does not cut caps ≥50% at ≤2% early-stop on
replay split ⇒ D1 does not transfer to UPB-native regime. A refitted
checkpoint is never a training parent (playbook rule).

## 44. TRIM: target-end trim prevention arm (PREREGISTERED 2026-12-17; stage ANCHOR28)

Upstream lineage (#244/#394/#397/#353): training targets should end at
linguistic content, not carry trailing silence that teaches late EOS.
Arm: exact B3 recipe (FR donor, share 0.25, 500 steps saves 100/250/500,
seeds 11 dgx + 23 dgx2) except donor AND replay audio trimmed at
speech_bounds energy-end +0.15 s (rows with trail <0.1 s verbatim;
replay = deterministic 3000-row stride subset, declared deviation).
Control: B3 (whole-file targets). Evals: FR@500, PV500@500 (+frag@500).
Gates: PV caps ≤4 both seeds (B3 10/13); FR PER Δ vs B3 ≤+0.01;
speech_bounds trail>5s rate on FR/PV gens ≤ B3. Falsifier: caps
unchanged (≥8) ⇒ trailing-silence content is not the caps driver
(consistent with November experiment-X negative at its dose).
Combination note: TRIM × D1 evaluated only if TRIM alone shows effect.

- **Rejected first arms (recorded):** (b) terminal-margin hinge (blunt,
  can raise global bias → premature crossings/tail deletions); (c) EOS-bias
  fine-tune (symptomatic; S1/S2 falsified head locus); (d) duration/stretch
  penalty (ill-posed under teacher-forced flow-matching without rollouts).

## 45. SEQDIST readout + dose escalation (PREREGISTERED 2026-12-17 night session; stage VELDIST8)

SEQDIST s11 (λ_vel=1.0, §37 manifest/recipe, parent DEACQ-S11@500) READ OUT
(`reviews/20261217_seqdist/REPORT.md`): overall FAIL vs §37 gates — DE Δ
paired vs parent +0.0144 [+0.0051,+0.0237] (CI-upper >+0.020), PV macro
CI-upper +0.0287, PV caps valid-only 4 (>3); ç PASS (recall 0.9558, x FA
0.0429, coverage 296/296), ES PASS (0.0883 ≤0.095). But vs matched controls
the effect is material: DE Δ −0.0226 [−0.0335,−0.0122] vs SEQREP and
−0.0217 vs SEQANCH (eos-anchor-only), i.e. residual DE loss ~60% below every
prior preservation screen (+0.032…+0.037). Telemetry: λ_vel=1.0 contributes
only ~0.9% of late-training flow loss (weighted ratio median 0.0090) — the
dose is far from saturation. Residual DE regression is diffuse (other
subs 78%), not ç|x-specific.

Arms (s11 screen first; envelope justification: result-motivated dose
response + independent seed confirmation of a measured partial effect):
- **SEQDIST2 (dgx)**: exact SEQDIST recipe with `--anchor-vel-weight 2.0`
  (single-variable dose escalation). Gates as §37. Decision: if DE Δ
  improves monotonically vs λ=1.0 without ES loss (ES ≤0.095), escalate to
  λ=4 screen; if DE Δ stalls or ES degrades, the operating point is near
  λ=1–2 and selective-distillation design (per-regime/per-subgroup) follows.
- **SEQDIST-S23 (dgx2)**: exact SEQDIST recipe, parent DEACQ-S23@500, seed
  23, λ=1.0. Purpose: seed replication of the partial effect (paired DE Δ
  vs s23 parent; §37's s23-confirm-only-on-pass is amended here because the
  s11 effect vs matched controls is CI-excluding-zero while gates fail on
  margins — recorded deviation, not a gate weakening: §37 gates stand for
  any promotion claim).
- **EOSPIPE (dgx2, after SEQDIST-S23)**: head-silenced dumps of SEQDIST-S11
  EMA on PV11/PV29/DE11 panels (entry drafts
  `reviews/20261217_eospipe/EOSPIPE_SEQDIST_DUMP_ENTRIES_20261217.json`),
  then official eos_repair diagnose→fit→validate→export on CPU; post-repair
  free-running PV+DE gens queued only after export exists. Tool stays
  Experimental; no promotion on caps alone (full §43-style gates on the
  derived checkpoint: calibrated caps, macro Δ, DE PER guard).
Third cumulative acquisition (DE→ES→PT-distill) is designed but NOT queued:
it fires only if a λ operating point passes §37 DE/ES gates on s11.

**SEQDIST2/s23 READ OUT (2026-12-17 night; `reviews/20261217_seqdist2/REPORT.md`):**
λ=2 branch = STALLS per DESIGN §1 (λ2−λ1 DE paired +0.0007 [−0.0074,+0.0093];
ES 0.0933 pass at 0.0017 margin; ç FA fails by one token on the real rule).
No λ=4; operating point λ=1.0. SEQDIST-S23 λ=1 replicates the vs-parent DE
regression (+0.0139 [+0.0057,+0.0223]) but PV caps valid-only 9 vs parent 0
FAIL. Next per DESIGN §2 rank-1: **SEQDISTNULL** (exact SEQDIST recipe +
`--anchor-vel-null-prob 0.5`, λ_vel=1.0; 6-step GPU smoke PASS — fork
anchor_vel exactly 0.0, null fraction ≈0.5 active). Gates as §37. Rank-2
(d1) final-z anchor arm waits for the zero-GPU `anchor_z` calibration from
SEQDIST telemetry (target w_z·anchor_z ≈0.01–0.02×flow).
**SEQDISTZ (dgx2, queued behind EOSPIPE dumps)**: exact SEQDIST recipe +
`--anchor-z-weight 0.5` (calibration: SEQDIST late-median anchor_z 0.0081,
flow 0.301 ⇒ w_z=0.5 ⇒ ≈0.013×flow, inside the DESIGN §2 band; flag exists
in r8 CLI, default 0). Gates as §37. EOSPIPE: official-tool CPU pipeline on
SEQDIST-S11 dumps (diagnose→label→fit→validate; export only on validate
PASS) — tool remains Experimental.

## 46. Rule-0 diagnostic (conditional) + T3 share screen (PREREGISTERED 2026-12-17 night; stage VELDIST8)

Per Neon #9 (Q2/Q3; `reviews/20261217_neon9/RECONCILIATION.md`):
- **Rule-0 (fires only if SEQDISTNULL and SEQZ1 both stall):** generate +
  score DEACQ-S11 (parent) vs SEQDIST-S11 (λ=1) on a deterministic
  100-utterance sample drawn from the DE slice of the seqrep replay
  manifest (the in-pool DE rows the anchor actually trains on; ~0.3
  GPU-h, zero trainer code). Decision: in-pool paired DE Δ <+0.005 ⇒
  residual is out-of-pool generalisation ⇒ zero-code broadened
  general-DE replay manifest screen next; Δ ≥+0.010 ⇒ anchoring itself
  insufficient in-pool ⇒ per-language reweighted anchor screen (variant
  b, acquire3-only change + new trainer revision + review) or PhaseA2
  audit first. Entries drafted, queued only on the plateau branch.
- **Third acquisition:** promotable DE→ES→PT chain remains gated on §37
  DE/ES pass AND parent PV caps ≤3 valid-only (Neon Q4 two-tier rule;
  D1-derived checkpoints never parents). A quarantined diagnostic-only
  compounding probe may fire on the plateau branch after Rule-0; never
  promoted, caps a primary readout.
- **T3-SHARE (dgx, queued immediately; stage VELDIST8 with all anchor
  flags off = r7-equivalent behaviour, test-pinned bit-identity):** B3
  recipe with fragment donor at `--donor-share 0.5` (between T3@1× 0.25
  and T3-C2 0.75), seed 11, parent W2-HYBRID@8000 EMA. Evals FR500-full,
  FR-frag, PV500 @500. Gates: PV caps ≤4 AND FR PER Δ vs B3 ≤+0.010
  (a strictly better tradeoff point than C2's caps 5/6 at PER
  +0.011/+0.024, or T3@1× caps 3/2 at PER +0.040). Falsifier: caps ≥8
  or FR Δ >+0.02 ⇒ no share point dominates; fragment line closes at
  the measured tradeoff curve.

**§46 ADDENDUM — replay-language defect (MEASURED 2026-12-17 night,
coordinator-verified on worker configs):** every §37-family arm
(SEQREP, SEQANCH, SEQDIST, SEQDIST2, SEQDISTNULL, SEQZ1) ran with the
trainer default `--replay-languages en,it,hi,xh,yo,sw,cs`; the DE slice
of `replay_mixed.jsonl` (724 of 2824 rows; `replay_rows=2099`, zero `de`
in `replay_rows_by_language` in all four configs read) NEVER entered
training or anchoring. Consequences: (i) §37's DE-capability-replay
hypothesis is UNTESTED — the recorded "falsification" is INVALID and is
superseded by this addendum (matched comparisons among the arms remain
valid on the effective PV-only replay); (ii) velocity-distillation gains
are measured on PV-replay rows only; (iii) Rule-0 as designed in Neon #9
(rows the anchor trains on) is void for DE and is NOT queued — its
prepared in-pool panel (reviews/20261217_rule0/) is retained as a
secondary eval for the corrected arm. **SEQDIST-DEREPLAY screen (dgx):**
exact SEQDIST λ=1 recipe + `--replay-languages en,it,hi,xh,yo,sw,cs,de`
(single-variable correction; DE rows then enter replay AND velocity
anchoring). Gates as §37. This supersedes Rule-0 as the next screen
under every NULL/Z branch.

## 47. Asymmetric run_train.sh on dgx2 + clean attribution arms (2026-12-17 night)

MEASURED: dgx2's deployed `standalone/run_train.sh` (b0567aea…) hard-coded
the replay manifest to r9pool7s, ignoring `UPB_REPLAY_MANIFEST`
(repo/dgx 84dcd9bf… honours it; identical `run.sh` everywhere). Fixed
2026-12-17 by symmetric deployment (dgx2 idle, hash-verified); ledger
finding SEQ46-02. Retrospective scope: trainings whose entries intended
the default r9pool7s replay are unaffected; intent-deviating arms are
SEQDIST-S23 (ran r9pool7s, not the §45 seqrep recipe) and SEQZ1 (r9pool7s
+ anchor_z 0.5 — passes §37 clauses as run but anchor_z attribution
INCONCLUSIVE, `reviews/20261217_seqz_t3sh/REPORT.md`).

Clean arms queued (exact SEQDIST λ=1 seqrep recipe unless stated; DE
excluded from replay_languages to match the λ1 effective config):
- **SEQZ2 (dgx2)**: + `--anchor-z-weight 0.5` only ⇒ isolates anchor_z vs λ1.
- **SEQDIST-S23-clean (dgx2, behind SEQZ2)**: λ=1 seed 23 exact recipe ⇒
  s23 replication of the vs-parent residual AND the matched-control basis.
- **SEQREP-S23-clean (dgx, after SEQQDEREPLAY)**: no-velocity matched
  control at s23 ⇒ verifies the distillation gain across seeds (Neon #9
  Q5.3). Gates as §37 throughout.

**SEQQDEREPLAY s11 READ OUT (`reviews/20261217_seqdereplay/REPORT.md`):**
DE vs parent −0.0005 [−0.0047,+0.0036] (retention loss eliminated); vs λ1
−0.0149 CI<0; ES 0.0899 PASS; PV macro CI-upper +0.0148 PASS; ç PASS;
**PV caps valid-only 5 FAIL (sole failing §37 clause)**. Capability replay
SUPPORTED for the tested combined form (s11). §48 addendum:
**SEQQDEREPLAY2 (dgx, queued)**: exact SEQQDEREPLAY recipe with
`--anchor-vel-weight 2.0` (single variable; λ=2 previously cut PV caps
4→2 on the broken replay) aimed at the caps clause. Gates as §37
including caps ≤3. SEQQDEREPLAY s23 confirmation queued on dgx2 (§47
chain tail).

## 49. Step-3 cumulative (DE→ES→PT) + EXP contrast panel (PREREGISTERED 2026-12-18 night; stage VELDIST8)

**SEQQDEREPLAY2/s23 READ OUT (`reviews/20261217_dereplay2/REPORT.md`):**
λ=1 DE-inclusive replay replicates ZERO DE retention loss across seeds
(s11 −0.0005 [−0.0047,+0.0036]; s23 −0.0012 [−0.0074,+0.0049]); caps
valid-only s11 5 FAIL / s23 3 PASS-at-bound; λ=2 s11 caps 0 PASS but ç FA
fails both rules. No arm passes all §37 clauses as written.
**Contrast chain independently reviewed (`reviews/20261218_cxreview/REPORT.md`):**
recall QUOTABLE; absolute FA at n=70 NOT quotable as a promotion gate
(4/5 arms flip within ±0.3 threshold; both parents fail the real rule);
paired FA (McNemar + cluster CIs) quotable and shows no arm measurably
worse than its matched parent. §37 verdicts unchanged retroactively.

- **SEQSTEP3 (dgx2)**: third cumulative step. Parent SEQQDEREPLAY-S23
  EMA (caps-3 arm; sha 3f60f352…), PT donor share 0.25 (PTACQ config),
  500 steps seed 23, λ_vel=1.0 + eos anchor 0.01, replay = deterministic
  DE+ES+PV manifest (`reviews/20261218_step3prep/`, 3065 rows, zero
  eval overlap measured), `--replay-languages en,it,hi,xh,yo,sw,cs,de,es`.
  Evals DE500/ES500/PT500/PV500. Readout: retention Δ per language vs
  step-2 parent (paired), PT acquisition vs floor/FS0, caps. Diagnostic
  cumulative evidence; promotion still requires the §37-family gates on
  the step-3 checkpoint itself.
- **EXP panel (dgx, gen-only)**: 274 duration-matched eval-reader files
  disjoint from eval100 (210 x tokens; `reviews/20261218_cxreview/` §5).
  Generations for DEACQ-S11 (parent) + SEQQDEREPLAY-λ1 s11 (arm) with
  matched texts; locked primary rule = codec threshold −3.7168
  (codec-domain generations; both parents pass it), real rule −3.8497 as
  sensitivity. Gate form per cxreview §6 dual reporting (absolute on EXP
  ≤10/210 FA + paired ΔFA/recall with McNemar + file/speaker cluster CIs);
  locked before EXP scoring.

**Step-3/EXP READ OUT (`reviews/20261218_step3readout/REPORT.md`):**
SEQSTEP3-S23 retains DE (−0.0023 [−0.0081,+0.0034]) and ES (+0.0015
[−0.0073,+0.0094]) vs step-2 parent and acquires PT (0.2416, §39-form
PASS); PV macro PASS-analog, caps valid-only 5 vs parent 3 (FAIL-analog
by 2). EXP: arm passes absolute ç gate on EXP under both rules (codec FA
4/210 primary, real 6/210), parent passes codec (5/210); paired ΔFA
−0.0048, no measurable worsening. §50 addendum: **SEQSTEP3-S11 (dgx)**
second-seed lineage replication (parent SEQQDEREPLAY λ1 s11, same replay
manifest sha b415a6e4…), and **SEQREPLAYC-S11 (dgx2)**: plain corrected
replay attribution control (DE-inclusive replay, velocity+eos anchors
off, otherwise exact SEQQDEREPLAY recipe) — separates flow-replay from
distillation contributions to the step-2 gain. Gates as §37/§39 analogs.

**Step3-S11 + attribution READ OUT (`reviews/20261218_step3s11/REPORT.md`):**
DE (+0.0005) and PT (0.2405) replicate s23; ES marginal (+0.0079, CI-upper
0.0025 under bound); **PV does not seed-replicate** (macro CI-upper
+0.0237 FAIL-analog; caps valid 12 vs parent 5). Plain corrected replay
(SEQREPLAYC) carries ~71% of the step-2 DE gain point-wise; anchor
residual −0.0043 inconclusive. §51 addendum: **SEQSTEP3L2-S11 (dgx)**:
exact SEQSTEP3-S11 recipe with `--anchor-vel-weight 2.0` (λ=2 cured PV
caps 5→0 at step 2 s11) — tests caps cure at step 3 on the failing s11
lineage. Gates: PV caps valid-only ≤3 and macro CI-upper ≤+0.020, DE/ES
retention analogs, PT §39-form. ç cell on EXP panel for any λ2 candidate
before promotion use (n=70 FA resolution insufficient, cxreview).

## 52. SEQTRIM corrected screen (PREREGISTERED 2026-12-18; stage VELDIST8)

**SEQSTEP3L2 READ OUT (`reviews/20261218_step3l2/REPORT.md`):** PV macro
repaired (CI-upper +0.0164 PASS) but caps valid-only 11 FAIL — λ2 cure
does not replicate at step 3. **SEQTRIM (dgx)**: exact SEQQDEREPLAY λ=1
recipe with §44-trimmed donor+replay manifests (builder
`experiments/r9/build_trim_manifests.py` mirroring the measured TRIM
treatment: `stit.audio.analyze` energy-end+0.15s, trim iff trail>0.25s;
two-build byte-identical, shas 0ea6b94f/c047bd4d). Single variable =
target-end trimming. Gates §37 incl caps ≤3. Retrospective audit
(`reviews/20261218_retro46/`): TRIM-S23 was donor-only trimmed
(SEQ46-02) — §44 two-seed reading INCONCLUSIVE, s11 fully treated only
(ledger SEQ46-03).

## 53. Scalable replay screens + cumulative gates (PREREGISTERED 2026-12-18 per Neon #10)

- **SEQDEREPLAY-PROP25-S11 (dgx2)**: exact SEQQDEREPLAY recipe with a
  deterministic 25% proportional stratified replay pool (M≈646 of the
  2583 effective rows; selection by sha256(filename) within language),
  matched 3000 draws. Endpoint: paired DE Δ CI-upper ≤+0.020, ES ≤0.095,
  PV macro CI-upper ≤+0.020, caps reported; EXP ç if DE passes.
  Branch: PASS → 10% screen + coverage-selected 25% (Q1d); FAIL →
  coverage-selected 25% next. No λ variation (λ=2 falsified at step 3).
- **Cumulative anti-ratchet gates (adopted):** every step-k readout also
  reports Δ vs the frozen step-0/step-2 anchors, not only vs immediate
  parent. Fixed-size pool (M≤3000) is the default scaling hypothesis;
  draw-share dilution is the named limit (Neon Q2).
- **0-GPU-h CPU triage bundle (parallel):** Type-A/B cap decomposition,
  paired eos_margin trajectories step1→2→3, manifest trailing-silence
  audit, ç RECALL on existing SEQREPLAYC/SEQSTEP3 DE500 wavs,
  eos_repair pooling audit (Neon Q3/Q5 items).

**SEQTRIM/PROP25/EXP23 READ OUT (`reviews/20261218_trimprop/REPORT.md`):**
SEQTRIM §37 PASS (soft ES leg: pooled-form pass, mean-utt would fail) —
PV caps valid-only **0** vs λ1's 5, DE retention intact (+0.0022, CI∋0 vs
λ1), ç recall 226/226. PROP25 (647-row pool, trainer-effective 629)
§53-branch PASS — DE CI-upper +0.0081, PV caps 0, ES both forms pass.
EXP23 replicates s11 under locked codec rule (arm FA 9/210, parent
7/210; real-rule sensitivity inconclusive-form). Triage: caps are
Type-A silent-tail (53/53 valid), margins flat across steps (no
monotonic erosion), manifest trails >0.25s in 69–97% of rows.
§54 addendum (queued): **SEQSTEP3TRIM-S11 (dgx)** — step-3 from SEQTRIM
parent, trimmed dees replay (PT donor untrimmed, scoped); **SEQTRIM-S23
(dgx)** seed confirmation; **SEQPROP10 (dgx2)** — 10% proportional pool
minimum-replay probe. COV25 queued dgx2 (§53 screen 2).

**COV25/PROP10/STEP3TRIM READ OUT (`reviews/20261218_covprop/REPORT.md`):**
coverage selection does NOT beat proportional at equal rows (DE
COV−PROP −0.0004 ∋0; PV caps 8 vs 0 against coverage despite +20.8%
duration favouring it). PROP10 FAILS (effective de dose 5.4% after
prompt-drops; DE CI-upper +0.0206, PV macro fail) — frontier for
as-built proportional ∈ (10%,25%]. STEP3TRIM: PER carries (DE/ES
retention PASS, PT 0.2253 §39-form PASS), caps valid-only 6 — halved
vs untrimmed step3 (12) but cure does not hold at step 3 (PT donor was
untrimmed). §55 addendum (queued): **SEQPROP25L0 (dgx2)** — PROP25
pool with anchors OFF (distillation marginal value under compression);
**SEQSTEP3TRIM2 (dgx, after trim4prep)** — step-3 TRIM with PT donor
also trimmed; **SEQPROP10P (dgx2, after prop10p prep)** — prompt-aware
10% pool (effective counts targeted, simulation-validated builder).
Exposure contract APPROVED on re-review (deploy conditions §5;
authoritative gates must not use --allow-unpinned-run-train).

## 56. Step-4 diagnostic Arabic (PREREGISTERED 2026-12-19 per Neon #12; stage VELDIST8; GPU QUEUE HELD pending licence capture)

**STEP3TRIM25P pair READ OUT (`reviews/20261218_trim25pread/`):** s23
passes every gated leg; s11 fails only ES absolute (+0.0005 pooled).
**STEP3TRIM25P-S47:** all legs PASS (DE cumulative margin 0.0003).
**SEQTRIM-S47:** caps cure replicates third seed (0); PV-macro FAIL-form
by 0.0015 (sw-driven). **Prompt audit:** H2a unsupported, H2b falsified,
caps are generation-seed sensitive (seed47 replicates seed29 counts).
Screen: ARFS0 zero-shot (`--unknown-language null`) then
**SEQSTEP4AR-S23 (dgx2)**: parent TRIM25P-S23, donor = trimmed
vowel-written CV17-ar subset (10,074 rows), replay = full trimmed
PV+DE+ES+PT union (3,021 pool / ~3,018 eff., cap 4000), λ_vel=1.0,
anchor_eos 0.01, 500 steps seed 23. Gates (Neon #12 forms): dual-bulk
retention vs parent AND frozen anchors (DEACQ-S23 DE/PV, SEQTRIM-S23
ES, TRIM25P-S23 PT), catastrophic-loop companion, joint PV caps
(pooled ≤5/180 AND each-seed ≤3/60 over gen seeds {11,29,47}),
per-panel caps guardrails, AR acquisition (≤floor+0.05 on expanded
primary tier + paired < ARFS0 + q|k/ʕ|ħ probe legs). DIAGNOSTIC label;
no promotion. Queue fires only after CC0 licence-text capture
(owner commands in reviews/20261219_arprobe) — entries drafted in
reviews/20261219_step4entries.

**§56.1 addendum (2026-12-19, coordinator pass; licence closed + entries v2):**
licence precondition CLOSED as RECORDED — Mozilla Common Voice Legal Terms
in force at CV17.0 release (2018-11-30 ed., link-updated 2022-04-14,
mozilla/legal-docs @1976adb) captured with hashes; edition timeline proves
no intervening edition; donor receipt `licence_status` upgraded on both
workers (backups kept), `upb_guard_donor` re-probed EXIT=0 on the exact
TRAIN inputs, guard code unchanged (`reviews/20261219_licence/`).
Entries v2 (`reviews/20261219_step4prep2/`, 15 entries, sha `6c5b07ac…`):
v1 13 byte-cloned + PV47 GEN/SCORE pair cloned from the PASS T25PV47
precedent (`depends=[TRAIN]`) so the joint caps gate is measurable;
preflight plain+exposure PASS / negative-control FAIL as required;
charge 2.40 gpu_h (stage-estimates ~3.10). Probe legs (`q|k` provisional
form, `ʕ|ħ` quotable form; `ħ|h`/`sˤ` diagnostic-only per codec tier) run
as post-hoc CPU scoring on dgx over the generated AR500/ARFS0 wavs
(design in the prep2 report §3). Queue order: ARFS0 pair first, outputs
read (fallback rows = 60 expected), then TRAIN + DE/ES/PT/AR500/PV500/
PV47 pairs. Budget at queue: 190.2/380 used (fresh guard 2026-12-19).

## 57. PT nasal causal patching (PREREGISTERED 2026-12-19 from reviews/20261218_ptreview section 4; inference-only, derived generations)

Question: does the nasalisation representation act causally in the
generator, or is it probe-visible only (ptreview claim 2, untested)?
Design (ptreview §4 verbatim scope): same-checkpoint activation patching
on nasal/oral minimal pairs from the PT eval panel (rows containing ɐ̃;
host twin ɐ, single-segment difference, `__base`/`__replace*` suffix
convention for `activation_capture.select_pairs`), ~15 pairs.
Checkpoint: SEQSTEP3TRIM25P-S11 on dgx (PT retained 0.240; nasal marking
retained at this lineage per step-3 readout). Sites:
transformer.layers.6/12/18; α ∈ {0, 0.5, 1}; directions mod→host
(creation) and host→mod (abolition); α=0 null must reproduce unpatched
bit-for-bit per the tool's reading rules. Readout: frozen PT nasal legs
(`pt_hidden_export` + probe/posterior at R1 thresholds, unchanged);
primary endpoint paired per-token flip count (McNemar vs α=0);
integrity guard ΔPER ≤ +0.02 vs unpatched (breaching items reported as
patch artefacts, not nulls). Cross-checkpoint patching excluded (§26.1
seam discipline). Cost cap 2.0 GPU-h; one-entry-first: capture smoke
read (instrument.json/failures) before any patching entry; patching
smoke (1 pair/layer/α) read before the sweep. A null at all sites does
not prove the site carries nothing (single donor trajectory, tool
reading rule 4). No promotion/serving consequence either way.

## 58. Step-5 factored diagnostic + Track C alignment v2 (PREREGISTERED 2026-12-19; Neon #13)

Serial order, DIAGNOSTIC_ONLY throughout (no promotion path in this
section; promotion needs a separate owner-GO entry).
**Stage 0 (caps mechanism, CPU+EOS dumps, RUNNING):** eos_repair
diagnose on SEQSTEP4AR-S23 dumps PV{11,29,47}/PT{11,29}/AR11 vs parent
continuous eos_margin; trimming-parity audit DONE (donor trails SHORTER
than replay — donor-untrimmed hypothesis falsified,
reviews/20261219_neon13). Hard gate: no step-5 training until Stage 0
classifies caps (Type-A head drift vs regime split vs variance).
**Stage 1 (conditional):** head-only fit+validate per regime incl.
healthy control, ONLY if Stage 0 = PATHOLOGY; derived checkpoint is a
diagnostic artifact, never silently promoted.
**Stage 2 (factored arms from TRIM25P-S23, matched replay/seed/panel):**
A1 pure dose — 1000 steps share 0.25 standard CV17-ar donor;
A2 q-enriched — 500 steps share 0.25 curated q+k+ʕ-balanced AR slice
(donor purity verified: real [q] recall 1.0; generated AUC 0.525 =
genuine gap). Gates (unchanged thresholds): retention dual-bulk
DE/ES/PT/PV vs parent+anchors; joint PV caps pooled ≤5/180 AND each
≤3/60; Δcaps ≤+2; loops 0; AR PER ≤floor+0.05 + paired < parent
zero-shot; ʕ|ħ recall ≥0.90 FA ≤0.05 retained; q|k pass = recall ≥0.40
or Δrecall ≥+0.30 (CI-lo ≥+0.20) AND twin k FA ≤0.15 AND AUC ≥0.75
(all PROVISIONAL-form until codec tier upgrades). Stopping: caps fail
in both arms after Stage 0/1, or any ancestor dual-bulk fail, or
diagnostic cap 8 GPU-h reached → halt cumulative AR line, document,
fall to mechanism work. **Track C v2 (independent serial track):**
clean-separation funnel over all 88 ɐ̃ pool pairs (capture-all on
TRIM25P-S11, classify clean host/mod separation at frozen legs), then
target-span patching (existing frame_range + fail-closed onset/span
checks from capture alignment) with mismatched-donor and off-window
falsifiers; encoder_output site only after n≥10 clean-separated pairs
(Neon #13 Q4). §57 claims stay at continuous-modulation provisional.

**Stage-2 outcome (2026-12-20, `reviews/20261219_step5read/REPORT.md` +
`REVIEW.md`):** both arms DIAGNOSTIC, no promotion. Retention dual-bulk
FAIL on PT in both arms (A1 pooled Δ +0.0096 CI-up +0.0234 — pooled leg
only; A2 +0.0226 CI-up +0.0394 — both legs), DE/ES/PV PASS under the
corrected registered forms (Q3 winsor inside resamples; PV valid-only
unit-level — independent review F1–F3, recomputed VALID). Caps: A2 PASS
2/180; A1 FAIL 6/180 (>5, spread 1/2/3, no s29 spike). AR PER PASS both
(A1 0.2708, A2 0.2798 vs bound 0.315; paired vs ARFS0 CI<0). Probe q|k:
both arms recall **0.241 (13/54)**, Δrecall +0.185 with speaker-cluster
CI excluding 0 (A1 [0.080,0.286], A2 [0.063,0.318]), AUC 0.663/0.696 —
partial acquisition, every §58 pass form FAILs (recall ≥0.40, Δ ≥+0.30 /
CI-lo ≥+0.20, FA ≤0.15 point for A2, AUC ≥0.75). ʕ|ħ at parent level
(0.892) but below the literal ≥0.90 retained form. Loops 0 everywhere.
Stopping rule check: caps did not fail in both arms; PT dual-bulk fails
in both arms (ancestor leg) → cumulative AR line halts for promotion
purposes; next design (§59) must treat PT protection and q exposure
response jointly. Budget 112.0/380 (guard local sums, 01:34Z).

## 59. Factored discrimination diagnostic (PREREGISTERED 2026-12-20; Neon #14)

DIAGNOSTIC_ONLY / MECHANISM_DISCRIMINATION throughout; promotion stays
HALTED per §58 stopping rule (ancestor PT dual-bulk fail in both arms).
Hard cap **5.0 GPU-h** cumulative for this section (expected 3.0–4.5);
budget at preregistration 112.0/380. Receipts:
`reviews/20261220_neon14/` (prompt, answer, reconciliation, Stage-0
audit). Serial stages; a stage's GPU entries queue only after the
previous stage's readouts are recorded, except B1/B2 trains which are
factored against existing arms and may run in parallel with Stage-1
inference entries on the other worker.

**Stage 0 (CPU, DONE 2026-12-20, 0 GPU-h):** q hit-overlap 7/13 shared
(not one easy subset); marked-score medians shift −14.2 → −8.9 (A1) /
−4.0 (A2) vs threshold 0 (partial separation, not threshold artifact);
PT erosion is substitution-dominated under enrichment (A2 Δsub +190 of
+283 excess edits) with zero truncated hypotheses — drift, not
early-stop. Expected [q] exposures ~664 (step-4) / ~1328 (A1) /
~818 (A2): A1 sees ~1.6× A2's at identical recall. Code fixes per
Neon #14 Q4 applied and recomputed (gates unchanged, v2 hashes in
step5 REPORT §5).

**Stage 1 (inference-only, ~0.5–1.7 GPU-h depending on dump scope):**
continuous EOS diagnose on parent TRIM25P-S23 + A1 + A2 (PV500/PT500
panels) and +5 fresh PV generation seeds on A1/A2 (8 gen-seeds total
per checkpoint for caps). Decision rule (Neon Q3): A2 PV late-stop
≥35% OR 8-seed cap rate ≥2.0% → 2/180 was sampling variance on shared
pathology → caps route to dedicated EOS mechanism work, no recipe
claims; A2 late-stop −15pp vs A1/step-4 (CI excl. 0) AND 8-seed cap
rate ≤1.5% → genuine checkpoint effect → 2nd train seed before any
recipe claim (in §60, not here).

**Stage 2 (factored training from TRIM25P-S23, seed s23, matched
replay/panel/gates; donor = enriched slice sha `0ed4037e…`):**
- **B1 (dgx):** 1000 steps enriched, standard replay (factorial
  completion cell {500,1000}×{natural,enriched}).
- **B2 (dgx2):** 500 steps enriched + PT replay-share boost ×3
  (PT 196→588 rows of 3413, share 6.5%→17.2% ≈ DE-level share; donor
  share 0.25 unchanged) — matched control vs A2 (only replay PT weight
  changes).
- **B3 (conditional, gated on B1/B2 readout):** B1 clears q AND B2
  rescues PT → B3a 1000-step enriched + PT boost (~1.0 GPU-h). B1
  stalls on q → B3b 2000-step natural (~1.8–2.0 GPU-h). B2 fails PT →
  no B3a; halt enrichment sweeps.

**Gate declarations (prospective amendments per Neon #14 Q4; §58
record stands unrewritten):** retention dual-bulk Q3 form with Type-7
percentile pinned, vs parent AND frozen anchors incl. ANCHOR_PT,
conjunctive (any PT fail = arm cannot support promotion design);
PV valid-only seed-matched unit contract (fail-closed asserts),
caps pooled ≤5/180 AND each ≤3/60 on the standard 3-gen-seed panel;
AR criterion computed in code (≤ floor+0.05 both estimators AND
paired CI<0 vs ARFS0); q pass = recall ≥0.40 OR Δrecall ≥+0.30
(speaker-cluster CI-lo ≥+0.20), AND FA point ≤0.15 AND cluster
CI-up ≤0.25, AND AUC ≥0.75; ʕ retained = Δrecall vs parent ≥−0.03
AND cluster CI-lo ≥−0.08, floor recall ≥0.85, AUC ≥0.90, FA point
≤0.15/CI-up ≤0.25; loops (Q3 companion) = 0 required. Mandatory
PT Ins/Del/Sub + EOS-bounds breakdown alongside (q recall, AUC, FA).

**Branching (Neon Q5, adopted):** license a §60 promotion-candidate
DESIGN only if some arm clears the q form AND PT dual-bulk PASSes
with PT boost AND Stage-1 caps/EOS controlled (8-seed rate ≤2.0%,
not degraded vs parent) — §60 must still add ≥2 train seeds.
q+PT succeed but Stage-1 confirms persistent pathology (PV late-stop
≥35%) → dedicated EOS mechanism track, AR recipe frozen. B1+B3b both
stall (recall <0.33/AUC ≤0.72), or q rises only via FA>0.20 at flat
AUC, or B2 cannot restore PT without breaking DE/ES/PV → close
cumulative Track-S AR line to Track C + EOS mechanism work.

**Outcome so far (2026-12-20, `reviews/20261220_neon14/REPORT.md`):**
B2 PT boost ×3 ineffective (PT dual FAIL +0.0214 pooled, substitution-
dominated erosion unchanged) → no B3a. B1 factorial cell stalls on q
(0.185, AUC 0.636; factorial cells 0.074/0.241/0.241/0.185 — no monotone
dose or enrichment effect within single-seed noise) and fails PT
marginally both legs + caps 6/180. Stage-1 caps at 8 gen-seeds: A1
26/480 (5.4%), A2 18/480 (3.75%) distinct-seed — Neon Q3 rule fired:
§58 A2 caps PASS was sampling variance (fresh-seed spikes 59/61 in
both arms). EOS diagnose: parent/A1/A2 all EOS_PATHOLOGY (PV late-stop
50.0%/44.1%/46.0%) — inherited pathology, caps routed to the dedicated
EOS mechanism track. B3b (2000-step natural) completes the fork:
PT dual PASS with improvement (pooled −0.0094), AR PER best (0.2588),
caps PASS 4/180 standard panel, q near-miss (recall 0.370, Δ +0.315
CI-lo +0.154, AUC 0.873, FA 0.000 — form fails recall-point and CI-lo
legs only), ʕ retained-form PASS (0.938). §60 design NOT licensed
(q form incomplete, B3b caps/EOS unmeasured at 8 seeds, one train
seed); promotion remains halted. Factorial reading: natural dose
monotone-ish .074→.241→.370; enrichment never beneficial, PT-damaging
at 500 steps, unrescued by ×3 replay boost.

## 60. B3 replication + dose curve + B3b EOS completion (PREREGISTERED 2026-12-20)

DIAGNOSTIC_ONLY. Budget reconciled 184.43/380 entry-wall
(`reviews/20261220_budget/`); §60 envelope cap 5.0 GPU-h (expected
~3.8). No promotion decision in this section regardless of outcome.
Gate forms unchanged from §59 declarations (Q3 Type-7, PV valid-only
seed-matched, AR criterion in code, q form, ʕ retained form, loops 0).
Enrichment and replay-share boost lines stay closed (no new
discriminating hypothesis).

**Arm R1 (dgx):** B3 recipe replicated on train seed 11 — parent
TRIM25P-S23, 2000 steps natural donor, standard replay,
**save-every 500** (checkpoint_000500/001000/001500/002000 preserved).
Full panels (DE/ES/PT/AR/PV500/PV47 gens+scores) at ckpt_002000;
AR500 gens+scores at ckpt_000500/001000/001500 (dose curve: AR PER +
probe q/ʕ at 500/1000/1500/2000). Decision: R1 replicates B3b (PT dual
PASS AND q recall ≥0.33 AND AUC ≥0.80) → natural-dose consolidation
real, design §61 dose extension (3000 steps) + second-seed already in
hand; R1 PT dual FAIL or q recall <0.15 → B3b was a seed fluctuation,
close the dose line and document; intermediate (PT PASS, q
0.15–0.33) → dose plateau, stop dose escalation.

**B3b completion (dgx2, ckpt sha `43a46714e6fd160c3c9afa07c383cf157a7f239bf292d199e53b7dd35b161861`):** EOS dumps PV11/PT11 +
diagnose; caps at 5 fresh PV gen-seeds (53/59/61/67/71) with the
expect-glob rename defect fixed in the builder (asserted). Decision
input to §61 only: B3b 8-seed caps rate and PV late-stop reported
against parent/A1/A2 (50.0/44.1/46.0%) — no recipe claim from one seed.

**Defect-class controls (steer §8):** builders assert seed-glob/expect
consistency and checkpoint-step consistency fail-closed; the §59
PV47S expect-glob defect (INCONCLUSIVE gens, manual scores) is the
regression case. Entry-preflight enhancement for seed-glob checks is
deferred to §61 with its own review (trainer-adjacent surface).

**Outcome (2026-12-20, `reviews/20261220_s60/REPORT.md`):** R1 seed-11
endpoint MET the replicate criterion — PT dual PASS (pooled +0.0020),
AR criterion PASS (0.2594 ≈ B3b 0.2588), q recall .352 (Δ +.296,
CI-lo +.177), AUC .852, FA .055; ʕ retained PASS (.969). Two seeds
agree: natural-dose consolidation is real, not seed fluctuation.
q full §59 form still fails recall-point (≥.40) and CI-lo (≥+.20)
legs on both seeds; promotion remains halted. Dose curve:
--save-every is a step LIST (builder defect; run1 saved {500,2000},
curve GENs failed closed) — R1B retrain with the corrected list is
running; curve (R1B): q .074→.241→.296→.333 at 500/1000/1500/2000, AUC
.548→.833, ΔCI-lo monotone rising, FA flat, ʕ stable — still
rising at 2000 (decelerating), §61.4 condition met. B3b EOS
completion: PV late .360 (lowest arm), PT premature .304 (worst),
caps8 19/840 (2.26%) — `reviews/20261220_eos_cpu/B3B_EOS.md`.

## 61. Mechanism diagnostics: Track C falsifier, Q5 gradient probe, EOS target-end-truth (PREREGISTERED 2026-12-20; conditional arms)

DIAGNOSTIC_ONLY throughout; no promotion decision in this section.
Budget: reconciled 184.43/380 entry-wall at §60 launch; §61 envelope
cap 6.0 GPU-h cumulative across arms below (falsifier ~0.5, gradient
probe ~0.2, target-end-truth arm ~2.5 incl. panels if fired).
Gate forms unchanged (§59 declarations). Arms fire on their stated
conditions only; a failed precondition closes the arm, not the gate.

**61.1 Track C mismatched-donor falsifier (Neon #15 Q1 step 0).**
`donor_pairing` opt-in shipped with independent review
(`reviews/20261220_trackc/`; B1 fixed, 119 pure tests, live smoke +
bad-hash refusal on dgx2). Cells: PTACQ 2-pair pool (only captured
pairs on dgx2), both topologies × creation/abolition × layers
6/12/18 × alpha 1.0/0.5 = 24 (`FALSIFIER_DESIGN.md` there; matched
controls in PTPATCH-SWEEP-PTACQ). Decision rule fixed pre-results:
mismatched ≈ matched directional nasal effect ⇒ specificity
falsified, §57 causal claims downgraded to site-sensitivity;
mismatched ≈ null ⇒ specificity holds on this pool, scale the
falsifier to the TRIM25P captured pool on dgx after symmetric
deploy (dgx2 deployed sha `7b04fc19…`; dgx pending idle worker).
Shared-prefix + span-only Track C v2 design follows the falsifier
outcome (Neon #15 rank-1), with its own falsifiers from the start.
**Falsifier-1 read 2026-12-20: INCONCLUSIVE (instrument)** on the
PTACQ pool — no pair has both valid matched and mismatched cells
(240-frame cap breaches mirror-image), and applied mismatched cells
collapse probe scores off-manifold in both directions instead of
null or matched-like effects (`reviews/20261220_trackc/FALSIFY1_RECEIPT.md`).
Scaled TRIM25P-pool falsifier still owed (dgx deploy when idle);
shared-prefix/span-only v2 remains the principled successor.

**61.2 Q5 gradient-cosine probe (Neon #15 Q5 step 2).**
`upbn/grad_probe3.py` (reviewed, 14 tests;
`reviews/20261220_s61prep/`): deterministic plain-loss gradients at
the TRIM25P fork, AR donor vs PT/PV replay, decision rule fixed
pre-data (INTERFERENCE ≥3 layer groups below noise / ALLOCATION
share-dominance / NO_CONFLICT). Outcome orders the replay arm:
interference → consolidation/distillation branch design;
allocation-or-drift → context-diverse PT replay at matched
speech-seconds (196 rows/28 speakers today) as the next arm.
Estimand limit recorded: eval/dropout-0 fork geometry, not the
training-time distribution (recipe dropout 0.2).

**61.3 EOS target-end-truth arm (CONDITIONAL on §60 B3b diagnose).**
Fires only if B3b PV late-stop (official diagnose estimand) is in
the parent class (≥40%) — i.e. the pathology is not cured by the
natural-dose arm either. Design per
`reviews/20261220_s61prep/EOS_TET_DESIGN.md`: exact B3b recipe with
AR donor AND all replay targets trimmed at content end
(speech_bounds energy-end +0.15 s, §44 form, both-side trimming —
SEQ46-03 lesson), seed 23 matched vs B3b. Endpoints: PV late +
PT premature (diagnose), caps-8, AR/PT/DE/ES retention guards.
Falsifier: PV late unchanged ±5pp ⇒ trailing targets are not the
driver at this dose. Trimming builder + receipt + independent
review precede queueing. CPU evidence already fixed
(`reviews/20261220_eos_cpu/`): bias cure falsified, PV late
item-persistent inherited, late=fast/early=slow speech.
**Condition evaluated 2026-12-20:** B3b PV late = 36.0% (official
diagnose; parent .500 / A1 .441 / A2 .460) — below the ≥40%
condition; **§61.3 does not fire.** B3b's dominant EOS defect is PT
premature-stop 30.4% (worst arm), which trimming does not address
mechanistically (`reviews/20261220_eos_cpu/B3B_EOS.md`).

**61.4 Dose extension (CONDITIONAL on §60 tree).** 3000-step
natural-dose arm (proper LR schedule, not dead-LR continuation)
only on the §60 replicate branch (PT dual PASS AND q ≥0.33 AND
AUC ≥0.80 on R1, curve still rising 1500→2000). Plateau or
fluctuation branches close the dose line per §60. Promotion
remains halted until all five Neon #15 gates hold on a candidate
(2-seed q+PT, clean EOS/8-seed caps, capability matrix,
receipts/IPA provenance, specification review).

**§61 execution addendum (2026-12-20 night).** §61.4 fired (§60 R1
replicate MET the tree criterion; R1B curve still rising at 2000).
Matched D3a/D3b pair (Neon #16): D3a = 3000-step natural dose,
exact B3b recipe (constant LR, `lr_min_ratio=1.0` measured — not
cosine), seed 23, on dgx; D3b = same with speaker-maximized PT
replay slice (196 rows, 52 two-token speakers, seconds ratio 1.024,
eval-disjoint; receipt in `reviews/20261220_s61prep/`), on dgx2.
Enqueue incidents D3B-01..03 (wrong queue file, eos_dump mkdir
refusal, grad_probe3 ledger-gate refusal) recorded in
`reviews/20261220_s61prep/INCIDENT_D3B_ENQUEUE.md`; all failed
closed, no gate edited. Both trains RUNNING from 23:39Z.

## 62. Enlarged q panel evaluation (PREREGISTERED 2026-12-20; Neon #16)

DIAGNOSTIC_ONLY. Promotion remains HALTED; this section licenses at
most a §60-style promotion-candidate DESIGN if every §59 branching
condition holds on the enlarged panel. No §62 generation entry may
queue before the panel manifest is built, hash-frozen, and recorded
here (Neon #16: enlarged panel must be preregistered before §62
evaluation; thresholds unchanged).

**Panel.** Plain-k/q Arabic evaluation items, n ≥ 150 target items
(current §59/§60 panel: 54 common items, 24 speakers,
`r1_probe_delta.json`; recall SE ≈ 0.065 — the CI-lo leg
is under-powered at that size). Construction reuses the existing
ar-probe panel builder and item filters verbatim; only the item
count grows (next eligible items from the same eval pool, same
selection rules). Frozen manifest sha256 recorded in this section
before first generation. Speakers eval-disjoint from the AR donor
train pool (asserted by builder, receipted). GT-side twins (plain k)
included per existing panel form; FA estimand unchanged.

**Gate form (unchanged from §59, verbatim legs):** q pass = recall
≥0.40 OR Δrecall ≥+0.30 (speaker-cluster CI-lo ≥+0.20), AND FA point
≤0.15 AND cluster CI-up ≤0.25, AND AUC ≥0.75; computed by the frozen
readout (`corrected_readout.py` v2 hashes). ʕ retained form and PT
dual-bulk Q3 form also unchanged and reported alongside.

**Primary comparisons (predeclared, no seed shopping):**
1. Dose: D3a@3000 (seed 23) vs B3b@2000 (seed 23), enlarged panel.
2. Context: D3b@3000 (seed 23) vs D3a@3000 (seed 23), enlarged panel.
Secondary (reported, not decisive alone): R1 (seed 11) endpoints on
the enlarged panel; D3a/D3b intermediate checkpoints if the dose
curve legs warrant. Both train seeds reported for every checkpoint
that has them.

**Power note.** At n=150, recall SE ≈ 0.04 near 0.35; the Δrecall
CI-lo ≥+0.20 leg remains the binding constraint and is the point:
a pass must be a measurement, not a lucky draw.

**EOS legs.** PV47S multi-seed gens + caps-8 required before any
promotion-candidate design (Neon #15 gate 2); §62 diagnostic
readouts report PV47 single-seed as-is and label caps8 NOT MEASURED
where absent. EOS diagnose dumps at D3a@1000/2000/3000 and
D3b@3000 (fixed retry entries; mkdir defect per D3B-02) precede any
§62 claim about EOS state.

**Budget.** Generation + scoring only; cap 3.0 GPU-h for this
section (expected ~1.5–2.5). Budget at preregistration:
188.5/380 (guard read 2026-12-20T23:41Z, incl. 0.5 peer margin).

**§62 addendum (Neon #17, 2026-12-21; `reviews/20261221_neon17/`).**
CPU sizing done before freeze: parent p0 = 0.056, paired SD(d) =
0.505, speaker ICC rho = 0.082, DEFF = 1.11 at n=54 (optimistic —
few clusters). Pool ceiling MEASURED: the heldout written pool has
95 q-rows / 28 speakers — n≥150 and G≥40 are unreachable from it.
Panel source therefore expands to the full CV17 Arabic test split
under the same written-IPA route as the heldout pool, receipted,
speaker-disjoint from donor train, targeting n≥150, G≥40,
per-speaker cap ≤6, seeded-hash-shuffle builder ordering
(documented). Estimands: full panel AND disjoint fresh extension
side by side (extension = unpeeked confirmatory estimand; promotion
may not rest on the original 54 alone). Holm-Bonferroni 97.5% CIs
across the two primary comparisons (no fixed-sequence gatekeeper);
tie-break prefers simpler D3a unless D3b beats it on its criterion
without regressions; second-seed confirmation required if the
winner clears only via the delta leg below recall 0.40. FA=0 uses a
non-degenerate speaker-level exact bound (n_eff), not the degenerate
bootstrap CI-up = 0. MDE predeclared ≈12–14pp: arm-vs-arm CIs
spanning zero are INCONCLUSIVE, never equivalence. Sizing target
n_eff ≥110. Fallback if pool expansion slips: heldout-only panel
(≤95 items, G=28) labelled UNDER-POWERED in advance.

**Panel freeze (2026-12-21, CPU build on dgx).** Builder
`reviews/20261220_s61prep/build_s62_panel.py` (seeded hash order
`s62panel-v1`, cap 6/speaker, duration [1,15] s, audio-exists
assert; fail-closed). Manifest
`staging-step4/s62panel/s62_q_panel.jsonl` sha256
`48744a7c6e45e3a436e0aed9be5e4a695d1e2cce40c235df23801db2b7d6635a`:
**150 items / 81 speakers** (current 34 unique items / 54 marked
rows locked in; extension 116 items). Tier composition: written
44 items (34 current + 10 extension), other tiers 106 — the
written subset is reported as a continuity stratum alongside the
full panel and the disjoint extension (116 items). No §62
generation may run on any other manifest; deployment to the second
worker requires the same sha256 verified.

**§62 outcome (2026-12-21; `reviews/20261220_s61prep/D3_REPORT.md`).**
Enlarged panel (213 marked / 81 speakers): D3a@3000 recall .446
(Δ+.404, CI-lo +.338, AUC .893, FA .038) and D3b@3000 .502
(Δ+.460, CI-lo +.386, AUC .922, FA .009) pass the §59 q form on
full AND extension-only estimands; B3b passes via the delta leg
(Δ+.300, CI-lo +.226). Primary comparisons at 97.5% simultaneous
CIs: dose D3a−B3b +.103 [+.023,+.190] (real); context D3b−D3a
+.056 [−.004,+.120] (INCONCLUSIVE — tie-break selects the simpler
D3a recipe; D3b PT-retention advantage recorded). EOS diagnose on
all D3 checkpoints: EOS_PATHOLOGY throughout (PV late .42–.47,
PT premature .24–.32) — clean-EOS gate not met, promotion stays
HALTED per §59 branching (EOS mechanism track next, AR recipe
frozen at D3a-3000-natural). Seed-11 @3000 replica queued for the
two-seed gate. Endpoint-checkpoint builder defect S62-04 recorded
(first-pass endpoint cells ran @2000; corrected entries reran).

## 63. E4 duration-weighted replay + Track C anchored prefill Gate-0 (2026-12-21 night)

**E4 arm (EOS prevention, Neon #19 order).** Duration-weighted PT replay
(matched PT seconds, T3 share 41%->66%) trained seed23@3000 from the same
TRIM25P parent/recipe as D3a. Harvest (`reviews/20261221_e4harvest/`):
corrected-readout dual gates all PASS (DE/ES/PT vs parent + anchors + PV
valid + AR criterion); AR probe q|k .556/AUC .898/FA .036 identical to
D3a@3000 (.556/.880/.055), ʕ|ħ retained. Primary EOS endpoint NOT met:
PT premature 0.2381 (5/21 judged) vs D3a 0.2800 (7/25) -- two judged
items, within binomial noise; never-stop class 0/78 vs 3/84 pooled
(directionally favourable, counts too small for a claim); PV late
0.4035 vs 0.4237 (inherited, unchanged). Frozen rule: E4 not adopted
over D3a; recipe basis stays D3a-3000-natural. §62 seed-11 @3000 cell
scored (`s62_extended.json`): recall .521 full / .547 extension-only,
delta vs parent11 CI975 excludes zero on both estimands -- seed11 joins
the seed23 enlarged-panel PASS. Caps8 for D3a@3000: standard panel PASS
(4/180); 8-seed pooled 19/840 = 2.26% exceeds the <=2.0% leg -- FAIL.
Promotion remains HALTED (EOS diagnose gates + caps8 leg). Next EOS
step: trajectory-level hypotheses (duration supervision /
target-end-truth unfired conditions / temporal mechanisms), no repair
mandate. Budget on completion: 198.9/380 (both workers' guards agree).

**Track C Gate-0 (anchored prefill A1).** Capture `--prefill-capture` +
runner anchored mode implemented with independent OpenCode review
(round-1 FAIL -> fixes F1/F2/F3/F5/F7 -> round-2 PASS WITH FINDINGS;
257 pure tests). Worker smokes: alpha=0 byte-identical end-to-end (L23
and L12); L23 alpha=1 byte-identical (structural final-layer/KV null,
measured); L12 alpha=1 reaches audio. Gate-0a (PTACQ pool): machinery
verified panel-wide, phonetic readout INCONCLUSIVE (instrument:
host baseline already nasal-side on frozen probe). Gate-0b (TRIM25P
pool, 15 pairs): rule met at L12 -- frozen-leg median delta monotone
in dose (0.00/+0.09/+1.15 for alpha 0/0.5/1.0) vs L0 +0.19 and L23 0.00;
falsifiers pass (distant-suffix +0.04, wrong-modifier -0.36 at L12
alpha=1). Status: diagnostic-provisional positive for anchored-prefill
A1 mediation at L12 (one checkpoint, continuous probe deltas). Next per
Neon #18 branch: A3 leave-one-pair-out composition design. Receipts:
`reviews/20261221_gate0a/`, `reviews/20261221_trackc_smoke/`,
`reviews/20261221_trackc_review/`.

## 64. EOS teacher-forced counterfactual + H8-lite gate (2026-12-22, PREREGISTERED)

Context: E6 CPU diagnostic on frozen free-running dumps
(`reviews/20261222_e6/E6_REPORT.md`): no generalizable linear
remaining-content signal in z beyond elapsed+length (partial dR2 <= 0
in 5/6 cells), EOS head orthogonal to all progress probes, no
pre-cutoff drift elevation, stop time compresses duration
(stop ~ 0.2*Tend + 0.5*Lsym). Neon EOS review branch rule: TF-clean +
drift => H2 screen; TF-fails + no remaining signal => H4 -> H8-lite.

Design (0-training diagnostic, `experiments/r9/next/tf_eos.py`):
evaluator-wrapper like `eos_dump.py`; the evaluator's own generate
loop runs unchanged except a forward hook on `flow.input_linear`
replaces the fed latent embedding from step 1 onward with the
reference utterance's GT latent (Mimi-encoded, normalized
(raw-emb_mean)/emb_std per `upbn/objective3.py`), armed per row via a
`voice_latents` wrap (disarmed during the generation-parity probe).
EOS silenced (threshold 1e9) so the full TF trajectory runs;
exact logits recorded by an `out_eos` hook and cross-verified against
the evaluator's own rounded traces (fail-closed on mismatch).
Injection stops at GT end; the tail free-runs. Classification by
`eos_replay.classify` (threshold -1.0, countdown 1, margins
early 0.1 s / late 0.6 s) against the labelled bounds in
`reviews/20261221_eosmech/D3A3000/items.jsonl` (relayed, sha in receipt).

Arms: PAR = SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt (ema);
D3A3000 = SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt (sha256
cdcf1bf10e...). Panels: pt judged (34) + pv judged (90), seed 11,
cfg 2, lang-mode true, same manifests/prompts as the S61 dumps.

Decision rules (locked before the run):
- TF-good >= 80% on both panels (both arms): H2-residual supported ->
  screen = short-rollout / latent-noise robustness training.
- TF still premature/late (good < 80% on either panel, either arm):
  H4 confirmed -> H8-lite screen (training-time auxiliary remaining-
  frames supervision from z, prediction head discarded at inference;
  separate preregistration + Neon design review before any training).
- Intermediate (60-80%): INCONCLUSIVE between H2/H4; Neon consult
  before choosing. Removing GT-length tail items (>= 240 frames cap)
  is a counted stratum, never a silent exclusion.
Falsifiers: hook-slice vs evaluator-trace mismatch aborts the entry;
armed-sequence mismatch aborts; parity probe runs hook-free.
Cost estimate <= 1.6 GPU-h total (4 entries x ~0.4), smoke entry first.
No checkpoint is modified; no gate threshold changes.

## 65. Track C A3 LOPO steering (2026-12-22, PREREGISTERED under delegated window)

Authority: `reviews/20261222_a3design/DESIGN_A3.md` (design draft) with
coordinator decisions LOCKED 2026-12-22 (delegated autonomous window):
(1) minimal Neon-faithful instantiation — LOO steering-direction
primary at L12 (cells C1-C12), weak same-site additivity C6; C13
two-span two-feature composition BLOCKED (no second-feature panel
exists; must not be relabelled); (2) symbol (CPE segment) coordinates
locked; (3) steering semantics mirror Gate-0b A1 (live + alpha*sign*
Delta at anchored prefill row, conditional row only — KV-bypass
confound carried explicitly); (4) raw-mean Delta, norms recorded, no
renormalisation; (5) thresholds locked as DESIGN sec.8 (C1 median
>= 25% of clean gap, S = median[d(C1)-d(C3)] > 0, dose monotone,
C7/C10 null bands |median| <= 0.25 x C1, N >= 12 pairs floor,
additivity band +/-0.25 x d(C1)); (6) F6 local gates absent — every
claim carries the limitation. Machinery: commit 8e80da82; independent
review PASS WITH FINDINGS (reviews/20261222_a3review/): F2/F4/F5 fixes
and the capture-side Delta builder must land before the batch; worker
smoke incl. C9 alpha=0 bit-equality gates the batch. Panel: Gate-0b
15-pair PT nasal pool, checkpoint TRIM25P-S23@500, frozen readout legs
unchanged. Cost estimate 2.2-2.4 GPU-h for 11-12 entries (Gate-0a
basis, +/-50%). A clean negative routes to the Neon #18 pivot
(mod_A<->mod_B), not to larger-N steering. Results are PROVISIONAL
until review+smoke complete; no claim ceiling above "shared direction
+ same-site additivity" on one checkpoint/one panel.

### 64b. TF v2 trimmed-GT amendment (2026-12-22, PREREGISTERED)

TF v1 result (D3A3000 pt, judged 34): good 5 / early 7 / late 22 under
content-end labels; stop_frame - gt_len median 0 (firing at reference
audio end incl. trailing silence); TF logit at Tend-1 median -13.1 for
late items vs free-run good items -8.9 (both far from threshold -1:
the head logit is spike-like, not a ramp). TF v1 therefore measures
audio-end firing under GT history, confounded by trailing silence
(gt_len/Tend median 1.15) for the sec.64 H2/H4 branch rule.
Amendment (same script + --trim-content-end flag, default off):
GT injection truncated at round(end_max*FPS) frames for judged items
(content end, audio clock); free tail after trim. Classification,
thresholds and labels unchanged. Endpoints: (i) good/early/late/never
counts on judged pt (34) and pv (90); (ii) median TF logit at
Tend-1/Tend/Tend+12. Decision: v2-good >= 80% -> head fires at stream
end when the stream ends at content end (audio-end semantics
confirmed; H8 target = remaining-to-stream-end is well-posed);
v2-good < 50% with flat logits at Tend -> head does not read
content/stream completion from GT-shaped states (H4 strengthened,
H8 design must include the head in the loop). Intermediate ->
INCONCLUSIVE, Neon decides. Smoke entry first (D3A3000 pt), then PAR
pt + pv panels as queued. No gate changes.

### 64c. TF v3 paired differential (2026-12-22, PREREGISTERED; supersedes sec.64b bands)

Neon H8 consult (reviews/20261222_neon_h8/): naive TF v2 trim is
non-discriminating by causality (pre-trim states bit-identical to v1;
post-trim free-tail firing confounds stream-end tracking with
discontinuity response). The sec.64b decision bands above are
SUPERSEDED by this paired-differential design; the v2 smoke already
run (pt11v2, counts identical to v1) stands as a descriptive data
point only. TF v1 measured results (sec.64/64b) are unchanged.

Design (tf_eos.py extensions, default off; pure helpers pinned by
tests/test_tf_eos_v3.py):
- `--trim-frac F`, F in {1.0, 0.5} (other values refused): pre-encoded
  GT latents sliced at round(F*Tend_frames); Tend = midpoint of the
  labelled [end_min,end_max] interval (audio clock, FPS=12.5 =
  eos_replay.FPS, asserted at receipt). Judged items only; unjudged
  items run untrimmed and are recorded with trim_len null.
- `--silence-continue S`, S=25 (Neon +25 frames): after the trim,
  S Mimi-encoded digital-silence latent frames (3 s silence encoded
  once per run, normalised identically to GT) are fed instead of a
  free tail. Refused without --trim-frac and combined with the v2
  --trim-content-end flag (mutually exclusive trims). Flag values
  are canonical-spelling only (frac exactly "1.0"/"0.5", silence
  exactly "0"/"25", `--trim-content-end` exactly "0"/"1"; `=` forms
  refused; review F1/F2/F6, reviews/20261222_tfrev3/). A requested
  trim longer than the encoded GT is CLIPPED to the encoded length
  (silence then starts at the physical audio end), recorded per
  item as trim_requested vs trim_len with a receipt count, and
  clipped items leave the paired primary denominator — smoke
  pt11v3f10 evidence: 6/34 judged pt items overshoot by 3-81
  frames, so refuse-the-run (the first F4 fix) would have killed
  the batch; amended before any v3 batch entry ran.
- Index convention (hook-pinned): exact[0] is the boundary step (no
  injection); GT frame i is injected at step i+1, so the last
  GT-influenced logit index is trim_len and silence-relative logit
  k (1-based) is exact[trim_len+k].
- Cells: per judged item, paired {trim 1.0, trim 0.5} x silence-cont
  25, arms PAR23 + D3A3000, panel pt (34) + pv (90). Same parent,
  recipe seed 11 evaluator settings frozen in sec.64 (cfg=2, seed=11,
  lang-mode true, EOS silenced); smoke ONE entry first (D3A3000 pt,
  trim 1.0), read its TF_RECEIPT/output files, then the rest.

Primary endpoint: uncensored firing rate per cell (any exact logit
> -1 strictly within the 12 silence-fed logits after trim_len; a run
ending before the window fills is window_censored, reports
window_fired=null, and is excluded from the paired denominator —
never counted as firing; free-tail steps are never labelled
silence-relative) + paired delta-logit
Dl(k) = logit_Tend(trim+k) - logit_0.5Tend(0.5trim+k), k in {3,6,12}
(silence-relative indices as above), median + paired bootstrap CI
over judged items per panel/arm-pair. Secondary: logit@Tend and
max logit in [Tend-4, Tend] (already measured in v1).

Branch rule (Neon reconciliation, reviews/20261222_neon_h8/):
- A1: fires after Tend-trim AND NOT after 0.5*Tend-trim -> content
  completion is tracked; do NOT run H8-lite; investigate H1
  (trailing-silence/target-end shift PAR23 vs D3a) and free-run vs
  TF calibration.
- A2: fires after BOTH trims -> acoustic silence/discontinuity
  trigger, not text completion -> H8-lite redesigned (sec.64d owed)
  becomes eligible as the next training screen.
- B/H4: fires after NEITHER trim -> no completion tracking under GT
  history -> H8-lite redesigned eligible, same gate as A2.
- Mixed/panel-discordant patterns (e.g. A1 on pt, A2 on pv) ->
  INCONCLUSIVE; no training launched on a discordant read.
"Fires" per cell = uncensored firing rate materially above the
other cell on the same items (paired McNemar discordant pairs
reported with exact two-sided p; the branch is taken on the paired
pattern, not on either rate alone). Cost estimate 0.2-0.5 GPU-h per
cell-set. No gate changes. Owed alongside: sec.64 _eos_loss
longest-in-batch label-drop audit; TF pause/stretch anti-leakage
probe design before any H8 claim.

### 66. EOS pause/stretch anti-leakage probe, Tend_GT-anchored (2026-12-22 night, PREREGISTERED)

Phase-0 clock audit (reviews/20261222_neon_h1/PHASE0_TEND_AUDIT.md,
Neon H-clock confirmed): items.jsonl bounds are labelled on
head-silenced GENERATED dumps (eos_label_dump), not GT audio;
misalignment vs GT speech end: pt median −0.96 s (29/34 beyond
0.5 s), pv −0.36 s (58/90 beyond 0.5 s), 21/124 beyond the GT
recording. TF v3's A1 branch stands under its preregistered clock,
but all cells below anchor to **Tend_GT** = STIT speech_bounds
speech_end on the GT audio (items_gt file built from the audit;
primary denominator: speech_found and Tend_GT ≥ 35 frames).

Purpose: separate (i) open-loop elapsed/remaining timer,
(ii) closed-loop phonetic-progress tracking, (iii) residual-content
representation, (iv) acoustic-end/silence cues. Design per Neon
consultation (reviews/20261222_neon_h1/) + implementation design
(STRETCH_DESIGN.md there). Arm D3A3000 only (PAR23 profiles were
near-identical in v1/v3); pv primary, pt secondary.

Cells (per judged item, paired, trailing silence-25 identical):
- BASE: Tend_GT trim + sil25 (items_gt, --trim-frac 1.0).
- FREEZE_FULL: repeat last latent frame K=25 at 0.5*Tend_GT, run to
  manip_Tend + sil25 (manip_Tend = Tend_GT+25).
- SIL_FULL: silence latents K=25 at 0.5*Tend_GT, run to manip_Tend
  + sil25 (matched K/length vs FREEZE_FULL).
- FREEZE_TRUNC: freeze K=25 at 0.5*Tend_GT then truncate the fed
  stream at the ORIGINAL Tend_GT elapsed frame + sil25.
- DELETE: delete D=round(0.25*Tend_GT) at 0.5*Tend_GT + sil25.
Smoke FREEZE_TRUNC pt first; read receipt/trace fields before batch.

Endpoints (pinned indexing exact[0]=boundary, GT frame i at step
i+1): j_fire (first logit > −1 strict, censored=None never firing),
d_orig = j_fire−(Tend_GT+1), d_manip = j_fire−(manip_Tend+1),
fire_during_insert, manip-window firing via silence_endpoint at
manip_Tend, paired Δlogit k∈{3,6,12} vs BASE. Pre-insert identity
exact[0..ins] must match BASE per item (fail-closed check reported).

Decision patterns (preregistered): TIMER if FREEZE_TRUNC fires at
original Tend clock (d_orig≈0) while FREEZE_FULL/SIL_FULL fire at
manip clock; PROGRESS if FREEZE_FULL+SIL_FULL+FREEZE_TRUNC all fire
at manip/original completion respectively (d_manip≈0) and DELETE
shows no manip-window fire; RESIDUAL if DELETE fires at d_manip≈0
despite unseen completion; SILENCE-CUE (iv) only if SIL_FULL fires
during insert and FREEZE_FULL does not. Non-convergent kinds =
artifact, no claim. DELETE timer prediction (fire at sil-k=D,
D up to ~44 > fed 25) handled by j_fire censoring/survival read.
No gate changes; H8-lite remains excluded unless this probe
falsifies closed-loop tracking (sec.64c reopening trigger).

### 67. H1 target-end-truth screen: speech-bounds-trimmed pools (2026-12-22 night, PREREGISTERED)

Hypothesis H1 (sec.64): inconsistent target-end labelling across
pools teaches a completion signal contaminated by trailing
silence. Measured asymmetry (Phase-0 re-audit via
reviews/20261222_neon_h1/H1_PREP.md checklist on dgx1 before any
training): replay trail p90 ~1.0 s vs Arabic donor ~0.15 s; donor
was trimmed at build (speech_end+0.15 s), replay only partially.

Phase-0 gates (CPU, fail-closed, all must pass before queueing):
pool census on live D3a manifests; estimator cross-check
(speech_bounds vs stit.audio ends; H1 estimator = STIT
speech_bounds.measure_file per owner routing, deviation from the
sec.44 estimator recorded); removed-tail energy guard (frac of
trimmed tails clearly above noise floor; precedent alarm 10%);
terminal-phone ASR/forced-alignment check (final-phone deletion
delta ≤1.5% overall, no systematic AR /q/ or PT-nasal drop; widen
pad 0.24→0.32 s and re-audit on breach); trim-build dry run with
per-row hashes, 1:1 row identity, prompt_audio untouched.

Screen (single GPU dgx1): parent PAR23 (TRIM25P-S23@500), seed 23,
constant LR, batch 8, donor share 0.25 — exactly the D3a recipe —
1000 steps, saves at 500/1000. Arm T01 consumes speech-bounds-
trimmed manifests (pad 0.24 s, min-saving 0.10 s, 25 ms fade,
above-floor tails kept verbatim and logged). AMENDMENT (2026-12-22
night, before queueing; reviews/20261222_neon_h1/phase0/
PHASE0_H1_RECEIPT.md): donor = verbatim R1, replay = sb-trimmed —
donor trim is 0.2% of seconds (pool already trimmed at build) while
its terminal-phone gate subset is 67% abstained (emphatics unmapped);
the measured gate is clean (0/89 violations) but blind exactly on
AR/q and PT-nasal classes. Control = existing
D3a@1000 (untrimmed, already trained; no new control GPU cost).
Exposure accounting (donor/replay seconds and 12.5 fps frames
before/after per language) reported with every readout; a replay
frame shift >15% flags the dose confound explicitly.

Endpoints vs D3a@1000 on identical panels: PV late-stop (primary
timing), PT premature-stop, generated silent-tail duration
distribution, caps at 375, repetition proxy (duration ratio),
retention duals (DE/ES/PV vs PAR23 parent), AR /q/ recall guard.
Decision rule (Neon-adopted): PV late Δ≤−0.05 with CI excluding 0
and PT premature Δ≤+0.03 → promote to 3000-step continuation;
PV late Δ≤−0.05 with PT premature Δ≥+0.05 → bias-tradeoff branch
(consolidate target-end-truth, no training-only fix claimed);
both |Δ|≤0.03 → abandon H1-as-training-fix (target-end-truth
still adopted for labels); anything else → INCONCLUSIVE, no
continuation without a design change. No checkpoint promotion on
red gates; budget guard per entry as usual.

### 68. Track C A2-position steering follow-up (2026-12-22 night, PREREGISTERED)

Context: sec.65 A3 (A1 suffix-anchored LOPO steering, L12) read
INCONCLUSIVE: C1 median +0.212 vs clean gap +3.43 (floor 0.857),
CI95 contains 0; falsifiers in-band; C9 identity exact. Geometry
check on the Gate-0A captures at exact A1 parity (d+1, the A1 suffix
row): per-pair L12 deltas are weakly shared there (pairwise cosine
median 0.34; cos to LOPO median 0.60; LOPO attenuation along own-pair
direction median 0.38 own-units; LOPO norm 0.62x median own norm),
whereas at the differing segment itself (d, the A2 segment-final
row) the same quantities are 0.59 / 0.76 / 0.64
(reviews/20261222_neon_h1/TRACKC_GEOMETRY_RECEIPT.md). A3's A1 cell
therefore delivered ~0.38 own-delta units per pair; much of the
Gate-0b transplant (+1.15 pooled, full donor rows) vs A3 gap is
geometric dose attenuation at the suffix site, before any downstream
nonlinearity. A3 verdict unchanged.

Hypothesis: LOPO mean-delta steering anchored at the differing
segment (A2) delivers a materially larger shared causal push than
the A1 suffix site, on identical pairs/falsifiers.

Cells (L12, k=1, symbol coordinates, LOPO deltas from Gate-0B
captures via a3_build_deltas --mode A2; A1 rebuild parity vs the
frozen A3 delta files is exact, max abs diff 0.0):
- A2-C1: tgt alpha 1.0 target host (primary)
- A2-C2: tgt alpha 0.5 (dose)
- A2-C3: wrong alpha 1.0 (specificity)
- A2-C9: tgt alpha 0.0 (identity, machinery)
Same checkpoint/panel/probe/thresholds as sec.65. Smoke A2-C9 first
(bit-equality vs clean host), then batch.

Decision (locked before queueing; per-pair estimand as sec.65):
primary leg probe_frozen per-pair median d(cell) vs own clean.
- SUPPORTED-directional: median d(A2-C1) >= 0.25 x median clean gap
  AND S = median[d(A2-C1) - d(A2-C3)] bootstrap CI95 excludes 0
  AND median d(A2-C2) <= median d(A2-C1) (dose monotone).
- NEGATIVE for the A2-steering form: median d(A2-C1) below the floor
  with CI95 excluding the floor (underpowered geometry-dose reading
  rejected; A1 INCONCLUSIVE verdict untouched).
- otherwise INCONCLUSIVE. Identity failure (A2-C9 not exactly clean)
  voids the batch readout (machinery), never a PASS.
No checkpoint promotion; research cells only. If A2 also fails at
adequate geometric dose, the limiting stage is downstream of the
span representation (probe/decoding propagation) and Track C
redirects there; that reading requires its own preregistration.

### 69. Track C A2 acoustic-realisation leg (2026-12-23, PREREGISTERED)

Context: sec.68 A2 steering is SUPPORTED-directional on the
representation (probe_frozen) leg. This section tests whether the
effect propagates to the waveform as a realised nasalisation.
Measurer (calibrated by construction against clean anchors): CTC
forced-alignment contrastive score with the lv60 snapshot
(ae45363b, same recogniser as the Phase-0 terminal-phone gate) via
stit.ctc_tail (expected_phones/map_phones/viterbi_states). For each
wav and each pair (single differing segment, SUBSTITUTION_SPAN):
align the HOST phone sequence, take the differing segment's frame
span, measure M = mean per-frame [logp(mod phone) − logp(host phone)]
over that span (host-span frame-restricted contrast; the symmetric
mod-span value is secondary). Items abstain (counted, never scored)
when either phone is unmapped in the recogniser vocab, sequences do
not differ by exactly one substitution, or alignment is infeasible.
Material (existing, no new generation): clean anchors = Gate-0B
evaluator wavs (__base__/__replace_nasal__, cfg9101); steered =
A2-C9 (a0.0) / A2-C2 (a0.5) / A2-C1 (a1.0) / A2-C3 (wrong a1.0)
evaluator wavs (cfg9201), identical pair/seeds.

Calibration gate (measurer believed only if): median M(clean_mod) > 0
AND median M(clean_host) < 0 AND paired sign consistency >= 75% of
scored anchor pairs each way (and >= 6 scored pairs; AMENDED with the
measure change above — absolute 12/15 assumed full coverage).
Failure -> leg INCONCLUSIVE-measurer
(no acoustic claim either way; fallback measurer needs its own
preregistration).
Decision (locked): SUPPORTED-acoustic iff calibration passes AND
median paired ΔM(C1 − C9) > 0 with bootstrap CI95 excluding 0 AND
sign consistency >= 75% of scored pairs AND specificity median
ΔM(C1 − C3) > 0 with CI95 excluding 0. Dose descriptive: median M ordered
C9 <= C2 <= C1 expected (monotone check reported, not gated).
Preservation reported: non-target context logscore (host alignment,
all frames outside the target span) paired Δ C1−C9 with CI95
(descriptive; detectable context damage flagged if CI95 excludes 0
with |median| > 25% of the clean-anchor context variability).
NEGATIVE-acoustic iff calibration passes and the C1−C9 CI95 includes
0 with sign consistency < 11/15 (representation control does not
propagate to acoustics at detectable level). Otherwise INCONCLUSIVE.
Item coverage < 50% non-abstained -> INCONCLUSIVE-coverage regardless.
No checkpoint promotion; this leg gates only the sec.70 design.

Amendment (2026-12-23, before any steered-cell contrast was read): the
lv60 contrastive measurer FAILED anchor calibration (clean_mod median
M < 0 on total-LL and on both span variants; 0/8 positive) — the
recogniser is not calibrated for PT nasal vowels (6/15 pairs also
abstain on unmapped nasal phones). Fallback measurer §69b: acoustic
probe trained on REAL Portuguese speech. Front-end: frozen lv60
wav2vec2 hidden layer 12, segment-mean features over forced-aligned
vowel spans (alignment by the same CTC machinery; segments labeled
nasal vs oral from the IPA of real pool recordings). LDA (shrinkage)
trained on real-pool segments from train speakers, calibration on
held-out real speakers (AUC gate >= 0.80 segment-level) AND clean
anchor separation (median M_ac(clean_mod) > median M_ac(clean_host),
sign consistency >= 75% of scored anchor pairs). M_ac = LDA decision
value at the differing segment of generated wavs (host-alignment
span). Decision rule otherwise identical to sec.69 (SUPPORTED /
NEGATIVE / INCONCLUSIVE with the same gates). A PT grapheme snapshot
(jonatasgrosman xlsr-53-portuguese 634ac655) was downloaded and
rejected: orthographic vocab cannot express the IPA contrast.
Steered-cell M_ac values are computed only after the calibration
gates are evaluated on anchors + held-out real speech.

### 70. Held-out modifier x host composition (CONDITIONAL on sec.69)

Recorded design, executed only if sec.69/69b reads
SUPPORTED-acoustic. Three-way distinction enforced in all reporting:
(a) supervised acquisition = capacity trained from real speech of
that language/contrast (e.g. PT nasalisation after PT donor training);
(b) interpolation = steering effect inside the trained modifier/host
distribution (sec.68 pairs: LOPO-held-out hosts, trained modifier);
(c) zero-shot composition = a modifier delta estimated from language
A pairs applied at the corresponding segment in a language-B host
whose pool never trained that modifier contrast, with clean-anchor
calibration in B (measurer of sec.69/69b must calibrate on B clean
generations first). Candidate design (to be preregistered in full,
with its own measurer calibration, only after the sec.69 gate):
PT-nasal A2 delta applied to ES/DE hosts at vowel segments with
matched clean anchors. No universality claim from sec.68 alone.

### 71. EOS mixed-mechanism follow-up: strengthened DELETE, dose, TF/free calibration (2026-12-23, PREREGISTERED)

Context: sec.66 resolved to a mixed timer+progress mechanism with
DELETE panel-divergent under a known operationalisation weakness
(D scaled with Tend: pv D~13 < fed silence 25, pt D~36 > 25).
TF-vs-free calibration on existing artifacts (pt, D3A3000, n=98,
Tend_GT clock): TF firing offset median 0 frames vs free-run stop
median -13.9 frames, paired diff median +17, Pearson r=0.16 —
teacher forcing supplies correct content and the EOS head fires on
completion; free-run premature stopping is a trajectory phenomenon
upstream of the EOS head, not an EOS-clock offset.

New TF cells (D3A3000, items_gt, K dose): DELETE_ABS (fixed D=25
frames deleted at midpoint, both panels; kind delete-abs),
FREEZE50 (freeze K=50), FTRUNC50 (freeze-trunc K=50), pv+pt each
(6 cells). Plus FREE-RUN pv dump for D3A3000 (eos_dump pv11, fresh
out dir) to complete the TF/free calibration on the primary panel.
Predictions (locked):
- DELETE_ABS under pure TIMER: fire at original Tend (d_manip ~ +25,
  window at manip clock largely unfired since D=25 <= fed silence).
  Under RESIDUAL/PROGRESS: fire at manip Tend (d_manip ~ 0) on BOTH
  panels (the sec.66 panel divergence should collapse with D fixed).
- FREEZE50: clock shift +50 (d_manip ~ 0) if elapsed/remaining
  tracking is exact; shift < 50 quantifies partial tracking.
- FTRUNC50 vs FTRUNC25: logit depression at original clock monotone
  in truncated amount if content-progress gated.
Decision (descriptive-pattern, no promotion): report per-cell
medians/windows/dlogits vs sec.66 cells; a coherent pattern requires
DELETE_ABS convergence across panels. H1 not reopened (sec.67
INCONCLUSIVE stands); H8-lite stays excluded unless DELETE_ABS +
FREEZE50 jointly falsify closed-loop tracking (sec.64c trigger).

### 69c. Acoustic measurer development (2026-12-23, PREREGISTERED)

Outcome of sec.69/69b (`reviews/20261223_a2acoustic/ACOUSTIC_LEG_RECEIPT.md`):
leg INCONCLUSIVE-measurer (CTC anchor calibration failed; LDA probe
held-out real AUC 0.529). Sec.70 remains blocked.
CORRIGENDUM 2026-12-23 (ledger S69-04): both failures traced to a
consumer-side viterbi state-encoding bug (2j+1 vs phone-index); the
recorded reasons above are SUPERSEDED, verdicts stand as no-claims.
Fix landed locally; rerun = roadmap D1. This section develops a
calibrated measurer on REAL speech only; steered wavs are not scored until
the front-end is locked by calibration gates.

Front-end candidates (fixed set, selection blind to steered cells):
frozen lv60 layers {6,8,10,12,16,20} x pooling {segment-mean,
centre-3-frames} over forced-aligned vowel spans from real PT pool
recordings (labels from recording IPA; speaker-disjoint train/hold-out
split fixed by speaker id hash before any fit). Also record span-duration
distribution and alignment-feasibility rate (the sec.69b empty-span
abstentions are a front-end defect to diagnose here, on real speech).
Selection rule: a front-end locks iff held-out-speaker AUC >= 0.80 overall
AND >= 0.70 per vowel pair (pairs with >= 30 held segments). If several
lock, the locked one is the LOWEST layer passing (least contextual bleed,
per Neon Q2); mean pooling preferred over centre-3 at equal layer. If none locks, the leg
stays INCONCLUSIVE-measurer and the candidate measurer of record becomes
blind human A/B listening on the 15 pairs (separate preregistration).

Locked-measurer gates (sec.69b hardened per Neon consultation #2,
`reviews/20261223_neon_arch/RECONCILIATION.md`):
G_ac = median[M(clean_mod) - M(clean_host)] on Gate-0B anchors; require
G_ac > 0 with >= 75% sign consistency AND synthetic anchors inside the
real-speech score distribution (median within held-out real IQR extended
1.5x). Negative controls on existing wavs: low-pass/muffled clean_host
and norm-matched random-vector steering (A2-C_rand, one 15-pair CPU/GPU
generation cell if GPU available; else deferred and the gate is reported
as NOT RUN, weakening SUPPORTED to descriptive).
Decision (locked): SUPPORTED-acoustic iff calibration gates pass AND
median paired dM(C1-C9) >= 0.25*G_ac with CI95 > 0 AND sign consistency
>= 75% AND dM(C1-C3) > 0 CI95 > 0 AND muffling/random controls < 0.15*G_ac
AND non-target oral-vowel |dM| < 0.15*G_ac (same utterances, non-target
vowel spans). NEGATIVE-acoustic iff calibration passes AND CI95 upper
bound < 0.20*G_ac (equivalence bound; CI containing 0 alone is
INCONCLUSIVE). Otherwise INCONCLUSIVE. Dual alignment (host-seq and
mod-seq spans) reported; primary = host-seq as sec.69.

### 70 amendment (2026-12-23, Neon consultation #2 adopted)

Sec.70's "clean-anchor calibration in B" must NOT use UPB's own B-language
generations (circular: conflates measurer validity with model capability).
Measurer calibration for sec.70: real 3rd-language nasal-vowel speech
(FR or PL; AUC >= 0.80) + real B oral-vowel false-positive rate, gates
before any B generation is scored. Sec.70 remains conditional on a
SUPPORTED-acoustic sec.69c readout and is NOT started.

### 71b. EOS identifiability cells + free-run decomposition (2026-12-23, PREREGISTERED)

Corrigendum to sec.66 (Neon consultation #2, confirmed): FREEZE_TRUNC has
Tend_manip == Tend_orig by construction, so its sec.66 pattern does not
identify an elapsed-time component; pure progress x acoustic-silence
remains viable. Corrected sec.66 reading: pure TIMER rejected (insertions
shift firing +K exactly); timer-vs-pure-progress OPEN. Measured sec.66
values unchanged.

New TF cells (D3A3000, items_gt, pv+pt): TRUNC_ONLY (kind trunc, K=25:
last 25 speech frames cut, no insertion; fed trailing silence extended
to >= 50 frames so Tend_orig is observable) and RATE_SLOW (kind
rate-slow: every 4th frame duplicated, 1.25x duration, full content
preserved, no midpoint cliff). Predictions (locked):
- Pure progress x silence: TRUNC_ONLY fires at manip Tend (median
  d_manip ~ 0, d_orig ~ -25) with logit depression within +-0.5 of
  FREEZE_TRUNC25; RATE_SLOW fires at manip Tend (d_manip ~ 0,
  d_orig ~ +0.25*Tend).
- Genuine elapsed-time component: TRUNC_ONLY median d_manip >= +12
  (waits toward Tend_orig) OR RATE_SLOW fires before completion
  (median d_manip <= -0.10*Tend).
Decision: descriptive-pattern vs sec.66/sec.71 cells; no promotion.
H8-lite reopening only under the sec.64c trigger as amended by these
cells jointly.

Part A (CPU, existing artifacts): free-run decomposition on D3A3000 pt
dump + sec.71 pv dump (when landed): forced alignment / STIT
speech_bounds on GENERATED audio decomposes t_stop - Tend_GT into
speaking-rate difference on complete utterances, silent-tail lag, and
terminal-phone omission rate. Architectural trigger (explicit progress
readout, Neon Q4) only if >= 50% of pt early stops (< -0.1 s) show genuine
missing terminal phones OR >= 50% of pv late stops show post-speech
silent tails > 0.6 s after complete realisation. Until then: measurement
roadmap only, no architecture change (Neon Q4 verdict adopted).
