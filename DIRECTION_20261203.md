# UPB direction, 2026-12-03: consolidation, release and the universal acoustic backbone

Owner briefs of 2026-12-03 (two messages): move from diagnosis to improvement and release readiness, restore the
universal-backbone objective, and run two tracks in parallel. This file is the assessment and the plan; `PLAN.md`
carries the canonical short form, `NEXT.md` the dated results, `STATE.md` the operating state.

Evidence words: CONFIRMED = replicated with its control; PRELIMINARY = one seed or one set; NEGATIVE = failed under a
valid test; INCONCLUSIVE = the test could not decide (evaluator, data or design); NOT MEASURED. Unless stated, every
number is free-running generation scored by the phone recogniser with its real-speech floor; no listening validation
exists except where "owner listening" is written. Estimates of time are estimates.

## 0. The five dimensions (never merged into one PER)

| # | dimension | question | current instrument |
|---|---|---|---|
| 1 | acoustic competence | can the backbone produce the sound at all? | teacher realised rate on real text; acoustic / hidden-state probes |
| 2 | phonetic access | can UPB reach it through features? | strict phone holdout, factorized vs shuffled control |
| 3 | controllability | can it be requested in another context or language? | K2 substitution benchmark |
| 4 | acquisition | can a missing or weak sound be taught? | R1 arms (LoRA + table / table only / replay only) |
| 5 | generation robustness | does it come out without onset, EOS, echo or timing failure? | short-utterance suite, echo study, cap / empty / timing flags |

Aggregate PER / WER is reported only as a preservation check.

## 1. Where we stand

### 1.1 Demonstrated and replicated

- **UPB encoder = Mixed23 on normal sentences (dimension 1 preserved).** 23 languages, two training seeds, 1310
  generations per model with processed prompts: pooled PER teacher .349, UPB-23 .345 / .344; cap rate .014 → .002 / .004.
  Owner listening exists only for the 7-language prototype (48 samples: "practically identical, sometimes slightly
  better"); UPB-23 itself has no recorded listening (corrected 2026-12-03 from the documentation review).
- **Access to an unseen phone through features (dimension 2).** Strict holdout (no token of the phone or its variants in
  encoder training): ʒ .880 / .861 / .922 / .886 on four seeds (teacher .892, shuffled ≈ 0); ɡ .797 (teacher .816,
  shuffled .066; one strict seed, replicated in the non-strict design on two seeds and at 7 languages); ɲ .633 / .449 /
  .449 / .398 (teacher .765, shuffled .000): real but partial.
- **Guidance distillation repairs the partial phone without serving cost.** ɲ .449 → .602 and .398 → .592, each with a
  γ0 control that does not move; ʒ and seen phones unchanged. It lifts weak seeds to about .6, not to the teacher.
- **Contrastive guidance at serving time** repairs ɲ on two encoders (.69 → .75, .53 → .74) and hurts phones without a
  deficit: a targeted tool, not a general one.
- **Causal feature directions at layers 4–6** (voicing, four place shifts, two manner shifts) with cross-relation, random
  and wrong-position controls.
- **Voice-prompt preparation matters more than the model variant.** Output level tracks prompt level (r = .98); a speech
  window + gain removes near-silent outputs (5 / 12 → 0) and lowers PER for both models; prompt quality pre-dates UPB.
- **Training-data contract defect:** untrimmed MLS targets (0.5 s lead / 0.6 s trail) cause the "preservation damage" of
  backbone training; `UPB_TRIM_SILENCE` removes it.
- **Short utterances (dimension 5).** `SHORT_SAFE` (guidance 3 + EOS floor 6 + prompt ended on a pause) cuts hard timing
  failures from .26–.64 to .08–.13. The remaining defect is an UTTERANCE-START effect (first phone wrong .45–.50 at the
  start vs .11–.17 mid / final), caused by guidance 3 in the first frames; guidance 2 for 4 frames then 3 gives ≈ .22–.25
  with the echo protection intact (0 of 132 vs 0 of 132), with clean and with noisy prompts. Normal sentences unchanged.

### 1.2 Promising, preliminary

- 25 rows per unseen language put Spanish at the teacher level on two seeds, but zero-row Spanish spans .115–.180
  between runs: effect ≈ run-to-run variance (L3 variance seeds running).
- No-Bantu encoder at or below teacher PER on six Bantu languages (one seed).
- The 2×4-then-3 guidance schedule (candidate `SHORT_SAFE` v2): no listening yet; isolated words keep a timing cost.
- Feature version 2 (ç, ᵻ, ᵑ, ᶢ as proper segments): retention-neutral, audible benefit NOT MEASURED.
- Tamil LoRA (R1tb, 1500 steps): ɭ / l contrast stronger on seen words for new speakers (.55 → .65 on a weak probe),
  not shown on novel words.

### 1.3 Negative, and whether the test was the intended one

| experiment | result | did it test the hypothesis? |
|---|---|---|
| Transfer to unseen languages / an unseen family as evidence of composition (L1, L2, F2, F4) | shuffled-feature encoder transfers equally | Yes. Transfer is real; it is an interface / inventory effect, not composition. |
| Controllability by phone substitution (K2) | requested phone realised ≈ .60 (l → r .27), teacher = UPB | Yes for "is it a UPB limit?" (no: backbone). The language prior overrides the symbol; no language-specific realisation layer exists to change that. |
| Selected-rollout distillation (G2) | no ɲ gain, losses on seen phones | No. Recipe drift (replay-only arm worst); the idea was not tested cleanly. Superseded by guidance distillation. |
| Analogy objective on the factorized table (P5b) | adds nothing over the table | Yes. |
| Palatal-coverage curriculum for ɲ (B1) | NEGATIVE | Partly: one seed per arm, and ɲ varies .40–.63 between seeds, which was not known then. |
| Velocity-space guidance pilot (K1, Neon exp3a) | no credible gain over stock guidance | Partly: one pilot on phone contrast; its EOS-decoupling part was not tested. |
| Tamil retroflex through UPB, steering, recombination | no credible effect | **No.** The recogniser is blind to Tamil retroflexes on real speech and the band-energy probe had AUC .72; competence of the backbone was never established. See 1.4 and section 4. |
| Beja vowel length through features / table | no advantage | Partly: two speakers, weak duration evaluator. |
| Timeline / occupancy conditioning, local quantity control (A01–A12, C01–C30) | no stable local control | Mostly evaluator-limited: generated-speech localisers failed. |
| Voice-prefix disentanglement diagnostic (R4) | inconclusive | No: too few consented voices; prompt-echo work later showed the prompt does act causally. |

### 1.4 Blocked, and by what

- **Evaluator:** clicks and ɬ (recogniser never emits them, even on real speech); ʎ; Tamil ɭ ɻ; Spanish tap / trill;
  Italian length; lexical stress, tone, rhythm (no instrument at all); French / Turkish onsets (recogniser may be the
  one failing). New today: a linear probe on the recogniser's hidden states separates real Tamil ʈ / t and ɖ / d with
  AUC ≈ 1.00 and ɭ / l, ɳ / n at ≈ .84–.86 on held-out speakers in a 40-utterance smoke test (band-energy probe .75–.89);
  full calibration running. If it holds, the evaluator block on retroflexes is lifted.
- **Data:** Tamil set in use is 2.4 h (the corpus on disk has 4,293 recordings); Beja has two speakers; no speaker ids
  for 16 of 23 languages (self-prompt evaluation); no tone- or length-marked text.
- **Backbone competence:** retroflex place exists in Mixed23 only through Hindi (13,838 tokens, 0.06 % of consonant
  tokens; ɭ and ɻ have no token and no data); no pharyngeals or tone marks in the labels; language identity
  never reaches the network, so one symbol cannot have two language-specific realisations by design.
- **Inference instability:** onset / EOS / echo failures contaminate every phone readout on short material; this is why
  the robustness track comes before more phone-level experiments.

### 1.5 Ideas from the three reviews: tested, partial, open

| source | idea | status |
|---|---|---|
| Neon exp2 | contextual factorized encoder, shuffled / atomic controls | TESTED, positive: this is UPB |
| Neon exp1A | contrastive phonetic guidance | TESTED, positive as targeted repair |
| Neon exp1B | on-policy selected-rollout distillation | PARTIAL: first recipe drifted; replaced by guidance distillation (positive) |
| Neon exp3a | velocity-space guidance, EOS decoupling, multi-step sampling | PARTIAL: K1 run once; EOS decoupling and multi-step NOT tested → relevant to robustness (track A) |
| Neon exp3b | voice-prefix disentanglement, perceiver resampler | diagnostic INCONCLUSIVE; resampler OPEN → relevant to prompt echo (track A, after cheap mitigations) |
| Neon D3 | cross-lingual acoustic grafting | OPEN → needs acquired capability first (track B step 10) |
| Neon D4 | typological basis for a language embedding, few-shot calibration | OPEN → the language-realisation layer (section 5); K2 says it is needed |
| Neon D5 | monotonic attention prior | OPEN, low priority |
| Neon D6–D8 | gradient-conflict analysis, speaker-invariant consistency, episodic meta-training | OPEN, speculative; better on a stronger backbone |
| Neon 6.1 / 6.4 | likelihood-ratio rollout selector; shared-noise minimal-pair batching | OPEN; 6.4 is cheap and fits acquisition (track B) |
| Neon 6.3 | multi-teacher consolidation into one encoder | OPEN → becomes relevant when a second backbone exists |
| DeepSeek E-COMPOSE | held-out segment composition, frozen reader | TESTED, positive |
| DeepSeek pkgA / pkgB | interface re-keying | PARTIAL (B1 smoke positive, GPU arms not run); fallback only |
| DeepSeek E-OCC | occupancy contract | shipped, not run on GPU; evaluator-limited |
| DeepSeek E-SUB | phone-identity subspace, causal deletion | PARTIAL (feature directions P5c / P5C3) |
| DeepSeek E-XFER | capability transfer without its source language | TESTED as language / family holdout: transfers, not feature-driven |
| DeepSeek E-ONPOL | on-policy latent editing | OPEN |
| DeepSeek E-LANG | language as a realisation code | OPEN → same as Neon D4 |
| Fable P1 | canonical segment interface migration | TESTED (bounded positive) |
| Fable P4 / R1 | acquisition with adequate capacity and matched controls | PARTIAL: Beja, Tamil at 1500 steps with a weak evaluator → track B |
| Fable P5 | composition objective, feature steering | TESTED |
| Fable P7 / P8 | alternatives, measurement | PARTIAL; measurement moves into STIT |
| Mixed21 D1 | EOS head refit on free-running states | VALIDATED on Mixed21 (R2h: caps .29 → 0); NOT applied to Mixed23 → track A |

## 2. What is genuinely necessary before consolidating this UPB generation

Essential (release work):

| # | work | engineering | GPU | depends on | value |
|---|---|---|---|---|---|
| A1 | EOS head refit (D1) transferred to Mixed23, fitted on Mixed23 + UPB states, short items included | 0.5 day | 1–2 h | dump of free-running states | removes the cause of early stop / overrun instead of masking it with a frame floor |
| A2 | Guidance schedule validation: isolated-word timing cost, seeds, 23 languages; then owner listening | 0.5 day | 0 (CPU) – 1 h | A1 (the floor may become unnecessary) | onset fix |
| A3 | Voice-prompt preparation as a fixed, tested function (speech window, level, ending on a pause) | 0.5 day | 0 | — | largest measured effect on quality |
| A4 | Regression suite: short words, short sentences, echo set, normal sentences, per-language preservation; one command, PASS / WARN / FAIL / INCONCLUSIVE | 1 day | 0.5 h per run | A1–A3 | reproducible release gate |
| A5 | Release candidate: recommended configuration, model-card corrections (ɲ over four seeds, transfer wording), manifest | 0.5 day | 0 | A1–A4, owner listening | the alpha / beta |
| A6 | Listening pass by the owner on a small pack (onsets, clicks, ɬ, schedule pairs) | owner | 0 | A2 | the only validation that is not a recogniser |

Useful, not blocking: L3 variance seeds (running, ends today); guidance distillation on the released encoder for its
weak phones (D1-deficit list; 1–2 h); feature version 2 audible readout (needs version-aware selection, 0.5 day).

Deferred until a stronger backbone exists: more unseen-language / family transfer seeds; controllability beyond K2
(needs a language-realisation component); clicks, ejectives, tone; re-keying; meta-training; multi-teacher
consolidation; any further Tamil work through UPB on unmodified Mixed23.

Stopped: further replication of transfer and of strict holdouts on Mixed23 (the answers are stable).

## 3. Track A (worker A): consolidation and release readiness

Temporary inference workarounds vs model improvements:

| failure | workaround available now | candidate model improvement |
|---|---|---|
| early stop, empty output, overrun | EOS floor 6, max-length cap | **A1: EOS head refit** (no acoustic weight changes) |
| prompt echo / continuation | prompt ended on a pause, guidance 3 | prompt-boundary handling in training data; voice-prefix resampler (Neon 3b) only if A1–A3 leave a residual |
| wrong first phone | guidance 2 for the first 4 frames | to be understood: the unconditional branch at the prompt boundary; EOS-decoupled guidance (Neon 3a) |
| quiet / noisy prompt | speech-window + gain preparation | prompt augmentation in training (not proposed now) |

Sequence and gates:

1. A1 dump + label + fit + offline replay (GPU ≈ 40 min, CPU fit). Gate: on held-out items, early-fire ≤ 2 %, short
   items no longer stop before the speech end, caps not worse. Then free-running confirmation (GPU ≈ 30 min).
   Note: D1 on Mixed21 fixed caps; early stops on short utterances are a different error, so the fit set must contain
   them. EOS repair is not expected to fix echo or onsets.
2. A2 with the refitted head: is the floor still needed? Is the isolated-word timing cost of the schedule gone?
3. A3 + A4 packaged; A5 release candidate staged (nothing published without the owner's GO).
4. After the release candidate: guidance distillation on the released encoder, then remaining research by value.

## 4. Track B (worker B): direct capability acquisition, Tamil retroflexes first

The question is not "add Tamil". It is: does teaching the backbone a weak / missing acoustic capability (dimension 4)
make UPB access (2) and control (3) work where they failed, and is the capability reusable elsewhere?

What we know: Mixed23 has retroflex stops and nasal only from Hindi (ʈ 7,370, ɖ 2,889, ɳ 2,183, ʂ 1,383 tokens) and no
ɭ / ɻ at all (byte fallback). All earlier Tamil readouts used an evaluator that could not see the contrast.

Steps (each one a gate for the next):

- **B0 evaluator (CPU, running).** Hidden-state probe calibrated on real Tamil, speaker-disjoint. Gate: held-out AUC ≥ .90
  for a contrast to be used as a measure; contrasts below that are reported INCONCLUSIVE.
- **B1 baseline re-read (CPU).** Apply the probe to the existing generations (base, LoRA 500 / 1500, table-only,
  replay-only, UPB-23 zero-shot, steering / recombination). This re-reads every earlier Tamil experiment at no GPU cost
  and tells whether Mixed23 already produces Hindi-like retroflex stops on Tamil text.
- **B2 data (CPU).** Full corpus on disk (4,293 recordings): quality audit, IPA audit of the retroflex series against a
  second source, speaker-disjoint split, novel-word list per contrast, minimal / near-minimal retroflex–dental pairs,
  replay set from the 23 languages (trimmed, processed prompts).
- **B3 staged acquisition (GPU, 2–4 h in total).** Arms, same seed and steps, checkpoints at 500 / 1500 / 4000:
  `targeted` (LoRA r16 + table; batches enriched for retroflex-bearing rows and their dental twins), `ordinary` (same
  capacity, Tamil rows sampled uniformly), `replay_only` (training itself), `table_only` (is the backbone needed?).
  Stop early when the probe curve is flat or preservation breaks (|ΔPER| > .02 on replay languages, cap, timing flags).
- **B4 readout.** Held-out speakers × seen / novel words × each contrast (probe), preservation on 23 languages,
  robustness flags, Hindi retroflexes (did the existing capability sharpen or drift?).
- **B5 UPB on the updated backbone.** (a) the released UPB-23 encoder unchanged; (b) if needed, a short encoder
  adaptation with step-count curve (how much UPB training does a new capability cost?).
- **B6 reuse.** Request the acquired phones in another language (K2-style substitution, e.g. ɭ in Italian / Hindi text),
  rerun the earlier failed steering and recombination items on the new backbone.
- **B7 generalise.** Same protocol for the next under-represented capability chosen from the atlas (section 6).

Decision gate after B4: if `targeted` > `ordinary` > `replay_only` on novel words and held-out speakers with
preservation intact, direct acquisition is a practical tool and the atlas drives what to teach next. If neither arm
moves the probe on novel words, the limit is elsewhere (data amount, tokenisation by byte fallback, capacity) and the
next test is new token rows + more data before any larger investment.

## 5. Long-term objective (restored): a universal phonetic backbone

Not Pocket TTS fine-tuned on more and more languages. One compact shared acoustic backbone trained on purpose to cover
the widest practical range of speech sounds, with:

- a compositional phonetic interface / controller (UPB);
- context-aware G2P and phonetic representations;
- optional light language components (profile, embedding, FiLM, adapter) that carry what is language-specific:
  allophones, stress, rhythm, tone, duration, the realisation of a shared symbol;
- targeted acquisition when a capability is really missing: teach it once, then test that it is reusable;
- no separate full backbone per language. Where competence exists, adding a language should need little or no backbone
  training.

Evidence so far for and against: access through features works on a frozen backbone (for); transfer to unseen
languages works without features (for the shared interface); the requested symbol loses against the language prior
(K2) and the language never reaches the network (against, until a realisation component exists).

## 6. Coverage atlas and donor languages

Three layers, kept apart: (1) theoretical inventory per language; (2) labelled dataset coverage; (3) demonstrated
acoustic competence. Layer 2 for Mixed23 exists as of today: `regression/atlas/mixed23_exposure.json` on worker B
(`atlas_exposure.py`, from the training manifest of 469,352 rows, 1,358 h):

- Exposure is far from balanced: sn 268 h and xh 253 h (38 % of all exposure hours); pt 11 h, en 14 h, pl 18 h, cs 19 h,
  hi 19 h. These are WEIGHTED hours: unique audio is 112,211 utterances / 285.9 h; Shona is 7.1 h of unique audio
  repeated 37×, Xhosa 9.3 h repeated 27× (STIT `scan`). A third of the exposure comes from about 16 h of recordings.
- Acoustic scan of the unique audio (STIT `scan`, energy estimates, not checked against a VAD): median active level
  xh −41 dBFS, zu −39, am −36; rows below −45 dBFS active level xh 48 %, zu 33 %, am 28 %, cs 19 %; low speech share
  tr 22 %. The most repeated language is also the quietest.
- 78 phone types. Features with thin support: retroflex place 13,838 tokens in 1 language (Hindi); clicks 176k tokens in
  2 languages (xh, zu); implosives 210k in 2 (sn, ha); uvular 96k in 8; dental 149k in 6; velarised 96k in 3.
- Not in the labels at all: ɭ, ɻ, pharyngeals (ħ, ʕ), tone (ejectives ARE present: 84,404 tokens in am, xh, ha, zu;
  the first draft said otherwise because the script dropped ʼ), aspiration contrasts as separate segments,
  Korean tense series, length for many languages (frontend does not write it).
- Single-language phones: ǁ (xh), ʈ ɖ ɳ ʂ (hi), ʝ (es), ǂ (zu), ɚ (en).

Still to build: layer 1 from an inventory source (PHOIBLE-style, licence to check) for the 23 languages and the
candidate pool; layer 3 from per-phone competence (teacher realised rate where the recogniser is usable, probes
elsewhere); then a greedy set-cover over features and contrasts to rank donor languages by marginal coverage per hour
of clean data. Candidate pool as given by the owner (en it es fr de cs ru tr; ar he; hi ta; ko zh vi; sw zu xh yo ha am;
lg et ka th, Beja, a rich click / phonation language). First guess to be tested by the set-cover, not assumed: the
largest marginal gains over Mixed23 are Arabic (pharyngeal, uvular, emphatic), Tamil or another Dravidian language
(retroflex series, ɻ), Mandarin / Vietnamese / Thai (tone, aspiration), Georgian or Amharic with correct labels
(ejectives), Hindi with more data (aspiration, breathy voice).

## 7. STIT and data quality (mandatory infrastructure; canonical rules and steps S0–S4 in `PLAN.md`)

Correction to the first draft of this section: STIT is larger than its `mvp` branch. Two unmerged research branches
already hold an orthography-rule and inventory audit of IPA labels (`stit.inventory`), validation of acoustic
contrast cues on real speech with a calibration registry (`contrast`, `calibration`), an observation schema, suites,
fault-injection self-tests, prompt-quality and CTC-tail measures and a VERSA runner. The exposure atlas, the Tamil
label fix and the probe calibration written today as scripts overlap with them; they are to be re-expressed in
those formats (step S1) after the branches are consolidated (step S0, owner decision), not grown further as scripts.

`mynah-stit` on `mvp`: manifest and audio integrity, EOS targets, supervision accounting, baseline-vs-candidate gates.
To move in, in this order (all exist as scripts; no new framework): voice-prompt and output audit; timing / EOS flags
on generated audio with cap rate; evaluator validity (real-speech floor, usable-contrast gate → INCONCLUSIVE, never
FAIL); paired phone readout and the utterance-initial phone check by position; chance-level control; echo metric;
hidden-state probe calibration; guidance-schedule probe; exposure atlas. Then: scan the Mixed23 training audio (level,
SNR, silence, clipping, speech share, by language and source) to answer whether the model was trained on the kind of
recordings that broke the listening pack. Rules: originals preserved; curated manifests reproducible; no blanket
denoising (clicks, fricatives, ejectives, phonation can be damaged); rare-phone rows are never dropped by a quality
filter without a count of what is lost. Adding STIT as a dependency of the engine still needs the owner's GO.

## 8. Mixed23 evolution (path A) versus reconstruction (path B)

Not decided, and no long run before the owner reviews the data audit and the Tamil result. Small comparison proposed
(design only):

- Same curated capability set (start: the Tamil retroflex set; later one more capability from the atlas), same hours,
  same steps, same evaluator.
- Arm A: Mixed23 + targeted acquisition (track B result is this arm, already paid for).
- Arm B: the official English 24-layer checkpoint with the phonetic tokenizer initialised as in the original recipe,
  trained on a small balanced curated subset (a few languages chosen by the atlas, clean data only) for a fixed budget
  (ESTIMATE 6–10 GPU-hours), then the same acquisition step.
- Read: capability gained per GPU-hour, controllability (K2), preservation, robustness flags, data efficiency, UPB
  compatibility (does the released encoder work, how much adaptation), deployment complexity.
- Caveat built into the design: arm B starts without the multilingual knowledge, so its curve must be read as
  "cost to reach a given competence", not at equal steps only.

## 9. Execution sequence

Worker A (track A): L3 eval (running) → A1 dump / fit / confirm → A2 → A4 full regression run → guidance distillation
on the released encoder. Worker B (track B): L3 eval (running) → B3 arms (after B0–B2 on CPU) → B4 → B5 → B6.
CPU (shared): probe calibration, baseline re-read, Tamil data audit, STIT moves, training-audio scan, atlas layers 1 / 3.
Decision gates for the owner: release candidate (after A4 + listening); public card correction; path A vs B design
after B4 and the training-audio scan.

## 10. Negative results to repeat after the backbone improves

Tamil composition through UPB (ʈ / t, ɭ / l), Tamil steering and recombination (P5C4), K2 controllability with the
acquired phones, strict-holdout ɲ (does a backbone with more palatal data close the gap to the teacher?), Beja length
(with more speakers), clicks / ɬ once an evaluator exists.
