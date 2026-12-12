You are an independent senior reviewer (speech synthesis, model release practice, continual learning). PART B of two: the MODEL AS A USABLE PRODUCT and the CONSOLIDATION STRATEGY. Be critical, concrete, no praise.

RULES FOR YOUR ANSWER
- Label every statement [EVIDENCE] (cite where in this bundle), [HYPOTHESIS] or [SPECULATION].
- Experiments and evaluations need: what, control or baseline, pass / fail criterion, cost (GPU-hours; a panel generation of 400-800 short items is 0.15-0.3; CPU scoring is free), stopping criterion. Budget for extra evaluation: about 1.5 GPU-hours.
- Citations: authors, year, title; mark UNVERIFIED if you cannot verify; do not invent.

QUESTIONS, each in its own numbered section:
1. From the evidence below, could the anchor (W2-HYBRID, seven languages) already be useful as an EXPERIMENTAL multilingual IPA-input TTS preview, independently of the failed held-out composition experiments? State what is supported, what is not measured, and what would make a preview misleading.
2. The minimum evaluation set that must exist before an experimental preview is published (intelligibility against the real-speech floor per language, stopping reliability, speaker similarity, a listening pack with human references and the earlier phoneme models as baselines, speed and memory, long utterances). For each: metric, protocol, threshold you would accept for "experimental preview", and what to write in the model card if it is not met.
3. How to compare fairly with the earlier models of the family (EU14, AFR7, Mixed23: Pocket-TTS phoneme models with another frontend) on overlapping languages: which panel, which metrics, which confounds.
4. Is the yo stopping failure (19 of 60 generations at the frame cap) a release blocker for that language, and what is the cheapest fix that does not retrain acoustics (threshold, countdown, head refit)? What controls are needed so that a fix does not truncate content?
5. A versioned release policy for a model family that is also a research line: what to keep per generation (inference export, full resumable anchor, exact revisions, hashes, capability matrix, regression results, limitations), how to number experimental previews against earlier public releases, what immutable tags mean, and when to retire old weights. Criticise our draft roadmap below.
6. Consolidation across generations: given that acquisition arms are separate 1,000-step runs and no checkpoint holds two acquired capabilities, what is the soundest route to "generation N+1" (joint retraining from the anchor with all validated donors; sequential acquisition with rehearsal; something else)? What regression gates must a new generation pass before the previous one's experimental weights are retired?
7. Risks we have not listed.
End with a one-page proposal: "UPB preview 0: what it is, what it claims, what it does not claim", in plain sentences suitable for a model card.

==================== EVIDENCE ON THE ANCHOR AS A TTS MODEL ====================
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

==================== CONSOLIDATED FINDINGS (FINDINGS.md) ====================
# UPB findings (consolidated; the dated log with every detail is `docs/history/FINDINGS_LOG.md`)

Classes: MEASURED (with its scope), NEGATIVE (for the tested form), INCONCLUSIVE, HYPOTHESIS, WITHDRAWN.
A number is cited with where it comes from; nothing here was verified by listening unless it says so.

## MEASURED (within the stated scope)
| finding | scope and evidence |
|---|---|
| Acquisition of SEEN Kabyle q and of the zˤ marked rate in a 1,000-step continuation, as recall gained over matched replay-only controls (q +0.53 [0.41, 0.65] and +0.57 [0.43, 0.71]; zˤ +0.42, +0.58; twin false alarms fall; intervals for zˤ, false alarms and coverage in the report) | corrected trainer; three flat seeds, hybrid, shuffled (the shuffled arm is a valid control for q only: NDR-01); `reviews/20261211_morning/report` |
| The shuffled-feature encoder acquires seen q (q\|k) too | so acquisition alone is not evidence of structure; holds as written for q\|k only (ledger NDR-01) |
| The tested encoder arms have similar seen-language phone error (.250-.254) | no advantage detected on seen languages; equivalence not formally bounded; `docs/history/FINDINGS_LOG.md` |
| The hybrid encoder places an emphatic at plain + shared offset by construction (also untrained) | architecture, not learning: `reviews/20261210_neon_training_review/RECLASSIFICATION.md` |
| Prompt level and target trailing silence cause most frame caps of the parents | causal, paired; same file |
| The corrected trainer resumes bit-exactly on CPU | a GPU-only restoration defect is not excluded (ledger OWN-14) |

## MEASURED and replicated over acquisition seeds; the interpretation is a HYPOTHESIS
- **Held-out zˤ marked rate (candidate composition)**: with zˤ absent from acquisition, over three acquisition seeds
  of ONE parent, hybrid recall 0.73 / 0.71 / 0.81 with twin false alarm 0.04 / 0.00 / 0.08 (150 marked and 24 plain
  tokens, all scored); flat 0.20 / 0.09 / 0.18; atomic `<unk>` row 0.42, analogical row 0.27 (one seed). Paired
  hybrid − flat on recall − false alarm: +0.53 [0.39, 0.67], +0.62 [0.54, 0.70], +0.59 [0.47, 0.69]. The shuffled
  arm reaches 0.22 / 0.45 / 0.50: its emphatics keep true vectors (NDR-01), so it is not a no-structure control and
  its seed spread is as large as its distance from flat. `reviews/20261211_evening/READOUT.md`.
- **Held-out sˤ (one seed)**: hybrid 0.51 [0.37, 0.65], false alarm 0.04 (57 marked, 45 plain tokens) against a
  parent at 0.14; flat 0.46 and shuffled 0.47 reach about the same rate (hybrid − flat on recall − false alarm
  +0.10 [−0.06, 0.27]: neither a difference nor an equivalence). **The hybrid advantage is therefore measured for
  zˤ only.** Hypothesis, untested: flat interpolates sˤ from the trained zˤ (131 tokens, same place and manner).
- Not shown by either: consonant identity, mechanism, parent-to-parent variance, absence of exposure in the base
  model, necessity of true features.

## MEASURED on the night of 2026-12-11/12 (causal cells and joint holdouts; `reviews/20261211_evening/NIGHT_READOUT.md`)
Scope of every line: Kabyle, one parent, the calibrated probe ("judged marked at the expected position": modifier
detection, not consonant identity), whole panels with every token scored, speaker bootstrap; one acquisition seed
unless stated.
- **The pharyngeal feature of the input is necessary for the marking of held-out zˤ** (hybrid arm): 0.73 untouched;
  0.07 with the feature removed at the token, 0.09 with the modifier lane zeroed, 0.07 with the encoder output of the
  token replaced by plain z's; 0.67 when only the neighbours' outputs are replaced; 0.69 without the interaction
  term. An untrained modifier of the same norm (labialisation) gives 0.06; a random vector added on top costs
  0.07-0.17 (three seeds). The effect is local to the token and specific to the pharyngeal direction.
- **It is sufficient on a plain z**: injecting the modifier on 111 plain z tokens in sentences without emphatics
  gives 0.49 against 0.04 for the null edit (+0.45 [0.36, 0.55]); a random vector gives 0.03-0.04 (three seeds).
- **The response to modifier strength is a threshold** between 0.5 and 0.75 of the trained strength, replicated on
  three acquisition seeds of the held-out arm; the arm that saw zˤ responds gradually (0.55 at half strength) and
  still needs the lane (0.16 without it).
- **Flat encoder, sˤ held out**: removing the pharyngeal feature also removes its marking (0.46 → 0.14; hybrid
  0.51 → 0.05). Feature-driven marking is not specific to the modifier lane.
- **Neither sibilant emphatic trained (zˤ and sˤ both held out)**: hybrid zˤ 0.69 [0.62, 0.76] and sˤ 0.33
  [0.21, 0.46]; flat zˤ 0.06 [0.03, 0.10] and sˤ 0.14 [0.05, 0.24]; paired hybrid − flat +0.63 [0.56, 0.71] on zˤ and
  +0.19 [0.09, 0.31] on sˤ, twin false alarms equal. The flat arm's held-out marking in the single holdouts rested on
  the other sibilant emphatic. Seeds 2 and 3: see the next section.
- **Joint holdout {zˤ, ðˤ}, hybrid**: marked rate 0.59 [0.51, 0.67] (−0.13 [−0.22, −0.05] against the single
  holdout). The matched flat arm is trained, its readout pending.

## MEASURED on 2026-12-12 (readout sections 17-23; same scope: marking at the expected position, not identity)
- **Held-out {zˤ, sˤ} REPLICATED over three acquisition seeds** by a reading rule fixed before the results: hybrid zˤ
  0.69 / 0.72 / 0.81 against flat 0.06 / 0.23 / 0.12 (hybrid − flat +0.63, +0.49 [0.40, 0.59], +0.69 [0.62, 0.75]);
  hybrid sˤ 0.33 / 0.53 / 0.60 against flat 0.14 / 0.18 / 0.19 (+0.19, +0.35 [0.20, 0.50], +0.40 [0.28, 0.53]). Twin
  false alarms: hybrid 1 of 24 on z, 4 of 45 on s; the differences from flat have intervals containing zero, which
  with so few twins is not evidence of equal rates. One hybrid and one flat PARENT: acquisition-seed replication.
- **A second, independently trained hybrid parent** reproduces held-out zˤ: 0.78 [0.72, 0.84], +0.55 [0.47, 0.62]
  over its own parent, twin false alarm 1 of 24 (one acquisition seed).
- **Every parent before acquisition** judges about a quarter of the held-out zˤ tokens marked and as many or more of
  the plain twins (hybrid 0.25 / 0.23, flat 0.35, relational 0.25 / 0.23): parents do not separate the pair; every
  acquisition lowers the twin false alarms of the HELD-OUT pair. (Corrected 2026-12-12 after the independent review:
  not true of seen pairs — the seen arm's seed 1 has 8 of 24 false alarms on z, and ðˤ|ð false alarms rise in the three
  seen seeds, 14-20 of 164 against the parent's 7.)
- **Relational parents** (cores deranged, modifier relations kept): held-out gain over own parent +0.08 [−0.01, 0.17]
  (free map) and +0.37 [0.28, 0.47] (bounded map). The maps disagree: the parent-level verdict on "phonetically true
  cores are needed" is INCONCLUSIVE by the rule written beforehand.
- **Matched flat arm of the joint holdout {zˤ, ðˤ}**: 0.07 against the hybrid's 0.59 (+0.52 [0.43, 0.60]) — but the
  hybrid arm's base at that position is not z (decoded z 10 of 150, marked AND z 3; exploratory. An earlier wording
  gave "decoded z 3": corrected 2026-12-12).

## NEGATIVE on 2026-12-12 (a failed prediction, recorded)
- **A held-out q is not composed** (core-lane holdout, hybrid parent 1, one seed): 0.05 [0.03, 0.07] against 0.09 for
  the parent and 0.78 when q is among the donor rows. The factorised encoder composes a trained modifier onto a base
  the model has; it did not build a new place of articulation from features. Limits: one parent, one seed; 13
  pretraining rows carry the symbol q; no flat arm with q held out.

## JOINT READING on 2026-12-12: marking AND decoded base (EXPLORATORY decode; readout section 24)
Counts of tokens judged marked AND decoded as the expected base by a phone recogniser; real recordings are the ceiling
(zˤ 121 of 150, sˤ 39 of 57, q 32 of 54). No intervals. The acoustic voicing rule failed its calibration: not applied.
- **zˤ held out**: hybrid parent 1 78, hybrid parent 2 90, relational parents 45 and 15 (their own parents: 31-36).
  The bounded relational parent's marking gain (+0.37) LOSES the base (decoded z in 36 of 150).
- **zˤ and sˤ held out, three acquisition seeds**: hybrid 80 / 25 / 65 against flat 7 / 26 / 17 on zˤ; hybrid 18 /
  21 / 24 against flat 7 / 8 / 11 on sˤ. **Failed prediction, recorded: read jointly, the zˤ result is NOT replicated
  across seeds** (seed 2: marked 108, decoded z 41). The marking verdict of the section above stands as written.
- **q held out is realised as k** (376 of 434; parent 369).
- **The seen q arm is not an established q**: probe-marked 338 of 433, decoded q 27, p 121, k 113; its plain k twins
  decoded ɡ 26 / k 26. The q|k probe cell needs a calibration case and the arm a listening and place check (ledger
  D12-10); the held-out comparison is against an unverified reference.

## CALIBRATED on 2026-12-12 (readout sections 25-26; the joint reading above is kept, these refine it)
- **Identity rules calibrated on real speech, speaker-disjoint** (`experiments/r9/next/identity_calib.py`): q against k
  AUC 0.985 / balanced accuracy 0.93; z against s 0.998 / 0.98 (also on the emphatic pair). Two-class rules: "q rather
  than k", not "a q". ħ against h is not testable (too few h). Every purely acoustic rule failed calibration.
- **Seen q: a partial acquisition.** Judged q rather than k in 0.70 of the tokens (real 0.97, parent and held-out
  0.06), with a spectral shift in the right direction; the greedy decode still calls it p or k where it calls the real
  one q (matched sentences: 22 q, 78 p, 72 k of 262). Not a canonical uvular; the pair probe (0.78) is more permissive
  than either reading. The held-out arm is k by every reading.
- **Joint holdout by the calibrated rule**: marked AND judged z — hybrid 94 / 59 / 74 against flat 8 / 31 / 18 (real
  135, seen arm 128 / 115 / 130). The hybrid is above flat in three seeds; the base is degraded in seeds 2 and 3, and
  in seed 2 the held-out zˤ has lost its high-frequency frication (spectral audit), with plain z intact.
- **Working hypothesis (replaces the voicing-matched one)**: the modifier absorbs the average non-modifier features of
  the emphatics it is trained on; a held-out base then drifts toward them (non-sibilant when only ðˤ is trained,
  voiceless when only tˤ and sˤ are). Untested by intervention.
- **Twin damage, new**: with q or ħ trained, the PLAIN twins change — k decoded ɡ 26 of 73, h decoded h 0 of 31
  (parent 60 and 17). The twin-margin term may be satisfied by moving the plain twin. Unverified by acoustics.

## What "validated" means today (do not overstate)
VALIDATED: modifier MARKING of held-out emphatic sibilants by the hybrid design (three seeds, two parents for zˤ),
with a causal account of the mark. Marking is NOT a realised phoneme: with the base required, one seed of three is
at the flat arm's level. NOT validated: complete phoneme realisation (the base consonant degrades above
the trained modifier strength and is not z in the joint holdout), composition in the core lane, retention after a
second acquisition, stopping after a continuation, access from other voices. No checkpoint holds two acquired
capabilities; nothing is a release candidate (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`).

### EXPLORATORY the same night (uncalibrated recogniser decoding of the base consonant; large effects, no intervals)
- Marking and base trade against each other above the threshold: held-out zˤ decoded as z 0.87 / 0.85 / 0.75 / 0.47 /
  0.20 at strengths 0.5 / 0.75 / 1 / 1.25 / 1.5; tokens both marked and z: 8 / 76 / 78 / 54 / 14 of 150 (real speech
  121). Held-out sˤ still gains at 1.5 (26 → 34 of 57 marked and s; real speech 39).
- Swapping the core to a voiceless one keeps the marking (0.57) and changes the base (decoded s in 62 of 150, z in 3).
- Without ðˤ in training the hybrid's zˤ is marked but is no longer a z (decoded z 0.07, s in 54 of 150); without sˤ
  instead it stays a z (0.78; 80 marked and z). HYPOTHESIS: a held-out emphatic keeps its base only if a trained
  emphatic obstruent shares its voicing. One prediction made beforehand failed (sˤ was not pulled toward a voiced
  sibilant when zˤ and sˤ were both out).
- An acoustic voicing rule FAILED its calibration (balanced accuracy 0.83-0.84 against a gate of 0.85): not used.
- No completion rule passed its controls (Kabyle: half of the complete recordings judged incomplete; later speech
  makes 14-24 % of truncated items look complete): no stop-head refit was released.

## Limits that qualify every statement above
- **Modifier detection, not identity**: the pair probe says "judged marked at the expected position"; it aligns zˤ as
  the recogniser's z and cannot tell which consonant was produced (ledger NDR-02, NFR-14). Identity code exists,
  uncalibrated.
- **Shuffled control defective**: its map left 28 of 67 Kabyle segment types (12.1 % of tokens, every emphatic) with
  TRUE vectors. hybrid − shuffled on the held-out panel (+0.51) stands as measured with no single-factor reading
  (`reviews/20261211_gap_cycle/NDR01_SHUFFLED_CONTROL.md`). Corrected controls are prepared, not run.
- **Cross-voice access looks partial** in every arm, hybrid included (q marked recall 0.61-0.79 under
  donor-language voices, 0.26-0.47 under host voices; hybrid held-out arm 0.63 and 0.42): INCONCLUSIVE, probe validity under voice shift is not bounded on real speech.
- **Stopping** regresses after every tested continuation (up to 114 of 551 items at the frame cap), mostly complete content
  plus a non-speech tail. Head refit is a hypothesis, prepared, not run.
  A stop threshold of −3 removes about two thirds of the caps of the hybrid held-out arm (preservation set 51 → 16
  of 188, no item cut, phone error unchanged); emphatic cells are too small (9-19 tokens) to exclude a recall cost.
- **Survivorship**: tokens of files the scorer cannot align are in no rate (ledger OWN-32); coverage and
  missing-token bounds are reported beside every rate.
- **GPU-dependent code of 2026-12-11 is unverified**: read by three review rounds, never executed on a worker.

## Negative, for the tested form only
- Symmetric twin margin (q recall −0.33 [−0.47, −0.22] against the one-way margin): the tested utterance-level hinge; not frame-local contrast.
- Head-only and body-only scopes: worse than joint FOR q; not measured for the emphatics on the corrected trainer.
- Cross-voice invariance term A3 / A4: for that implementation (gradient into the encoder, donor audio after a host
  prompt); the principle is open.
- Weight interpolation parent → acquired: one path, one seed, one coefficient for encoder and backbone.

## INCONCLUSIVE: no difference shown (underpowered; not evidence of absence)
Function-space anchor, history noise, consistency term, voice dropouts, 2,000 steps; preservation deltas
−0.02 … +0.03 with intervals mostly containing zero.

## Withdrawn
"The hybrid arm acquires less q" (revision-2 trainer defect); "features give no advantage" (measured where any code
suffices); every statement resting on a logged loss of the revision-2 trainers (drifting learned weight).

## Open questions and what decides each
`PLAN.md` (P1-P3) and `docs/objectives.md`.

==================== GENEALOGY AND RELEASE ROADMAP (draft) ====================
# UPB model genealogy and release roadmap (2026-12-12)

Owner's direction of 2026-12-12: periodic scientific consolidation and release management instead of an ever-growing
set of experimental checkpoints. This file records the strategy, the state established from evidence, and what is
proposed. Statements are marked VERIFIED (checked on the machines or on the hub today), MEASURED (a recorded
readout), or PROPOSED. Nothing here authorises a training campaign, a deletion or an upload.

## 1. Artifact classes (binding for retention)

| class | what it is | kept as | lifetime |
|---|---|---|---|
| **STABLE_RELEASE** | a validated inference-ready model | inference weights + configuration + evidence; published revision recorded with file hashes | permanent; once published and verified against the hub, ONE local copy at most |
| **RESEARCH_ANCHOR** | a full resumable checkpoint chosen as the foundation of future research | full checkpoint (raw + EMA + optimizer), source revision, data manifests, genealogy | until superseded by a new anchor AND no pending experiment starts from it; then at most its inference weights |
| **EXPERIMENTAL** | acquisition arms, ablations, pilots, hypothesis tests | during the campaign: final checkpoint; after the campaign's consolidation: a compact evaluation snapshot (raw + EMA, no optimizer) only if a scientifically important comparison needs it, otherwise results and evidence only | expires at the consolidation that follows its campaign, unless retained by name with a written reason |

Evidence (results, logs, configurations, manifests, hashes, verdicts, listening packs) is never an artifact class to
prune: it is kept for every class. Protected provenance archives are outside this policy.

## 2. Genealogy

```
OSS English Pocket TTS (kyutai/pocket-tts, revision db04f0e, english_2026-09_24l)        FOUNDATION (public)
 ├─ LEGACY generations (multilingual fine-tunes with per-language text tables; November 2026)
 │    EU14  (recipe_eu  s1 … s9@15000)        published: pocket-tts-phonemes-multilang @ 7066fc3
 │    AFR7  (recipe_africa a1 … a6@11000)     published: pocket-tts-phonemes-africa   @ 8169de4
 │    Mixed21 / Mixed23 (v3_060)   Mixed23 N@14250 inference weights published: pocket-tts-phonemes-multilang,
 │                                 branch v3-wip @ 56a57cf and tag v3-mixed23-n-14250 @ ebb705d;
 │                                 the R2@13000 / B2@10000 references and all training checkpoints are not published
 │    pilots of 20 November, language-embedding experiments, Xhosa/Shona pilot, G2P micro-training
 │    pre-R9 UPB on Mixed23 (30 November - 6 December: deltas, adapters)   inside the protected archive
 └─ CURRENT UPB (UPB-native; from 9 December) — starts again from the English foundation
      parents, 8,000 steps, seven languages (cs en hi it sw xh yo):
        W2-HYBRID (hybrid parent 1), W2-HYBRID-P2 (hybrid parent 2), W2-FLAT, W2-ATOMIC, W2T-FLAT,
        relational parents REL1 / REL2 (gap cycle)
      acquisition arms, 1,000 steps from a parent's EMA, Kabyle donor rows + replay:
        seen arms (A4K …), held-out arms (XZ, XJ, XZS, XQ), seeds 2-3, controls, interventions
```

VERIFIED today:
- **Current parents do not depend on Mixed23.** `W2-HYBRID/train/config.json` loads `upb_native/english24l`, whose
  `model.safetensors` is a link to the hub cache file of `kyutai/pocket-tts` revision `db04f0e…`
  (`languages/english_2026-09_24l`). No current trainer, parent or arm reads a legacy checkpoint.
  Consequence for storage: that hub cache directory is an ACTIVE dependency and is excluded from cache cleanups.
- **Published legacy weights are recoverable from the hub**: the hub's `model.safetensors` of
  `pocket-tts-phonemes-multilang` (revision `7066fc3`, sha256 `1049b3ed…2061`) equals the local
  `phon/frozen/eu14-s9-15000/model.safetensors`; `pocket-tts-phonemes-africa` (revision `8169de4`, sha256
  `d938c4d1…c9bd`) equals `phon/frozen/africa-a6-11000/model.safetensors`. Both revisions are served.
- **Mixed23 (correction, 2026-12-12: an earlier version of this file said "nothing published")**: the exported
  inference weights of Mixed23 N@14250 ARE published in `pocket-tts-phonemes-multilang` — branch `v3-wip` (commit
  `56a57cf`) and tag `v3-mixed23-n-14250` (commit `ebb705d`, also branch `v3`); `model.safetensors` sha256
  `08d0698a…0d7e` in both, equal to the local `phon/hf_upload_v3_wip_20261129/model.safetensors`. NOT published: the
  raw / EMA training checkpoints, the R2@13000 and B2@10000 references and the other Mixed runs. The only consumers
  of the Mixed line are the pre-R9 experiments of the protected archive (finished) and the historical tables.

## 3. Current foundation candidates

"Universal10": **no artifact, configuration or record of that name exists** in the repository or on the machines.
It is treated below as the NAME OF THE GOAL (a consolidated ten-language foundation), not as an existing candidate.
What exists:

| candidate | what it is | validated (MEASURED) | weaknesses / unresolved |
|---|---|---|---|
| **W2-HYBRID** (hybrid parent 1) + acquisition recipe revision 3 | 7-language parent; factorised encoder (core + gated modifier lane + interaction) | seen contrasts acquired in 1,000 steps (q 0.78 against 0.09 for the parent); **held-out zˤ composed: 0.69 / 0.72 / 0.81 on three acquisition seeds, hybrid − flat +0.49 … +0.69**; held-out sˤ 0.33 / 0.53 / 0.60 (replicated by the pre-written rule); pharyngeal feature necessary and sufficient for the mark (causal table); twin false alarms 0-2 of 24 | marking, not identity: above the trained modifier strength the base consonant degrades (decoded z 0.75 → 0.20); joint holdout XJ marks but its base is not z (3 of 150); **held-out q is NOT composed (0.05, parent 0.09)**: no composition in the core lane; stopping regressed on the parents' languages and no head refit passes the controls; access from other voices INCONCLUSIVE; phone preservation underpowered |
| **W2-HYBRID-P2** (hybrid parent 2) | independent second parent, same recipe | held-out zˤ 0.78 [0.72, 0.84], gain over its own parent +0.55; decoded base z 0.76 | one acquisition seed; same open points as parent 1 |
| **W2-FLAT** | features → MLP, no factorisation | seen contrasts acquired | held-out zˤ 0.06 / 0.23 / 0.12 across seeds; one flat parent only |
| REL1 / REL2 (relational parents) | cores deranged, modifier relations kept | REL2 held-out +0.37 over its parent; REL1 +0.08 | the two maps disagree: parent-level verdict INCONCLUSIVE by the pre-written rule |
| W2-ATOMIC | embedding row per segment | baseline | cannot represent an unseen segment by construction |

Improvements that coexist in ONE checkpoint: none beyond a single acquisition. Every result above lives in a
separate 1,000-step arm from a parent: seen-q, seen-emphatics, held-out arms and seeds are different files. No
checkpoint holds "q + emphatics + restored stopping" together, and no checkpoint was tested for retaining an earlier
acquisition after a later one.

## 4. Next research anchor (PROPOSED)

**W2-HYBRID (hybrid parent 1), final checkpoint, as the RESEARCH_ANCHOR; W2-HYBRID-P2 as the one alternative anchor;
W2-FLAT as the control anchor.** Reason: the only design with a held-out composition replicated on three seeds and
confirmed on a second parent, with a causal account of the mark. The relational and atomic parents become
EXPERIMENTAL at the consolidation (results kept; snapshots only if a pending comparison needs them).
Not an anchor yet: any acquisition arm (each holds one capability and a regressed stop head).

## 5. What is missing before a Universal10 release candidate

None of this is met today; a release candidate cannot be named.
1. **A consolidated checkpoint**: the acquired capabilities together in one model, by a method to be validated
   (sequential acquisition with replay of earlier donors, or one joint acquisition; distillation only if those
   fail). Independently trained arms are NOT merged by averaging weights.
2. **Retention**: after each added capability, the earlier ones re-measured on their own panels (target recall AND
   twin false alarms), and the parents' languages re-measured with adequate power (today underpowered).
3. **Identity-preserving composition**: base identity measured, not only the mark (decoding is exploratory today);
   the strength / identity trade-off resolved (base-conditioned gating, per-segment strength).
4. **Core-lane composition**: currently absent (held-out q). Either a design that achieves it or an explicit
   statement that new places need seen data.
5. **Stopping**: a head refit or training change that passes the completion controls on Kabyle and on the parents'
   languages. No refit is released today.
6. **Cross-speaker behaviour**: a probe validated under voice shift, then access from host voices.
7. **Coverage**: ten languages is a target, seven are trained plus one acquisition language; the three to add and
   their data admission (licences, donors) are not decided.
8. **Listening**: a listening pack with successes and failures read by the owner.
9. **Inference compatibility**: an export that the public runtime loads (the UPB encoder replaces the text
   conditioning: a loader and a small runtime change are needed; not built).

## 6. Release gates (minimum evidence)

| gate | reproducibility | evidence | quality / listening | licensing and provenance | inference | limits |
|---|---|---|---|---|---|---|
| **Experimental research checkpoint** | trainer revision pinned, command and seed recorded, gate entry passed | its own readout with controls; failed predictions recorded | none required | data rows from admitted sources | evaluator loads it | — |
| **Internal RESEARCH_ANCHOR** | bit-identical or documented rerun path; data manifests and hashes; genealogy to the foundation | capability replicated on ≥ 2 seeds and ≥ 2 parents or the limit stated; retention of the parents' languages measured with power; ledger stage clean | owner listening of a pack with failures | every training source licensed for research use, recorded | full checkpoint resumes (resume smoke) | written known-weakness list |
| **Public experimental release** | as anchor + export procedure reproducible; hashes of published files | all anchor evidence + cross-speaker and stopping measured (may be weak, must be stated) | listening pack published or described; no systematic failure hidden | licences compatible with redistribution of WEIGHTS; third-party notices; model card with data sources; **owner's explicit approval** | loads in the documented runtime from a clean install | model card states limits and "experimental" |
| **Public stable release** | as above + independent rerun of the export and evaluation | every claimed capability with target recall, twin false alarms, coverage and uncertainty; retention; stopping reliable on every supported language | owner listening sign-off per language | as above, reviewed | clean-install smoke on the supported runtimes | limits documented; **owner's explicit approval** |

## 7. Legacy generations: retention classification and proposal

The owner does not intend to resume EU14, AFR7 or the Mixed models; current UPB does not read them (section 2).
Local weight files still held after today's cleanup (allocated GiB, machine 1 / machine 2):

| family | m1 | m2 | class of what remains | PROPOSED |
|---|---|---|---|---|
| EU14 line (`recipe_eu`) | 95.5 | 2.4 | published inference weights recoverable from the hub (verified); lineage boundaries; final checkpoints with optimizers | keep ONE local copy of the published file and the final full checkpoint s9@15000 on one machine as cold storage; retire every other final, boundary checkpoint and optimizer |
| AFR7 line (`recipe_africa`) | — | 93.2 | as EU14 | as EU14 (a6@11000) |
| Mixed21 / Mixed23 (`v3_060`) | 225.1 | 177.8 | N@14250 inference weights published (see section 2); R2@13000 and B2@10000 are unpublished references of demonstrated value (the pre-R9 findings rest on them) | keep, on one machine each plus one copy on the other: R2@13000 and B2@10000 as inference weights + ONE full checkpoint of R2@13000; retire all other runs' finals, milestones' optimizers and candidates |
| language-embedding experiments | 36.7 | 132.7 | unpublished experiments, concluded | keep results; retire all weights except one exported model per arm that a finding cites |
| pilots of 20 November | 43 | — | superseded by EU14 | retire all weights; keep results |
| Xhosa / Shona pilot, diagnostics | — | 97 | unpublished pilot | keep the best exported model per arm; retire the rest |
| G2P micro-training | — | 70.6 | concluded comparison (OLD vs NEW frontend) | keep the two best exported models; retire checkpoints and milestones |
| `frozen/`, `release_v2/` (exports and frozen checkpoints of EU14 / AFR7 stages) | 25.4 | 19.5 | the published files (kept once) and earlier stages' exports | one copy per published file; earlier stages' frozen pairs retired |

Upper bound of what this proposal frees: about **380 GiB on machine 1 and 520 GiB on machine 2** (exact numbers come
from the allowlist, built with the same manual procedure, when the owner approves the classification). With today's
measured free space (776.7 / 848.9 GiB) that reaches about 1.15 / 1.35 TiB. NOT done: nothing of this table has been
removed; it needs the owner's approval because it retires FINAL checkpoints and unpublished weights.
Before execution, per family: the hub hash check repeated for every published file; a search that no record of the
current campaign names the file; the kept set copied and verified on the second machine.

## 8. Storage requirements under this policy (estimates)

Measured unit sizes: full acquisition checkpoint 4.7 GiB (optimizer 2.3, raw 1.2, EMA 1.2); evaluation snapshot
2.5 GiB; inference export 1.25 GiB; an 8,000-step parent's final checkpoint 4.7 GiB.
- **Permanent** (anchors and releases): foundation 1.3; three anchors in full (≈ 15) with their evaluation audio
  (≈ 10 as FLAC); legacy cold set (EU14, AFR7, Mixed23 incumbent + candidate: ≈ 15); evidence trees (results, logs,
  token exports: ≈ 30 per campaign). **About 75-100 GiB per machine**, plus datasets (unchanged) and the protected
  archive.
- **Peak experimental**, one campaign of about 30 arms per machine with final-only checkpoints: 30 × 4.7 = 141 GiB
  of checkpoints + ≈ 25 GiB of generated audio as WAV (≈ 8 as FLAC) + fetch copies from the peer (≈ 30).
  **About 200 GiB per machine at peak**, falling to about 75 (snapshots of the arms a comparison needs) or less after
  the campaign's consolidation.
- Admission rule: a campaign is released only if free space after its forecast peak stays above the 350 GiB
  restriction line; at today's free space that holds with margin.

## 9. Capability consolidation: design questions to settle BEFORE any training (PROPOSED order)

1. CPU / small-GPU diagnostics first: does a second acquisition from an acquired arm keep the first capability
   (two 1,000-step arms in sequence, with and without replay of the first donor rows)? Cost: about 1 GPU-hour.
2. Joint versus sequential acquisition of {q, emphatics} from the anchor, same budget, both read on all panels.
3. Stopping: refit or joint training of the stop head inside the acquisition, judged by the completion control set.
4. Only then a consolidation candidate: one model, all panels, retention, identity, voices, listening.
The evidence, the proposed design and its GPU and storage cost are presented to the owner before item 2 or any
larger run; the cumulative authorisation stands at 80 GPU-hours (68.66 used by the budget guard's count on 2026-12-12).

==================== MODEL REGISTRY ====================
# Model registry (2026-12-12)

One line per model that matters. Classes: `GENEALOGY_AND_RELEASE_ROADMAP.md`. Paths are relative to the worker's
home; `$R9` = `fable-upb-staging/regression/upb_native_r9`. A hash named "index" is the sha256 in the checkpoint's
index file beside it (`checkpoint_N.json`).

## Foundation
| model | where | identity |
|---|---|---|
| OSS English Pocket TTS, 24 layers | `upb-runtime/foundation/english24l/` on both workers (hard links to the hub cache files) | `kyutai/pocket-tts` revision `db04f0e`, `languages/english_2026-09_24l`; `model.safetensors` sha256 `778b53db…9f9a`, `tokenizer.json` `f498428e…6687` |

## Research anchors (designated by the owner on 2026-12-12; a research designation, NOT a release)
| role | model | final checkpoint (worker's home relative) | sha256 recorded in its index | configuration (sha256 of `train/config.json`) |
|---|---|---|---|---|
| **primary research anchor** | **W2-HYBRID** (hybrid parent 1, `hybrid_v3`, 8,000 steps) | worker 1: `$R9/runs/W2-HYBRID/train/checkpoint_008000.pt` | `0eedf70c4b1b3787da149231d6212bb2565af620a93c38d9b402fb108da429e5` | `3df57abd4c699d9e4bb21cbce75548f7e93eeaa0c19bec11c918bbab048c1b8f` |
| independent alternative | **W2-HYBRID-P2** (hybrid parent 2, `hybrid_v3`) | worker 1: `$R9/runs/W2-HYBRID-P2/train/checkpoint_008000.pt` | `d6dd111cb20a2064ec4ab52d35b658f09f0a8ca775cfc247eead2adf547b3f51` | `74ca6fa6fb4e2fbe92c4235a9505aecb1d489fc2160fc9b2650984938c2b1d64` |
| scientific control | **W2-FLAT** (flat parent, `flat_v2`) | worker 2 and worker 1: `$R9/runs/W2-FLAT/train/checkpoint_008000.pt` | `43d2872375e1b62207e79c444453b6e6bb0d0cb758b65de4e774e038d5e19c26` (same on both workers) | `210d79c10b04b730bcda348eed4e1c9bb1692cf63a08b8f4c522f22a62d47354` |

All three start from the foundation above, are trained on seven languages (cs en hi it sw xh yo) and are kept as
FULL resumable checkpoints with their trajectories (never reduced to snapshots, never touched by cleanups). The
hashes are the ones written by the trainer at save time; re-hash the file before a campaign that starts from it.
What the anchor is validated for: modifier MARKING of held-out emphatic sibilants (three acquisition seeds; second
parent for zˤ) with a causal account. What it is NOT validated for: complete phoneme realisation (base identity),
core-lane composition (held-out q fails), retention after a second acquisition, stopping after a continuation,
access from other voices (`FINDINGS.md`, `NEXT_CYCLE.md`).

## Other current models (UPB-native)
| model | class | status | where | evidence |
|---|---|---|---|---|
| REL1, REL2 (relational parents) | EXPERIMENTAL | verdict INCONCLUSIVE | `$R9/runs/W2-REL1`, `W2-REL2` (worker 1) | readout sections 19-21 |
| W2-ATOMIC, W2T-FLAT, W2-SHUF, W2B-FLAT, W2H-FLAT | EXPERIMENTAL | baselines and historical controls | `$R9/runs/` | reports of 9-11 December |
| acquisition arms (`ACQ-*`, `R10-*`: seen, held-out XZ / XJ / XZS / XQ, seeds 2-3, controls) | EXPERIMENTAL | each holds ONE acquisition; stop head regressed | `$R9/runs/<ARM>/train/checkpoint_001000.pt` (final only; intermediates named by a record are kept) | `reviews/20261211_evening/NIGHT_READOUT.md` |

Retained artifact of a NEW finished arm (from 2026-12-12): a verified snapshot with `retention.json` beside it
(original sha256, snapshot sha256, identity proof): `STANDALONE.md`.

No STABLE_RELEASE exists for current UPB. "Universal10" is a goal, not an artifact.

## Legacy generations (not resumed; retention proposal in the roadmap, section 7)
| model | published | local | identity |
|---|---|---|---|
| EU14 (`recipe_eu` s9@15000) | `pocket-tts-phonemes-multilang` revision `7066fc3` | `frankenstein-lab/phon/frozen/eu14-s9-15000/` | published `model.safetensors` sha256 `1049b3ed…2061` = local file (verified 2026-12-12) |
| AFR7 (`recipe_africa` a6@11000) | `pocket-tts-phonemes-africa` revision `8169de4` | `frankenstein-lab/phon/frozen/africa-a6-11000/` | sha256 `d938c4d1…c9bd` = local file (verified 2026-12-12) |
| Mixed23 N@14250 (inference weights) | `pocket-tts-phonemes-multilang` branch `v3-wip` @ `56a57cf`, tag `v3-mixed23-n-14250` @ `ebb705d` | `frankenstein-lab/phon/hf_upload_v3_wip_20261129/model.safetensors`; training state: the step-14250 files kept under `langemb_exp` and `g2p_microtrain` | sha256 `08d0698a…0d7e` = local file (verified 2026-12-12) |
| Mixed references R2@13000, B2@10000 (`v3_060`) | NOT published | `frankenstein-lab/phon/v3_060/` (hard-linked milestones, `candidates_20261126/`) | unique unpublished models; backbone of the pre-R9 experiments in the protected archive |
| per-language deltas | `pocket-tts-deltas` revision `d831bfd` | — | published |

==================== OBJECTIVES AND ARCHITECTURE NOTES ====================
# Objective and hypotheses

UPB is not a multilingual fine-tune of a TTS model. The object of study is a **shared phonetic backbone** that can:
1. acquire a phonetic capability from real speech of a donor language;
2. reuse it in other languages and with other voices;
3. compose phonetic identities and modifiers, including combinations never trained;
4. acquire missing capabilities incrementally, preserving the existing ones;
5. use one shared model (no per-language models) with minimal dependence on language conditioning and on the voice prompt;
6. stay efficient at inference (no added modules, one model).
Pocket TTS (a flow-matching backbone) is the experimental foundation today; UPB's claims are about the phonetic
interface and the acquisition method, and should survive a change of backbone.

## Hypotheses, status, and the experiment that decides
| hypothesis | status | decided by |
|---|---|---|
| A capability is acquired in a short continuation without losing the parents' languages | acquisition of SEEN contrasts MEASURED (q replicated across seeds; zˤ as a marked rate); phone preservation INCONCLUSIVE (underpowered); stopping on the parents' languages: MEASURED regression | powered preservation panel over several seeds |
| The factorised encoder lets the backbone COMPOSE base + modifier for a held-out segment | HYPOTHESIS (a one-seed held-out zˤ marked rate is MEASURED; consonant identity, mechanism, replication and valid controls pending) | replications; causal table; joint holdout; identity; relational parent |
| Composition holds beyond the modifier lane (place + manner) | open | q held out |
| Composition needs phonetically true features, not only a consistent code | open; the historical shuffled control cannot answer | relational shuffled parent against the hybrid one |
| An acquired capability is accessible from other voices | INCONCLUSIVE (q marked recall 0.26-0.47 under host voices against 0.61-0.79 under donor-language voices, but the probe's validity under voice shift and speaker similarity are not validated) | probe validity under voice shift first; then matched-timbre data |
| Stopping can be restored by refitting the 1,025-parameter head on the model's own states | hypothesis | head refit with free-running confirmation |
| Several donors of one feature reduce the binding to one donor's voices | never tested | needs an admitted second donor |

What is demonstrated and what is not: `../FINDINGS.md`. Ideas tested, invalidated or never run: `IDEA_INVENTORY.md`.
# Architecture and phonetic representation

- **Backbone**: Pocket TTS FlowLM, 24 layers, flow matching over codec latents at 12.5 frames per second; a linear
  head `flow_lm.out_eos` (1,025 parameters) on the guidance-combined state decides stopping (served threshold −1;
  a readout at −3 on 2026-12-11 is an exploratory diagnosis, not a new default).
- **Encoder** (`upbn/encoder.py`, class `UPBEncoder`): IPA text → segments (`upbn/phonetics_v2.py`) → per-segment
  vector → layer norm → low-rank language FiLM → two context blocks (kernels 3 and 5, receptive field ±3 segments)
  → projection → L2 norm × gain. It replaces the backbone's text conditioning.
- **Arms** (`cfg.arm`): `atomic_fixed` (embedding row per segment, `<unk>` row for unseen), `flat_v2` (features → MLP),
  `hybrid_v3` and `hybrid_v3_shuffled`.
- **Hybrid front**: `core = additive(x without the modifier lane)`; `gate = sigmoid(mod_gate(core)) * x[modifier lane]`;
  `h = core + mod_scale * (gate @ modifier)`; plus `inter = inter_out(gelu(inter_in(x)))`, dropped per token in
  training (30 %). The modifier rows start at random initialisation and are trained only where a modifier occurs.
- **Schema v3** (`upbn/schema_v3.py`): 129 features in lanes `core`, `modifier`, `tone`, `state`, `unknown`.
  An emphatic differs from its plain twin by one bit (`mod_pharyngealized`); voicing is privative.
- **Shuffled arm**: `cfg.shuffle_map` sends a stress-free segment key to the segment whose TRUE vector is used; a key
  absent from the map keeps its own vector (this is the defect of the historical control: ledger NDR-01).
- **Checkpoints**: one file with `model`, `cpe` (encoder state), `cpe_config`, `ema`, `config`, optimiser state.
  Evaluation reads raw or EMA weights explicitly. A derived checkpoint is a new file with a whole-checkpoint
  equality proof (`experiments/r9/next/derive_*.py`).
- **Languages**: parents on seven languages (cs, en, hi, it, sw, xh, yo); Kabyle is the acquisition language.

==================== ACQUISITION TRAINER: options and setup (upbn/acquire3.py, first part) ====================
#!/usr/bin/env python3
"""Incremental donor admission, recipe revision 3 (corrected trainer; `acquire.py` is the unchanged revision 2).

Same task, data handling, checkpoint schema and resume contract as `acquire.py`. Differences, all from the
verification of 2026-12-10 (`reviews/20261210_neon_training_review/VERIFICATION.md`):

  loss weight      the learned loss weight of the flow objective is replaced by the constant reference
                   (log-variance 0.0, see objective3.py): not optimised, not clipped, not averaged.
  telemetry        unweighted flow_diag / flow_distill / EOS / twin / anchor terms, gradient norm per parameter
                   group before clipping, and how often each clipped group was clipped.
  contrast pass    true and twin text share every random draw (encoder dropouts, voice dropout decision, noise,
                   flow time); the configured --voice-dropout applies to it; the margin uses the instantaneous
                   flow_diag error only (no gradient through the self-distillation term); optional restriction to
                   the frames the edit moves most (--twin-frame-frac).
  replay draws     no row is drawn for an objective that is switched off (the invariance term of revision 2 is
                   not part of this trainer).
  scope            --selective-modules / --freeze-modules name backbone modules besides transformer layers, so
                   the flow head, the input projection and the voice projection can be isolated.
  retention        optional function-space anchor of the replay rows to the frozen parent (--anchor-z-weight,
                   --anchor-eos-weight); optional noise on the teacher-forced audio history (--history-noise).
  dev losses       evaluated with the fixed weight and reported per term, so they are comparable across runs.

Symmetric twins need no code: list both directions in --twin-pairs (q:k,k:q,...).
Every option that changes the objective is off by default; a revision-3 arm differs from its control in one flag.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from upbn import objective3 as O  # noqa: E402
from upbn import phonetics_v2 as v2  # noqa: E402
from upbn import schema_v3 as v3  # noqa: E402
from upbn import train as T  # noqa: E402
from upbn.acquire import parse_layers, twin_text  # noqa: E402
from upbn.encoder import build_encoder  # noqa: E402

MODULES = {"flow_net": ("flow_net",), "input_linear": ("input_linear",), "out_norm": ("out_norm",), "out_eos": ("out_eos",),
           "speaker_proj": ("speaker_proj_weight",), "bos": ("bos_emb", "bos_before_voice")}
# arguments that define the experiment: a resume must carry the same values as the checkpoint it continues
RESUME_LOCKED = ("parent_weights", "donor_language", "init_language_from", "replay_languages", "exclude_donor_segments",
                 "max_donor_rows", "max_replay_rows", "max_dev_rows", "replay_stratified", "scope", "selective_layers", "selective_modules",
                 "freeze_modules", "steps", "batch_size", "donor_share", "contrast_batch", "twin_pairs", "twin_weight",
                 "twin_margin", "twin_frame_frac", "anchor_z_weight", "anchor_eos_weight", "history_noise",
                 "flow_batch_multiplier", "text_dropout", "voice_dropout", "donor_voice_dropout", "lr_backbone",
                 "lr_encoder", "lr_min_ratio", "warmup", "weight_decay", "clip", "ema_decay", "eos_weight", "eval_every",
                 "seed", "eval_seed", "max_seconds", "prompt_seconds", "allow_existing_language")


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


def module_list(spec: str) -> list[str]:
    names = [x.strip() for x in spec.split(",") if x.strip()]
    bad = [n for n in names if n not in MODULES]
    if bad:
END OF BUNDLE B
