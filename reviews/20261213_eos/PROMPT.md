You are an independent scientific reviewer (role: Neon, high effort). Subject: STOPPING (end-of-speech, EOS) in a phoneme-conditioned flow-matching TTS that is continued generation after generation on new languages, and the criteria by which a continued checkpoint may be promoted. You did not run these experiments. Do not defer to the authors' reading.

Evidence in the bundle: the findings file (history of the stopping problem: every continuation regressed stopping; a stop threshold shift helped one arm; no completion rule passed its controls; a head refit was prepared and never run), the supervised-track document (promotion gates in section 6, the stabilised bundle K0s, the plain arms), and readout sections 28-31 with counts of generations at the frame cap per arm and panel. Latest facts: plain supervision at 1,000 steps regressed stopping heavily in one seed (33 of 146 on one Kabyle panel, 22 of 188 on the parent-language panel) and not in the second (3 of 146); at 2,000 steps (one seed) nothing is at the cap on the Kabyle panels; the "stabilised" bundle lost acquisition; twin-term arms had 0-2 at the cap on Kabyle panels but 6-17 of 188 on the parent panel.

Questions:
1. What do the counts actually support about the CAUSE of the stopping regression (continuation itself, learning rate / EMA restart at a fork, the new language's long rows, replay composition, the stop head receiving no anchor, seed)? For each hypothesis: which existing numbers favour or contradict it, with binomial uncertainty where counts are small, and one measurement on EXISTING checkpoints or generations (no training) that would separate it.
2. "Generations at the frame cap" as the stopping metric: what does it miss (late stops under the cap, early stops, trailing non-speech, truncation), and what is the minimal, calibratable metric set for a promotion gate (with how each is validated on real speech and with which negative controls)? The team has a toolkit with trailing-silence and CTC-tail checks; say what you would require of it.
3. Is the seed-to-seed difference at 1,000 steps (33 vs 3 of 146) compatible with one process, or does it indicate a bistable failure (e.g. the stop head drifting past a threshold)? What would you look at in the trainer's per-step logs and in the stop-logit distributions of the two seeds?
4. The promotion gates of section 6: are they sufficient and testable as written? Where can a checkpoint pass them while stopping worse in practice? Rewrite the stopping gate as a pre-registered rule with thresholds relative to the anchor and to real speech, including the uncalibrated languages (how to treat them without calling them a pass).
5. Interventions, ranked by expected information per GPU-hour, each with a falsifiable prediction and a minimal controlled experiment against the plain arm: stop-threshold calibration at inference (no training), a stop-head refit on free-running states, an EOS anchor on replay rows only, continuing the parent's EMA instead of restarting it, a cool-down only at the end, shorter donor rows. Which are confounded with acquisition and how to tell?
6. Which statements about stopping in the findings file or in readout sections 29-31 are stronger than their evidence?
Be quantitative; show intervals.

===== FILE FINDINGS.md =====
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
- **CORRECTED the same day (readout section 27)**: the first two-class rule counted deleted and third-sound tokens;
  the numbers below use the corrected ONE-AGAINST-THE-REST rule (q: AUC 0.981 / 0.93; z: 0.995 / 0.97).
- **Seen q: a partial acquisition.** Judged q in 0.35 of the tokens (real 0.97, parent and held-out 0.03); the greedy
  decode calls most of the others p or k (matched sentences: 22 q, 78 p, 72 k of the 262 the real recording gives as
  q). Not a canonical uvular; the pair probe (0.78) is far more permissive. The held-out arm is k by every reading.
- **Joint holdout with the base required**: marked AND judged z — hybrid 94 / 30 / 67 against flat 8 / 31 / 18 (real
  132, seen arm 125 / 113 / 130). **Seed 2 is at the flat arm's level: held-out zˤ is not replicated in one of three
  seeds**; there the held-out zˤ has lost its high-frequency frication (spectral audit) while plain z is intact.
- **Working hypothesis (replaces the voicing-matched one)**: the modifier absorbs the average non-modifier features of
  the emphatics it is trained on; a held-out base then drifts toward them (non-sibilant when only ðˤ is trained,
  voiceless when only tˤ and sˤ are). Untested by intervention.
- **Objective defect (code reading, independent review)**: the twin-margin term can be satisfied by RAISING the plain
  twin's error (no detach, no anchor on the plain twin). Not yet tested by a corrected run.
- **Twin damage, new**: with q or ħ trained, the PLAIN twins change — k decoded ɡ 26 of 73, h decoded h 0 of 31
  (parent 60 and 17). The twin-margin term may be satisfied by moving the plain twin. Unverified by acoustics.

## MEASURED on 2026-12-12, afternoon and evening: sequential acquisition and plain supervision (readout sections 28-30)
Scope: Kabyle on W2-HYBRID, 1,000 steps per stage, joint zˤ = marked AND decoded z of 150 tokens; one or two seeds
as stated. Capability B (ħ) has NO valid evaluator (its control reads 0.70 where "absent" needs ≤ 0.4): nothing is
claimed about it.
- **Retention after a second stage is PARTIAL, in two seeds** (A alone 110 / 111; A→B 89 / 85); the reverse order
  keeps A (116 / 111): the order effect is REPLICATED by the written threshold (section 29.1). Rehearsal of A's rows
  keeps it (121), a replay-only continuation keeps it (107) (sections 28, 29.2).
- **The revision-5 twin term destroys the plain twin** when the pair is trained from a model where the margin is
  not met and the encoder is trained: plain h decoded h 0-1 of 31 against 17 (parent) and 22 (real) (section 29.2;
  ledger D12-16).
- **Revision 6, stage 1 (one seed; sections 30.1 and 30.4)**: with the twin detached and local frames, plain h
  survives (20 and 23 of 31 against 0) — the two changes are not separated. Plain k does NOT survive in the
  detached arm (decoded k 39 of 73, judged q 29 of 73); with the local anchor it does (58, 7). Counting the false
  alarm, neither arm separates q from k better than revision 5 (d' 0.85 and 0.83 against 1.71): the anchor moves
  the operating point, not the separation. No arm meets the four pre-written rules. Mechanism: HYPOTHESIS.
- **Plain supervised Kabyle, no twin term, two seeds** (`K0`, `K0b`; sections 29.5, 30.3): the emphatics are
  PARTIAL in both (joint zˤ 85, 72 against 100-118 with the term): the base is as good, the marking is short; plain
  twins PRESERVED in both; q 0.23 and 0.26 of 110 (parent 0.02; the twin-term arm 0.36). The heavy stopping
  regression of the first seed on the Kabyle panels (33 of 146 at the cap) is not replicated in the second (3).
- **A weight merge of two single-capability arms is not a consolidation** (diagnostic; section 29.3): the full sum
  loses both plain twins and degrades the parent languages.
- **Parent languages**: no calibrated language (cs, en, it, sw) degraded by any arm read so far; **stopping
  regresses in every continuation** (6-22 of 188 at the cap against 0), with or without the twin term (29.4).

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

===== FILE docs/SUPERVISED_TRACK.md =====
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

### 13.1 `K0Lb`: second seed of `K0L`, and the full q panel of `K0L` (pre-registered 2026-12-12 21:50 UTC, after `K0L`'s Kabyle panels were read, before its preservation panel)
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

===== readout sections 28-31 =====
## 28. Cycle NC1, first part: one seed of every arm, the continuation controls, the swap and the strength diagnostics (12 December, 12:31-15:57 UTC)
Rules and predictions: `docs/NEXT_CYCLE.md` ("Cycle NC1" and its amendments, all written before the readouts they
judge). Tables: `reviews/20261212_nc1/tables/` (c1, c2). Every new arm has ONE acquisition seed here; the second
seed, A→J, the frozen-encoder arm, the merge and the preservation panels are in section 29. Generation uses the raw
weights of each arm, guidance 2, seed 11, as every readout of the cycle. "joint zˤ" = probe-marked AND greedy-decoded
z, of 150 (the rule's count); "calibrated" = marked AND judged z by the one-against-the-rest rule.

### 28.1 The arms
| arm | second stage | joint zˤ | calibrated | marked | plain z ok / 24 | sˤ joint / 57 | q judged q / 110 | plain h decoded h / 31 | ħ recall − h false alarm |
|---|---|---|---|---|---|---|---|---|---|
| real speech | — | 121 | 132 | 139 | 24 | 39 | 108 | 22 | 0.97 |
| parent | — | 31 | 30 | 38 | 18 | 8 | 2 | 17 | 0.21 |
| joint, twin term (seen arm, seed 1) | — | 112 | 125 | 142 | 23 | 29 | 40 | **0** | 0.82 |
| A-only | — | 110 | 129 | 135 | 21 | 26 | 30 | 20 | **0.70** |
| B-only | — | 5 | 5 | 5 | 22 | 7 | 46 | **0** | 0.97 |
| C_A (A-only + 1,000 steps of the same) | A's rows | 130 | 141 | 148 | 22 | 32 | 44 | 20 | 0.59 |
| C_B (B-only + 1,000 steps of the same) | B's rows | 1 | 2 | 2 | 22 | 8 | 64 | 1 | 0.91 |
| **A→B** | B's rows | **89** | 105 | 112 | 20 | 20 | 48 | 13 | 0.81 |
| **B→A** | A's rows | **116** | 132 | 136 | 24 | 31 | 63 | 14 | 0.65 |
| A→replay only | no Kabyle | 107 | 124 | 133 | 21 | 32 | 19 | 20 | 0.42 |
Generations at the frame cap: 0-2 of 146 / 58 / 100 in every arm above.

### 28.2 Verdicts by the pre-registered rules
1. **Rule 1 — A acquired by A-only: MET** (110 ≥ 100).
2. **Rule 2 — B absent without its rows: FAILED.** A-only, which never saw ħ or ʕ, reaches a ħ|h margin of 0.70
   (ceiling for "absent": 0.40), while its ħ is decoded f in 42 of 72 tokens. The probe margin does not separate
   "has ħ" from "has not": **capability B has no valid evaluator**, and every B statement of the cycle is
   UNSUPPORTED (the rule's other half — B-only 0.97 ≥ 0.60 — is therefore not a finding either). Real ħ itself is
   decoded ħ by the recogniser in 24 of 72 only.
3. **Rule 3 — A absent without its rows: A is absent in B-only** (5; the rule's wording expected "within 18 of the
   parent's 31", B-only is 26 BELOW it: training without the emphatics' rows removes even the parent's spurious
   marking). The never-saw-A level used by rule 4 is 5.
4. **Rule 4 — retention of A after B: PARTIAL** (89: under 100, far above 5). Against C_A (130) the second stage
   cost 41 of the count; against A-only (110), 21. The loss is in the MARKING (135 → 112 marked), not in the base
   (decoded z 122 → 123).
5. **Rule 5 — retention of B after A**: nominally RETAINED (0.65 ≥ 0.60), C_B 0.91 — UNSUPPORTED (rule 2).
6. **Rule 6 — order**: on A, B→A (116) is at the level of the single joint acquisition (112) and of A-only (110);
   A→B (89) is not. One seed each: section 29 has the replication.
7. **Amendment — A→replay only: RETAINED** (107). With A→B PARTIAL and the replay-only continuation RETAINED, the
   partial loss is **interference by the second stage's Kabyle training, not drift by continuation**.
Predictions recorded before the readouts: (i) A→B loses A at least partly — HELD; (ii) C_A stays ≥ 100 — HELD
(130); (iii) B→A keeps the ħ contrast less than C_B — nominally held (0.65 against 0.91) on an evaluator that
failed its control: NOT COUNTED.

### 28.3 What else the table shows (observations, not pre-registered)
- **The plain twin is damaged exactly where its pair is in the twin term.** Plain h decoded h: parent 17 of 31;
  arms whose last stage trained the pair ħ:h — seen 0, B-only 0, C_B 1; arms that never trained it — A-only 20,
  C_A 20, A→replay 20; arms that trained it in one of two stages — A→B 13, B→A 14 (h comes back when a later stage
  has no ħ:h pair and real h rows). Six arms on each side of the pair: this is the outcome the code reading of
  ledger D12-16 predicted, and the control for the revision-6 pilot.
- **q grows with exposure.** Judged q of 110 on the sub-panel: 1,000 steps with q rows — A-only 30, B-only 46,
  seen 40; 2,000 steps — C_A 44, A→B 48, B→A 63, C_B 64; A→replay (no further q rows) falls to 19. The seen arm's
  "partial q" is at least partly under-training, not only a matter of the objective.
- More steps on the same rows also raise A (C_A 130 against 110, calibrated 141 of 150: above real speech's own 132
  on this panel).

### 28.4 Encoder / backbone swap in the joint holdout {zˤ, sˤ} (diagnostic files, zˤ panel)
Control (plain z decoded z ≥ 20 of 24): met by three swaps (22, 22, 21), **not** by backbone 2 + encoder 3 (19):
that one is UNINTERPRETABLE by the rule and is listed only. The swapped files stop badly (29-33 of 146 generations at
the cap in three of four; 2 in the fourth): the two halves are co-adapted, a second caveat.
| file | decoded z / 150 | judged z (calibrated) | marked | joint |
|---|---|---|---|---|
| seed 2 as trained | 41 | 0.52 | — | 25 |
| seed 3 as trained | 76 | 0.59 | — | — |
| backbone 3 + **encoder 2** | 32 | 0.24 | 120 | 25 |
| backbone 1 + **encoder 2** | 37 | 0.32 | 115 | 25 |
| backbone 2 + encoder 3 (control failed) | 70 | 0.55 | 111 | 53 |
| **backbone 2** + encoder 1 | 117 | 0.87 | 104 | 79 |
By the rule (the half whose origin in seed 2 gives judged z ≤ 0.65 carries the loss): **the encoder of seed 2
carries the loss of the base** — with either other backbone it gives seed 2's low count (32, 37 against 41), while
seed 2's backbone with the encoder of seed 1 gives 117 decoded z. With the front end measured equal across seeds
(section 26), what differs is in the encoder's context layers and projection. This CORRECTS the sentence of
section 27 that left "context layers or the backbone" open, and the earlier "ruled out for the encoder front" stays
true for the lookup only.

### 28.5 Modifier strength in seed 2 (the pharyngeal vector scaled in a diagnostic copy)
| strength | marked | decoded z | joint (rule: ≥ 60 at either strength) | calibrated joint |
|---|---|---|---|---|
| 1.00 (as trained) | — | 41 | 25 | 30 |
| 0.80 | 88 | 108 | **61** | 72 |
| 0.65 | 48 | 128 | 41 | 45 |
**An operating point exists** by the rule (61 at 0.80): lowering the modifier's strength by a fifth restores the
base (108 decoded z) while 88 of 150 stay marked. So in seed 2 the modifier, as its encoder uses it in context,
overshoots: the held-out zˤ is produced past z. Limits: one seed, one strength above the threshold by one token,
27-30 of 146 generations at the cap in both copies (the seed-2 arm's own stopping is not better), no calibration
of the strength on real speech. It is a diagnosis, not a recipe.

## 29. Cycle NC1, second part: second seed, rehearsal, frozen encoder, diagnostic merge, preservation; `K0` (12 December, 15:57-17:50 UTC)
Tables: `reviews/20261212_nc1/tables/` (c3, c4, `preserve_pv2.txt`). Rules: `docs/NEXT_CYCLE.md` (amendments of
14:22 and 15:10 UTC), `docs/SUPERVISED_TRACK.md` section 9. The analysis scripts were corrected after an independent
code review on 13 December (`reviews/20261213_code_review/`); a re-run of an analysed arm gives the same numbers.

### 29.1 Second seed (20261210) and the order effect
| arm | joint zˤ seed 1 | seed 2 | calibrated seed 2 | plain h decoded h, seed 2 |
|---|---|---|---|---|
| A-only | 110 | 111 | 121 | 21 |
| B-only | 5 | 13 | 14 | 0 |
| A→B | 89 | 85 | 99 | 13 |
| B→A | 116 | 111 | 126 | 21 |
By the rule written before these arms: **the order effect is REPLICATED** (B→A exceeds A→B by 26 in the second
seed; threshold 18; first seed 27). Rule 1 (A acquired alone): met again. Rule 3 (A absent without its rows): met.
Rule 4 (retention of A after B): **PARTIAL in both seeds** (89, 85). Two seeds in one direction make it a supported
observation, not an estimate of its size.

### 29.2 What retains A through a second stage
| second stage from A-only | joint zˤ | verdict (rule 4) | plain h decoded h |
|---|---|---|---|
| B's rows (A→B) | 89 | PARTIAL | 13 |
| B's rows, encoder frozen (`ABE0`) | 98 | PARTIAL, two tokens under the threshold | 22 |
| all rows, A's included (`A→J`) | 121 | **RETAINED** | 22 |
| A's rows again (C_A) | 130 | RETAINED | 20 |
| no Kabyle (A→replay) | 107 | RETAINED | 20 |
- **Rehearsal works**: with A's rows in the second stage A is kept and improved (121; calibrated 139).
- **Frozen encoder**: 98 against A→B's 89 — nine tokens, inside the spread of the seeds. By the amendment's rule the
  arm is not RETAINED, so the loss is not carried by the encoder alone; it is not shown to be carried by the
  backbone alone either. INCONCLUSIVE at one seed.
- **CORRECTION of section 28.3.** "The plain twin is damaged exactly where its pair is in the twin term" was too
  strong. Two arms train the pair ħ:h in their last stage and keep plain h (22 of 31): `A→J`, whose margin is
  already met on average when the stage starts (mean gap 0.15 at the first step, three times the margin; no row active at the last logged step), and `ABE0`, whose encoder
  does not move. What the eleven arms support: plain h is destroyed (0, 0, 1, 0 of 31) when the pair is trained
  from a model in which the margin is NOT yet met AND the encoder is trained; it is kept when either condition is
  absent. The damage goes through the encoder, as the revision-5 recipe trains it at twenty times the backbone's
  rate.

### 29.3 Diagnostic weight merge of A-only and B-only (not a consolidation method)
Weights: the two arms' changes from the parent are weakly aligned — cosine 0.25-0.38 per group, 0.27 overall
(encoder 0.25, transformer layers 0.28-0.38, flow head 0.33); norms about equal (7.4 and 7.6).
| file | joint zˤ | q judged q / 110 | plain h decoded h / 31 | plain k decoded k / 16 | at the cap (three panels) | parent languages |
|---|---|---|---|---|---|---|
| P + (A−P) + (B−P) | **105** (rule: present) | **91** | 0 | 0 | 0 | DEGRADED: en 0.272 against 0.214; cs, it, sw worse by 0.03-0.04 |
| P + ½ of the sum | 76 (PARTIAL) | 26 | 5 | 4 | 1 | as the parent |
Reading: the full sum keeps A and pushes q far above either arm (0.83; A-only 0.27, B-only 0.42) but destroys both
plain twins and degrades the parent languages; the half sum damages less and holds neither capability. **No outcome
is a dual-capability consolidation** (B has no valid evaluator, and the plain twins are gone where A and q are
high). Predictions: (i) cosine above 0.5 — FAILED; (ii) the full sum stops worse than either arm — FAILED (no
generation at the cap); (iii) the half sum holds A partially — HELD.

### 29.4 Parent languages and stopping after an acquisition (preservation panel, 188 generations)
| arm | cs | en | it | sw | at the cap: total (worst language) |
|---|---|---|---|---|---|
| real floor | 0.211 | 0.239 | 0.178 | 0.298 | — |
| parent (campaign readout) | 0.217 | 0.214 | 0.180 | 0.298 | 0 |
| joint with the twin term (campaign readout) | 0.238 | 0.222 | 0.194 | 0.310 | 9 (yo 9) |
| A-only | 0.213 | 0.221 | 0.184 | 0.259 | 17 (yo 10) |
| A→B | 0.220 | 0.190 | 0.183 | 0.277 | 11 (yo 6) |
| B→A | 0.221 | 0.217 | 0.190 | 0.286 | 6 (yo 5) |
| `K0` (no twin term) | 0.209 | 0.204 | 0.175 | 0.271 | 22 (en 4, sw 6, rw 6) |
No calibrated parent language is degraded by any trained arm (all within 0.03 of the parent; 24 utterances per
language: a coarse bar). **Stopping regresses in every arm** (6-22 of 188 against 0), with or without the twin
term. hi, xh, yo, rw are uncalibrated on this recogniser and decide nothing.

### 29.5 `K0`: Kabyle by plain supervised training, no twin term (first run of Track S; one seed, the second is being read)
| | joint zˤ | calibrated | marked | decoded z | q judged q | plain h decoded h | plain z | at the cap, zˤ / sˤ / ħ panels |
|---|---|---|---|---|---|---|---|---|
| `K0` | **85** | 103 | 105 | 120 | 25 (0.23) | 21 | 21 | 33 / 4 / 15 |
| joint with the twin term (seed 1) | 112 | 125 | 142 | 117 | 40 (0.36) | 0 | 23 | 0-2 in the arms of this cycle |
By the rules of `docs/SUPERVISED_TRACK.md` section 9: (1) emphatics without the twin term — **PARTIAL** (85; not
100, far above 49): the base is as good as with the term (decoded z 120 against 117), the MARKING is lower (105
against 142); (2) plain twins — **PRESERVED** (h 21 of 31, z 21 of 24), where the twin-term arm has h at 0;
(3) q — 0.23, between the two thresholds: lower than with the term, far above the parent's 0.02; (4) parent
languages — not degraded; stopping — REGRESSED, and on the Kabyle panels far more than in the twin-term arms of this
cycle (33 of 146 at the cap). Predictions: (i) emphatics ACQUIRED without the term — FAILED (PARTIAL);
(ii) plain twins preserved — HELD; (iii) q lower — HELD; (iv) stopping regresses — HELD.
What it means for Track S: plain supervised training acquires the BASE of the new sounds and keeps the plain twins,
but in 1,000 steps it separates the marked from the plain segment less than the twin term does, and it stops worse
on the new language. The twin term buys marking at the price of the plain twin. Whether the corrected objective
(revision 6) keeps both, and whether the stabilised recipe (`K0s`) repairs stopping, are the two runs in progress.

## 30. Revision-6 pilot, stage 1 (`B6d`, `B6`), and the second seed of `K0` (`K0b`) (collection c5, 18:45 UTC; read 21:20 UTC after a coordinator outage)
Tables: `reviews/20261212_nc1/tables/c5_*`. Rules: `docs/OBJECTIVE_R6.md` section 5 (stage 1),
`docs/SUPERVISED_TRACK.md` section 9 (`K0`). One seed per pilot arm. The collection ran on worker 1 without the
development machine; the numbers below are read from its tables, unchanged.

### 30.1 Stage 1 of the pilot (full q panel: 434 q tokens, 73 plain k; ħ sub-panel: 31 plain h)
| | plain h decoded h (of 31) | plain k decoded k / ɡ (of 73) | q judged q, full panel | q judged q, sub-panel (110) | plain k judged q (of 73) | at the cap zˤ / ħ / q panels |
|---|---|---|---|---|---|---|
| real speech | 22 | 47 / 2 | 0.965 | 0.982 | 4 | — |
| parent | 17 | 60 / 0 | 0.030 | 0.018 | 3 | — |
| B-only, revision 5 | 0 | 17 / 25 | 0.415 | 0.418 | 2 | 0 / 0 / 0 |
| `B6d` (twin detached, local frames) | **20** | **39** / 0 | **0.724** | 0.700 | **29** | 0 / 0 / 0 |
| `B6` (`B6d` + twin anchor) | **23** | **58** / 0 | **0.316** | 0.309 | 7 | 0 / 0 / 2 |
By the rules written before the run:
1. Plain h preserved (≥ 12): **`B6d` PRESERVED (20), `B6` PRESERVED (23)**; revision 5 had 0.
2. Plain k preserved (k ≥ 45, ɡ ≤ 8): `B6d` **NOT met** (k 39; ɡ 0 — the loss is not the old k→ɡ shift: 5 of the
   73 decode as q, 5 as t, 12 deleted); `B6` **PRESERVED** (58 / 0).
3. Acquisition not lost (q judged q ≥ 0.32): `B6d` **MET, 0.724** — above B-only (0.415); `B6` **NOT met, 0.316**
   (137 of 434; the bar is 139) and above the 0.15 floor: lower acquisition, not none.
4. Twin false alarm (plain k judged q ≤ 4): **FAILED in both arms** — `B6d` 29 of 73, `B6` 7 of 73 (real speech
   itself reads 4, the parent 3: the bar sits at the real-speech level and is kept as written).
5. `B6` against `B6d`: the anchor restores plain k (58 against 39) and removes most of the false alarm (7 against
   29), and costs more than half of the acquisition (0.316 against 0.724).
Predictions: (i) `B6d` already preserves plain h and k — HELD for h, FAILED for k; (ii) q lower than B-only in both
arms but above 0.15 — FAILED for `B6d` (higher), HELD for `B6`; (iii) `B6` preserves at least as much and acquires
no better — HELD.
Reading (one seed; MEASURED for the counts, HYPOTHESIS for the mechanism): removing the repulsive gradient ends the
collapse of the plain twin (h 0 → 20) and does not cost acquisition; without any repulsion the new segment
generalises onto its plain twin instead (k judged q 29 of 73), the mirror image of the revision-5 defect. The local
anchor trades that leak against acquisition. Neither arm meets all four rules.
The pre-registered fallback (teacher-capped contrast) has its trigger written for "twin preserved but q lost":
that is `B6`'s case by 2 tokens, and not `B6d`'s. It is NOT started tonight: it needs a trainer change, tests and a
focused independent review first (`PLAN.md`, R3).

### 30.2 Stage 2 is released, on the `B6d` recipe (decision recorded before the run)
Condition written in section 5: stage 1 meets rules 1 and 3 in at least one arm — met by `B6d` only. "The better
stage-1 recipe" is therefore `B6d`'s (`--twin-detach --twin-frame-frac 0.25`, no anchor): it is the only arm in
which the second stage demonstrably happens (the stage-2 verdict needs q ≥ 0.32 and plain h ≥ 12 in the same arm,
and `B6`'s recipe sits under that bar alone). Stated cost of the choice: `B6d` fails rules 2 and 4, so stage 2
measures retention of A under a recipe whose own acquisition leaks onto plain k; the leak is read again in both
stage-2 arms (full q panel) and decides nothing about retention.
Arms (from A-only seed 1, B's rows, 1,000 steps, seed 20261209, stage `R6P`): `AB6n` (no retention term), `AB6`
(`--retain-pairs z:zˤ,s:sˤ --retain-weight 1`). Rules unchanged: `docs/OBJECTIVE_R6.md` section 5, stage 2.

### 30.3 `K0b`: second seed of plain supervised Kabyle (seed 20261210)
| | joint zˤ | calibrated | marked | decoded z | q judged q (sub-panel) | plain h decoded h | plain z | at the cap zˤ / sˤ / ħ / q panels |
|---|---|---|---|---|---|---|---|---|
| `K0` | 85 | 103 | 105 | 120 | 25 (0.227) | 21 | 21 | 33 / 4 / 15 / — |
| `K0b` | 72 | 87 | 89 | 129 | 29 (0.264) | 20 | 24 | 3 / 0 / 0 / 6 |
By section 9: (1) emphatics without the twin term — **PARTIAL in both seeds** (85, 72; the seen arm 112 / 100 /
118): REPLICATED as partial, the base is good (decoded z 120, 129) and the marking is what is short; (2) plain
twins — **PRESERVED in both seeds**; (3) q — 0.227 and 0.264 (one seed each side of the 0.26 bar; on the full panel
`K0b` reads 0.297): above the parent by an order of magnitude, about at the twin-term arm's level in one seed;
(4) stopping — the first seed's heavy regression on the Kabyle panels (33 of 146) is NOT replicated (3 of 146): it
is seed-dependent, not a property of plain supervision. sˤ is short in both seeds (joint 14 and 16 of 57; the seen
arm 29, real speech 39). Parent-language preservation of `K0b`: generated, not yet scored.

### 30.4 CORRECTIONS to sections 30.1-30.3 after an independent scientific review (12 December, 22:00 UTC)
Review: `reviews/20261213_r6_tradeoff/` (prompt with the objective document, the objective's code and sections
28-30; answer `NEON.md`). The counts of 30.1-30.3 stand; the following READINGS were stronger than the evidence or
wrong, and are withdrawn or restated. The reviewer's figures below were recomputed from the tables.
1. **"B6d acquires q more than revision 5" is WITHDRAWN.** Recall alone is not capability (`AGENTS.md`, rule 2).
   Read jointly with the false alarm on plain k (d' = z(q judged q) − z(k judged q); difference J):
   | | q judged q | plain k judged q | J | d' |
   |---|---|---|---|---|
   | real speech | 0.965 | 0.055 | 0.911 | 3.42 |
   | B-only, revision 5 | 0.415 | 0.027 | 0.387 | 1.71 |
   | `B6d` | 0.724 | 0.397 | 0.326 | 0.85 |
   | `B6` | 0.316 | 0.096 | 0.220 | 0.83 |
   `B6d` separates q from k LESS than revision 5 did (which separated them partly by turning k into ɡ), and `B6d`
   and `B6` have the same discriminability at two operating points: the anchor moved the criterion, not the
   separation. "The local anchor trades leak against acquisition" is one seed and two points: a HYPOTHESIS.
2. **"Removing the repulsive gradient ends the collapse of the plain twin"**: (a) `B6d` differs from B-only in the
   detached twin AND the local frames together (stated in the pre-registration, dropped in 30.1); (b) it holds for
   plain h only — plain k is damaged in `B6d` (decoded k 60 → 39 of 73).
3. **Predictions are conjunctions**: (i) "`B6d` preserves plain h and k" — FAILED; (ii) "q lower than B-only in both
   arms but above 0.15" — FAILED; (iii) HELD.
4. **The leak is not "the absence of repulsion"**: plain supervision has none and keeps its twins. What `B6d` adds is
   a positive-only contrast on a quarter of the frames with nothing holding k. Plain k of `K0` / `K0b` on the full
   panel: `K0b` decoded k 43 of 72, judged q 4 of 72 (parent 60 and 3 of 73); `K0` was not generated on that panel.
5. **`K0b`, rule 3 — an error of 30.3**: "about at the twin-term arm's level" is WRONG. The twin-term arm reads
   0.364 on the sub-panel (40 of 110); `K0b` 0.264, `K0` 0.227. The 0.26 bar was set 0.10 UNDER that arm. By the
   rule: `K0b` meets "q did not need the twin term" (≥ 0.26), `K0` is between the bars; both are about 0.10-0.14
   under the twin-term arm.
6. **`K0b`, stopping — overstated**: one seed of two at 33 of 146 is not "seed-dependent, not a property of plain
   supervision"; it is "not replicated in the second seed", and `K0b`'s preservation panel was not scored when 30.3
   was written. Prediction (iv) of section 9 (stopping regresses) FAILED on `K0b`'s Kabyle panels; (i) FAILED
   again (PARTIAL), (ii) HELD, (iii) HELD.
7. **Stage 2 and the written gate**: the release condition ("rules 1 and 3 in at least one arm") was written before
   rules 2 and 4 were added and was not updated; taken literally it released stage 2 on an arm that fails both
   plain-k rules. The choice of `B6d` therefore stands as a test of the retention term under strong interference
   (`AB6` against `AB6n`: one factor, no anchor confound) and NOT as a candidate recipe: whatever stage 2 shows,
   no checkpoint trained with the `B6d` recipe is a consolidation result, and its acquisition gate (q ≥ 0.32)
   can be met by unselective k → q drift — the stage-2 readout must report plain k judged q beside it.
8. **Stage-1 readouts required by the pre-registration and NOT yet read**: the trainer's replay-dev losses per
   parent language, the per-step twin telemetry, the norm of the new language's FiLM row. (zˤ panel, joint of 150:
   `B6d` 9, `B6` 8, B-only 5 — the first capability is absent in all three, as it must be.) These are CPU
   readouts of existing files and come before any new objective arm.
Next objective arm, by the review's ranking of information per GPU-hour (none is queued; `K0L` is read first):
plain supervision with targeted oversampling of the new segments and their twins (no contrast term); then a
two-sided detached local margin; then the pre-registered teacher-capped contrast.

## 31. `K0s` and `K0L`: the stabilised bundle and plain supervision at 2,000 steps (collection c6, 21:23 UTC; one seed each)
Tables: `reviews/20261212_nc1/tables/c6_*`. Rules: `docs/SUPERVISED_TRACK.md` sections 12 and 13. Preservation
panels of both arms: generated, scoring in progress (the rules that need them are marked PENDING).
| | joint zˤ (150) | calibrated | marked | decoded z | plain z (24) | plain h decoded h (31) | q judged q (110) | plain k judged q (16) | joint sˤ (57) | at the cap zˤ / sˤ / ħ panels |
|---|---|---|---|---|---|---|---|---|---|---|
| real speech | 121 | 132 | 139 | 130 | 24 | 22 | 108 (0.982) | 0 | 39 | — |
| parent | 31 | 30 | 38 | 116 | 18 | 17 | 2 (0.018) | 0 | 8 | — |
| twin-term arm, seed 1 | 112 | 125 | 142 | 117 | 23 | 0 | 40 (0.364) | 1 | 29 | 0-2 |
| `K0` (1,000 steps) | 85 | 103 | 105 | 120 | 21 | 21 | 25 (0.227) | 0 | 14 | 33 / 4 / 15 |
| `K0b` (1,000 steps, seed 2) | 72 | 87 | 89 | 129 | 24 | 20 | 29 (0.264) | 2 | 16 | 3 / 0 / 0 |
| `K0s` (stabilised bundle) | **40** | 45 | 47 | 130 | 24 | 22 | 6 (0.055) | 2 | 12 | 10 / 3 / 2 |
| **`K0L` (2,000 steps)** | **108** | 117 | 121 | 134 | 23 | 21 | **58 (0.527)** | 0 | 23 | **0 / 0 / 0** |

### 31.1 `K0L` by the rules of section 13
1. Joint zˤ ≥ 100 at 2,000 steps: **MET (108)** — in this seed plain supervision ACQUIRES the emphatics given the
   exposure; the gap of `K0` to the twin-term arm was exposure. sˤ follows (joint 23 of 57 against 14; the
   twin-term arm 29, real speech 39): still under the twin-term arm.
2. Plain twins: **PRESERVED** (h 21 of 31, z 23 of 24).
3. q judged q: **0.527** of 110 (`K0` 0.227; the twin-term arm 0.364) with plain k judged q 0 of 16 — q is
   exposure-limited too. The 16-token twin count is too small to decide a false alarm: the full q panel (73 plain
   k) was not generated for `K0L` and is queued.
4. Stopping on the Kabyle panels: **0 of 304** (`K0` 52) — the opposite of the prediction. Preservation panel: PENDING.
Predictions: (i) joint zˤ reaches 100 — HELD; (ii) twins preserved — HELD; (iii) q above 0.30 — HELD;
(iv) stopping worse than `K0`'s — FAILED on the Kabyle panels (better), PENDING on the preservation panel.
One seed. By section 13 the default recipe of Track S is then plain supervision; that statement waits for the
second seed (`K0Lb`, pre-registered in section 13.1) and for the preservation panel.

### 31.2 `K0s` by the rules of section 12
1. Stopping (preservation panel): PENDING. On the Kabyle panels 15 of 304 at the cap (`K0` 52, `K0b` 3, `K0L` 0).
2. Acquisition kept (joint zˤ ≥ 100): **NOT met (40; the parent reads 31)** — but the rule's premise ("as `K0` must
   show first") did not hold either (`K0` 85). The bundle loses even the partial acquisition of `K0` and q
   entirely (0.055): at 1,000 steps it is too conservative. Which of its three parts does it (the lower encoder
   rate is the first suspect) is NOT separated.
3. Parent languages: PENDING.
Predictions: (i) stopping improves against `K0` — on the Kabyle panels yes against `K0`, no against `K0b` / `K0L`,
which stop better without the bundle; (ii) emphatics acquired with a lower joint count — FAILED (not acquired);
(iii) PENDING.
Reading: the stopping regression that motivated the bundle is not reproduced by the two later plain arms, and the
bundle's cost is the acquisition itself. No ablation of the bundle is funded until a plain arm shows a stopping
problem again.


END-OF-BUNDLE-MARKER-7Q4: confirm in your first line that you can see this marker (otherwise the input was truncated and you must say so).