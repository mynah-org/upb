# UPB scientific plan — hypotheses, pending readouts, decision trees (single source; rewritten 13 December 2026)

What this file is: the ONE place that says what is believed, what would change it, and what to do after each
result. What it is not: the live state and the checklist of open work (`STATE.md`), the ledger of established
results with their numbers (`FINDINGS.md`), or the rules of an experiment (each block's pre-registration in
`docs/SUPERVISED_TRACK.md` — Track S — and `docs/NEXT_CYCLE.md` — Track C: thresholds are THERE and are not
repeated here, so that they cannot drift). The plan of 12 December is kept in `docs/history/PLAN_20261212.md`.

Rules that every step below obeys: a block is pre-registered and reviewed before it is queued; a result is read only
from entries the execution audit says are VERIFIED; a failed gate is never weakened (a re-based criterion is a
second, labelled verdict); budget — hard cap 380 GPU-hours cumulative (180 original + 200 authorised
2026-12-15 for the new research phase; soft checkpoint 180; training requires pre-registration and Neon High
validation, publications remain owner-GO) (`STATE.md`, "Budget rule"); G1 is an
immutable anchor; nothing is uploaded without the owner's approval.

**Permanent Dataset Reproducibility Contract and release requirement (owner, 2026-12-14).** The binding schema,
incremental delta rules, rights matrix, historical exceptions and clean-room gates live in
`docs/reproducibility.md`; `AGENTS.md` makes them mandatory. Every future release, including a research preview,
ships the corresponding lightweight Reproducibility Pack, and no new pool becomes authoritative without its
receipt, integrity checks and deterministic rebuild. `G1-original`, `G1-recovered` and `G1-enhanced` remain
separate identities. This is a data-authority gate, not permission to alter historical evidence or upload without
the owner's approval.

**Prosody milestone update (2026-12-14; exploratory, Neon reviewed).** The authorised A0/A1 pair completed on
the matched 11,412-row population and a 127-row panel. A1's typed-boundary tensor is functionally active in the
preregistered raw counterfactual (78 event-bearing rows change; 48/48 no-event controls are bit-identical), but
the duration response is heterogeneous and removing events makes event-bearing outputs longer on average. EMA
readouts reduce caps but do not establish pause semantics: STIT is an energy heuristic with non-common abstention
denominators, not calibrated VAD, ASR or human evidence. Therefore this is **exploration only**; A0/A1 remain
immutable research checkpoints and G1-original remains the anchor. Before any new training, the plan prioritises
calibrated/paired evaluation and blinded listening of saved EMA audio, an EMA shifted-position/type-swap/unknown-
boundary counterfactual suite, and CPU/provenance closure of the 612 unsafe plus 2 alignment-failure MIT rows.
Details: `reviews/20261214_prosody/MILESTONE_READOUT_20261214.md` and the Neon review beside it.

## 0. The problem that may not be replaced (owner, 13 December 2026 — this section governs every other section, every branch table and every agent)
**The scientific objective of UPB**: ONE universal backbone that learns SHARED, CONTROLLABLE and COMPOSITIONAL
phonetic representations from a SMALL number of languages chosen for phonetic representativeness, and that
generalises to unseen languages, unseen phones, unseen combinations of features and unseen phonotactic contexts —
with as little data, compute and language-specific fine-tuning as possible.
**What may be questioned freely**: the implementation, the training recipe, the representations, the architecture
(encoder, lanes, conditioning, stopping, averaging, the foundation).
**What may not be done**: replace the problem by an easier one. Concretely:
1. **Not a destination**: a many-language model with a phonetic encoder on top (the Mixed23 / `upb-23` line), or
   any system whose answer to a new language is "train on that language". Those lines are COMPARATIVE REFERENCES
   only — they give ceilings and baselines, never the next architecture.
2. **Per-language adapters and per-language fine-tuning are baselines or fallbacks**, never the research result.
3. **Coverage is not generalisation.** That an unseen language's symbols were seen in training (inventory
   coverage) says nothing by itself about whether the model REALISES them acoustically in a new language, in new
   contexts, for a new speaker. Coverage statistics are an instrument for CHOOSING training languages and for
   stratifying tests; they are never evidence of capability and never a substitute for composition.
4. **A local metric never outranks the objective — and two things are kept apart.** A change that improves a
   panel number without improving any held-out measure below is NOT AN ADVANCE towards the objective; it is not
   thereby a scientific regression. It is reported as "local gain, no held-out benefit" and may still be useful
   (a release, a baseline, a diagnostic). A REGRESSION is a loss on a held-out measure, on retention or on one of
   the four verdicts of 9.4. Every block states which held-out measure it serves.
5. **A negative result narrows the mechanism, not the goal.** If one implementation of composition fails (a lane,
   a loss, an encoder), the conclusion is "this mechanism does not do it" and the next step is another mechanism
   for the same goal — not the retirement of the goal. Only the owner can change the goal.
6. **Preserving the objective does not protect any hypothesis from falsification.** The lanes, the hybrid
   encoder, feature composition as currently implemented, the selection idea and every claim in this plan stand
   or fall by their tests; a refuted hypothesis is recorded as refuted.
**First scientific priority (owner, 13 December; wording CORRECTED the same night after the encoder's code was read —
section 13.1): do the articulatory features act CAUSALLY, or is each phone an opaque code?** Neither encoder has a
per-symbol row; both are nearly additive maps of the features (MEASURED). The shortcut, if there is one, is in
the BACKBONE, which receives one vector per phone and may treat it as an identifier. The test is CAUSAL CONTROL OF
SINGLE FEATURES (G-ctl; 11.4, 13.3): change one feature value of one segment at the input and measure
acoustically whether that property — and only that — changes, in a graded way. This is a central verification of
UPB, applied to G1 and the flat parent first (generation only) and to every later variant.
**The measures that count (held-out by construction; each reported separately, never aggregated — see 9.4):**
(G-lang) unseen language from seen phones, another speaker's prompt; (G-phone) phones held out of training whose
feature values are all seen; (G-feat) a held-out feature value, where a claim is made at all; (G-ctx) seen phones
in phonotactic contexts absent from training; (G-ctl) causal control — changing one feature of the input changes
that property of the output and nothing else; (G-cost) hours, steps and languages needed. Retention of what was
learned is a constraint on every one of them.

## 1. Where the two tracks stand (13 December, evening)
**Track S — supervised evolution.** From the anchor G1 (seven languages), plain supervised continuation with a fixed
replay pool acquires Kabyle sounds that are in the data: the emphatic zˤ reaches the level of real recordings at
3,000-4,000 steps in two seeds on the averaged weights, sˤ too at 4,000, the new place of articulation q keeps
rising and is under half of real speech at 4,000. The cost appears with steps: Swahili loses 0.08 phone error at
4,000 (paired, both seeds), not at 3,000. One hour of French is acquired in 500 steps and is worse at 1,000. The
stop behaviour is the generation's weakness and is not fixed by a threshold. Raw and averaged weights disagree in
direction across arms. No consolidated generation (G2) has been trained.
**Track C — composition.** A held-out emphatic is MARKED by the hybrid encoder whatever the objective; with the base
consonant required, the twin-term arms split by seed. New on 13 December: with PLAIN supervision and both emphatic
sibilants held out, two seeds of the hybrid parent produce the held-out zˤ with its base in 70 and 81 of 150
tokens (parent 31), and switching the modifier vector off removes it — by counts the "composes" outcome, by the
registered rules NOT READABLE (one twin gate, set above the parent's own level). A held-out new place (q) was not
composed. Whether this needs the hybrid encoder, and whether it is a property of one parent, is being run.
**Measurement.** Every identity count rests on an exploratory greedy decode; the calibrated rule has known gaps
(third sounds, deletions); coverage is computed over what was scored, not over an expected roster.

## 2. Open hypotheses — evidence, counter-evidence, what decides
| id | hypothesis | for | against / limits | decided by |
|---|---|---|---|---|
| S1 | Plain supervision with enough steps acquires a seen new sound fully (no extra loss needed) | zˤ and sˤ at the level of real speech at 3,000-4,000 steps, intact twins, two seeds (16.1) | q at 120 of 434 against 261 for real speech; 2,000 steps split by seed and by weights (86 / 101 EMA; 108 / 92 raw); one parent | block N2's paired rules with the 2,000-step panels; third seed `K0Xc` (16.2); rule 2 on q |
| S2 | The retention cost of a longer run comes from re-reading a fixed replay pool, not from the donor language | Swahili's loss grows with steps (+0.03 at 2,000-3,000, +0.08 at 4,000) in both seeds; other languages nearly flat | Swahili has the LARGEST share of the pool and loses most (so "too little Swahili" is rejected); Kabyle and Swahili both come from Common Voice (interference not excluded); 12 sentences | block R1 (whole pool); Swahili under the FRENCH donor at 2,000 / 3,000 / 4,000 (17.1); phone-level confusions of the Swahili recognitions (CPU, owed) |
| S3 | A new language has an exposure optimum: too many passes over little data hurt | one French hour: acquired at 500 steps, worse at 1,000 in four arms | three hours at 1,000 steps reached 0.101 (better than one hour) but stopped badly on parents; dose and readers changed together | block F2 (three hours to 4,000 steps, two seeds; steps 500 … 4,000) |
| S4 | The averaged weights are the right ones to fork from and to ship | in the anchor: same error, far better stopping (10 against 34 of 188) | in 2,000-step continuations the direction reverses and differs between seeds (`K0L` loses 22 joint tokens and plain-k twins, `K0Lb` gains 9; stopping 20 against 9) | raw panels of the curve at 3,000 / 4,000 (14.2d); module mixes and interpolation (14.2, 14.2b); if still mixed: a fork ablation (not designed) |
| S5 | The late stop is a property of the stop head's training, not of the decoding threshold | the stop logit stays far under the threshold after speech ends; the stop frame follows the noise seed (32 % shared frames; earlier models 5-13 %); every lower threshold trades caps for cuts | the end-of-speech estimate is uncalibrated; the offline screen saw only two seeds | block ST1 version 2 (calibration with an independent end-of-speech reference, new seeds); then a training-side block if it fails |
| S6 | A capability acquired in one plain stage survives a second plain stage that teaches another | with the twin term: partial (110 → 89 / 85); corrected objective, one seed: better | nothing with the fully plain objective yet | `A0B0`, `A0bB0` (rule 5 of section 16) |
| C1 | Plain supervision composes a held-out modifier + base pair on the hybrid parent | FOUR seeds (read 13 December): zˤ joint 70 / 81 / 71 / 86 of 150 with the base kept and unmarked twins, lane effect 88-113, sˤ joint 19-24; outcome A's thresholds met under the amended gate, PROVISIONAL (three audit items owed); the pair queued before the first readout passes every registered gate — a replication check, not a confirmatory verdict | the registered four-seed verdict stays NOT READABLE (one seed, one twin gate set above the parent); exploratory decode; the probe marks a quarter of the tokens on the parent; above strength 1 the base is lost in every seed; the sweep's entries cannot be audited | the owed audit items (paired twin tables against the parent, the parent's plain-k count, an auditable strength-0 run); calibrated identity re-scoring (CPU); the plain-z injection on existing checkpoints (generation only: is the vector sufficient outside the emphatic's contexts?); then the matrix of 3.5 |
| C2 | That composition needs the hybrid encoder | twin-term evidence: flat 7 / 26 / 17 joint against hybrid 80 / 25 / 65 | never tested with plain supervision; one parent per architecture; recipe tuned on the hybrid parent | block C1-F, four flat seeds |
| C3 | It is a property of the architecture, not of one parent | parent 2 marked and kept the base once with the twin term (90 of 150) | one parent in every plain result | block C1-P2 (two seeds from the second hybrid parent) |
| C4 | Composition is limited to the modifier lane: a new PLACE is not composed | held-out q: 0.05 against 0.78 when seen, realised as k (one parent, one seed, twin term) | no plain-supervision test; no flat control | not scheduled; design after C1 is settled |
| C5 | The twin term is not needed, and harms plain twins | plain arms keep the base in both seeds where twin seed 2 lost it; the term can be satisfied by damaging the twin | unmatched steps (1,000 against 2,000), no paired comparison | a matched 2,000-step twin arm ONLY if the C1 matrix below asks for it |
| M1 | The identity counts are right enough for the verdicts they feed | real recordings score high; plain twins behave | calibrated rule judges a p-dominant token q; deletions can count; no expected roster | identity fixtures at the real thresholds; calibrated re-scoring of C1 audio; rosters (STIT) |

## 3. Decision trees for the readouts that are pending (rules: the block's section; here: what follows)
**3.1 Kabyle curve (N2, + third seed `K0Xc`)** — rules: `SUPERVISED_TRACK` 16, 16.2.
- zˤ ACQUIRED at 3,000 and 4,000 in all three seeds → S1 holds for the emphatics on this parent; the step count is
  then decided by retention (3.2), not by acquisition.
- `K0Xc` not acquired at 3,000 or 4,000 → the two-seed pass was seed luck in part: report 2 of 3, do NOT fix a step
  count from it; the next Track S block is a fourth and fifth seed, not a new recipe.
- q CLIMBING to 4,000 and under 0.80 → rule 2 says "not met"; q needs more than steps on this data: the contrast
  term's first condition stays unmet; do not lengthen runs for q alone (it costs Swahili).
- Unexpected: twins damaged at 4,000 in the new seed → treat 4,000 as inadmissible whatever R1 says.
**3.2 Larger replay pool (R1)** — rules: section 18.
- PASS → a consolidated run may use the whole pool and up to 4,000 steps; S2 supported (pool size or shares: not
  separated); no targeted-replay block.
- FAIL on Swahili with acquisition intact → pool size is not the cause: run the CPU audits first (Swahili
  confusions; per-sentence deltas), then design the targeted pool; G2 stays at 3,000 steps.
- FAIL on acquisition (q lower) → more replay costs acquisition at equal steps: keep the capped pool and 3,000.
- Unexpected: Swahili fixed but another language lost → shares, not size: a stratified pool is the next arm.
**3.3 French curve (F2, + step 3,000)** — rules: section 17, 17.1; the five rows give the admissible step count.
- Rows 3 or 4 AND Swahili stable under the French donor → the Swahili loss is Kabyle-specific (S2 weakened): G2's
  step count follows the Kabyle curve and R1.
- Swahili ALSO loses under French → donor-independent (S2 strengthened): R1's verdict decides the pool for G2.
- Row 1 (French not sustained at 2,000) → the two languages need different exposure: G2 needs a schedule (French
  rows capped or added late): design that block before any joint run.
- Row 2 (retention or stopping fails at 2,000) → no joint run on this recipe; replay and stop first.
**3.4 Plain sequential chain (`A0B0`, `A0bB0`)** — rule 5 of section 16.
- RETAINED in both seeds with q acquired → sequential plain stages are a viable way to add capabilities; a joint
  run is still preferred for G2 (one run, one anchor), the chain is the fallback.
- PARTLY FORGOTTEN or q not acquired in stage 2 → consolidation must be JOINT (multi-language donor admission is
  then a hard prerequisite, see 4).
**3.5 Composition matrix (C1 four seeds × C1-F × C1-P2)** — rules: `NEXT_CYCLE`, block C1, its amendments, C1-F,
extensions. The registered C1 verdict is NOT READABLE and stays so; the cells below use the amended, labelled gate,
and NO follow-up is decided from greedy tables before the calibrated re-scoring is done.
| hybrid, four seeds (amended) | flat, four seeds | second hybrid parent | reading | next |
|---|---|---|---|---|
| A (composes) | does not | replicates | composition under plain supervision is tied to the hybrid parents, on two of them | the place question (C4) with plain supervision; write the claim with its limits |
| A | composes too | any | not a property of the hybrid encoder: the backbone and the plain recipe do it | drop the encoder comparison as the track's object; study what the flat parent uses (probe) |
| A | does not | does not replicate | parent-specific | a third hybrid parent before any architectural statement |
| C2 (in between / seed-split) | any | any | not decided | by cause: matched 2,000-step twin arm, or reciprocal encoder swaps, or a single holdout (the block's written follow-ups) |
| B (does not compose) | any | any | the two-seed counts did not hold | the twin term stays the track's object; matched 2,000-step twin holdout |
| NOT READABLE under the amended gate too | — | — | a twin is really damaged | read which twin and in which seeds; no composition statement |
Unexpected: calibrated identity disagrees with the greedy counts by more than the seed spread → every cell is
re-read on the calibrated measure and the greedy tables become secondary.
**3.6 Raw panels of the curve (14.2d)**: raw and EMA agree at 3,000-4,000 → the 2,000-step reversal was an early
transient: default EMA for fork and export, stated. They disagree in the same direction in both seeds → a real
difference: evaluate both sets on the full gate suite for G2. Opposite directions again → a fork ablation is
needed before G2's weights are chosen.
**3.7 Stop calibration (ST1 version 2, to be written)**: a setting that passes on NEW seeds → documented as an
option in the next card; none → the stop head is a training-side block (to be designed with the evidence of S5).

## 4. Path to a consolidated generation (G2) — what each prerequisite waits for
1. Step count and replay pool: 3.1 + 3.2 + 3.3. 2. Fork and export weights: 3.6. 3. A stop gate with three numbers
per seed (at the cap, trailing non-speech, seed-shared frames): written when ST1 v2 is read. 4. Joint or
sequential: 3.4. 5. Multi-language donor admission in the launcher and a smoke that both languages enter the
updates (engineering; `reviews/20261213_astra_63_upb_review/`). 6. The trainer revision with resume invariants
(branch `trainer-rev8a`, `docs/RECOVERY_CHECKPOINTS.md` 8.5) — required before any run longer than about an hour.
7. Promotion gates written before the run (`SUPERVISED_TRACK` section 14 item 4). G2 is NOT started by any single
readout: it needs 1-7.

### 4.1 Punctuation and pauses (owner's listening, 13 December; VERIFIED cause)
The owner hears weaker pauses at commas and full stops than in the real recordings. None of the 11,412 training
transcriptions carries punctuation, so the model was never told where they are. Three levels, in order of cost:
(1) inference only, now: split at punctuation and join with silence (in the remade listening pack, beside the
default, for comparison); (2) **data contract of the NEXT anchor**: punctuation kept as tokens in the phone
sequence (the segmenter has the option), with the pause it corresponds to left in the target audio — to be
decided together with the trimming of edges, since both are about silence; (3) OPTIONAL, a proposal for the owner
and NOT planned: a short continuation of G1 on its own seven languages with punctuation tokens, published as a
later preview (G1 itself stays immutable) — worth doing only if (1) is judged insufficient by ear; about 1 GPU-hour
plus panels, with the usual retention and stopping checks, and it would be confounded with whatever else the
continuation changes (constant rate, averaging window: section 12.2).

## 5. Division of work after 13 December
- **Implementing agent** (mechanical and implementation work; every item has its specification): the checklist of
  `STATE.md` — readouts by the blocks' rules, the trainer revision (`TRAINER_PATCH_SPEC.md`, branch
  `trainer-rev8a`), recovery checkpoints (`docs/RECOVERY_CHECKPOINTS.md` section 8.5), rosters and identity
  fixtures (`reviews/20261213_astra_63_upb_review/RECONCILIATION.md`), ST1 version 2
  (`reviews/20261213_st1/RECONCILIATION.md`), deployment at idle boundaries, the release upload after approval.
- **Scientific reviewer** (`docs/agent-workflow.md`): every pre-registration before queueing, every verdict that
  changes a belief of section 2, every gate amendment. **Implementation reviewer** (read-only, enforced): every
  code change before deployment.
- **Owner**: listening and release approval; releasing held legacy entries; any use of the budget reserve above
  the soft cap is stated to the owner in the pre-registration.
After each readout: update the row of section 2 it touches (for / against), follow the tree of section 3, record
the result in `FINDINGS.md`, and only then write the next pre-registration.

## 6. Critical review of the direction (13 December; the coordinator's own assessment, put to an independent reviewer — its dispositions will be added here)
The question is not how to improve the current experiments but whether they explore the right space. Each point:
the assumption, why it may be wrong, the cheapest test, what would change.

**6.1 The stopping weakness is probably a DATA regression, not a property of the model (new evidence, 13 December).**
`docs/EOS_PLAYBOOK.md` already records, from the earlier model line: "training targets carry untrimmed silence (data
contract) … fix the data: `UPB_TRIM_SILENCE=0.10,0.15`". Neither the anchor's configuration nor any arm's records a
trim, and the standalone environment does not set it. MEASURED today on a random sample of the anchor's training
targets (STIT, 60 rows per language): trailing non-speech mean 0.32 s (hi) to 1.16 s (yo), 90th percentile up to
2.8 s, maximum 8.1 s; Kabyle donor 0.63 s trailing and 0.56 s leading; French 0.47 / 0.47. The language with the
longest training tails (Yoruba) is the one that does not stop (7 of 24 at the cap); the one with the shortest
(Hindi) has the shortest generated tail. A tail whose length cannot be predicted from the text makes the stop time
a random variable — which is what "the stop frame follows the seed" describes. HYPOTHESIS S5b: G1 reproduces the
tails it was trained on; the remedy is the data contract, not a threshold and not a new loss. Test: block ST2
(`docs/SUPERVISED_TRACK.md` section 19): the 2,000-step Kabyle recipe with trimmed targets against its existing
untrimmed partners. If it holds: every later training is trimmed; a replay-only trimmed continuation of G1 becomes
a candidate "stop repair" for the next preview; block ST1 (threshold calibration) loses most of its interest.
**6.2 "Composition" as tested may be the easy case.** The modifier that is composed (pharyngealisation) is present
in training on OTHER consonants and is realised largely on the neighbouring vowels; the probe judges a mark "at
the expected position" and the base consonant barely has to change. The one test in the core lane (a held-out
place, q) failed. The result of block C1 may therefore be "a spreading, prosody-like feature transfers to a new
host" — real, but not evidence that the encoder composes arbitrary feature combinations. Cheapest tests: (a) on the
existing C1 audio, where the probe's evidence sits (consonant frames or adjacent vowels: the probe's per-frame
output); (b) a held-out CORE-lane combination with plain supervision (a voicing or manner cell that the other
languages cover), which is the experiment that would actually bear the claim. If (b) fails like q did: the claim
becomes "modifiers transfer", and the product story must not promise unseen phones.
**6.3 Zero-shot LANGUAGES are the composition test that matters for the product, and it is nearly free.** A
language never trained, written in phones the model has seen, is recombination at the scale of whole utterances.
The panel already holds one such row (Kinyarwanda: error 0.35 against a recogniser floor of 0.48 — uncalibrated,
so undecided). Languages with IPA on the workers and a recogniser that is calibrated for them (German, Spanish;
Korean, Turkish, Amharic in the clean pool) can be synthesised with G1 in minutes, with no training: error
against the real-speech floor per language, and per-phone errors split into "phone seen in training" and "phone
not seen". This measures what "universal" means today and tells Track C which combinations fail in practice.
**6.4 Incremental acquisition may be a false economy at this scale.** The anchor itself cost 8,000 steps (about 80
minutes) on 11,412 rows. A continuation of 4,000 steps costs half of that and brings forgetting (Swahili), a
raw / EMA puzzle and a stop regression. Retraining the anchor's recipe from the foundation on the union (seven
languages + Kabyle + French) costs about as much as two continuation experiments and has no forgetting question.
Continuation is needed only when the old data are unavailable or the pool is too large to retrain — neither is
true now. Test (about 2 GPU-hours, one seed first): the union retrain against the best continuation, on the same
panels. If the retrain is at least as good: generations are RETRAINS, and Track S's subject becomes data dose and
selection, not replay.
**6.5 The averaged weights' lag is probably the "raw against EMA" puzzle.** With a decay of 0.999 the average spans
about a thousand steps: at step 2,000 of a continuation the EMA is roughly the model of step 1,000-1,500 (and
`K0L`'s EMA joint count, 86, equals `K0`'s raw count at 1,000 steps, 85), while in the 8,000-step anchor the lag is
harmless. If so, there is no deep question: short continuations need a faster average or the raw weights, and the
3,000 / 4,000-step raw panels (14.2d) should show the gap closing.
**6.6 One recogniser, twelve sentences, no listener.** Every retention number rests on 12 sentences per language
(the Swahili finding on 24 generations), every identity number on one probe and a greedy decode, and nothing has
been heard by a person. Cheap repairs: a larger parent panel (generation minutes; a new panel version, the old one
kept), a second phone recogniser of another family as a cross-check, and a short ABX by the owner or a native
speaker on the contrasts that carry the claims (emphatic against plain; Swahili before and after).
**6.7 Evaluation uses the speaker's own voice as the prompt.** Real use is another voice; cross-voice access to
acquired sounds looked partial and was left INCONCLUSIVE. A default cross-speaker prompt condition on every panel
costs nothing but generation time and removes a flattering assumption.
**6.8 Tone and length.** Yoruba's tone is "not evaluated at all" and there is no measure of quantity contrasts; for
African and many other target languages these are not details. Without a measure, the claim "supports language X"
cannot be made for a tonal language whatever the phone error says.
**Order suggested** (information per GPU-hour): 6.1 (block ST2, about 1 h) → 6.3 (zero-shot languages, minutes) →
6.5 (read with 14.2d, already queued) → 6.6 panel enlargement (minutes) → 6.4 (union retrain, 2 h, one seed) →
6.2 (b) after the C1 matrix. None replaces the queued work; all are pre-registered and reviewed before they run.

### 6.9 The independent challenge of this section (13 December; `reviews/20261213_direction/`) — dispositions
| point | reviewer | disposition |
|---|---|---|
| 6.1 stop = data regression | PARTLY | ACCEPTED. The untrimmed tails are a real data-contract defect, but they cannot be the whole cause: on the SAME data the anchor's raw weights reach the cap 34 times against 10 for the EMA; continuations on donors with SHORTER tails made parent stopping worse; and a stop frame shared across DIFFERENT texts is not what faithful reproduction of per-utterance tails predicts. S5b is downgraded to "a contributing cause"; the competing cause is the stop head's instability on self-generated states (exposure bias), which trimming would shorten on average without removing the runaway cases. |
| block ST2 | DO NOT QUEUE as written | ACCEPTED; not queued (`docs/SUPERVISED_TRACK.md` 19, status line). Its positive rule could pass with more caps, it measured tails only after a normal stop (censoring), the proof of the trim could be met by the LEADING trim alone and said nothing about the replay pool, the guards were blind to a cut final voiceless stop, and its null refuted nothing. |
| 6.2 the easy case | AGREE, with a correction | ACCEPTED: q is not a composition test either — no other uvular is in training, so it tests EXTRAPOLATION to an unseen feature value. A valid core-lane test holds out a cell whose place, manner and voicing are each seen elsewhere (e.g. ʒ or g), with no leakage through allophones. Hypothesis rows S1 / C4 are to be read with this. |
| 6.3 zero-shot languages | PARTLY | ACCEPTED: seen phones in a new language test phonotactic generalisation, not feature composition — still the product's reality check. The Kinyarwanda row (synthetic error BELOW the real-speech floor) shows the comparison to a floor is not trustworthy there; zero-shot results need a human spot check. |
| 6.4 false economy | AGREE | The fair comparison is written down: same data contract, matched total compute (anchor 8k + continuation 3-4k against a union retrain at 8k and at 11-12k), matched language sampling, two seeds, cross-speaker panel. |
| 6.5 EMA lag | DISAGREE | ACCEPTED: lag alone explains neither the sign flip between two seeds of one recipe nor the EMA's ADVANTAGE in the converged anchor. The average does two things — it lags (bad for a short acquisition) and it removes the variance of un-annealed updates (good for stopping). Consequence: "use raw weights for short continuations" is withdrawn; the candidate fix is in the recipe (learning-rate decay to near zero, EMA warm-up), tested with the from-scratch arms below. |
| 6.6-6.8 | AGREE | owner ABX is only a check for gross artefacts; contrasts need native or trained listeners; 50 sentences per language and a second recogniser family. |

**What neither the plan nor the critique had considered (reviewer's part C; all five accepted as open assumptions):**
(1) **the codec's ceiling** — if the audio codec blurs a weak uvular release, no recipe brings q to the real-speech rate: pass REAL q / zˤ / sˤ / Yoruba audio through the codec round trip and score it with the same probe (minutes); (2) **the feature schema and the transcriptions** — one IPA symbol with different realisations in two languages (Kabyle and Swahili share symbols) may explain the Swahili loss better than replay size: Swahili per-phone confusions split by "phone shared with Kabyle", and a manual audit of 30 text → IPA → features rows; (3) **corpus entanglement** — language is confounded with speaker, microphone and corpus (Kabyle and Swahili are both Common Voice): speakers per language, signal-to-noise, counts of clean q / zˤ / sˤ tokens; (4) **the implicit stop head itself** — strong flow-matching systems predict durations explicitly, which makes caps impossible by construction: forensics of every cap (did the text finish? is the shared frame an absolute index or an offset after speech end?); (5) **per-language adapters** on a frozen backbone: zero forgetting by construction, absent from the plan; one or two GPU-hours for Kabyle and French against full fine-tuning.

**Revised order (replaces the order at the end of 6.8; the queued blocks finish and are read, nothing new is queued from Track S's replay line until step 2 is decided):**
1. **No training (CPU and generation minutes): measurement, ceilings, forensics.** Codec round trip on real hard sounds; cap forensics on existing audio; dry run of the trim on 50 donor and 50 replay clips with the final phone checked (voiceless stops first); Swahili confusions; corpus audit; panel version 2 (50 sentences per language, cross-speaker prompt, unconditional stop measures, edge-phone deletion); zero-shot languages with a human spot check. Each is a STIT capability or a use of one, not a new script.
2. **The refuting test of the stop (about 10 GPU-hours, pre-registration owed):** the seven-language anchor from the foundation, two seeds × three arms — untrimmed; trimmed (margins from step 1, the variable RECORDED in the configuration, trimmed seconds logged per role and per edge); trimmed + learning-rate decay + EMA warm-up — raw and EMA on panel 2. If caps and seed-shared frames persist in the third arm, the data hypothesis is refuted and the work moves to the stop head (explicit duration).
3. **Union retrain against continuation against adapters** (about 12 GPU-hours) on step 2's contract: decides Track S's method.
4. **Track C's deciding test**: hybrid against flat on the held-out pair (queued: C1-F) AND on a true core-lane cell (new); where the probe fires (CPU) first.
5. Data curation for hard sounds and a blinded listening gate before G2.
Steps 2-5 together are about 40 GPU-hours: they fit inside the hard cap only if the replay line (R1 follow-ups, further sequential chains, twin-term follow-ups) stops being extended — which is this review's recommendation to the owner.

### 6.10 Checks run on 13 December after the challenge (CPU, existing artefacts; scripts in `reviews/20261213_direction/tools/`, candidates for STIT; all EXPLORATORY unless marked)
**Averaged against raw weights — the lag explanation is REFUTED in weight space (MEASURED; one parameter in 16
sampled; anchor at 7 saved steps, continuations `K0Xb`, `K0Xc`, `FX3`; `~/upb-runtime/audit/ema_lag*_20261213.json`
on worker 1).** (a) The averaged model has covered 0.91-0.93 of the raw model's displacement at every saved step
of every run; its nearest point on the saved raw path is about 180 steps behind at step 2,000 and 400 behind at
4,000 — not "the model of 1,000 steps earlier" (section 6.5 was wrong). (b) 50-87 % of the distance between the
averaged and the raw weights is OFF the raw path: the average is mostly a different, smoother point, not an
earlier one. (c) The raw model's displacement grows like the square root of the steps (anchor: 1.4, 2.2, 3.3,
4.9, 7.2, 10.4 at 250 … 8,000) — the signature of a noise-driven walk; VERIFIED in the configurations: the
learning rate is CONSTANT (`lr_min_ratio` 1.0) in the anchor and in every continuation. (d) Two seeds of one
recipe give the same geometry to three digits, so the seed-to-seed sign flip of "raw against EMA" on the panels
is not a difference in how far the average lags. HYPOTHESIS that replaces 6.5: raw weights sit on a noise shell
around the average; which of the two scores better on 150 tokens is largely which random point was drawn; the
fix is in the recipe (decay of the learning rate), and raw weights should not be read as "further along".
Function-space check owed, no training (implementing agent, when the queued raw curve panels `n2r` are scored):
if the acquisition counts of EMA at 3,000 / 4,000 lie between raw at 2,000 and raw at 4,000 in both seeds, lag
still matters in function space; if EMA and raw at the same step differ by less than the seed-to-seed spread, it
does not.
**The trim (block ST2's manipulated variable; `docs/SUPERVISED_TRACK.md` 19, addendum).** VERIFIED by reading the
trainer: no latent cache on disk — targets are read and encoded at every start, so the variable takes effect
without invalidating anything, on donor, replay AND both development sets, never on prompts. MEASURED on 540
sampled targets: with the playbook's margins the cut falls more than 0.05 s BEFORE STIT's own estimate of the end
of speech in 97 clips (18 %), and 10 % of removed tails hold frames clearly above the noise floor against 3 % of
removed leads. The margins are therefore NOT cleared for use.
**Phone inventories (VERIFIED, text only; ZS1's `inventory.json`).** Of the tokens of 16 languages the anchor
never saw, 78-100 % are segment types it was trained on; "new combinations" are at most 16 % (Amharic) and "new
feature values" at most 16 % (Russian); two unseen languages (Zulu, Luganda) contain nothing unseen.

## 7. Is the architecture the right one? (13 December; the coordinator's critique — HYPOTHESES with their tests, nothing here is a result unless marked)
What UPB is today: an English flow-matching foundation, fully fine-tuned; text replaced by an encoder with a
per-symbol lane, a feature lane and modifier vectors (`hybrid_v3`); a language embedding (dropped 40 % of the time
in training, null for unknown languages); an implicit stop head; languages added by sequential continuation with
replay; evaluation by one phone recogniser. Seven assumptions carry it. For each: the simpler alternative and the
test that separates them.
| # | assumption carried | why it may be wrong | simpler alternative | discriminating test (cost) | if the alternative wins |
|---|---|---|---|---|---|
| A1 | universality needs COMPOSITION of features | with only seven training languages, 78-100 % of an unseen language's tokens are already seen types (6.10); each language added shrinks the rest. Composition may matter for a few per cent of tokens | universality by COVERAGE: choose training languages as a set cover of segment types and feature values | text only: coverage of a large inventory database by 7 / 23 / greedy-N languages (CPU); ZS1's class C reading (queued) | the research claim narrows to "modifier transfer"; effort moves to choosing and cleaning languages |
| A2 | the hybrid encoder (lanes, modifier vectors, twin terms) is needed | the flat control was never beaten on trained phones; twin terms gave no gated gain; above strength 1 the modifier destroys its base | flat symbol table INITIALISED from the feature vectors (a linear map), then free: composition at initialisation, no lanes | C1-F (queued) and ZS1 class C; then one anchor-recipe run of the initialised-flat encoder (about 1.5 h) | drop lanes and modifier machinery; one encoder, fewer hyper-parameters |
| A3 | a language embedding helps | it lets the model store allophony per language, which is what transfer to an unseen language lacks; unseen languages get a condition that is only seen through dropout | no language input: phones and the voice prompt carry everything | generation only on ZS1's panel: trained languages with the null language; unseen languages with the nearest trained language (minutes) | remove it at the next retrain; "language" stops being an interface concept |
| A4 | an implicit stop head | exposure bias on self-generated states (6.9) | explicit duration (per utterance first) | cap forensics (CPU), then the from-scratch stop test | duration predictor; caps disappear by construction |
| A5 | full fine-tuning + sequential acquisition | forgetting, replay engineering, raw / EMA instability at a constant learning rate | periodic JOINT retrain (block JT1, `docs/SUPERVISED_TRACK.md` 21); per-language adapters between retrains | JT1 (about 6 h); one adapter arm (1-2 h) | Track S becomes data selection; continuation survives only as a fast preview |
| A6 | an English foundation is the right start | the project's own earlier line (`upb-23`, release v0.1.0) reached 23 languages by training ONLY an encoder over a frozen multilingual backbone — less compute and no forgetting by construction; the present line gave that up for an independent backbone | encoder-only over a frozen multilingual backbone, where one may be used | reference arm: `upb-23` on ZS1's panel (those 23 languages are its TRAINING languages: a supervised ceiling, generation only, if the matched-panel tool can run it) | if the gap to that ceiling is large and the licence allows: the backbone, not the encoder, is where data should go |
| A7 | fifteen hours of speech are enough to study these questions | seed spreads of 70-86 on one count, sign flips, a 12-sentence panel: much of what is being engineered around may be small-data noise | more data per language before more method | one dose-doubling arm inside JT1 (same steps, twice the rows of two languages) | results below a data threshold are not architectural facts; state the threshold |
**Also unexamined**: the INPUT side of the product — the model speaks phones, users have text; for a low-resource
language the transcription step is probably the true ceiling, and no experiment measures it (audit owed: 30 rows
per language, text → phones → audio). And a definition of done: "universal" has no operational threshold yet.
PROPOSED (owner to accept or change): a language counts as supported when, from automatic transcriptions and with
ANOTHER speaker's prompt, the phone-error gap to real speech is within 0.05 on a recogniser that is valid there,
no generation reaches the cap, and a blinded listener check of its contrastive sounds passes.
**The smallest design that might do the job ("UPB-lite", a hypothesis to test, not a plan)**: flat symbol table
initialised from features; no language input; joint training on a coverage-selected set with trimmed targets and a
decaying learning rate; explicit duration; adapters for a fast preview of a new language. Every component is
decided by one row above; none requires the others.

## 8. Owner's decisions of 13 December (evening) and what they change
1. **GO to the new direction** (`6.9` order, section 7). 2. **The replay line is FROZEN, not deleted**: block R1 and
everything already queued finish and are read by their own rules; no new block extends replay pools, sequential
chains or twin terms unless a result below reopens it (reopening conditions: JT1 says INTERFERENCE or MIXED with a
joint arm no better than the chain; or the owner asks). Nothing is removed from disk or from the documents.
3. **Up to about 40 GPU-hours are an ALLOCATION inside the 180-hour hard cap, not a consumption target**: each
block is queued only when the evidence that precedes it in section 8.3 exists and says so. 4. **Priority now**:
measures without training and cheap probes. 5. **Adapters**: two different things, never to be confused (8.1).
6. **Explicit duration** must be weighed against streaming and low latency (8.2). 7. An idle GPU is acceptable;
unreviewed work is not.

### 8.1 Adapters: a per-language baseline against a shared, feature-indexed component (HYPOTHESES)
- **L-adapter (baseline, NOT the project's goal)**: a low-rank adapter per language on a frozen backbone. Zero
  forgetting by construction; needs data and a training run for every language; gives nothing to a language
  without data; grows linearly with languages. Its role here is a REFERENCE: the cost and quality of the obvious
  engineering answer, against which any universal mechanism must justify itself.
- **F-adapter (candidate universal mechanism, in the spirit of UPB)**: shared low-rank components INDEXED BY
  PHONETIC FEATURE VALUES (one small component per value of place, manner, voicing, secondary articulation,
  vowel height / backness / rounding, tone when measured), applied per phone position as the sum of the components
  of the features that phone carries, the backbone frozen or nearly so. A new language adds NO parameters; a new
  sound is a new sum of existing components; a truly new feature value adds one component, trainable from that
  feature's tokens in any language. This moves composition from the INPUT embedding (where the hybrid encoder puts
  it, and where the backbone is free to ignore it) to the place where acoustic realisation is computed.
- **What separates them (one block, to pre-register after ZS1 and JT1; about 4-6 GPU-hours)**: on frozen G1, train
  with the same Kabyle rows (a) an L-adapter, (b) F-adapters, (c) full fine-tuning (exists: `K0Xb`). Read: Kabyle
  acquisition; parent retention (both adapters: zero loss expected with the adapter off — verify); and the
  discriminating reading: the held-out pair (zˤ, sˤ excluded from training, as in block C1) and ZS1's class C
  phones of OTHER languages, with (a) necessarily switched off or mis-applied there and (b) composing. If (b) does
  not beat (c) and the flat control on held-out combinations, feature-indexed composition has failed twice (input
  and backbone) and the universal claim rests on coverage alone (A1).
- Order: only after ZS1's class C reading and C1-F exist — if flat equals hybrid on new combinations AND coverage
  is high, the F-adapter is the last architectural test of composition worth its cost, and it is run once.

### 8.2 Explicit duration against streaming and low latency (ANALYSIS; nothing measured)
What must be preserved: audio starts after the first frames (no whole-utterance pass before sound), generation is
frame by frame, and text may arrive incrementally from a language model.
| mechanism | first-audio latency | incremental text | removes caps | training change |
|---|---|---|---|---|
| implicit stop head (today) | none | yes | no (the weakness) | — |
| utterance-level duration predicted from the whole text, then a countdown input | one small forward pass: negligible | NO — needs the full text | yes | new head + countdown conditioning; retrain |
| per-phone durations with hard alignment (the classic non-autoregressive design) | whole text needed | NO | yes | replaces the autoregressive conditioning: a different model |
| **progress conditioning**: the number of phones of the text given so far, and at each frame the stop head sees "phones still unspoken" from a monotonic tracker | none | yes (the count grows as text arrives; an end-of-text flag closes it) | largely (stop only when the tracker is at the end; runaway impossible beyond a margin) | small: tracker + conditioning of the stop head |
| **rate bound at inference**: cap = phones × a per-speaker rate measured on the prompt (or a fixed generous rate) + margin; stop-head firing ignored before a minimum | none | yes | bounds the damage, does not fix the tail | NONE — inference only |
Reading: full explicit duration is compatible with low latency but NOT with incremental text; the two last rows
keep both properties. Order of tests: (1) cap forensics (CPU; do caps happen after the text has finished?);
(2) the inference-only rate bound on existing checkpoints (generation minutes; measures how much of the weakness
it removes and whether it truncates speech: a candidate default for the NEXT preview, never for the immutable
G1); (3) only if the from-scratch stop test (6.9 step 2) leaves caps: progress conditioning. An utterance-level
predictor is a fallback for non-streaming use only.

## 9. Three further directions (owner's request, 13 December evening) — evidence, competing hypotheses, cheapest tests, decision rules, costs. No budget is added by this section.

### 9.1 One common cause? Constant learning rate, raw / EMA, forgetting and the unstable stop
**Evidence.** VERIFIED: every run, anchor included, has a constant learning rate after warm-up (`lr_min_ratio` 1.0;
the trainer has the decay option `--lr-min-ratio`, never used). MEASURED (6.10): raw weights move like a
noise-driven walk; the average stays at 0.91-0.93 of the displacement and mostly OFF the path; the same geometry
in anchor and continuations and in two seeds. MEASURED earlier: the anchor's raw weights reach the cap 34 times
against 10 for its average; two seeds of one recipe differ by 20 against 9 caps and flip the sign of raw against
EMA on acquisition; Swahili loses 0.08 although it has the largest replay share.
**Hypothesis N (noise shell).** At a constant rate the raw weights never settle: they sit at a noise radius around
a smoother centre. Consequences that would then share ONE cause: (a) raw against EMA differences of random sign;
(b) the stop decision, a low-margin, once-per-utterance event trained with weight 0.1, is the output most
sensitive to weight noise → seed-dependent stop frames and caps; (c) part of "forgetting" is diffusion along
directions that replay constrains weakly, not displacement by the new language.
**Competing accounts and what each predicts differently.**
| observation to make | N: noise shell | D: untrimmed tails | X: exposure bias of the stop head | I: interference |
|---|---|---|---|---|
| caps of a POST-HOC average of raw checkpoints (no training) | fall to the EMA's level | unchanged | unchanged | — |
| caps along the line raw → EMA (weights interpolated at 0, 0.5, 1) | monotone decrease | flat | flat | — |
| Swahili loss on RAW against EMA weights of the same checkpoint | larger on raw | equal | equal | equal |
| Swahili loss when the anchor is merely continued without Kabyle (`JT-0`) | present | absent | absent | absent |
| a continuation with a DECAYING rate, same seed and worker | raw ≈ EMA; fewer caps; smaller Swahili loss | no change in caps | no change in caps | Swahili loss unchanged |
| trimmed targets, from scratch | little | caps fall | little | — |
**Tests, cheapest first.**
- *L0, existing tables only (CPU, implementing agent)*: for every arm that has BOTH raw and EMA panels (anchor,
  `K0`, `K0L`, `K0Lb`, `K0s`, `FR3`, `FX3`, `PXZS1-4`, the curve arms once `n2r` is scored): caps, trailing
  non-speech, Swahili and other calibrated languages' error, acquisition counts — raw minus EMA, per arm. Rule:
  N is SUPPORTED AT THIS LEVEL if raw has more caps than EMA in at least 80 % of arms AND the Swahili loss is
  larger on raw in at least 80 %; REFUTED AT THIS LEVEL if neither holds in 60 %; else open.
- *L1, generation only (about 0.6 GPU-hours; needs a small "derive" step that writes an averaged or interpolated
  checkpoint — the modifier-scale step is the model for it; pre-registration owed)*: anchor raw at 6,000 and
  8,000 averaged; anchor raw → EMA at 0.5; `K0Xb` raw at 2,000 / 3,000 / 4,000 averaged; parent panel, caps and
  tails. Rule: N SUPPORTED if the averaged-raw checkpoints' caps are within 3 of the EMA's and at least 10 below
  raw's (anchor: 34 raw, 10 EMA); REFUTED if within 3 of raw's.
- *L2, the only new training (about 1.3 GPU-hours; DESIGN, review owed before pre-registration)*: the 2,000-step
  plain Kabyle recipe with `--lr-min-ratio 0.05` (cosine decay), seed 20261210 on worker 1 (partner `K0Lb`, same
  seed, same worker, constant rate) and seed 20261209 on worker 2 (partner `K0L`). Raw and EMA parent and zˤ
  panels. Rule: N SUPPORTED if in both seeds |raw − EMA| in caps is at most 3, caps on raw fall by at least half
  against the partner's raw, and zˤ joint is not lower than the partner's by a paired p < 0.05; then the decaying
  rate enters every later recipe (JT1, the from-scratch stop test — where it is already arm C). REFUTED if caps on
  raw do not fall in either seed.
- Run L0 first; L1 only if L0 does not refute; L2 only if L1 supports or is ambiguous. If N is supported at L1
  the from-scratch stop test keeps its three arms but its PRIOR moves to arm C, and ST-type trim work waits.

### 9.2 Training languages as a weighted set cover (EXPLORATORY computation done; world-level study owed)
**Computed today** (text only; 23-language pool + Kabyle, up to 1,200 rows per language; a segment type counts as
trainable in a language with at least 30 tokens; `reviews/20261213_direction/tools/set_cover.py`): for the
languages NOT selected, the share of tokens whose type is seen.
| selection | seen (mean) | seen (worst language) | new feature values | within-word bigrams seen |
|---|---|---|---|---|
| current seven (cs en hi it sw xh yo) | 0.909 | 0.763 (ru) | 0.033 | 0.756 |
| greedy 5: pt hi yo kab ru | 0.964 | 0.911 (tr) | 0.009 | 0.778 |
| greedy 7: + tr sn | 0.980 | 0.945 (am) | 0.007 | 0.840 |
| greedy 10: + am de fr | 0.987 | 0.968 (xh) | 0.005 | 0.880 |
| greedy 12: + xh nl | 0.994 | 0.975 (en) | 0.003 | 0.904 |
Reading (EXPLORATORY): five well-chosen languages cover the others' phones better than the present seven; the
present seven are redundant (cs, it, sw, en add little to each other); after about ten languages the returns are
small. LIMITS, each a reason not to act on the table alone: the universe is 24 languages transcribed by one
convention (a symbol shared by two languages is counted as the same sound — exactly the assumption M3 tests);
clicks, tones, length, phonation beyond these languages are absent; bigrams are a weak proxy for phonotactics;
nothing acoustic is in it; hours and corpus quality per language are ignored.
**The fuller formulation for the implementing agent (CPU; about a day of work, no GPU).** Universe elements, each
with a weight: (1) segment types, weighted by the number of world languages that have them (a public inventory
database) and by token frequency where texts exist; (2) feature VALUES and (3) feature-value PAIRS within a
segment (the combinations composition would need); (4) phonotactic classes — syllable shapes and cluster types
over broad classes rather than raw bigrams; (5) prosodic types: tone (none / register / contour), contrastive
length, stress type, from a typological database; (6) acoustic realisation classes where one symbol hides
several (aspiration and voice-onset classes of stops, rhotic types) — from measurements on real speech of the
pool (STIT), not from symbols. A language covers an element only with enough CLEAN tokens (M4's counts). Cost of a
language: hours available under a usable licence, corpus quality, speakers. Objective: maximise weighted coverage
of the world inventory under a budget of total hours; report the curve and the marginal language at each step,
and the stability of the selection under bootstrap of the weights.
**Decision use.** The set-cover result is a HYPOTHESIS about which anchor would transfer best, to be tested once:
an anchor of the greedy seven against the present seven, same recipe, hours and steps (about 1.5 GPU-hours per
anchor), read on the languages held out from BOTH (ZS1's method). Rule: the coverage hypothesis is SUPPORTED if
the greedy anchor's median gap on doubly held-out languages is lower by at least 0.05 and its class-C error is not
higher; it is run only after ZS1 shows that seen types transfer at all (T reading GOOD or PARTIAL) — if transfer
is POOR even for seen types, coverage of types is not the bottleneck and this block is not run.

### 9.3 The earlier line as an architectural baseline: `upb-23` over frozen Mixed23 (not assumed inferior)
**What exists (VERIFIED in the registry and the genealogy record).** A phoneme backbone trained on 23 languages
(Mixed23, published inference weights) and, over it FROZEN, feature encoders trained alone (`upb-23`, `upb-7`,
strict-holdout variants; release v0.1.0). The present parents do not depend on it: they restart from the English
foundation with seven languages and full fine-tuning. NOT RECOVERED in today's reading: a head-to-head of the two
lines under one evaluator — the claim "G1 is better" has no measurement behind it in the current documents.
**Competing hypotheses.** (B1) a frozen multilingual backbone already contains the acoustic realisations, and a
feature encoder only has to ADDRESS them: cheaper, no forgetting, more languages — but it cannot produce a sound
the backbone never made. (B2) full training from features lets the backbone learn feature-conditioned realisation,
which is what composition needs — at the price of everything measured today. They differ on NEW sounds and on
languages outside the 23, and agree elsewhere.
**Test R23 (generation and scoring only; about 1 GPU-hour; pre-registration owed).** `upb-23` and Mixed23 itself
(symbol input) against G1 and the flat parent, with today's evaluators, on: (1) ZS1's 23-language panel — trained
languages of that line, so its numbers are a SUPERVISED CEILING for G1's zero-shot ones, and on G1's seven a direct
comparison at 23 against 7 languages; (2) the Kabyle panels (q, zˤ, sˤ): zero-shot for both lines; (3) the stop
measures of M2 (does a line trained on trimmed, contract-checked data stop cleanly?); (4) a cross-speaker prompt.
The strict-holdout encoders of that release give a ready-made composition test on the frozen backbone.
**Decision rules.** FROZEN LINE AHEAD if `upb-23` is at least as good as G1 on G1's own seven languages (gap within
0.03), better on the sixteen others, and stops cleanly → the default anchor question reopens: the next anchor is
either that backbone with a controllable encoder, or a native retrain on a set-cover selection — to be decided by
9.2's test and the licence of the 23-language data. G1 AHEAD ON CONTROL if the frozen line cannot realise held-out
or acquired sounds (Kabyle panels at the plain-twin level) while G1's line can → the two are complementary and
the hybrids below are the candidates. Otherwise report the per-dimension table of 9.4 for both.
**Hybrids worth one test each, in order of cost (HYPOTHESES).** (H1) F-adapters (8.1) on the FROZEN multilingual
backbone: phonetic control added where realisation is computed, the backbone's coverage kept; new sound = new
component (4-6 h). (H2) the multilingual backbone as the INITIALISATION of the present recipe in place of the
English foundation (one anchor run, 1.5 h): tests assumption A6 directly. (H3) frozen lower layers, trainable
upper layers plus encoder: a cheap midpoint if H2 forgets. Each is read on the same four dimensions; none is run
before R23.

### 9.4 "Supported language": four separate verdicts, never one score (PROPOSAL replacing the single definition of section 7)
| dimension | question | measure | PASS | evidence class required |
|---|---|---|---|---|
| I — intelligible | is what was asked said? | phone-error gap to real speech on a recogniser VALID for the language (second recogniser family agrees), 50 sentences, another speaker's prompt | gap ≤ 0.05 and no sentence above 0.5 | automatic; UNSUPPORTED if no valid recogniser |
| Q — natural quality | does it sound like a speaker of the language? | blinded listeners (native where possible): naturalness and accent against real recordings; an automatic quality predictor only as a regression alarm | set with the owner at the first listening round | human; never automatic alone |
| S — stop reliability | does it end when the text ends? | over 200 generations, two seeds: at the cap; cut before the last phone; trailing non-speech (median, 95th percentile) | 0 at the cap, 0 truncated, 95th percentile of the tail ≤ 1.0 s | automatic (STIT) |
| P — phonetic control | are the language's contrasts realised on request? | per contrast of the language (minimal pairs, tone and length included): calibrated probe valid on real speech with negative controls, plus listener ABX on a sample | each contrast ≥ 0.8 of the real-speech rate; a contrast without a valid probe is UNSUPPORTED, not passed | automatic + human sample |
A release note states the four verdicts per language (PASS / FAIL / UNSUPPORTED / NOT MEASURED). A change that
improves one and regresses another is a REGRESSION on that dimension and is reported as such; no weighted sum
exists. G1 today, by this table (from existing measurements): I — PASS on cs en it sw (own-voice prompt only: so
NOT MEASURED as defined), UNSUPPORTED on hi xh yo; Q — NOT MEASURED; S — FAIL (yo at the cap; tails); P — NOT
MEASURED except the Kabyle probes of derived arms.

## 10. Second independent review (`reviews/20261213_architecture/`) — corrections, and THE BRANCH TABLE for the next agent
### 10.1 Corrections to sections 6.10, 7, 9.1 (accepted)
- **The averaging schedule was misread (VERIFIED in code after the review: `upbn/train.py`, `ema_decay_at` =
  min(decay, (1 + step) / (10 + step))).** Below about 9,000 steps the average is NOT a 1,000-step window: its
  window is about a TENTH of the steps done (200 steps at 2,000; 800 at 8,000), and a continuation restarts the
  ramp at step 0, discarding the parent's average at once. The constant "0.91 of the displacement" and the lag of
  180 / 400 steps measured in 6.10 are this schedule's signature, not evidence about noise. What stands from 6.10:
  the learning rate is constant (VERIFIED); the raw displacement grows roughly like the square root of the steps
  (MEASURED, global norm). What is WITHDRAWN: "REFUTED in weight space", "noise shell" as a reading of those
  numbers, and the function-space rule of 6.10's last paragraph (a paired within-seed difference may be smaller
  than the spread between seeds and still be real).
- **Consequences for 9.1.** Hypothesis N stays a HYPOTHESIS with three rivals the measurements cannot separate:
  weight noise acting on a cliff-like stop decision; lag in small modules (encoder rows, stop head) invisible to a
  global norm; and plain evaluation noise on 150 tokens / 12 sentences. L0's rule is replaced: per arm, PAIRED
  raw-minus-EMA differences with sentence-clustered 95 % intervals; first on `K0L` / `K0Lb` — if both intervals
  contain zero, the "sign flip" is evaluation noise and is closed as such. Then the bracketing test on the scored
  curve panels: LAG if EMA(t) lies between raw(t − Δ) and raw(t) in OPPOSITE directions on acquisition and on
  Swahili retention; NOISE if raw(t) is worse than EMA(t) on both and more volatile from step to step. L1 and L2
  keep their rules. A new, free variable for L2 and for every later recipe: the averaging window itself (a short
  continuation has almost no averaging) — record it, and consider a fixed short decay for continuations.
- **Section 7**: A2's alternative is corrected — a flat table merely INITIALISED from features leaves unseen rows
  at their initial values while trained rows move away; the candidate is a SHARED projection of the feature vector
  plus a regularised per-symbol residual, or character-level decomposed IPA (base and diacritics as separate
  tokens). A3: an own-voice prompt leaks the language; the language-input ablation is only meaningful with another
  speaker's prompt. A6: the frozen line on its own 23 languages is a supervised ceiling, not transfer. The
  reviewer's single most doubtful assumption: A1 / A2 — universality through engineered feature lanes trained on
  few languages; its "least complex system" (decomposed IPA + shared feature projection, in-context voice prompt,
  no closed language table, explicit per-token duration, joint training on a coverage-selected set with a decaying
  rate, a small adapter + language vector for a one-hour language, cross-speaker evaluation with two recognisers
  and listeners) and the published families that already work this way are in the review, Part D — to be read
  before any new encoder work. Tension with 8.2, stated: per-token duration with hard alignment gives up
  incremental text; the owner's streaming requirement decides between it and progress conditioning.
- **Block JT1: REDESIGN** (`docs/SUPERVISED_TRACK.md` 21, status line): the chain's trainer draws four flow samples
  per step and the anchor's one — the arms as designed had half the chain's compute; the DRIFT rule was inverted;
  capped replay and the trainer differ between the sides. First the cheapest causal arm, `C-0`.

### 10.2 The branch table (the ONE place that says what follows from each pending result; apply top to bottom; a row whose input is missing is skipped, not guessed; every GPU block still needs its pre-registration, a scientific review and room under the caps)
| # | input (where its rule is frozen) | outcome | what the next agent does |
|---|---|---|---|
| 1 | M1 codec round trip (`MEASURES_SPEC`) | CEILING for a sound | that sound's target becomes the round-trip rate; no further recipe work aimed at it; codec question to the owner |
| 2 | M1 | NO CEILING | the remaining gap is data or model: M4's clean-token counts before any new Kabyle training |
| 3 | M2 cap forensics | ≥ 70 % SILENT TAIL, shared frame is an OFFSET after speech end | M7 (alignment-checked margins) → pre-register the from-scratch stop test (three arms, 6.9 step 2); inference rate bound (8.2) as generation-only block |
| 4 | M2 | ≥ 30 % STALL / BABBLE, or the shared frame is an ABSOLUTE index | stop work on trims; pre-register progress conditioning or duration (8.2) — report to the owner first (it touches streaming) |
| 5 | M3 Swahili confusions + block R1's reading | SYMBOL INTERFERENCE | M9 transcription sheet and the symbol-realisation audit before ANY retention training; `C-0` not needed to exonerate Kabyle |
| 6 | M3 + R1 | diffuse loss | pre-register `C-0` (replay-only continuation, the chain's trainer and pool, 4,000 steps, about 1.5 h): loses ≥ 0.05 → the loss is drift / capped replay / the recipe, go to 9.1 L2 with decaying rate; loses < 0.02 → Kabyle is necessary: redesigned joint arms with matched flow draws on panel version 2 |
| 7 | ZS1, reading T (section 20 + 20.1) | POOR even on seen types | the failure is in REALISATION across languages, not in the inventory: section 11.3 (what the model ties to language and to speaker) is the next question — cross-speaker and null-language generations first; the selection study waits |
| 8 | ZS1, reading T | GOOD or PARTIAL | world-level set-cover study (CPU), then the greedy-seven anchor against the present seven only if rows 3-6 leave budget |
| 9 | ZS1 class C-core + block C1-F | hybrid SUPPORTED on C-core (provisional) or flat fails the held-out pair | keep the hybrid encoder; pre-register the true core-lane held-out cell (hybrid against flat, two seeds) |
| 10 | ZS1 class C-core + C1-F | NO ADVANTAGE, or flat also composes the held-out pair | the conclusion is about THIS MECHANISM (input lanes, twin terms), not about the goal (section 0, point 5): stop extending the lane machinery; move the composition question to the next mechanism of section 11.2 (shared feature projection with decomposed symbols; feature-indexed components inside the backbone), each tested on G-phone and G-ctl with the flat control |
| 11 | 9.1 L0 → L1 → L2 | N supported at L1 or L2 | decaying rate and a recorded averaging window in every later recipe; the from-scratch stop test's prior moves to its third arm |
| 12 | R23 (9.3) — a REFERENCE measurement, optional | the many-language line is ahead on a dimension | record it as the ceiling for that dimension in the four-verdict table; it sets how far the universal backbone has to go and never becomes the architecture (section 0, point 1) |
| 13 | anything not in this table, any gate that fails, any result that contradicts a row's premise | — | stop that branch, write what was found, ask for a scientific review; never re-base a rule after seeing its table |
**13 December, late — first results against this table** (`reviews/20261214_measures/EVALUATION.md`): rows 3-4 NOT triggered (measure M2 invalid as run; M2b owed); row 1 applies to q provisionally; rows 5-6 not triggered (M3 uninformative). The sˤ probe is invalid on real speech: wherever sˤ appears in a gate or a claim, read UNSUPPORTED.
Order of work for the implementing agent: finish and read the queued blocks by their own rules (R1, C1-F, C1-P2,
A0bB0, raw panels, French) → M2, M1, M3, M4 → ZS1 scoring → rows 1-13.

## 11. The research programme under section 0 (13 December, late; HYPOTHESES and designs — nothing here is a result; sections 7, 9.2 and 9.3 are to be read through this one)
Re-reading of earlier sections: 7-A1 ("coverage instead of composition") is WITHDRAWN as an alternative goal — coverage
is a selection instrument (11.1); 9.3's hybrids on a frozen many-language backbone are NOT candidates; 8.1's
per-language adapter stays a baseline; the "least complex system" of the second review is a source of components
(decomposed symbols, shared projection, decaying rate), not a target, because its answer to scale is more languages.

### 11.1 Choosing few, phonetically complementary languages
The selection problem is not "cover the symbols" but "span the SPACE so that what is held out lies INSIDE it".
- **Units**: feature values, and — the quantity composition needs — feature-value PAIRS within a segment (voicing
  × place, rounding × height, secondary articulation × manner…), each realised on SEVERAL different hosts and in
  several languages. A feature seen on one segment of one language is confounded with that segment and that
  language and cannot be learned as a feature.
- **Design criterion (to compute, CPU)**: for each feature value, the number of distinct hosts and of distinct
  languages that carry it with enough clean tokens; a selection is good when every value has at least three
  hosts in at least two languages, and when the held-out cells (11.4) are INTERIOR: each of their values is
  supported that way. The 9.2 table measures none of this and must not be used as the selection.
- **Also in the objective**: phonotactic diversity (syllable shapes, clusters, by broad class), prosodic types
  (tone, length, stress) once they can be measured, and ACOUSTIC distinctness — two languages that write one
  symbol and realise it differently count as two realisations (measured on real speech with STIT), which is what
  teaches the model that a symbol is not a sound.
- **Test of a selection** (the only evidence that counts): two anchors of equal hours and steps — the designed
  small set against a set of the same size with maximal symbol coverage but poor feature spanning — read on
  G-lang, G-phone and G-ctx of languages held out from both. If spanning does not beat coverage, selection by
  phonetic structure is not the lever and the effort goes to 11.2-11.3.
### 11.2 Shared articulatory representations: where composition can live
Three places, tested as rivals on the same held-out cells, each against the flat control:
(a) **input**: every symbol decomposed into feature values through ONE shared projection (no free per-symbol row,
or a small residual with a penalty) — an unseen phone gets a well-defined input by construction; (b) **inside the
backbone**: feature-indexed components applied at phone positions (8.1's F-components, trained jointly from the
start, not as an afterthought on a frozen model); (c) **an auxiliary objective**: the backbone's states at phone
positions must predict the articulatory features of that phone (and, separately, must NOT predict language or
speaker — 11.3), so that features are represented where realisation is computed. Today's hybrid encoder is a
mixture of (a) and a per-symbol lane that lets the model ignore the features; the per-symbol lane is the first
suspect. One anchor-recipe run per variant (about 1.5 GPU-hours each), read on G-phone and G-ctl.
### 11.3 Separating phoneme, allophony, language and speaker
What is entangled today (HYPOTHESES from today's findings): the language embedding stores each language's
realisation of a symbol; the own-voice prompt carries language and channel; corpora coincide with languages.
- **Phone against allophone**: train on phones as narrow as the data allow, let context produce allophony (the
  backbone sees neighbours), and measure allophony as a context effect that TRANSFERS (G-ctx), not as a property
  of a language id.
- **Language**: either removed as an input or reduced to a low-dimensional vector that can be predicted from
  typological features (so an unseen language has a meaningful value instead of "null"); tested by generating
  trained languages without it and unseen ones with a predicted one, with another speaker's prompt.
- **Speaker**: every evaluation and part of training use a prompt from ANOTHER speaker and, where possible,
  another language (cross-prompt training pairs); a probe measures how much language can be read from the prompt
  pathway and how much speaker from the phone pathway — both should fall.
- **Corpus**: at least two corpora per language where they exist, or the confound is declared on every claim (M4).
### 11.4 Compositional generalisation and causal control: the tests that define success
- **Held-out design fixed BEFORE an anchor is trained**: a set of interior cells (phones whose every feature value
  is seen on other hosts: e.g. a voiced member of a place whose voiceless member stays, a rounded vowel of a
  height that stays) removed from ALL training languages, plus held-out contexts (clusters, positions) and whole
  held-out languages. The cell tested so far (pharyngealised sibilants) is a spreading modifier; q was an
  extrapolation; neither is the general case.
- **Causal control (G-ctl)**: minimal interventions at the input — flip one feature value of one segment — with
  three readings: the targeted acoustic property changes (measured acoustically, e.g. voicing, formants, spectral
  centre, not only by a recogniser); the others do not; the size of the change tracks the size of the
  intervention. This is the operational meaning of "controllable" and it needs no new language.
- **Evidence classes**: a probe or recogniser alone is EXPLORATORY; acoustic measurement on calibrated contrasts
  is MEASURED; a listener check is required before "established".
### 11.5 Training that consolidates without forgetting
The question is how a universal backbone GROWS, not how to bolt languages on. Candidates, in order of evidence
needed: (1) joint retraining on the designed set as the default way to add a language at this data scale, with a
decaying learning rate and a recorded averaging window — forgetting is then not a phenomenon to manage; (2) when
continuation is unavoidable, protect what must be shared: a consistency term to the parent on held-in languages
(the parent as teacher on replay rows) and the feature-prediction objective of 11.2(c) kept on, so that the new
language is absorbed through shared features instead of new per-symbol memory; (3) measure consolidation by the
G-measures of the PARENT's held-out cells after the new language, not only by its panel error: a continuation
that keeps Swahili's error and loses composition has failed. The frozen replay line (section 8) is reopened only
as an instance of (2), with those measures.
### 11.6 Order and cost (an allocation, not a commitment; each step needs the previous step's evidence)
1. CPU: the spanning analysis of 11.1 on the available pools; the held-out design of 11.4; acoustic measures for
   G-ctl in STIT (voicing, place cues, vowel formants) validated on real speech. 2. Generation only: G-ctl and
   cross-speaker / null-language readings on G1 and the flat parent — the baseline of what today's model does
   (about 1 GPU-hour). 3. One anchor per representation variant of 11.2 with the held-out design (about 1.5 h
   each, three variants + flat). 4. The selection test of 11.1 (two anchors). 5. Consolidation, 11.5. Steps 3-5
   fit in the 40-hour allocation only if nothing else is added; none is queued by this section.

## 12. Owner's decisions of 13 December, late evening (binding; they refine sections 0, 8, 9, 10, 11)
1. **Measures M1-M9**: GO for the implementing agent, CPU only, within its work order; active trainings, queues,
   keepers and scoring are never interrupted; pressure on memory, disk and I/O is kept low (low CPU and I/O
   priority, one model at a time, small batches, no large copies); no change to the deployed trainer, no
   destructive cleanup.
2. **No new TRAINING is started without the owner's authorisation**, whatever a branch table says: a table row
   that ends in a training block ends in "pre-register, review, ASK". Generation-only and CPU blocks follow the
   usual rule (pre-registration and review). The hard cap stays 180 GPU-hours.
3. **R23 is a performance comparison only.** The hybrids that return to the many-language backbone (9.3, H1-H3)
   are NOT authorised.
4. **Language selection is a main line** (12.1), validated on languages AND families excluded from the selection.
   Symbol coverage is not the result: the results are acoustic transfer, composition of features, causal phonetic
   control and generalisation to unseen languages (section 0).
5. **"Supported language" = four independent verdicts** (9.4): APPROVED as a structure; the thresholds are to be
   revised with the owner before they are used in any release note.
6. **A further competing hypothesis for 9.1** is added (12.2); existing artefacts first, no automatic training.

### 12.1 Language selection: the full problem, and how a selection is validated
**Objective to maximise, for a set of k languages under a data budget** (each term computed separately and
reported separately; the weights are an explicit, varied input — the selection must be stable under them):
(a) *articulatory spanning*: every feature value on at least three hosts in at least two selected languages;
every feature-value pair that a held-out cell needs present on other hosts (11.1); (b) *phonotactics*: syllable
shapes and cluster types over broad classes, positions (initial, medial, final) per class; (c) *prosody*: tone
type, contrastive length, stress type — as typological facts until they are measurable in audio; (d) *acoustic
realisation*: for symbols shared by several languages, the spread of measured realisations (voice-onset classes,
rhotic types, vowel qualities) from real speech — a selection should contain DIFFERENT realisations of one symbol
and the data to tell them apart; (e) *cost*: usable hours under a free licence, number of speakers, corpus
quality (M4), a second corpus where one exists.
**Validation that the selection itself cannot contaminate** (the owner's requirement): the selection is computed
on a DEVELOPMENT pool of languages; a TEST pool is set aside BEFORE the computation and never enters it —
languages from families with no member in the development pool, plus some languages of represented families.
Reported separately: unseen language of a seen family; unseen language of an UNSEEN family. Stability: leave one
family out of the development pool, recompute, and report how much the selection changes. Only then the
experimental test of 11.1 (designed small set against a same-size set of maximal symbol coverage, equal hours
and steps), read on the test pool with the G-measures — which needs the owner's GO (point 2).
**What today's greedy table is**: an encouraging first look (five languages beat the present seven on symbols seen
by the rest of a 24-language pool), computed on symbols only, in one transcription convention, with the test
languages inside the pool. It motivates the study; it selects nothing.
**For the implementing agent (CPU, text and existing audio only)**: build the element tables (a)-(e) with their
sources and licences; fix the development / test split by family in a committed file before any optimisation;
produce the selection curves for k = 4 … 12 with bootstrap stability; list for the best k the held-out cells of
11.4 that are interior; report the data cost of each candidate set. Output: `reviews/<date>_selection/`.

### 12.2 Hypothesis E: averaging reset, decay counter, learning rate and length of training interact
**Facts (VERIFIED in code and configurations).** The averaging decay is min(0.999, (1 + step) / (10 + step)); the
step counter restarts at 0 in every continuation, so the parent's average is discarded within a few steps and the
window is about a tenth of the continuation's length (100 steps at 1,000; 200 at 2,000; 400 at 4,000; 800 at the
anchor's 8,000); the learning rate is constant after 200 warm-up steps; continuations start from the parent's
AVERAGED weights with a fresh optimiser.
**Hypothesis E.** What has been read as properties of acquisition (raw against EMA of either sign, seed-dependent
stops, the French optimum at 500 steps, part of the Swahili loss) is partly the product of these four settings
together: a short continuation is evaluated on an average over very few, un-annealed steps; its "EMA" is
therefore nearly as noisy as its raw weights, while the anchor's is not; and comparisons across arms of different
lengths compare different amounts of averaging as well as different amounts of training.
**What E predicts that its rivals (9.1: N, D, X, I) do not**: the advantage of EMA over raw (caps, tails, parent
error) GROWS with the averaging window across arms, and is near zero for the shortest continuations whatever the
language; two arms of one recipe that differ only in length differ in stability in the direction of the window.
**Analyses of existing artefacts (CPU; implementing agent; no training, no new generation):**
1. One table over every arm that has raw and EMA panels: steps, averaging window, raw-minus-EMA differences
   (caps, trailing non-speech, calibrated parent error, acquisition) with paired sentence-clustered intervals.
   Rule: E SUPPORTED AT THIS LEVEL if the paired EMA advantage on caps or tails increases with the window (rank
   correlation over at least eight arms positive with a 95 % interval excluding zero) and is not distinguishable
   from zero for windows of 200 steps or less; NOT SUPPORTED if no trend.
2. From saved checkpoints (weights only, CPU): per MODULE (stop head, encoder rows, backbone) the distance between
   raw and averaged weights relative to that module's displacement, anchor against continuations — does the stop
   head differ most?
3. The telemetry of the runs: development stop loss and flow loss along training, raw (and EMA where recorded),
   around the points where panels exist.
**Then, only by pre-registration and review (generation only, about 0.6 GPU-hours — 9.1's L1)**: checkpoints
averaged after the fact over a longer window, against raw and the recorded EMA. **Any training** (a continuation
with a fixed averaging window carried over from the parent, with or without a decaying rate — 9.1's L2) is a
PROPOSAL to the owner with the two tables above attached; it is not started by any agent on its own.

### 12.3 Additions to the branch table of 10.2 (same rules; these rows take precedence where they overlap)
| # | input | outcome | what the next agent does |
|---|---|---|---|
| 14 | any row of 10.2 or 11.6 that ends in a training run | — | pre-register, obtain the scientific review, then ASK the owner; prepare data and specification meanwhile; never queue it |
| 15 | 12.2 analyses 1-3 | E supported | pre-register 9.1's L1 (generation only); write the training proposal (fixed window carried from the parent; decaying rate) for the owner; mark every earlier raw-against-EMA and cross-length comparison in `FINDINGS.md` as confounded by the averaging window |
| 16 | 12.2 analyses 1-3 | no trend | E closed at this level; 9.1's paired L0 decides between N and evaluation noise |
| 17 | 12.1 study | a stable selection exists (same core under family leave-out and weight changes) | the held-out design of 11.4 is fixed on it; the two-anchor test is written as a proposal to the owner |
| 18 | 12.1 study | the selection is unstable | report which term drives it; no anchor proposal; more data about realisations (d) first |
| 19 | R23 | any | a line in the four-verdict table as a reference ceiling; no architectural consequence; no hybrid |
| 20 | a result that improves a panel number with no held-out measure improving | — | report it as "local gain, no held-out benefit": not an advance towards section 0, not a regression either unless a held-out measure, retention or one of the four verdicts gets worse |
| 21 | G-ctl on G1 and the flat parent (generation only; pre-registration owed; FIRST among the new generation-only blocks) | single-feature interventions change the targeted property only with the symbol row present, or not at all | the per-symbol row is a shortcut: the representation variants of 11.2 without a free symbol row move first (training: ASK) |
| 22 | G-ctl | interventions work with the symbol row removed | features are used causally: record as MEASURED, extend to held-out cells |

## 13. Research synthesis of 13 December (night): diagnosis, ideas, the experiments that discriminate (two investigators, independently: the coordinator and the scientific reviewer — `reviews/20261213_research/NEON_PROPOSALS.md` holds the reviewer's full proposals with formulas; this section is the agenda the next agent works from; it supersedes the ORDER lists of 6.9 and 11.6, not their content)
### 13.0 READ THIS FIRST — where the science stands on the night of 13 December, and what to do next (an index of 13.1-13.9; where subsections differ, the LATER one holds: 13.5 over 13.1-13.4, 13.9 over 13.7-13.8)
**What is known (each with its class).**
1. Both encoders are near-additive maps of the features and separate single features well (MEASURED on weights):
   composition is decided by what the BACKBONE does with that input.
2. Block C1: a spreading modifier (emphasis) composes with an unseen host — the base stays z (not the trained
   neighbour ðˤ), the effect on the following vowel is causal, graded, voicing-specific and reaches the value of
   real emphatics (EXPLORATORY, two independent instruments, four seeds; no codec round trip, no listener yet).
3. Above the trained strength the held-out host collapses while a trained host does not; the encoder input is
   identical across seeds and the acoustics are not: the weak point is in the backbone's learned response
   (ESTABLISHED), through a confounded and unbalanced set of hosts — whether the mechanism is the specific
   confound or a collapse towards the dominant trained host is OPEN.
4. Nothing is known yet about features realised INSIDE a fast segment (stop voicing, place) — the case the
   mission most needs.
5. Withdrawn tonight: "the averaged weights lag by 1,000 steps" (the decay is ramped); "q tested composition"
   (it was supervised); "block C1's sˤ counts" (its probe fails on real speech); symbol coverage as a criterion.
**What to do, in order (stages 0-1 need no owner's GO; every TRAINING does).**
1. Resume the two interrupted work orders (`STATE.md`), with the self-check rules.
2. CPU: the instruments with their validity gates (signal measures and machine ABX; real speech raw and through
   the codec) — tonight's scripts in `reviews/20261213_research/` are the prototypes; codec discriminability and
   additivity (13.5); ZS1's scoring against the registered per-type predictions (13.8 as corrected in 13.9).
3. Generation only, after pre-registration and review: the amended geodesic test (13.9) with its trained-host
   calibration; the pure-emphatic and carrier-swap checks; then the graded-or-snapping test on a FAST-segment
   feature (13.4 step 5; specification in `NEON_ROUND2.md` section 2) and the prompt test (step 6).
4. Put to the owner: `I9` + `I9-bal` (13.9; about 4 GPU-hours) — or whatever the rules of 13.5 select if stage 1
   says otherwise. Not before step 3's geodesic result.
5. In parallel, CPU: language selection as covering of feature-value pairs AND triples with an effective number of
   hosts of at least two, validated on held-out families (12.1, 13.8-13.9).
**The idea that organises all of it**: a feature is learned as a host-independent, causal effect only if the
training DESIGN shows it varying independently of the other features (balanced, on several hosts and languages)
and the OBJECTIVE or the interface makes the confounded solution worse than the factorised one. Selection of
languages, choice of held-out phones, the encoder's format and the training loss are four handles on that one
condition.

### 13.1 What was measured tonight (weights and text only; scripts in `reviews/20261213_research/`; MEASURED, one checkpoint each)
1. **The encoders are additive feature maps.** Hybrid parent: interaction residual 4 % of the additive core (norms
   0.15 against 3.67); each trained phone's vector is predicted from the others' features with cosine 1.000
   (median; 0.992 after the context blocks). Flat parent (an MLP of the same features): 0.976. The two arms are
   nearly the same function at the encoder — which is why losses on the encoder changed nothing and why "hybrid
   against flat" has shown no difference on trained phones. **Composition is decided in the backbone.**
2. **The modifier is larger than its base, and the output is renormalised.** In a block-C1 encoder the vector of the
   held-out zˤ at the trained strength is closer to ANOTHER pharyngealised consonant (cosine 0.80 to dˤ) than to
   its own base z (0.74); the modifier term outweighs the core (norm before normalisation 3.4 → 6.0), and the
   final projection to a fixed norm makes the base's share fall as the modifier grows (0.65 at 1.25, 0.56 at 1.5,
   0.44 at 2). This is the mechanism of "above strength 1 the base is lost" — a property of the encoder's
   geometry, not of the backbone — and it means the input for zˤ says "pharyngealised" louder than "z".
3. **Design support of unseen phones** (how many trained phones carry each of its feature values; leverage in the
   training design): under block C1's design the held-out pair had 5 hosts (leverage about 500); ZS1's vowels y,
   ø, ɯ, ɑ have 10-18 hosts (about 105-120); kʼ has 2 (about 5,000); ɫ and palatalised consonants carry a value
   NEVER active (unsupported). q: under the seven languages the uvular place is unsupported; in the Kabyle arms q
   was SUPERVISED — q has never been a composition test (rows S1 / C4 of section 2 are to be read so).
   **PREDICTIONS REGISTERED BEFORE ZS1 IS SCORED**: (P-design) exact realisation of y, ø, ɯ, ɑ exceeds that of kʼ
   and ɕ; (P-snap, the rival) unseen types are realised as their nearest trained neighbour in encoder space
   (ɨ → ᵻ, ɜ → ə, ʊ̃ → ũ, kʼ → k, ɫ → l), whatever their support.
### 13.2 Diagnosis shared by both investigators (HYPOTHESES; each has a test in 13.4)
- **D1 — nothing in the objective rewards a compositional use of the features.** About a hundred distinct phone
  vectors occur in training; the flow-matching loss is indifferent to whether the backbone computes with
  feature directions or stores one template per vector. An additive encoder guarantees a well-formed INPUT for an
  unseen phone; it does not make the backbone's response to that input compositional. Expected symptom: an
  unseen vector is realised as the nearest trained template (P-snap).
- **D2 — the encoder's geometry fights its own additivity** (13.1.2): one vector per phone on a fixed-norm sphere,
  with local context blocks that mix neighbours before the backbone. Features compete for norm; scaling one
  shrinks the rest.
- **D3 — time.** Phones enter as an unaligned prefix; the same attention must find alignment, rate, coarticulation
  and realisation. Nothing binds a frame to a segment's features, so there is no local place where a single
  feature can act — and at 12.5 frames per second a stop's closure, burst and onset share one or two latent
  frames: slow, spreading features (pharyngealisation, nasality, vowel quality) are nearly additive in that
  latent space, fast obstruent contrasts probably are not. This would explain why the one success is a spreading
  modifier, and it links composition to the stop problem (both are alignment problems).
- **D4 — the prompt carries language and channel.** Prompts come from the same speaker, language and corpus (often
  the same recording): the backbone can read the language from the prompt whatever the language input does, and
  can partition itself by corpus. Consequences predicted: poor realisation with another speaker's prompt; the
  Swahili loss when another Common Voice language is added.
### 13.3 Ideas — concretely implementable, each aimed at a named diagnosis (details and formulas: the reviewer's file; ✔ = proposed independently by both investigators)
| id | mechanism (what to build) | removes | external model? |
|---|---|---|---|
| **I1 ✔ feature-group guidance** | in training, drop each feature GROUP (place, manner, laryngeal, secondary, vowel quality) on a random subset of segments; the one network then knows partial specifications; at sampling, a feature's effect is the difference between "with" and "without" it, added with a weight — composition and graded control of ONE feature in the output space, the others held fixed | D1, D2 (control without norm competition) | none |
| **I2 factored tokens** | no fixed-norm projection, no context blocks; each segment enters as four tokens (manner, place, laryngeal, secondary; for vowels height, backness, rounding, tone / length) sharing one position; an unseen phone is then four tokens each seen before | D1, D2 | none |
| **I3 ✔ frame-level grounding** | linear heads on the backbone's frame states predict the articulatory features of the phone being spoken (alignment from an aligner trained on the same data only) and a handful of signal measures of the target (voicing, pitch, spectral centre, formants) — features become directions where sound is computed | D1, D3 | none (the aligner is fitted on the training data) |
| **I4 ✔ prompt decoupling** | prompts from OTHER utterances (other language where possible) with channel perturbation; no language input, or a penalty for language being readable from the prompt pathway; loss balanced across languages | D4 | none |
| **I5 transcribed prompt** | the prompt's own phones are given with its audio, so the prompt becomes an aligned example of how this speaker and language realise features — language as CONTEXT, usable for an unseen language at inference | D4, D1 | none |
| **I6 episodic hold-out training** | each step holds out one interior phone (or one language): update on batches without it so that the batch containing it improves (first-order meta-learning) — optimises directly for "an unseen combination works" | D1 | none |
| **I7 gestural phases + monotonic progress** | stops and affricates enter as closure + release tokens (an unseen affricate = seen phases); a few attention heads are supervised to be monotonic; their progress and an end-of-text flag feed the stop head — streaming-safe | D3, the stop | none |
| **I8 feature-indexed components in every layer** | low-rank, feature-indexed additions to what the phone tokens contribute at each layer, kept orthogonal across feature groups (8.1's F-components, made streaming-safe) | D1 | none |
Selection of languages: the reviewer's transferability score T (design leverage × codec discriminability ×
additivity of the feature's shift across hosts in the codec's latent space × phonotactic divergence) replaces
symbol coverage as the criterion of 12.1 — and is itself FALSIFIABLE on ZS1 before any training (13.4, step 2).
Evaluation: three families, each admitted only through a real-speech AND codec-round-trip validity gate (the sˤ
lesson): signal measures per feature (voicing, burst spectrum, formant shifts on the consonant and on the vowel
separately, pitch, duration); machine ABX on self-supervised speech representations (two model families — used
as INSTRUMENTS, they do not touch the training claim); interventions (G-ctl). Results as a ratio to what the
codec round trip of real speech achieves.
### 13.4 Order of work, with what would falsify what (stages 0 and 1 need no training; EVERY training block: pre-registration, scientific review, then the OWNER'S GO)
**Stage 0 — CPU on existing audio and weights (implementing agent, now).**
1. *Instruments*: the signal measures and the machine-ABX evaluator with their validity gates on real and
   round-tripped speech; re-read block C1's zˤ audio with them (is the mark on the consonant or on the vowels?).
2. *Is the latent space additive at all?* (D3) On REAL speech through the codec: per feature, the agreement of
   its latent shift across hosts (leave one host out). If fast obstruent features (voicing, place of stops) are
   not additive in the codec's latents while spreading ones are, then composition of those contrasts is not
   available to ANY model on this codec at this frame rate — a limit to report to the owner, and a reason to
   prefer I7 and I3 over I1 / I2 for them.
3. *The transferability score* T for every unseen type and language of ZS1, BEFORE ZS1 is scored; then its rank
   correlation with the measured outcome. Falsified if below 0.55 or not better than plain symbol coverage by
   0.15.
4. *ZS1's scoring* (M5) with the exact / nearest-neighbour / other / deleted outcome: P-design against P-snap.
**Stage 1 — generation only on existing checkpoints (pre-registration and review; about 1-2 GPU-hours in all).**
5. *Does the backbone respond to a feature direction in a graded way or by snapping?* (D1) Move the INPUT vector
   of one segment along a single feature between two trained phones (s → z, t → d, i → u, plain → emphatic) in
   steps, keeping its norm; measure the targeted property and the others. Graded and specific → features are
   causal directions and composition is plausible with today's backbone (then the weak point is D2 / D3);
   step-like → templates (D1): I1, I3, I6 move first. Also with the block-C1 checkpoints: the held-out pair with
   the modifier's share reduced so that the base dominates (13.1.2) — does identity recover?
6. *Does the prompt set the phonetics?* (D4) The same texts with prompts of another speaker, another language,
   another corpus; and trained languages with the null language. Realisation moves with the prompt → I4 / I5
   first.
**Stage 2 — training, only with the owner's GO; one shared design so that arms are comparable**: the anchor recipe
on the seven languages with two or three INTERIOR phones removed from all training rows (chosen by the spanning
table: every feature value on at least three other hosts; the implementing agent proposes candidates and the
rows lost), a decaying learning rate, trimmed targets once M7 clears the margins; control = the present encoder
under the same recipe. Arms in the order the stage-0/1 evidence gives them; by cost: I1 (1.6 h), I3 (1.6 h),
I7 (1.9 h), I6 (2.2 h), I2 (1.9 h + control 1.5 h), I4 (about 1.6 h), I8 (2.0 h), I5 (needs prompt
transcripts: data work first). Reading for all: realisation of the held-out phones as a ratio to the codec
round trip (signal measures + machine ABX, another speaker's prompt), single-feature control (specificity and
gradedness), unseen languages of ZS1, caps. An idea is SUPPORTED if it exceeds the control by 0.15 with an
interval excluding zero on the held-out phones and does not lose on trained ones; REFUTED if it does not beat
the control; two seeds before anything is adopted. **If no arm beats the control on held-out phones**, the finding
is that composition of those contrasts is not learnable in this latent space at this data scale — to be reported
to the owner with stage 0's additivity table; it narrows the mechanism (frame rate, codec, alignment), it does not
retire section 0.
**Default recommendation if the owner asks for one first training block** (about 5 GPU-hours): control + I1 + I3 on
the shared design — the two ideas both investigators reached independently, with no architectural surgery, no
external model, and a direct reading on composition AND control.

### 13.5 After the co-investigator's second round (`reviews/20261213_research/NEON_ROUND2.md`) — ACCEPTED corrections; where this subsection and 13.1-13.4 differ, THIS one holds
**Readings corrected.**
- 13.1.1: "decided in the backbone" → decided by the BACKBONE TOGETHER WITH THE ENCODER'S METRIC. Additivity says the
  map lies in the span of the features; it says nothing about whether one feature's difference is large enough,
  relative to others, to be separable. The cosines 0.976 / 0.992 must be read against the cosine between minimal
  pairs (owed: that scale, CPU). "No difference on trained phones" says nothing about unseen ones.
- 13.1.2: what proves that the modifier outweighs the base is the norm jump (3.4 → 6.0), not the cosine ordering.
  **Consequence for block C1: it has NOT yet demonstrated composition.** A held-out zˤ whose input lies inside the
  cluster of TRAINED emphatic coronals may simply trigger a trained emphatic template, whose lowering of the
  neighbouring vowels satisfies the probe. C1's status becomes: UNRESOLVED between composition and snapping to a
  trained emphatic; the reading that resolves it needs no training (the conjunction scoring below, on C1's
  existing audio).
- 13.1.3: P-design and P-snap are confounded as registered (the well-supported types are steady vowels of several
  languages, the badly supported one is a fast obstruent of one or two). They are to be compared CONTROLLING for
  the cosine to the nearest trained neighbour and stratified by vowel / obstruent; leverage values are only
  comparable with the design matrix stated (here: type rows weighted by token counts, ridge 1e-4).
- D1 is stronger than written: real speech has allophony and interactions, so a template per phone reaches a LOWER
  training loss than a compositional map. Ideas that merely PERMIT composition (I2 alone, weak linear probes like
  I3) work against the optimum of the loss; ideas that change what is optimised (I1's partial specifications, I6's
  held-out episodes) do not.
- D2 holds two separate things: fixed-norm projection with unbalanced norms (harmful), and local context blocks
  (they carry coarticulation, needed for unseen contexts). They are removed SEPARATELY, the projection first.
- D3, corrected: a feature that is not additive in the codec's latents is NOT thereby out of reach — a nonlinear
  backbone can map composed inputs to non-additive latent trajectories. Only a contrast the codec does not
  PRESERVE (low discriminability of real round-tripped speech) is a ceiling. Non-additivity only rules out linear
  steering in latent space and linear frame probes. Stage 0 step 2 therefore measures two things, kept apart:
  discriminability (ceiling) and additivity (which mechanisms can work).
- D4, added: the language is also readable from the phone sequence itself (phonotactics); and where languages
  share a broad symbol with different realisations, removing the language input without narrower phones or a
  prompt anchor makes the model average them.
**Ideas corrected.** I1 has two forms that must be named: (a) training with dropped feature groups and ordinary
sampling (tests D1 as a regulariser); (b) decomposed guidance, velocity(nothing) + Σ weight × (velocity(group) −
velocity(nothing)), which alone avoids evaluating the backbone at the unseen joint input, assumes additivity of
velocities and multiplies the passes. Dropping a group before a fixed-norm projection rescales the rest: I1 is
run only on a norm-balanced encoder (D2 fixed first). One GLOBAL guidance weight, fixed before reading held-out
phones — a weight tuned per phone replaces zero-shot by knob-turning. I3 is deferred until an aligner fitted on
the training data is shown to err by at most 25 ms; linear decodability is not causal use. I5 needs no new data
(every utterance has its phones); its unseen-language score counts as zero-shot ONLY with a prompt of a SEEN
language — a transcribed prompt of the unseen language is in-context adaptation, reported apart.
**Default first training block, revised (if stages 0-1 do not say otherwise; owner's GO; about 5.5 GPU-hours)**:
control + norm-balanced I1 (fixed global weight) + I6; I4 in place of I6 if the prompt test shows hijacking.
**Branch rules from stage 0-1 to the first arm**: the eight rules of the review, section 3, in their priority order
(codec ceiling → stop and report; prompt hijacking → I4 first and folded into the baseline; graded response and
base recovered when the modifier's share is reduced → norm-balanced encoder / I2; snapping with additive latents
→ I1 then I6; snapping with non-additive latents → I6 with I7; graded on slow features and snapping on stops →
I7; ZS1 says snap → I6 before I3; score T passes → it selects held-out phones and languages). Their numeric
thresholds are in that file and are FROZEN as written there; the precise specifications of the two heaviest
tests (codec additivity and discriminability; graded-or-snapping response) are in its section 2.
**The control that every claim of composition or control must pass (mandatory from now on, C1 included)**:
score a held-out phone or an edited feature against EVERY trained neighbour one feature away (for zˤ: against z
AND against the trained emphatics), success = the WORST margin over all of them, never an average; plus one
stress case where the feature is put on a host far from its training hosts, where blending towards a trained
neighbour cannot land near the target.
**Stage 2 under section 0 (corrections)**: each arm names the G-measure it targets and is SUPPORTED / REFUTED on
THAT measure (an arm aimed at unseen languages is not refuted by two in-language phones); unseen CONTEXTS
(G-ctx) are read for every arm; the hold-out removes at most 10 % of a language's rows — beyond that, mask the
loss on the held-out phone's frames instead — and tokens and hours lost per language are reported; a negative
conclusion names the mechanism falsified (codec frame rate, alignment, objective) and never "needs more
languages".

### 13.6 Two measurements made after 13.5 (weights only; `reviews/20261213_research/minpair.py`; MEASURED)
- **The scale that 13.5 asked for.** Trained phones that differ in ONE feature value have a cosine of 0.79 (median;
  10th-90th percentile 0.66-0.92) at the hybrid encoder's output and 0.73 (0.57-0.85) at the flat one's (s~z 0.82
  / 0.71, t~d 0.80 / 0.74, i~u 0.77 / 0.65). The additive prediction of a left-out phone (0.992 and 0.976) is
  therefore far closer to the truth than a one-feature neighbour is: the encoders' departure from additivity is
  small ON THE SCALE THAT MATTERS, and single features are well separated at the input. The input side is not
  where a feature gets lost; D2's problem is the IMBALANCE between a modifier and its base, not a lack of
  separation.
- **Where the held-out emphatics sit in block C1's encoder.** zˤ: nearest trained phones rˤ 0.78, ðˤ 0.74 (960
  training tokens), its base z 0.74, tˤ 0.73. sˤ: tˤ 0.82, its base s 0.78, rˤ 0.71. So the held-out phone is about
  as far from its plain base as from trained emphatics — one feature away from each, as designed, not inside
  one template's cell. This does NOT settle composition against snapping (that is decided in the backbone), but it
  names the decisive neighbour: **ðˤ, a trained voiced emphatic fricative one place away from zˤ**. An output
  that is really ðˤ would be marked as emphatic and may well be decoded as "z". The worst-case scoring of 13.5
  for block C1 must therefore include zˤ against ðˤ (sibilant against non-sibilant frication: spectral centre and
  high-frequency energy of the consonant itself), beside zˤ against z.
- **The decisive neighbour, checked on the block's EXISTING per-token exports (same recogniser as the block's own
  reading, so EXPLORATORY; four seeds, 150 held-out tokens and 27 trained ðˤ tokens each; worker 1,
  `~/upb-runtime/exp/nc1/PXZS*/id_zx.jsonl`).** Generated zˤ tokens are decoded as z in 110-117 of 150 with a mean
  posterior of 0.80-0.91 on z and 0.01-0.07 on ð; the same models' generated ðˤ tokens (a TRAINED emphatic) are
  decoded as ð in 14-20 of 27 with 0.00-0.04 on z. The instrument separates the two sounds on this model's audio,
  and the held-out phone is not the trained neighbour: **"snapping to the trained emphatic ðˤ" is NOT SUPPORTED**.
  With the strength-0 control of the block (the mark falls to 5-8 of 150 without the modifier, below the parent's
  38), what block C1 shows is now: the base consonant's identity is kept AND the mark depends causally on the
  modifier, on a host never trained with it. What remains open is WHERE the mark is realised (on the consonant or
  only on the neighbouring vowels — the signal measures of stage 0) and whether a listener hears zˤ. C1's status:
  composition of a SPREADING modifier with an unseen host, supported under one recogniser and one probe; not yet
  shown for a feature realised inside the segment.
- **First recogniser-independent reading of causal control (signal measures on existing audio; `reviews/20261213_research/locus.py`;
  EXPLORATORY: crude spectral centroids, windows from the recogniser's alignment, no calibration on real speech
  yet).** Same sentences, same noise seed, the modifier of the held-out zˤ switched from 0 to 1 (150 paired tokens
  per seed, four seeds): the spectral centre of the CONSONANT's own window falls by 427, 773, 503 and 954 Hz
  (every 95 % interval excludes zero) and that of the 80 ms that follow (0.5-3 kHz band) by 158, 198, 187 and
  206 Hz. The models' own TRAINED emphatic pair moves the same way (ðˤ against ð: about −550 to −750 Hz on the
  consonant, −200 to −310 Hz after it). So the modifier acts on the consonant itself as well as on the following
  vowel, in the direction of a trained emphatic, on a host it was never trained with — the first evidence of
  CAUSAL, feature-specific control that does not pass through the phone recogniser or the probe. The seed with
  the largest shift (`PXZS4`) is the one that loses the base first above strength 1, as the norm geometry of
  13.1.2 predicts. Owed before this is more than exploratory: the validity gate of 13.3 (the same measures on
  real zˤ against z, raw and through the codec), specificity (voicing and frication of the base unchanged), the
  intermediate strengths (is the shift graded?), and a second host.
- **Dose-response of the modifier on the held-out host — stage 1's "graded or snapping" question answered for ONE
  feature from EXISTING audio (`reviews/20261213_research/dose.py`; strengths 0, 0.5, 0.75, 1, 1.25, 1.5; 150 paired
  tokens × four seeds; EXPLORATORY for the same reasons as above).**
  | read-out (change against strength 0, range over the four seeds) | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 |
  |---|---|---|---|---|---|
  | following vowel, spectral centre 0.5-3 kHz (TARGET cue) | −56…−111 Hz | −112…−169 | −158…−206 | −175…−254 | −184…−266 |
  | consonant, spectral centre 1-10 kHz (TARGET cue) | −49…−121 Hz | −166…−327 | −427…−954 | −1,223…−3,077 | −2,558…−3,671 |
  | consonant, energy share above 4 kHz (BASE: sibilance; 0.36-0.41 at 0) | −0.01…−0.02 | −0.05…−0.06 | −0.10…−0.18 | −0.23…−0.34 | −0.33…−0.38 |
  | consonant, energy share below 400 Hz (BASE: voicing; 0.50-0.55 at 0) | no change | no change | no change (one seed +0.07) | no consistent change | no consistent change |
  | tokens decoded as z (of 150) | 130-138 | 120-135 | 110-117 | 24-96 | 4-36 |
  Reading: (1) the vowel-side cue is GRADED and saturates at the trained strength — a smooth causal dose-response;
  (2) the consonant-side cue is graded up to 1 and then falls off a CLIFF between 1 and 1.25, where sibilance
  collapses and the tokens are decoded as ð (the trained emphatic neighbour: 18-24 of 150 in three seeds at
  1.25-1.5), as vowels, or are deleted: above the trained norm the input leaves the sibilant's region for the
  emphatic cluster and beyond, as the geometry of 13.1.2 predicts; (3) voicing does not move at any strength:
  the intervention is SPECIFIC with respect to voicing; (4) sibilance is NOT fully preserved even at 1 (a loss of
  a quarter to a half of the high-frequency share) — whether a real zˤ shows the same loss against z is the
  first thing the real-speech calibration must say: if it does, this is the feature; if not, it is the beginning
  of the base's erosion. In the terms of 13.5's rules: graded and specific within the trained range for a
  spreading modifier, with an encoder-norm cliff beyond it — the pattern of rule 3 (norm-balanced encoder first)
  for THIS feature; nothing yet for a feature realised inside a fast segment (stop voicing, place), which is
  what stage 1 step 5 must still generate.
- **The calibration on real speech that the row above asked for (`reviews/20261213_research/realcal.py`; the panel's own
  REAL recordings, 150 zˤ and 24 plain-z tokens from different sentences, fixed 100 ms window on the consonant and
  the 80 ms after it; EXPLORATORY: between-sentence comparison, one panel, no codec round trip yet).** In real
  speech the emphatic differs from the plain sibilant mainly AFTER the consonant: following-vowel centre 874
  against 1,117 Hz (−243 Hz, −0.60 standard deviations); on the consonant itself the difference is small (centre
  −178 Hz, −0.17 sd; share above 4 kHz 0.354 against 0.401; voicing unchanged). Generated tokens at the trained
  strength: following-vowel centre 897 Hz (`PXZS1`) and 870 Hz (`PXZS4`) — AT THE REAL EMPHATIC'S VALUE, and the
  model's change from strength 0 to 1 (−158 to −206 Hz) is of the real contrast's size. On the consonant the
  model moves MORE than real speech does (centre −427 to −954 Hz; share above 4 kHz down to 0.336 in `PXZS1`, close
  to real, but 0.223 in `PXZS4`, well below real): the partial loss of sibilance at strength 1 is, in the
  high-gain seeds, the START OF THE BASE'S EROSION, not part of the feature. Conclusions to carry: (i) the valid
  acoustic correlate of this contrast is on the following vowel, and on it the held-out phone is realised like a
  real one, in a graded, causal and voicing-specific way; (ii) the seeds differ in how far the modifier
  overshoots on the consonant, which is the norm imbalance of D2, and the working strength is seed-dependent
  (about 0.75-1); (iii) the block shows composition of a SPREADING feature with an unseen host by two independent
  instruments (recogniser + probe; signal measures) — and still nothing about features realised inside a fast
  segment.

### 13.7 Is the base / modifier imbalance the cause, or a symptom? (13 December, late; measurements on existing weights and exports — EXPLORATORY; the co-investigator's independent account: `reviews/20261213_research/NEON_ROUND3.md`; scripts `entangle.py`, `host.py`)
**Measured.**
1. The ENCODER is the same in the four seeds of block C1 to two decimals (modifier norm 5.28-5.31, base core 3.35-3.43,
   scale 0.776-0.779, gate 0.89 on every host), and the modifier's norm is that of its RANDOM INITIALISATION: the
   encoder hardly learned; "emphatic" is a random direction of large norm, nearly orthogonal to every base
   feature direction tested (|cosine| ≤ 0.15) and identical in effect on every host (cosine 0.97-1.00).
2. With that identical input the ACOUSTICS differ by seed by a factor of two to four (13.6).
3. The cliff above the trained strength is HOST-SPECIFIC: at strengths 1 → 1.25 → 1.5 the held-out zˤ is decoded as
   its base in 110-117 → 24-96 → 4-36 of 150, while the TRAINED emphatic ðˤ, scaled in the same sentences with the
   same norm share, keeps its base in 14-20 → 15-21 → 12-19 of 27, flat, in all four seeds (plain z, s and ð are
   unaffected, as they should be).
4. The same, WITHOUT the recogniser (signal measures on the trained host ðˤ, 27 paired tokens per seed,
   `dose_host.py`): its consonant centre falls smoothly and SATURATES — about −330 to −550 Hz at 0.5, −720 to
   −1,080 at 1, −880 to −1,060 at 1.25, −870 to −1,270 at 1.5 — with no cliff, where the held-out zˤ goes from
   −427…−954 at 1 to −1,223…−3,077 at 1.25. And the size of the emphatic's effect on the TRAINED host's consonant
   (about −700 to −1,000 Hz) is what the high-gain seeds apply to the sibilant, although a REAL emphatic sibilant
   moves by only −178 Hz: the backbone transfers the consonant-side effect it learned on non-sibilants.
**Conclusion (both investigators, independently).** The imbalance is an AMPLIFIER, not the cause. A pure effect of
input geometry would erode the trained host as well, and could not differ between seeds that receive the same
vector. The cause is an IDENTIFIABILITY failure in the backbone under a confounded training design with an
objective that does not ask for invariance: "emphatic" was only ever seen on NON-sibilant hosts (ðˤ 960 tokens,
tˤ 220, rˤ 286), so "emphatic lowers the vowel and leaves the base alone" and "emphatic pulls towards the trained
emphatic templates and removes sibilance" fit the training data equally well; each seed lands somewhere between
them. Voicing survives because every trained emphatic host and every vowel is voiced; the vowel cue is smooth
because it is unconfounded across the three hosts. The fixed-norm format then adds a zero-sum budget that
dilutes the base and moves the held-out phone towards the boundary. This is the general problem of UPB in one
example: a feature is learned as a causal, host-independent effect only if the design and the objective make
the confounded solution worse than the factorised one.
**The zero-training test that separates the two factors (generation only; pre-registration and review; minutes
of GPU; rule FROZEN here).** On the four checkpoints, same sentences and noise seeds, replace the held-out
segment's encoder OUTPUT by vectors of the SAME norm at the SAME angle from the plain base as the emphatic at
each strength, but turned (a) towards the emphatic direction, (b) towards its negation, (c) towards five random
directions orthogonal to the base, to the emphatic direction and to the base-feature subspace. Sibilance lost
along (c) is pure dilution; the extra loss along (a) is the backbone's reading of the emphatic direction.
Entanglement fraction at strength 1.25 = extra loss / total loss: ≥ 0.70 with ð decodes almost only on (a) and a
seed variance at least three times larger on (a) than on (c) → BACKBONE ENTANGLEMENT is primary: objective and
design first; ≤ 0.30 → INPUT GEOMETRY is primary: the encoder's format first; between → both.
**Alternatives beyond rebalancing norms (each with its trap, from the co-investigator; ids continue 13.3).**
| id | what changes | the way it could fool us |
|---|---|---|
| I2′ separate, separately normalised channels or tokens per feature group | the interface: no zero-sum norm budget | the base survives only because the feature is under-realised: read sibilance AT MATCHED vowel marking, never at raw strength |
| I1b decomposed velocity guidance | sampling: the emphatic's effect is taken as a velocity difference on TRAINED hosts and added to the plain base's velocity | the differences vanish off their own trajectories: a plain z with a marked vowel passes the two measures with no consonant-side emphasis |
| **I9 effect-consistency objective + balanced hosts** | the objective: the change a feature causes in the backbone's velocity must agree across its hosts and stay out of the subspace that distinguishes hosts; hosts sampled in balance | enforced too early in the network and re-entangled later; or it flattens real host-specific cues |
| I10 multiplicative, zero-initialised modifiers | the encoder: a feature acts as a gated rotation / scaling of the base, not as an added vector | an under-trained modifier looks safe; again compare at matched marking |
| I6′ leave-one-HOST-out episodes with balancing | training: the feature must work on a host absent from the update | all three trained hosts share "non-sibilant": the shared confound survives — needs plain sibilants in the consistency term |
**The first training experiment the evidence points to (a PROPOSAL to the owner; nothing is queued; about 1.5-2
GPU-hours: three seeds of the 2,000-step block-C1 recipe)**: encoder and initialisation unchanged; emphatic hosts
sampled in balance; the effect-consistency term (I9) at the late layers, including plain sibilants as unlabeled
hosts; control = the four existing seeds. SUCCESS, read at the strength where the vowel cue reaches the real
emphatic's value (870-900 Hz): sibilance share at least 0.33 (real: 0.354), at least 85 % decoded as z up to
strength 1.25, the spread between seeds reduced, the trained hosts unchanged. REFUTED if the base still erodes at
matched marking, or if the entanglement fraction of the geodesic test had been below 0.30. It is run only after
the geodesic test, and its instruments first pass the real-speech and codec validity gate. What it would mean
for the mission if it works: host-invariant feature effects can be TRAINED FOR with a small term and a balanced
design — the mechanism every later anchor would carry, for every feature, from the first step.

### 13.8 From the emphatic case to a general criterion: PAIR COVERAGE of the training design (text only; `reviews/20261213_research/pairs.py`; the audit is VERIFIED as a count, its use as a predictor is a HYPOTHESIS)
The emphatic eroded sibilance because the design never showed "emphatic" and "sibilant" TOGETHER. Generalised: an
unseen phone can be expected to compose only if every PAIR of its feature values has been seen together on other
hosts (preferably on two or more); a pair never seen together is a confound the backbone is free to resolve
either way, and the prediction is specific — one member of that pair is lost or eroded, seed-dependently. This
is the "strength-two covering" criterion of experimental design applied to phone inventories, and it replaces
both symbol coverage and the single leverage number as the first criterion for choosing languages (12.1 a) and
for choosing held-out phones.
**The anchor's design** (seven languages, 125 types): 216 pairs of feature values seen together, 48 of them on a
single host only.
**Predictions for ZS1, registered before it is scored** (they refine P-design / P-snap of 13.1):
| unseen type | pairs never seen together | prediction |
|---|---|---|
| ɯ, ɑ, ɜ, ʊ̃, ɑ̃ | none | COMPOSE — if these fail, the failure is not a pair confound (then: snapping, D1) |
| y, ø | front + rounded | rounding or frontness lost (towards i / e or u / o) |
| ɨ, ɵ, ɐ̃ | central + close; central + rounded; central + nasalised | the central quality or the other member lost |
| β | fricative + bilabial | towards v or b |
| ç, ɕ | fricative + palatal (ɕ also palatal + sibilant) | towards ʃ or c |
| kʼ, tʼ | ejective + stop | ejection lost or the stop distorted |
| ɫ, palatalised, labialised, implosive | a feature VALUE never trained | no claim (extrapolation, not composition) |
Reading rule: per type, exact / nearest-neighbour / other, with the signal measure of the feature predicted to be
lost where one exists; the criterion is SUPPORTED if the types without uncovered pairs are realised exactly at
least 0.25 more often than those with one (obstruents and vowels compared separately, at matched distance to the
nearest trained neighbour), REFUTED if there is no difference.
**As a selection criterion** (24-language pool, share of the other languages' pair occurrences that the selection
never shows together): the present seven 1.35 % (worst language 6.0 %); a greedy seven (en, pl, kab, ru, yo, xh,
sn) 0.20 % (worst 0.7 %); ten languages 0.06 %. Small shares — uncovered pairs are rare by token — but they are
exactly the cases on which composition is claimed or lost. The selection problem of 12.1 is therefore posed as:
the smallest set of languages whose inventories show every attested pair of feature values together on at least
two hosts and in at least two languages, at the lowest data cost — and a held-out phone for a composition test
is VALID only if all its pairs are covered by the rest (zˤ in block C1 was not: emphatic + sibilant).

### 13.9 Final validation round (`reviews/20261213_research/NEON_ROUND4.md`) — ACCEPTED; where 13.7 / 13.8 differ, THIS holds
**13.7's inference, restated at its true strength.** ESTABLISHED by the data: the backbone, not the input, decides
(identical encoder vectors, acoustics differing two- to fourfold between seeds). NOT established: that the cause
is the specific confound "emphatic = non-sibilant". An alternative the data do not exclude: ðˤ supplies 65 % of
the emphatic tokens, so the pure emphatic direction's default realisation IS ðˤ — raising the strength pushes
every host towards it; z crosses a boundary and collapses, ð "collapses into itself", and nothing about
sibilance need have been learned ("prior-mode collapse", helped by dilution). The checks it asked for, as far as
existing audio allows: the trained host's acoustics ARE smooth and saturating (13.7, point 4 — done); the other
trained hosts: only tˤ is in the panel, 8 tokens per seed, decoded as t in 5-8 of 8 at strength 0 and 4-5 of 8 at
1.5 in every seed — a mild erosion on far too few tokens: INCONCLUSIVE, and it leaves the alternative open.
Both accounts put the failure in what the backbone learned from an unbalanced, confounded set of hosts; they
differ in the remedy's emphasis (balance of hosts against an invariance term), which is exactly what the control
arm below separates.
**The geodesic test — amendments, binding before it is run (they replace the rule frozen in 13.7).** (A1) the
intervention is made at the per-phone encoder output BEFORE the context blocks, with a fourth arm (d): five to
eight directions INSIDE the trained feature subspace (orthogonal to the base's sibilance and voicing axes and to
the emphatic direction), same norm and angle — random directions outside the subspace perturb the backbone less
and would inflate the entanglement fraction; the perturbation's norm and angle AFTER the context blocks are
logged for every arm; a small arm injects after the context blocks with the neighbours held at strength 0.
(A2) the negated direction enters the rule: entanglement requires the loss along the emphatic direction to be
at least twice that along its negation at strengths 1 and 1.25, no collapse to ð on the negation, and the vowel
cue moving oppositely or not at all there; a symmetric collapse means out-of-distribution failure, not
directional entanglement. (A3) the fraction is computed at strength 1 AND 1.25, against both (c) and (d), only
where the loss along the emphatic direction is at least 0.08 of energy share; per seed and averaged. (A4) eight
to ten directions in (c); variance between seeds per direction first; the variance ratio is a diagnostic, not a
gate. (A5) acoustic windows come from the strength-0 alignment of the same utterance and noise seed, never from
each arm's own alignment; "ð almost only on the emphatic direction" becomes: at least three times the highest
rate of the other arms and at least 10 % in three of four seeds. (A6) the same arms on the trained hosts tˤ
(about 50 tokens: a panel must be built) and ðˤ, as the calibration of what dilution alone does to a trained
host. Also from this round, minutes of GPU: feed the pure emphatic direction with no base — is its default
realisation ðˤ? — and put ðˤ in zˤ's carrier sentences (context rescue).
**13.8, corrected.** Pair coverage is a NECESSARY condition against pairwise confounds, not a sufficient one:
three-way confounds survive it (ɯ: every pair is covered, yet every trained close vowel is either front and
unrounded or back and rounded); a pair on one host, or on hosts as unbalanced as 960 : 220 : 286, is still
confounded — require an EFFECTIVE number of hosts of at least two and a token floor per host; two hosts and two
languages are separate requirements; pairs ACROSS neighbouring segments (the feature and its context) are
missing and matter for phonotactics; and which member is lost is not symmetric (the rarer, the shorter, the
higher-frequency cue goes first). Phonetic corrections to the registered predictions: ɯ leaves the "should
compose" row (a three-way probe of its own); ʊ̃ and ɜ carry caveats (nasality shifts height; ə's short, unstressed
habit); y and ø may centralise rather than lose one feature — read F2 and F3; "central" is a point on a
continuum and may be interpolated; β is excluded from recogniser scoring (a correct β is heard as v or w); ɕ's
neighbours are ʃ and s, ç's are x, h, ʃ — not the stop c; for ejectives check what the anchor's ejective hosts
are (if affricates, the predicted error is affrication) and score with burst and lag measures. **The 0.25 rule
is WITHDRAWN as a falsifier**: all "covered" types are vowels, five against five types is one phone's noise, and
exact-match rates of rare symbols measure the recogniser. ZS1's per-type outcomes are read descriptively against
these predictions with calibrated instruments; the criterion itself is tested where it can be: by the choice of
held-out phones in stage 2 (matched pairs of obstruents, one with all pairs and triples covered, one without).
**The first training proposal, in its final form (to the OWNER; nothing queued).** Loss, batches, masks, stop-
gradients, weights and schedule: the review's section 4, precise enough to implement (three forward passes on a
quarter of the batch — plain, emphatic toggled on one phone, another plain host swapped in; agreement of the
post-consonant velocity shift with a running mean over balanced trained hosts; the shift on the consonant kept
out of the direction that separates hosts and within the trained hosts' size; plain sibilants included as
unlabeled hosts; ramped in after 250 steps; about +33 % time per step). **Arms**: `I9` (balanced hosts + the
term), and the control that makes it interpretable, `I9-bal` (balanced hosts only) — three seeds each, the four
existing seeds as the unbalanced reference; about 2.0-2.7 GPU-hours for `I9` and 1.5 for `I9-bal`. REFUTED if the
amended geodesic test gives a fraction of 0.30 or less; or `I9` does not beat `I9-bal` at matched vowel marking
(870-900 Hz); or it keeps sibilance only by under-marking; or it harms the trained emphatics. If `I9-bal` alone
repairs the held-out phone, the lesson is BALANCE OF HOSTS IN THE DESIGN — a data principle for the selection of
12.1 / 13.8, cheaper than any objective.

### 13.10 A first signal-measure look at the codec and fast contrasts (`reviews/20261213_research/codec_fast.py`; REAL Kabyle tokens, raw against the round-tripped audio left by measure M1; EXPLORATORY: crude 80 ms measures, weak for stops even on raw speech)
How well one signal measure separates two sounds (area under the curve; raw → after the codec): k against q,
spectral centre 0.69 → 0.72; t against k, 0.60 → 0.58; s against z, low-frequency share 0.84 → 0.86; s against ð,
high-frequency share 0.95 → 0.96; z against ð 0.90 → 0.90; χ against ʁ 0.90 → 0.90; ħ against ʕ 0.88 → 0.87; zˤ
against z 0.62 → 0.65; t against tˤ 0.62 → 0.61. **No contrast loses separability through the codec by these
measures.** The collapse of the ordinary recogniser on round-tripped q (0.86 → 0.30, measure M1) is therefore a
fragility of that recogniser on codec audio, not evidence that the codec destroys the contrast; M1's
provisional "ceiling for q" (probe, −13 %) is not supported by the signal. What this does NOT show: that stops
are well preserved — the measures barely separate stops on RAW speech (0.60-0.69), so they cannot see a loss;
burst-level measures (release spectrum in 10-20 ms windows, voice-onset lag) are owed before the codec question
of 13.5's rule 1 is closed either way.

### 13.11 Are fast contrasts REALISED at all in generated speech? (`reviews/20261213_research/gen_fast.py`; trained phones in the Kabyle panel, four block-C1 seeds against the panel's real recordings; same crude measures: EXPLORATORY)
Separation of two sounds by one signal measure (area under the curve; 0.5 = none; real speech | generated, four
seeds): voicing, s against z: 0.88 | 0.93-0.95; sibilance, s against ð: 0.94 | 0.97-0.98, z against ð: 0.87 |
0.83-0.91; manner, t against s: 0.83 | 0.89-0.96; voicing, χ against ʁ: 0.83 | 0.87-0.94; place, k against q:
0.67 | 0.72-0.79; place, t against k: 0.67 | 0.51-0.62 (the one weaker case). For TRAINED phones the model
realises voicing, manner, sibilance and the velar / uvular place at least as distinctly as the real recordings
do, with the same sign. Two consequences: (1) the ability to PRODUCE fast contrasts in this latent space is
there — what is untested is their COMPOSITION on unseen phones and their control by single-feature
interventions (stage 1 step 5), not their realisability; (2) k and q are acoustically distinct in generated
speech by this measure, which sits badly with "q is acquired at under half the real rate" as judged by the
recogniser and the probe (120 of 434): that verdict may partly be the recogniser's fragility on generated
audio (13.10) — q's acquisition is to be re-read with burst-level signal measures before anything is concluded
from it.

### 13.12 Which phones of the present seven languages could be VALID held-out cells? (`reviews/20261213_research/holdout.py`; text only; a count, VERIFIED as such)
Criterion run: every pair and every triple of the phone's feature values carried by OTHER trained phones with an
effective number of hosts of at least two (token-weighted) in at least two languages. Result: 20 of 113 types
qualify and ALL are vowels, each present in 41-100 % of some language's rows; NO consonant qualifies. Two
readings, both needed:
- **The triple condition is ill-posed for a phone with exactly three core values** (voiced + stop + velar IS ɡ): its
  full combination can only be hosted by a modified variant. For such phones the condition is "every PAIR", and
  the held-out test is precisely whether the triple composes. With pairs only and a raw count of hosts: ɡ (worst
  pair on 6 hosts), b (7), d (5), z (3), s (3) qualify — but their EFFECTIVE host numbers are 1.0-1.8: each
  pair is carried overwhelmingly by one frequent phone (velar + stop by k; voiced + fricative by v or z …).
- **So the present design is unbalanced for every consonant feature pair**: the anchor has seen each consonant
  combination mostly through one dominant host — the situation that produced the emphatic result (13.7), now
  shown to be the rule, not the exception. This is the concrete content of "few languages chosen for phonetic
  representativeness": the selection must deliver, for each pair of consonant feature values, at least two
  hosts of comparable weight in two languages (12.1 / 13.8-13.9), and until then any consonant composition test
  needs HOST-BALANCED SAMPLING in training (the `I9-bal` arm generalised) or it measures the dominant host.
- Practical consequences for stage 2: a consonant hold-out among ɡ, b, d (stops: the fast-segment case of 13.0
  point 4) with balanced sampling of the remaining hosts of each of its pairs; the phone is too frequent to drop
  rows (it occurs in most utterances) — its frames are MASKED from the loss instead, which needs the alignment
  that M7 and the instruments also need; the vowel candidates (nasal ã; the Yoruba tone-marked vowels, which
  hold out a vowel × tone cell) are the cheap first cases because their pairs are genuinely balanced.
- **Unseen phones the anchor could compose WITHOUT training (`reviews/20261213_research/cells.py`; text only; a count, VERIFIED as
  such).** Of the base phones absent from training whose every feature value is trained (36), only FIVE have every
  pair of their values on at least two other trained phones — ɑ, ɒ, ɤ, ɯ, ɜ, all vowels (and ɯ, ɤ carry the
  three-way confound of 13.9); four have a pair on one host only (ʐ, ɰ, ɘ, ɝ); the other 27, among them EVERY
  remaining unseen consonant (ɸ, β, ç, ʝ, ɕ, ʑ, ɦ, ʔ, ɱ …) and the front rounded vowels, have a pair never seen
  together. **So no valid zero-shot composition cell exists for a consonant in the present seven languages**: on
  G1 as it is, composition of a fast-segment feature cannot be tested by asking for an unseen phone. What CAN be
  done without training is a test of CONTROL — the cross-host transplant of stop voicing proposed in the final
  cold start (`STATE.md`): since every trained stop's voiced or voiceless partner is itself trained, moving p
  towards b is a path between two TRAINED phones, and the question it answers is whether the backbone's response
  along one feature is graded, specific and the same whichever pair the direction was taken from — control, not
  composition. Composition of a consonant cell needs either a hold-out with retraining (ɡ, b or d, with balanced
  hosts and masked frames; the owner's GO) or a language set chosen so that such cells exist (12.1, 13.8-13.9).

### 13.13 First reading of the finished blocks by the scientific reviewer (13 December, night; from the readout tables and encoder weights; the main agent reads the same blocks independently — `reviews/20261213_handover/WORK_ORDER_READOUTS.md`; rules of each block still to be applied formally by it)
**C1-F — the FLAT parent does NOT compose the held-out emphatic; the hybrid does, on two parents.** Marked /
marked-and-z of 150 (exploratory decode, raw weights, 2,000 steps): flat `PFZS1-4`: 17 / 15, 27 / 21, 36 / 27,
50 / 45 (the untrained hybrid parent: 38 / 31); hybrid parent 1 `PXZS1-4`: 96-119 / 70-86; hybrid parent 2
`PYZS1-2`: 94 / 62, 105 / 85; real speech 139 / 121. Ten seeds, two architectures, two hybrid parents: the
difference is not seed noise. **My prediction of 13.1 ("the encoders are near-identical additive maps, so the flat
will compose too") is REFUTED.**
**Why — measured on the encoders of these arms (`flatmod.py`).** After the same training the FLAT encoder moves a
phone very little when the emphatic feature is added (cosine emphatic-to-plain 0.92-0.96 on every host, trained or
not; effect norm 0.2-0.3) and less consistently across hosts (cosine between the effect on ð and on t 0.81); the
HYBRID moves it a lot (cosine 0.70-0.76) and identically on every host (0.97-0.99). The flat DOES put the feature
on the unseen z (0.947, like its trained hosts) — the backbone ignores it there and honours it only where it was
trained. So: (1) a small input difference is enough for the backbone to produce a TRAINED emphatic (it knows that
cell) and not enough to move an UNSEEN host out of its plain neighbour's region — the template / nearest-cell
behaviour of D1, now observed; (2) what makes the hybrid transfer is that its modifier is a LARGE, host-invariant
displacement — and its size is that of a random initialisation (13.7), not something learned.
**The same on AUDIO, without recogniser or probe (`flat_audio.py`; following-vowel spectral centre, real zˤ 874 Hz,
real z 1,117 Hz; consonant energy share above 4 kHz; EXPLORATORY, between-sentence).** FLAT arms: on TRAINED hosts
the emphatic is fully realised — ðˤ 856-892 Hz against ð 1,151-1,179; tˤ 797-866 against t 1,316-1,492 — but the
held-out zˤ stays at 932-979 Hz (the same models' plain z: 962-1,133) with its sibilance untouched (0.36-0.42).
HYBRID arms: held-out zˤ at 870-897 Hz, the real value, with sibilance at 0.22-0.34. The two architectures sit at
the two ends of ONE trade-off on the unseen host: feature not realised and base intact, or feature realised and
base partly eroded; on trained hosts both realise it.
**Consequence: the modifier's size is not only an amplifier of the failure (13.7) — it is what ENABLES the
transfer.** One quantity, the salience of a feature in the input, buys generalisation to an unseen host and, in a
single fixed-norm vector, pays for it with the base's share (the cliff). 13.7's conclusion is refined, not
reversed: the backbone decides, and it follows a feature onto a new host only when the input makes that feature
impossible to ignore.
**R1 — CORRECTED by the main agent's independent, PAIRED reading (13.16): the paragraph below compared unpaired pooled means and overstated the effect; read it as superseded.** **R1 — the whole replay pool (EXPLORATORY, 24 Swahili generations per arm).** Swahili phone error: anchor 0.211; the
capped-replay chain 0.220 and 0.252 (two seeds, 4,000 steps); whole pool `RM1` 0.213, `RM2` 0.214 — at the
anchor's level in both seeds, with acquisition unchanged (zˤ marked-and-z 119 and 112 of 150; q 120 and 119 of
434). The Swahili loss shrinks to nothing when the replay pool is not capped. To verify before it is stated as a
result: the paired reading by the block's rule, and why the loss quoted earlier (+0.08) is larger than the
difference between these unpaired means (which seed and which measure it used). q does not move at all (120 in
every arm of every recipe): with 13.10-13.11 this points at the INSTRUMENT, not the model.
**What this does to the priorities.**
1. FIRST, generation only (with the geodesic test): a DOSE test in the flat arms — give the unseen z the flat
   encoder's own emphatic effect multiplied by 1, 2, 3, 4 (same norm bookkeeping as the geodesic test). If marking
   rises with the dose, the flat architecture "fails" only by under-dosing and the mechanism is salience; if it
   does not, host-invariance of the direction (0.81 against 0.98) matters as well.
2. The first TRAINING proposal changes: **a separately normalised channel or token for each feature group (I2′)
   moves ahead of or beside `I9`** — it is the one idea that gives a feature full salience WITHOUT taking the
   base's share, which is exactly the trade-off the data now show. `I9` / `I9-bal` remain proposals for the
   backbone side (balance of hosts; invariance of the effect); the comparable control for all of them is the
   present hybrid at the same recipe. Which goes first is to be settled after the dose and geodesic tests and
   with the co-investigator's view — the owner's GO is required for any of them.
3. The mission-level lesson: composition onto an unseen host appeared where the architecture FORCED a feature to
   be a large, host-independent displacement, and did not appear where the network was free to learn its size.
   "Shared, controllable, compositional" may need to be built into the interface, not hoped for from training.

### 13.14 Should the INTERFACE make composition structurally possible? (owner's direction, 13 December, night; three notions kept apart; the next training is fixed only after the independent readings of C1-F, R1 and ZS1 are compared)
**Three different things that the C1 / C1-F evidence could mean, and what tells them apart.**
| notion | what it says | evidence so far | what would show it |
|---|---|---|---|
| **Salience** | the backbone follows a feature onto an unseen host only if the input change is large | flat: small change, no transfer; hybrid: large change, transfer — but the two also differ in host-consistency | the dose sweep in the flat arms: transfer appears as the flat's OWN effect is enlarged |
| **Identifiability** | the data must show the feature varying independently of the others (balanced hosts, pairs covered), or its effect is not defined on a new host | emphatic seen only on non-sibilants, 65 % on one host; the cliff strikes the held-out host only | balanced hosts alone (`I9-bal`) change the held-out host's outcome at matched marking |
| **Learned factorisation** | the backbone represents the feature as a separate factor it applies to any base | NOT shown by anything yet: transfer with erosion is compatible with "displaced towards the trained emphatics" | feature realised at the real value WITH the base intact, on a held-out host, and a second feature edited independently on the same segment |
Salience can be supplied by the interface; identifiability by the data design; factorisation is the property the
mission asks for and must be demonstrated, not inferred from the first two.
**The flat dose sweep reads BOTH axes, jointly (binding for its pre-registration).** For every dose: the feature
(following-vowel spectral centre against the real emphatic's 870-900 Hz; consonant-side shift against real) AND
the base (energy share above 4 kHz against real zˤ's 0.354; voicing share; decoded base), on the strength-0
alignment. The result is a CURVE of base preservation against feature realisation, compared with the hybrid's
curve from 13.6. Outcomes: (i) the flat reaches the real feature value with the base intact where the hybrid
erodes → salience without a fixed-norm competitor composes: the interface, not the objective, is the lever;
(ii) the flat traces the SAME trade-off curve as the hybrid → more marking only buys the same erosion: salience
is not enough, identifiability or the backbone's objective is the limit (`I9-bal` / `I9` first); (iii) no
transfer at any dose → host-consistency of the direction matters as well. "More marking" alone is not success.
**Interface designs to compare (each guarantees something by construction and leaves something to learn).**
| design | guaranteed by construction | still to be learned | cost / risk |
|---|---|---|---|
| A. per-group normalisation inside one vector (each feature group has its own fixed share of the norm) | no group can dilute another; salience of every group is set | that the backbone reads the groups as factors | minimal change; groups still superposed in one vector |
| B. independent channels: one token per feature group at the same position (I2 / I2′) | no competition at all; an unseen phone is a set of tokens each seen before | binding the tokens of one segment; alignment with a longer prefix | 4× prefix length; departs from the foundation's one-token habit |
| C. conditioning inside the backbone: feature-indexed, low-rank additions at intermediate layers (I8) or FiLM-like gating by feature group | the feature enters where realisation is computed, the same way on every host | that later layers keep it factorised | new parameters in every layer; harder to analyse |
| D. present hybrid (additive vector + large modifier, one fixed norm) | host-invariant direction | everything else; pays with the base | the reference |
A fair comparison holds the data, steps and seeds fixed, uses a held-out cell whose pairs are covered by BALANCED
hosts (13.12), and reads the joint curve above plus a two-feature edit. Proposal to prepare, NOT to run: D
against A against B on the 2,000-step block-C1 recipe (three seeds each, about 25 minutes per run: under 4
GPU-hours), with `I9-bal`'s balanced sampling as a second factor if the budget allows — to be fixed after the
readings are compared and reviewed, and put to the owner.

### 13.15 The co-investigator on C1-F, and where the two of us end (`reviews/20261213_research/NEON_ROUND5.md`; its separators run on existing weights: `manifold.py`)
**"Salience" alone was too simple.** Flat and hybrid differ in three things at once: the SIZE of the emphatic
displacement, its consistency across hosts, and WHERE it lies relative to the plain phones. Measured on the
block's encoders (four flat seeds, two hybrid):
| | flat | hybrid |
|---|---|---|
| size of the effect on z, relative to the distance from z to its nearest plain phone (s) | 0.45-0.53 | 1.34-1.39 |
| share of the effect lying INSIDE the subspace spanned by the plain phones | 0.66-0.87 | 0.34-0.37 |
| alignment of the effect on the unseen z with the effects on trained hosts (cosine with ð's; share inside their span) | 0.92-0.94; 0.90-0.93 | 0.99; 0.99 |
So the flat's effect on the unseen host points the right way (the "rotated away from the trained hosts" account is
NOT supported), but it is SMALL — half the distance to the neighbouring phone — and lies mostly INSIDE the plain
phones' own subspace, where a detector of it interferes with plain phones and the cheapest solution for the
backbone is a host-gated one. The hybrid's is larger than the distance to the neighbouring phone and mostly
ORTHOGONAL to the plain phones. Three properties, then, not one: **salience, host-invariant direction,
orthogonality to the base's subspace** — in the hybrid all three come from an untrained random vector. (Four
flat seeds do not order by any single one of them: 15, 21, 27, 45 marked-and-z against displacements 0.947,
0.917, 0.916, 0.925 — too few to separate.)
**The dose sweep, final specification** (the review's section 2, binding with 13.14's joint read-out): on the sphere,
by geodesic steps at multiples of the flat's own angle up to the hybrid's angle and beyond (never to the point
where the base vanishes); three arms — the flat's OWN direction on z, the mean direction of the trained hosts, a
random direction outside all of them; the same sweep on the trained hosts ð and t; read-outs per seed, paired
against dose 0; the six-row outcome table of that section decides what was shown.
**Ranking of the first training experiment — both investigators now agree: the INTERFACE first.**
1. **Separately normalised feature-group channels inside the one vector** (not extra tokens: same dimension and
   sequence length; each group — manner, place, laryngeal, secondary articulation, prosody — its own fixed share of
   the norm, with an explicit "unmarked" value so the norm never depends on whether a modifier is present). By
   construction: the same displacement for a feature on every host, salience that training cannot shrink, no
   feature taking norm from another, and every unattested combination well-formed. Still to be LEARNED, and to be
   measured: that the backbone applies a feature as a factor on any host (host-gated lookup remains possible) and
   the lawful, non-additive acoustics of each combination.
2. `I9` + `I9-bal` AFTER it and ON it (balanced hosts; effect-consistency) — the backbone-side pressure, cheap once
   the new parent exists; first only if the dose sweep shows that even a large, aligned displacement is ignored
   AND the geodesic test shows the cliff at constant base norm.
3. Held-out-host episodes; 4. decomposed guidance (an inference-time probe); 5. multiplicative modifiers — rejected
   for the interface (host-dependent by construction).
**The proposal as it would be put to the owner (NOT queued; the dose sweep and the geodesic test come first, and
the main agent's independent reading):** stage 1 — one anchor with the new interface under the anchor's recipe
(8,000 steps, 1.5 h) and four seeds of the block-C1 fine-tune with the emphatic sibilants held out and the
uncapped replay pool (25 minutes each); CONTROL — the existing hybrid seeds, re-read with the same signal
measures, plus a matched hybrid parent if the recipe changes in any other way; about 3.5 GPU-hours. PASS, per
seed, recogniser-independent: following-vowel centre at the real emphatic's 870-900 Hz AND consonant energy share
above 4 kHz of at least 0.33 AND voicing unchanged, in at least three of four seeds, with no cliff on the held-out
host up to 1.25 × the trained strength, trained emphatics and the anchor's languages not degraded (Swahili within
0.02). REFUTED: the held-out host still trades the base for the feature along the hybrid's curve — then the
limit is in the backbone and `I9-bal` / `I9` go next on that parent. Stage 2 only after a pass: a second parent
and two seeds.
**Two conditions the owner attached to the interface proposal (13 December, night) — binding on its specification.**
- *Geometric separation must be guaranteed, not assumed.* Normalising each group separately and then ADDING the
  results in one shared subspace gives no separation at all. The groups must occupy DISJOINT coordinate blocks of
  the vector (a direct sum; embedding dimension and sequence length unchanged), and the separation must still
  hold AT THE BACKBONE'S INPUT: in the present encoder a layer normalisation over the whole vector, the language
  modulation, the two context blocks and a dense output projection all follow the feature map, and each of them
  mixes coordinates. So the specification must (a) make everything after the group maps block-wise (per-group
  normalisation last; block-diagonal projection; context mixing along the SEQUENCE only, never across groups) or
  move it before them, and (b) be VERIFIED on weights before any training, by a test that is part of the
  implementation: changing the value of one group leaves every other block of the encoder's output bit-identical,
  for random feature assignments including unattested ones; the displacement subspaces of different groups have
  zero overlap; the norm of every block is the same whether a modifier is present or "unmarked". (c) One layer
  later the backbone's own input projection can still silence a group: its per-group gain is logged during
  training and is part of the read-out.
- *Replication of the fine-tune is not replication of the anchor.* Stage 1 is ONE anchor with four fine-tune
  seeds: it measures the spread of the fine-tune on that anchor only. The two hybrid parents already differ
  (70-86 against 62-85), so a pass on one anchor supports "this interface, on this anchor" and nothing more
  general. The cost is kept low for now and the LIMIT is recorded: no claim about the interface as such before a
  second anchor (stage 2), and the control it is compared with must then also have two anchors.

### 13.16 Two independent readings compared (the main agent's: branch `readouts-20261214`, `reviews/20261214_readouts/`; the reviewer's: 13.13-13.15) — and the recommendation as it stands at the handover
| block | main agent (registered rule, paired) | reviewer (tables, weights, signal measures) | where they stand |
|---|---|---|---|
| C1-F | registered verdict NOT READABLE (one seed's plain-s gate: 35 of 45 against 36); literal exploratory reading FLAT DOES NOT (15 and 21 of 150); "weakens 'the flat composes', not an architecture-level result"; extensions and re-scoring still to read | flat does not transfer in four seeds, hybrid does in six on two parents; flat realises the feature on trained hosts only (audio); three geometric properties separate the encoders | AGREE on the direction. The main agent is right that the registered verdict is NOT READABLE and that two seeds on one parent is not an architecture result; the reviewer's four-plus-six seeds, weights and audio are EXPLORATORY evidence beyond the registered rule. Status: flat does not compose here — exploratory, consistent across ten seeds, registered gate unread |
| R1 | literal verdict FAIL on the Swahili clause: whole against capped pool −0.039 [−0.101, +0.023] and −0.048 [−0.105, +0.009] (paired; the required improvement of 0.025 is not shown); against the anchor the cost REMAINS +0.047 and +0.035; acquisition and the other languages unchanged | "the loss shrinks to nothing" from unpaired pooled means (0.213 / 0.214 against 0.211) | THE MAIN AGENT IS RIGHT AND THE REVIEWER WAS WRONG: the paired reading is the registered one, and by it the whole pool does not demonstrably repair Swahili and a cost against the anchor remains. R1: INCONCLUSIVE on the pool, the Swahili cost stands |
| ZS1 | not yet scored | predictions registered (13.8-13.9, 13.12) | pending; the main agent reads it first, alone |

What the comparison says about the handover: on R1 the main agent applied the registered paired rule and
contradicted the reviewer's quicker reading — correctly. That is the behaviour the project needs from it.
**Recommendation at the handover (nothing is queued; no training without the owner's GO).** (1) The main agent
finishes its readings (C1 extensions, ZS1 with the registered predictions, the calibrated re-score) and writes
its own summary. (2) Generation only, after pre-registration and the scientific reviewer's review: the dose
sweep in the flat arms (13.15, joint read-out of 13.14), the amended geodesic test (13.9), the voicing
transplant (final cold start). (3) Then the training proposal to the owner: the interface with separately
normalised, geometrically separated feature-group channels — stage 1 on one anchor, limit recorded — with
`I9-bal` / `I9` after it on the same parent. If (2) contradicts this order (a large aligned displacement
ignored by the backbone; the cliff at constant base norm), the backbone-side arms go first. (4) R1 leaves the
Swahili cost unexplained: the confusion split by measured realisation, and `C-0`, remain the way to decide —
with the owner's GO for `C-0`.

### 13.17 Two priority leads from the December EOS/activation evidence (2026-12-16; registered so they are not lost)

Recorded in `FINDINGS.md` ("Promising leads") with full limits and falsifiers;
the experiments live in `SUPERVISED_TRACK.md` §26/§27. Summary for planning:
- **Lead A (EOS calibration + stretch).** A bias-equivalent EOS threshold
  shift rescues clean-ending PV500 caps monotonically at zero PER cost, and
  cap items show temporal stretching rather than cursor stall. If the locus
  generalises, cheap stop-decision calibration (inference-side or a small
  training-side term) could unlock operating points that caps currently
  block in every arm. Deciders: S1 seam control + S2 reverse transplant +
  cross-trajectory audit (§26.1); falsified if reverse transplant does not
  transfer polarity or the audit shows purely trajectory-side failure.
- **Lead B (encoder-preserved, downstream-lost modifier geometry).** If
  composition failure is downstream of a healthy encoder representation,
  backbone-side interventions (patching-proven sites, conditioning-path
  training) outrank encoder work for compositional generalisation — with
  consequences for every future donor, not only Kabyle. Deciders:
  same-checkpoint counterfactual patching first (Neon F7), then cross-
  checkpoint patching under seam controls; falsified if patching the Δ at
  backbone sites does not move realisation, or if deep-layer residuals are
  alignment attrition rather than geometry loss.
Priority after the current builder queue: Lead A decidable within §26 Stage A
(≤1.5 GPU-h); Lead B's patching stage follows the measured captures. Neither
lead promotes a checkpoint or a serving change by itself.

### 13.18 Cumulative chain state, replay policy, step-4 gate (2026-12-19; handoff addendum)

Established (FINDINGS.md night-6 + day-2 blocks; SUPERVISED_TRACK §§37–56):
corrected DE-inclusive replay eliminates DE retention loss at step 2
(both seeds; plain replay ≈88% of the joint gain, velocity
distillation the remainder, resolving under compression);
target-end TRIM cures PV caps at step 2 across three seeds (0/2/0)
and mostly holds at step 3 (full pool 3/4, 25% pool 3/2/2 pooled,
joint 3-seed gate PASS on TRIM25P); three-step DE→ES→PT chain is
PER-clean on all lineages with per-seed gate flips at margins
(ES absolute, PV-macro CI-up, caps ±1 item). Caps are Type-A
silent-tail, generation-seed sensitive, margins flat. Replay:
25% prompt-aware pool (629–706 eff. rows) is the working compressed
candidate; 17% fails at step 3; coverage selection does not beat
proportional at equal rows. No checkpoint is promotable under §37
as written; TRIM25P-S23 is the designated step-4 parent (diagnostic).

Next, in order: (1) owner captures CV17-ar CC0 licence text
(commands in reviews/20261219_arprobe §4.2) — the donor guard then
admits the queued-ready diagnostic SEQSTEP4AR-S23 (§56: full trimmed
PV+DE+ES+PT pool, dual-bulk + loop gates, joint caps, ARFS0 first);
(2) M1 owner labelling (pack in ~/Downloads) → boundary thresholds;
(3) PT ũ identity measurement (CPU, spec'd) + causal patching test
for nasal probes (design ready, 0.5–2 GPU-h); (4) step-5 pool
policy only after step-4 readout (per-language floor ≥60–80 rows).
Budget 175.3/380 GPU-h used at handoff. Live state: STATE.md.

### 13.19 Day-3 addendum (2026-12-19, migration session; FINDINGS day-3 block)
Licence closed RECORDED; step-4 diagnostic executed: retention dual-bulk
PASS everywhere, AR PER acquisition PASS, ʕ|ħ probe leg strong, **q|k
generated recall 0.074 (not acquired at 500 steps)**; caps still fail
jointly (seed-29 sensitive). EXP-S11 replication passes absolute cell
with a −8-token paired recall dip. Next, in order: (1) PT nasal causal
patching (§57: capture running, then smoke → sweep, cap 2 GPU-h);
(2) caps mechanism design for seed-29-class draws before any step-5
promotion attempt (eos_repair diagnose-first candidate, unverified);
(3) AR q dose question only inside a designed block (donor-share/steps
for uvular place, cf. Kabyle q history) — not by extending this run;
(4) M1 owner labelling still pending. Budget ≈176.6/380 (guard read
22:29Z). Live state: STATE.md.

### 13.20 §58 factored outcome (2026-12-20, migration session night)
Stage-2 readout complete for both arms (`reviews/20261219_step5read/`):
PT retention FAILs in both (A1 marginal pooled CI-up, A2 both legs),
caps A2 PASS 2/180 vs A1 FAIL 6/180 spread, AR PER PASS both, q|k
partial acquisition in both arms (0.241 = 13/54, cluster ΔCI excludes 0,
AUC 0.66/0.70) with every pass form failing; independent review forced
Q3/valid-only recomputation — all PASS legs confirmed VALID. Next:
(1) Neon §59 design (q exposure-response vs PT-protection factored
again; caps mechanism at s29-class draws still open — EOS repair
validate-failed, no export); (2) Track C alignment v2 (funnel done:
binary patching falsified on this pool; continuous patching remains the
instrument); (3) M1 owner labelling still pending (excluded from the
night's autonomy). Budget 112.0/380 by local guard sums (merged reads
historically higher; per-worker queue-time guard authoritative). Both
queues empty at readout; GPUs idle only behind the §59 design gate.

### 13.21 §59 factored discrimination (2026-12-20, migration night)
B1 (1000-enriched) stalls on q (0.185) and fails PT marginally + caps
6/180; B2 (PT boost ×3) does not rescue PT (substitution-dominated,
boost-invariant) → B3a cancelled, enrichment sweeps halted. Factorial
q cells {500nat .074, 500enr .241, 1000nat .241, 1000enr .185}: no
monotone dose/enrichment effect at n=54, one seed. Stage-1: caps at 8
gen-seeds A1 26/480, A2 18/480 (fresh-seed spikes) — §58 A2 PASS was
variance; EOS diagnose PATHOLOGY parent/A1/A2 (PV late 44–50%). B3b
2000-step natural running as the last q-dose cell. Next window:
B3b readout decides close-vs-continue (Neon Q5 fork); EOS mechanism
track owns caps; M1 owner labelling still pending. (Close-out 04:35Z:
B3b readout complete — PT PASS improved, q 0.370/AUC 0.873 near-miss,
ʕ PASS; §60 not licensed. Next: B3-recipe second-seed replication +
3000-step dose decision, B3b EOS/caps-8seed measurement.)

### 13.22 §60 running + EOS/Q5 CPU diagnostics (2026-12-20, Muse migration window)
Budget reconciled 184.43/380 entry-wall (116.3 night figure was SA-only;
`reviews/20261220_budget/`). §60 chains RUNNING since 21:00Z: R1 replicate
on dgx (B3 recipe seed 11, save-every-500, AR dose curve 500–2000) and B3b
EOS completion on dgx2 (dumps + PV47S53–71 caps, fixed globs) — harvest
per `reviews/20261220_s60/HARVEST.md`, tree in SUPERVISED_TRACK §60.
Neon #15 adopted (mismatched falsifier unblock → shared-prefix/span Track C;
EOS target-end-truth primary; Q5 probe before replay changes). CPU results:
no head-bias shift cures PV late (inherited, item-persistent); late=fast,
early=slow speech (duration prior); PT erosion diffuse vowel drift, doubled
by boost, narrow replay contexts (196 rows/28 speakers). Track C pairing-map
implementation done locally (PROVISIONAL; review+deploy owed). §61 prep
designs in `reviews/20261220_s61prep/`. M1 labelling excluded as instructed.

### 13.23 Mac-only research window: measurer bug, NeuTTS audit, progress roadmap (2026-12-23)

Dossier: `reviews/20261223_mac_research/` (+ Neon #3 in
`reviews/20261223_neon3/`). Critical finding: state-encoding bug in the
sec.69-family measurers invalidates their stated failure reasons and
the Part A trigger evaluation (ledger S69-04; verdicts stand as
no-claims). NeuTTS Mini 1 FSM/event-token mechanism audited (ideas-only;
licence-incompatible). Pocket Duplex cross-project: protocols importable,
no tracker. Consensus next queue on DGX return (ROADMAP.md P0):
D0 deployed-identity check, D1 bug-fixed sweep + enriched real-PT split,
calibrated Part A autopsy + oracle EOS-suppression test, prefix-attention
head scan. HOLD on verifiers/FSM/training arms until diagnostics decide
H-rate vs H-omission vs H-garble for free-run stops.

### 13.24 Contract audit + AVP-FSM review (2026-12-23, Mac window 2)

STIT-UPB contract audit complete (ledger S69-05): F-4 leak fixed;
Part A slicing/None/offset fixed; STIT pin-lineage candidate branch
0bc58f9 (phone_frames fail-closed, 558 tests) awaits explicit pin-bump
decision. Neon #5: greedy AVP prototype abandoned as designed; soft-DP
+ broad-class scorer only after D2/D3 gates (calibrated autopsy +
oracle EOS counterfactuals). Next DGX queue = ROADMAP D0-D5.

### 13.25 Dependency restructure after D2B (2026-12-24; Neon deps review)

PT completeness LOCK_FAILED (lv60 v3 + D2B) blocks only PT-measurer-
dependent claims (Part A autopsy, D3-on-PT). It does not block:
non-PT completeness battery + D3 (own v4 pre-registration), TF
progress probing, distributed EOS interventions, or the Track C
acoustic leg via listening/DSP/SSL measurers. Neon verdict
RESTRUCTURE-DEPENDENCIES / PROCEED-WITH-CHANGES
(`reviews/20261224_followup/neon_deps/`): merge B+D (mechanistic
progress/patching), split B0 (words[] audit) and A0 (scorer/language
admissibility) as 0-GPU-h prerequisites, decouple C.
P0 executed (`reviews/20261224_followup/P0_RECEIPT.md`): 384-head scan
(broadly distributed signal; layer-band route), lv60 census per
language (ES 99.2% cleanest; IT 30.1% needs geminate equiv decision;
EN 84.6%), prefix-drift = calibration drift not ranking loss
(length-stratified tau in v4), EOSDUMP prevalence invalid by design
(forced cap) -> free-running prevalence eval queued, words[]
regeneration blocked on artifact location, Track C blind listening
pack built (owner rating pending). P1 next: DSP nasal calibration +
frozen-SSL probe (C), v4 battery + D3 on the admissible language (A),
TF capture + probes vs clock/VAD baselines + layer-band value-zeroing
(B+D). PT gates unchanged; budget 214.4/380 GPU-h.

### 13.26 ES V4 battery + human D3 oracle (2026-12-24)

ES PER floor (lv60, real pool): 0.122 micro (239 measured) — instrument
competent. ES battery v4 (per-language, length-stratified tau, tiered
gates, Mimi-RT leg): **LOCK_FAILED all bins** — p_complete is blind to
internal omissions (FC 0.90-0.98) and appended content (0.91-0.96) by
construction and weak on DROP_LAST>=160ms (0.24-0.50); recall/control
tiers pass. Automated D3 therefore stays off; R_oracle on ES is being
measured with the owner as blind measurer (fork-eval K-suppression
generation + blind A/B pack vs K40, duplicates included; rating
pending). Next scorer step: tail-residual/internal-fit sensitivity
(STI-side, own pre-registration). Receipt:
`reviews/20261224_followup/ES_V4_RECEIPT.md`. Budget 214.676/380.

### 13.27 Mac-only window: STIT completeness module + B+D prep (2026-12-24)

STIT branch `exp/ctc-completeness` @18cb172 (from pin 8b9631f, UPB pin
unchanged): experimental `stit.ctc_completeness/0` — terminal margin,
internal deletion LLR (pin `deletion_scores`), penalized free-tail +
insertion LLRs; conjunctive verdict, measures separate; 18 synthetic
tests (brute-force/Bk-identity verified free-tail DP), full suite 573
passed. Neon STIT verdict REDIRECT adopted; our occupancy prototype
superseded with documented flaws (`reviews/20261224_mac2/stit2/`).
B+D: preregistration draft (`BD_PREREG.md`, Neon PROBE-FIRST/HOLD-
TRAINING: M0 nulls -> M1 TF probe screen F1-F4 vs Clock/VAD-Clock ->
M2 layer-band patching -> M3 soft-DP feasibility) + `d4_null.py`
tested synthetic. words[] B0: local subset screen clean (9,925 rows,
structural validity; AF/HI pilot subset, not anchor pools) + DGX
recovery checklist (`timing_artifacts/REPORT.md` §6). Duplex audit:
W303/W304 deltas, TRUNC1 blindness confirmed independently, monotone
heads stay falsified (`duplex/REPORT.md`). Oracle fork review:
UNSAFE-TO-USE on blinding (filenames leaked condition) — pack
re-blinded locally same day (audio unchanged, KEY moved out); fork
hard-asserts countdown==1; worker deploy of fixes pending LAN window
(`oracle_review/RECONCILIATION.md`). Next LAN window order: deploy
fixes -> M0 nulls -> ES logp cache + DEV screen (STIT) -> M1 capture
-> owner ratings (A2 + oracle packs) -> D3 human-oracle readout.

### 13.28 Identification vs induction + 12.5 fps accounting (2026-12-24)

Neon IND (`reviews/20261224_mac2/neon_ind/`): four levels — I-a explicit
BASE-fit cursor, I-b causal participation (M2), I-c implicit
information extractable by a head trained on FROZEN h_t (DPI: induces
the readout, not the representation), II backbone adaptation under
temporal supervision. M1-M4 failure falsifies at most I-a/I-b/I-c on
frozen D3A3000; it never falsifies learnability (II), M3, or §66 TF
content-coupling. BASE-only probe failure cannot even falsify I-c
(clock/progress collinearity, Duplex W214b/W247): BD_PREREG now carries
the mandatory M1-DECONFOUNDED split + PRE-0 CPU pretest + never-conclude
list. Conditional induction preregistration drafted
(`INDUCTION_PREREG.md`): (a) frozen 2-channel (progress, on-track) head
first (~0.5-1.5 GPU-h) with zero-splice TEXT_* killer gates, natural
room-tone pauses, SHUFFLED_TARGET negative; (b) minimal adaptation
gated on L*>=12 + H-PARALLEL + R_oracle>=0.50, flow co-training, aux
grad cap 5-10%; (c) short Track S continuation deferred (owner GO).
12.5 fps accounting corrected after Neon caught the nuclei-frame
comparison bug (margin+n_phones instead of frames): rerun gives
nuclei > frames = 0/9925 and 0/192; single-token nucleus CTC
infeasible 1.39%/1.56%; phoneme-CTC infeasible 6.22% overall (617/9925)
but 36-39% in et.cv/nl.fleurs subsets — no infeasibility filtering;
targets are syllable-nucleus-weighted word-intervals (Huber, +-1 frame
tolerance). LAN order now: deploy fixes -> M0+PRE-0 -> words[] anchor
QA -> M1 (with deconfounded split) -> M4 -> variant (a) only if branch
conditions hold. Budget unchanged 214.676/380; zero GPU this window.

### 13.29 LAN night: gallery rebuilt, M1 screen, DEV screen (2026-12-24/25)

Gallery deliverable A done: canonical generator improved (owner sketch
UX, capability sections, Advanced mode); new ZIP
`~/Downloads/UPB_listening_latest.zip` (sha256 661b4a30…) + extracted
folder in Downloads — 42 demos, 9 languages, 78 generated renders from
D3b@3000-R1 (research candidate, EOS limits named on-page), 198
players incl. licensed human references (CC0/CC BY 4.0 per-row) and
voice prompts; browser-verified desktop+mobile. AGENTS.md permanent
canonical-generator rule added. Model matrix + HF readiness in
`reviews/20261224_night/` (no stable release ready; promotion AR line
HALTED on EOS gates; nothing published).

Research deliverable B: budget 214.676 -> 217.396/380 formal COMPLETE.
M0/PRE-0 (scan384 reliable Spearman 0.970, distributed; PRE-0
inconclusive-weak). M1 captures PT+DE+text-side (17 cells PASS,
2.7 GPU-h): I-a falsified (terminal AUC 0.29-0.52 all taps, linear+MLP,
deconfounded too); Rank-0 forensics keep I-c open (direct classifier
TEXT_MISMATCH 0.845 vs length 0.509; variant-(a) m channel terminal
AUC 0.95-0.99 on full mismatch, p channel gates fail). STIT DEV
screen: tail legs strong (0.989/0.926), internal_del near chance incl.
word-span re-screen; only tau_term feasible. words[] anchor join 100%
identity (7 langs), de/es/pt offset-0 consistent, en offset anomaly
recorded. Disk keeper guard restored by intermediate reclaim (finals
kept). Next window order: owner ratings (A2 + ES oracle v2 packs) ->
M4 R_oracle -> M3 soft-DP feasibility -> (a) free-running read-only
test -> Level-II (c) preregistration draft (piecewise warps, text-side
perturbations, natural pauses, 3-arm matched) gated on owner GO.
dgx2 untouched except read-only checkpoint copy + UPB staging sync
(fork/d4_null hash-verified); QUEUE: only HELD TRAINB pending.

### 13.30 Night 2026-12-25/26: ka STOP, variant-(a) free-running, EOS-invariance scan

Budget formal 217.396 -> ~217.53/380 COMPLETE (window spend ~0.13 GPU-h:
FREECAP smokes + FREECAP-PT + PTMISMATCH2; all other work CPU). dgx1 disk
reclaim (regenerable TFPROBE ev/wavs, duplicate ES logp cache
hash-verified, FX3 intermediates; finals/traces kept) 344G -> 361 GiB free
(>350 GiB keeper line, ~11 GiB headroom — watch before large captures).
dgx2 untouched (one read-only qstat; Duplex active, load from their work).

Track A (phonetic expansion): capability atlas + selection delivered
(reviews/20261225_phonetic/). Georgian ejective trait-first screen
preregistered as DRAFT, then CPU-gated to a recorded STOP: census passed
(16,519 ejective tokens, 1,500-row slice receipted) but pinned recognizer
has no ejective tokens (representable FAIL, strict PER 0/100 measurable,
collapse-PER 0.583 > .40 §9.1). Neon High HOLD concurs and adds: aspiration
shortcut (plain series is aspirated [pʰ tʰ kʰ] — SELECTION §1 corrected),
qʼ holdout leak, slice/pass contradiction, FS0 unmatched, speaker-audit
protocol. NO training queued; no gate weakened; H1 untested not falsified.
Open decision: re-rank Amharic (493 verified speakers) vs Georgian for a
recognizer-independent downgraded screen, or repair recognizer first.

Track C: tf_freecap built/deployed (hash bd80e136); FREECAP-PT +
PTMISMATCH captures COMPLETE (100+100). TF-trained (a) heads transfer to
correct free-running generations (terminal p̂ 0.88–0.90); deranged-prefix
mismatch measured null (AUC ~0.50 all arms incl. free-trained Z) — faithful
wrong-plan generation has no internal mismatch (design correction recorded).
Natural premature-proxy stops: terminal p̂ AUC 0.72 (z+L12+L20), medians
0.841 vs 0.885 (no EOS jump-to-1, no realized-fraction fall); m̂ null.
Advisory only. M3 feasibility written: FREE_RUN_GEN ready, REAL_MIMI_RT
capture is the blocking prerequisite (M3_FEASIBILITY.md).

Track B: EOS-invariance proxy scan over 15 existing artifacts (0 GPU-h,
scan_v1.json): matched G1-EMA vs A0-EMA panel indistinguishable across
DE/ES/PT (premature 18 vs 21, late 26 vs 26); RAW→EMA caps 23→3. Permanent
matched battery (PROTOCOL.md) still required per acquisition.

Ledger S72-02 (ka STOP), S72-03 (variant-a free-running), S72-04 (EOS scan).
Next window order: owner ratings (A2 + ES oracle v2) -> M4 R_oracle ->
REAL_MIMI_RT capture + M3 emission-head screen -> Amharic/Georgian re-rank
decision -> Level-II preregistration only if gates met. words[] EN anomaly
closed as QA-script clipping bug (offset v3: en 217/327 valid).

### 13.31 Continuation 2026-12-26: ka screen executed, AR interference, M3 gap/DP, EOS AR oracle

Budget formal 218.02 (pre-ka snapshot 2026-12-25T23:46Z) -> 224.022/380
COMPLETE at close (remaining 155.97; tonight charged ~6.0 GPU-h incl.
TRAIN2 completion, FS02, KAEG/FS0R generations, KARET retention gens,
ARORACLE; guard re-run budget_close_ka.json). dgx1 disk 371 GiB free
(>350 GiB keeper line; KAEG generations accumulated — watch before
large captures; TFATTN dump still held). dgx2 untouched (read-only
checks only; Pocket Duplex allocation intact).

Track A executed (prereg v2 downgraded screen, recognizer-independent
per-place probes frozen before readout): queue chain required three
receipted recoveries — stale expect snapshots made TRAIN2/FS02 verdicts
INCONCLUSIVE despite COMPLETE artifacts (recovery via verify-only
entries + qretry/qredepend; deterministic retrain into finished run
dirs is refused by run.sh and was not attempted); ka_dev panel had
prompt==target on all rows (rebuilt ka_panel.jsonl, rotation offset 37,
single pseudo-speaker limitation recorded); verify-entry commands
needed doubled braces for worker str.format. Dose readout (paired,
coverage 57/100): lab EJ recall parent .062 -> D1000 .625; vel .143 ->
.500 (H1 recall point gates met at D1000 lab+vel); FS0 delta points
+.437/+.429 (paired-bootstrap CI-lo leg NOT established, n=14-16);
velar aspiration FA parent .508 -> D1000 .016 (donor-specific; FS0
.429). Retention diagnostics (100-item paired panels, NOT the section-62
dual-bulk H2 form): PT/DE/ES intact at D1000 (median dPER 0), AR
degrades donor-specifically and monotone in dose (D250 +.022, D500
+.042, D1000 +.062 median dPER; FS0 0.000). Replay plain-stop FA: no
donor-driven increase on PT/DE/ES. EOS caps 0-.01 all arms. H2 verdict:
NOT TESTED in registered form; seed-2 design NOT authorized (needs
H1+H2); AR interference is the blocking retention question.

Track C/M3: phone-granularity emission premise POSITIVE on REAL_RT
(AUC .89-.94 speaker-disjoint); REAL->GEN transfer collapses below
chance (.36-.43) = domain shift; GEN-trained heads recover .84-.91
(speaker-disjoint). Soft-DP discriminates wrong/reversed targets
(.79-.80) but is at chance for terminal truncation (.52; per-token
.43, tail .62) — alignment-likelihood functionals cannot verify
completeness. Negative for tested forms only; any verifier needs
GEN-domain discriminative training under its own preregistration.

Track B: EOS-suppression oracle replicated on AR panel: premature-proxy
items are content-complete at natural stop (coverage 1.0, gain 0/30),
same as PT. No threshold-delay headroom on either panel; duration
proxies demoted to screening signals permanently.

Ledger S72-06 (ka dose), S72-07 (retention/AR interference), S72-08
(M3 gap/DP), S72-09 (EOS AR oracle); rebuild 458 findings consistent.
Next: (1) H2-form panels or AR-mitigation redesign (dose/replay) before
any ka seed-2; paired bootstrap for delta legs; (2) Amharic measurer
validation mirroring ka pipeline before any training queueing;
(3) M3 completeness-head preregistration only if pursued — GEN-domain
discriminative, never RT-trained/DP-likelihood deployment; (4) owner
ratings A2 + ES oracle v2 still pending (R_oracle).

### 13.32 AR mitigation arm (2026-12-26 continuation): anchoring confirmed, Pareto tradeoff

Discovery driving this arm: the v2-frozen replay pool
(replay_pvdeespt_trim) contains ZERO Arabic rows (verified counts),
so registered AR retention ran with no replay protection; FS0 intact
ruled out pure drift. PREREG_V3 (Neon High PROCEED WITH CHANGES,
v3.1 tightened gates) preregistered KAEJ2AR2 (donor + 360
panel-disjoint AR train rows, overlap audit 0 filename/text/speaker)
vs KAEJ2FS0AR control, seed 23, D1000 primary. Disk gate initially
refused both trainings (371<375G); receipted reclaim (D3a
intermediates + FREECAP tf captures, 26.6G, parent sha cdcf1bf1
verified unchanged, TFATTN 123G dump kept) restarted them.

Readout (ARMITIGATION_READOUT.md): AR leg PASS — paired median
dPER 0.0000 / aggregate -0.0053 (err 1239->1218) vs unmitigated
+.062/+306; FS0AR median 0.0000 (no masking). ka leg FAIL points:
lab EJ .562 ✓ but ASP-FA .115 > .10; vel EJ .357 < .40, delta
+.214. Collateral PT/DE/ES retention + replay-FA clean; EOS caps 0.
Pre-registered mitigation PASS form NOT MET: Pareto tradeoff at
donor-share .25/1000 steps — AR anchoring and ka velar acquisition
compete in this recipe. No share sweep under this amendment.

Ledger S72-10 (459 findings consistent). Budget guard COMPLETE at
close: 222.552 used / 157.438 remaining (pre-arm snapshot read
224.736 — merged peer-ledger charging shifts between runs; tonight
wall-clock ~1.2 GPU-h trainings+gens). Disk 358G free, queue drained,
dgx1 keeper IDLE. Next: preregister share x dose frontier design if
ka line continues (intermediate AR share / protected extension);
H2 registered form and Amharic measurer-first prep unchanged;
owner ratings A2 + ES oracle v2 still pending.

### 13.33 Mac-only window 2026-12-26 (zero SSH/GPU): frontier HOLD, EOS/domain-shift protocols tightened, budget defect

Deliverables in reviews/20261226_macwindow/: REPLAY_DESIGN.md
(capability-replay audit + allocator spec + frontier design, as
amended §7), COMPOSITIONAL_DESIGN.md + ka_manski_bounds.py (run:
Manski delta bounds include zero at s=1 — donor effect NOT
worst-case-established over the 43% unaligned; Fisher reproduced),
DOMAINSHIFT_PROTOCOL.md (as amended), EOS_TAXONOMY.md (battery v2 +
protection contract + §4.3 amendment), AMHARIC_ROUTE_DRAFT.md +
amharic_route_table_draft.csv (326 fidel rows from unicodedata;
freeze-blocker found: espeak orders 1<->6 swapped vs draft),
BUDGET_RECONCILIATION.md + dedup proposal (tested, not deployed;
ledger S72-11, 460 findings). Neon High: frontier HOLD (enlarge ka
panel + rescore first; two branching errors in §4 staging corrected;
continuation-over-retrain), EOS Primary A PROCEED WITH CHANGES
((t,Lsym) matching, Z-MLP acoustic ceiling, EOS tap, active-speech
contrast, G2 split), domain-shift PROCEED WITH CHANGES (decisive
Z_mimi(GEN_audio) control first, unsupervised-only recovery gates).

LAN queue order (dgx1; dgx2 remains Pocket Duplex):
- Stage 0 CPU (no GPU-h): enlarged ka panel + rescore existing
  dose saves + paired cluster bootstrap (per-token dump); domain-
  shift decisive control + Z-hook code inspection; EOS Primary A
  screen on FREECAP captures (+<=0.6 GPU-h AR capture block only if
  H taps absent). Amharic Stage-0 CPU in parallel (route freeze
  arbitration orders 1/6, CH-series census gate, probe tiers).
- Stage 1 GPU (~1.5h, only if Stage 0 confirms Pareto drop real):
  B1 pair (180 AR rows, 1000 steps, donor+FS0) + gens/readouts.
- Stage 2 GPU (conditional, branching per REPLAY_DESIGN §7):
  B3-continuation from KAEJ2AR2-D1000 if B1 AR-fails; B2-continuation
  from B1 if dose binding (verify constant-LR + resumable state
  first; 600-step continuations ~0.4h each vs 2.2h retrains).
- EOS Fallback B (0.6-1.0 GPU-h) only if Primary A positive.
Budget formal at window open: 222.552/380 used (guard reading;
see S72-11 for non-monotonicity caveat). Owner ratings A2 + ES
oracle v2 still pending.

### 13.34 Mac window 2026-12-27 (zero SSH/GPU): curriculum, allocator, residual head, budget review, Amharic arbitration

Deliverables in `reviews/20261227_macwindow/` (+ tools in
`experiments/prosody/replay_allocator.py`, `tests/test_replay_allocator.py`,
`experiments/r9/next/residual_head_screen.py`):

- **Capability-driven curriculum** (`CURRICULUM_DESIGN.md` + §7 Neon
  amendment): T1–T7 auditable terms with provenance; T1 = candidate
  identity, T6 = fail-closed gate, T3 = replay-minima input, Pareto
  axes (T2,T4,T5,T7); two queues (GPU SELECTABLE-only vs CPU-unblock by
  expected unlocked candidates/CPU-day); gates G-parent + G-replay
  feedback; STOP-harm at every dose, STOP-flat CI floor, FA plateau;
  retirement requires phonetically adjacent challenge or auto-unretire;
  saturation per-cell (axis needs H3). Falsifiers corrected (T5/T4
  calibration; G-floor/G-data scope). No training selectable today:
  CPU unblocks first (ta joint probe, yo tone instrument).
- **Replay allocator implemented + sims** (`ALLOCATOR_SIMULATIONS.md`
  with post-fix amendment): greedy vulnerability-weighted allocation
  under the 6000-draw row-uniform law, fail-closed. Post-Neon-fix sims:
  pools 28/51/54/52/56 rows at L=7…100, slope 0.224,
  `RESULTS_SHA256 4907852d…` (supersedes 924a388c…). 22 tests pass.
  Neon showed the slope is largely constructed by the synthetic family
  (trait saturation, independent 50% holders, omitted languages, ~78×
  repetition): scalability = hypothesis. LAN falsification battery:
  real-manifest audit (0 GPU-h), cross-lingual trait-protection test,
  repetition-vs-diversity test (see NEON_RECONCILIATION §Q2). EOS/
  duration constraints NOT enforced (explicit in report) — LAN work.
- **Residual-content head screen implemented** (`residual_head_screen.py`
  + synthetic suite 5/5): (t,Lsym)-matched primary + active-speech
  co-gate; Zw windowed-Z ceiling; MLP clock baselines; coverage-complete
  primary restriction; G2a identity exclusion + lift-over-panel-baseline;
  G2b identity exclusion. Neon blocking bugs fixed before any real run.
  Accepted LAN preconditions: dur_prior/prompt-rate baseline, nested
  arm selection, truncation counterfactual, bootstrap ≥1000.
- **Budget guard**: independent review APPROVE WITH CHANGES (C1–C5 core
  sound; P3/P4b retry-overlap double-counts remain — 7.0h/4.917h probes).
  Neon Q4 additions (isfinite bounds, open_end partition test, realpath
  dedup, corrections validation/sync, F11 verdict) recorded as
  pre-deployment checklist in `NEON_RECONCILIATION.md` §Q4. Proposal
  still NOT deployed; live guard untouched.
- **Amharic orders 1/6 ARBITRATED**: order 1 ⟨ä⟩ = ə, order 6 ⟨ə⟩ = ɨ
  for Amharic (Amharic phonology inventory + fidel chart; Geʽez script
  "sixth column" = /ɨ/; espeak-ng probe agrees). Draft generator + CSV
  corrected (diff confined to orders 1/6, 83 rows); addendum in
  `reviews/20261226_macwindow/AMHARIC_ROUTE_DRAFT.md`. Freeze-blocker
  removed; remaining freeze items unchanged.
- **Neon High** (`NEON_PROMPT.md`/`NEON_ANSWER_raw.txt`/
  `NEON_RECONCILIATION.md`): Q1 REVISE (fixed by amendment), Q2
  PROVISIONAL ONLY (fixes applied; claim downgraded), Q3 BLOCK→fixed
  pre-run, Q4 APPROVE WITH ADDITIONS (checklist recorded).

LAN Stage 0 (dgx1 CPU, updated): §13.33 list PLUS allocator
real-manifest audit; residual-screen preconditions (dur_prior baseline,
nested selection, truncation counterfactual) before authoritative G1.
Stage 1/2 unchanged. Budget unchanged 222.552/380 (zero GPU-h this
window). STIT pin unchanged. dgx2 untouched (zero SSH). No ledger change:
no empirical finding altered — defects were caught pre-run in new
Mac-only code/designs, recorded here and in NEON_RECONCILIATION.

### 13.35 Architecture window 2026-12-26 (Mac-only, zero GPU-h): composer, plasticity, articulatory recognizer, joint supervision

Deliverables in `reviews/20261226_archwindow/` (prototypes rerun and
verified by coordinator; Neon High review + reconciliation in
`NEON_RECONCILIATION.md`; binding amendments appended to each design):

- **A Composer** (`COMPOSER_AUDIT.md` + `composer_prototype.py`):
  live hybrid_v3 front = gated-additive + zero-init inter MLP
  (~4% of core norm on trained phones). LOCO prototype (matched
  params): bilinear wins only under bilinear truth (0.0007 vs 0.1616),
  loses under additive truth (0.0212 vs 0.0003, gauge blowups >40x
  noise floor) and generic-nonlinear truth (0.2034 vs 0.1378).
  **Neon Q1 DROP: bilinear LAN experiment not queued.** Reopening =
  0-GPU-h real-data LOCO residual audit (additive vs mod_gate vs
  inter-MLP vs regularized bilinear, >=3 modifiers); >=15% relative
  LOCO MSE over inter-MLP without additive-pair regression.
- **B Plasticity** (`PLASTICITY_DESIGN.md` + §8 Neon amendment):
  graft-vs-freeze separation enforced (grafts = locus only; S72-07 =
  replay omission under L4, not freeze evidence). L1 front-only
  (redefined: gated, inter frozen at parent), L2 shared composer =
  existing inter form, L3 selective (data-driven layers), L4 joint.
  Escalation needs powered panels (STOP-flat cannot fire at n=14-16).
  Redesigned smallest LAN test: L3-vs-L4 on DE->ES sequential step,
  seeds 11+23, per-group clip parity (~2x1000-step arms, sized at LAN
  preregistration). Historical grad_conflict run: NO_CONFLICT +
  SCOPE_DIFFERS (top-12 layers 0,13-23).
- **C Articulatory recognizer** (`ARTICULATORY_RECOGNIZER.md` +
  `trait_head_prototype.py`, synthetic selftest PASS; aspiration
  shortcut control reproduced qualitatively FA .444->.069): extend
  ka/kab probes with grouped 4-way laryngeal heads + graded validity
  mask/abstention (P1+P4); P3 new recognizer rejected, P2 Mimi-latent
  head on hold. **Neon Q3 REVISE adopted.** LAN falsifier (0 GPU-h):
  REAL-audio host-held-out lab+vel->cor + ka<->am cross-lang on cached
  features, hull/generated-plain FA at frozen real thresholds; drop
  if AUC-lo <0.75 or FA >0.15. STIT pin unchanged.
- **D Joint supervision** (`JOINT_SUPERVISION_DESIGN.md` + amendment):
  **Neon Q4 DROP Stage 1** (inverted Stage-0 gate; TF plan==realization
  collinearity; words[] gaps PT 3/196, Kabyle 0/412, EN 110/327
  invalid unexplained; zero measured truncation headroom). Residual
  screen stays standalone diagnostic (0-1.0 GPU-h, 20261227
  preconditions). Reopening needs >10% free-running headroom on
  >=80% verified words[] pool + matched-augmentation redesign.

LAN Stage 0 additions (0 GPU-h): composer residual LOCO audit;
trait-head REAL falsifier on cached features; words[] coverage /
EN-invalid audit. Stage 1/2 (ka frontier) unchanged. Budget formal
unchanged 222.552/380; zero SSH this window; dgx2 untouched; no
ledger change (design decisions only, no finding altered).

### 13.36 LAN overnight window 2026-12-26/27 (dgx1 UPB, dgx2 Pocket Duplex read-only): KABIG, PLAST, Tamil screen, trainer-revision r9 registration

Executed the §13.33-13.35 preparations as measured experiments.
Receipts and incremental facts: `reviews/20261226_night/NIGHT_NOTES.md`;
Neon next-cycle review + coordinator reconciliation:
`reviews/20261226_night/neon_nextcycle/RECONCILIATION.md`.
Budget guard snapshots: 223.036/380 at PLAST-L4 start, 225.088/380 at
PLAST-L1-S23 start, 227.751/380 at the last gate (Tamil FS0 E500 GEN;
wall-clock entry charging, ceiling 380 unchanged, no dedup guard
deployed; window consumption ~5.2 GPU-h). STIT pin unchanged (8b9631f).

- **KABIG (389-row ka panel, parent->FS0/dose arms, paired cluster
  bootstrap 10000x seed 23, measurer_domain_v2 legs PASS lab+vel):**
  lab ejective acquisition CONFIRMED at 500 steps (FS0->D500 delta
  +0.271 CI [0.143,0.400] pt-route PASS) and 1000 (D1000 +0.427
  [0.292,0.552], all legs PASS; AR2 +0.448 [0.333,0.561]). Velar leg
  INCONCLUSIVE-power at every dose (n=39 tokens, 3 sentence clusters;
  D1000 delta +0.154 CI includes 0) — not negative: vel ASP-FA
  diagnostic collapses (0.373->0.015). Conjunctive lab+vel FAIL
  recorded; B1 frontier NOT activated (Stage-1 condition unmet for
  vel). Dose curve lab: FS0 .229 -> D500 .500 -> D1000 .656.
- **PLAST DE->ES plasticity (L1 encoder / L3 selective 0,13-23 / L4
  joint, 500 steps, seeds 11+23, ES acquisition + DE retention PER,
  n=100 panels):** L4 stable (ES .0889/.0890, DE .1113/.1202). L3
  ES-noninferior to L4 both seeds (paired -0.0026 / +0.0056); DE
  superiority criterion (Neon-adopted: point <=-0.015 and paired
  CI-hi<0, both seeds) met at seed23 only (-0.0209 [-0.0312,-0.0112])
  not seed11 (-0.0040, CI includes 0) -> adoption gates NOT fully
  met; hitmax no veto. L1 (encoder-only) insufficient: ES .1287/.1281
  (paired vs L4 +0.038/+0.040, CIs exclude 0) despite best DE
  retention (.0835/.0843). Step-size confounder check still owed
  before any Track-S adoption claim. SEQDEESR (r7 trainer) is
  historical context only (ES .0932 / DE .1186).
- **Tamil retroflex joint probe + screen:** stop_voiceless
  intervocalic JOINT_CALIBRATED (REAL AUC .995 BA .98; codec
  AUC-lo95 .965+ BA .916+ FA_twin .045; permutation null PASS
  0/1000 exceedances). Donor screen (500 steps, saves 100/250/500)
  reads JOINT_CALIBRATED on generated audio at every save (recall
  .880/.940/.991 monotonic); approximant MARKING_LEVEL_MAX (codec
  gates pass, PROVISIONAL twin route cap); lateral FAIL_REAL both
  calibrations (measurer-blocked). FS0 stop recall .350/.316/.368 at
  saves 100/250/500 vs donor .880/.940/.991 (deltas +0.530/+0.624/
  +0.624; FS0 flat = weak partial parent realization, no acquisition
  without donor); approximant deltas +0.056/+0.250/+0.222. Frozen
  thresholds from REAL dev; layer h8 primary (selected on dev);
  fixed-sequence 500->250->100 interpretation. Screen chain 14/14
  PASS after prompt-contract and brace-escaping fixes.
- **Trainer gate defect + revision r9 (finding S72-12):** r7/r8 pins
  photograph the e58f996-era trainer; current checkout refused
  fail-closed twice (nothing trained mismatched). Revision r9 +
  stage PLAST9 registered pinning HEAD exactly (20 files incl.
  grad_probe3.py); deployed ledger patched surgically preserving
  final_revision (wholesale deploy would break TESTS-REPO evidence
  via tree_digest recomputation — separate debt, with repo<->deployed
  ledger divergence 461 vs 427 findings). v9 mirrored to dgx2
  (checkout there still r8 trainer; PLAST9 usable after sync).
- **Defects found live and fixed (all fail-closed, no evidence lost):**
  PLAST run-name collision; stale GEN dirs blocking retries; GEN
  eval-revision contract (e58f996 bundle vs current training sources);
  Tamil panel self-prompt contract; SCORE command brace escaping
  (worker KEYERROR at launch); stale worker copy of
  ta_probe_multiclass.py (KeyError codec on small cells).
- **Stage-0 diagnostics:** residual-content PT screen G1 FAIL on
  margins only (diagnostic); allocator real-pool audit fails
  divergence/repetition rules (diagnostic-only, repetition cap owed);
  domain-shift decisive control supports H1 (synthetic acoustic
  realization) over H2 (normalization); composer LOCO audit BLOCKED
  (no h16 vectors in PXZS caches; bilinear stays DROPPED); words[]
  artefacts absent on worker and Mac (BLOCKED-absent).
- **Next (Neon-concurred):** KAVEL-V1 prospective blind vel panel
  (~110-130 unique vel sentences, frozen before generation) before
  any frontier training; PLAST step-size confounder check (0 GPU-h);
  ledger repo/deployed reconciliation + TESTS-REPO regeneration;
  dgx2 checkout sync (owner); Tamil retention/transfer design only
  after FS0 deltas close.

### 13.37 Mac window 2026-12-27 evening (zero SSH/GPU): Tamil transfer+retention, plasticity confounder, EOS/domshift, pipeline+budget hardening

Deliverables in `reviews/20261227_evening/` (Neon High bundle+answer+
`neon/RECONCILIATION.md`: REVISE x4, all adopted after coordinator
source verification; no material Neon claim rejected).

- **Tamil (A):** transfer design separates acquisition/reuse/adaptation/
  composition, but Neon Q1 corrections adopted as amendment: parent
  zero-shot cell (A0) with unk-vs-hi FiLM control missing (current cap
  DESCRIPTIVE_NO_PARENT), reverse-transfer read of TAMIL1@500 on Hindi,
  geminate-first context holdout, FLEURS-ID overlap audit; Hindi-only
  arm reframed as marginal-dose (FAIL uninformative), host-holdout arm
  dropped (donor-floor unsatisfiable). **Replay audit (S74-01):**
  builder-proved zero-AR inheritance — ta_screen_entries.py clones
  KAEJ1 with zero replay overrides (coordinator grep 0 hits), so
  TAMIL1 trained on the 3,021-row zero-AR pool, NOT replay_plusar;
  worker census BLOCKED-absent with exact L0-L5 checklist. TAMIL1 =
  research-only permanently if L1 confirms 0 AR; retention prereg
  amended fail-fast (Gate0 census -> Gate1 R-AR+paired R-EOS -> Gate2
  +R-HI leg), R-EOS self-contradiction fixed (parent already 2.26%),
  NI gates repaired (CI-hi form), .880@100 scoped to zero-AR recipe.
- **Plasticity (B):** code audit verified by coordinator in
  acquire3.py (encoder always trains; backbone LR 1e-5 / encoder 2e-4;
  per-group clipping; L3 freezes layers 1-12+flow_net+out_eos trained).
  Per-parameter AdamW step size is scope-invariant, so naive step-size
  confounder cannot explain L3's edge; total displacement differs
  (both hypotheses predict). Stage-0 screen first (auditor on worker
  checkpoints, L4@250, post-hoc interpolation); L4-LRA arm only if the
  screen earns it; H-size equivalence rule replaced by full-CI form
  (rule 1). Auditor `plast_update_audit.py` Mac selftest PASS.
- **EOS/domshift (C):** numbers reverified from receipts. Neon Q4
  catches adopted: Tamil h8 is wav2vec2-xlsr SSL (NOT FlowLM taps —
  my draft equated them; corrected), GENmimi->GENflow .618 >
  GENmimi->GENmimi .527 paradox flags possible frame-lag capture
  defect (H1 conditional on lag sweep), E1 sign error fixed +
  dur_prior baseline added, E2 reframed (3 spaces, matched paths,
  wrong-plan text-leakage control). Two CPU-only LAN screens E1/E2.
- **Pipeline (D, S74-03):** qdryrun extensionless-spec crash fixed;
  new standalone/cmdrender.py (fail-closed brace rendering) +
  experiments/r9/next/panel_validate.py (self-prompt gate); 15 pure
  tests pass (coordinator re-ran). Worker redeploy+smoke owed.
- **Budget (D, S74-02):** dedup C1-C8 implemented Mac-only in
  v3/budget_guard.py (unified attempt key, monotone confirmed total,
  future-snapshot refusal, stale-once, bad-argv FAILED verdict);
  30 new tests pass; fail-closed fixture epoch fixed (53 passed
  total). NOT deployed; 380 ceiling unchanged; deployment checklist
  in BUDGET_DEDUP_REPORT.md (DD1/DD3/DD4/DD6 deferred decisions).
- **KAVEL-V1/curriculum (E):** prereg draft (Stage-0 dump audit ->
  120-sentence blind panel SHA-frozen, coverage >=0.74, conjunctive
  lab+vel) + capability table updated (TAMIL1 not a parent; L3
  conditional; allocator diagnostic-only; Amharic route BLOCKED-spec).
- Ledger 467 (S74-01/02/03). Budget unchanged 227.751/380 snapshot
  (0 GPU-h this window); STIT pin 8b9631f unchanged; dgx2/Duplex
  untouched (zero SSH all window).

**LAN order (next window):** Stage-0 CPU block (replay census L0-L3,
GENmimi lag sweep, PLAST auditor+L4@250/interpolation screen, Tamil
0-train diagnostics A0/Hindi-calibration/reverse-transfer/A5-geminate,
KABIG dump audit) -> Tamil retention Gate 1 fail-fast -> KAVEL-V1
generation -> EOS E1/E2 screens -> PLAST L4-LRA only if screen earns
it -> next acquisition (Amharic only after fidel arbitration).

### 13.38 Owner listening feedback 2026-12-27 (qualitative; Mac-only registration)

Owner listening of `~/Downloads/UPB_listening_latest` (D3b@3000,
checkpoint sha ee831b2b..., seed 11) registered in
`reviews/20261227_evening/owner_listening/OWNER_LISTENING_20261227.md`:
Arabic pronunciation still needs qualitative work beyond single-contrast
gates (axes: segmental, vowels, stress, emphatic context, duration,
rhythm, G2P); Italian prosody-section generations perceived as tenser/
more aggressive than reference despite similar timbre (axes: style vs
identity, F0 contour, energy, rate, pauses, actual prompt segment).
Light uncalibrated screen (numpy acoustic_screen.py): IT prosody gen
speech 0.68x/0.98x reference with shorter internal pauses, AR gen
shorter than ref in 9/10 rows — hypotheses only. NOT MOS/blind/verdicts;
no historical verdict changed; backlog item, not a global blocker.
Next gallery regeneration must verify Swahili/Xhosa/Yoruba coverage
(currently absent from the menu despite anchor membership).

### 13.39 Mac LAN-preparation window 2026-12-27 (zero SSH/GPU): shortlist, expressive path, EOS prep, battery, gallery-LAN

Five parallel subagents + coordinator verification + Neon High
(REVISE x4, all adopted after source checks, one premise partially
rejected with receipt evidence — `reviews/20261227_prep/neon/`).
Deliverables under `reviews/20261227_prep/`.

- **Acquisitions (§2):** no new training is honestly READY today.
  Ranked by information-per-GPU-h after Neon reorder: (1) PLAST
  Stage-0 screen (0 GPU-h; auditor + L4@250/interpolation) then
  L4-LRA only if earned, on the AS-RUN pool cloned verbatim
  (coordinator fix: shortlist's replay_plusar mandate for this
  DEACQ-era control broke matched validity); (2) KAVEL-V1 velar
  panel (eval-only, ~0.3-0.6 GPU-h) after Stage-0 dump audit incl.
  MNAR selection check + disjoint-supply/route verification;
  (3) A0 parent zero-shot + Hindi retroflex calibration (CPU-first,
  aspiration hard negatives) decoupled from (4) Tamil Gate-1
  diagnostic-only read (TAMIL1 fails Gate 0 by construction;
  waived diagnostic, no promotion path). Amharic BLOCKED-spec;
  C8 yo calibration BLOCKED pending speaker map.
- **Expressive fidelity (§3):** code trace verified (voice = per-frame
  linear sequential prefix tokens, NO pooling — train.py assemble;
  prompt truncated [0,5s) raw, gallery gains are playback-only;
  duration not modelled explicitly). Neon decisive cell adopted:
  fixed-Tv post-Mimi latent-frame permutation (pure H-pool test) +
  Stage-A window/gain + codec-ceiling cells + >=5-seed floor;
  resample cells downgraded (formant/Tv confounds). Battery spec
  JSON amended; same-content cells BLOCKED pending speaker identity.
- **EOS (§4):** genmimi_lag_sweep.py built + 16 tests + selftest PASS
  (coordinator re-ran). Neon Stage-0a paired label-free GENflow vs
  GENmimi diagnostic adopted WITH identity precondition (GENflow npz
  has no filenames; tf vs ev cells — same-100 premise unproven);
  span pooling, joint (Z/VAD+phoneme-weighted dur_prior) baseline,
  wrong-plan in E1, leakage-vs-shift split, lag-null calibration caveat.
- **Battery (§5):** SCREEN/FULL spec + battery_spec.json +
  battery_entries.py builder (synthetic 13/13, coordinator re-ran);
  Neon repairs adopted: Gate-0 expected-draws minima, donor-vs-parent
  in SCREEN, pinned estimator/95% CI, completed provisional rule,
  numeric paired S-EOS, Track-S hard gates vs Track-C scoping split,
  en/fr/it canary. Costs: SCREEN ~1.2 GPU-h, FULL ~2-8 by shape.
- **Gallery LAN (§6):** 7 missing_text rows (cs items; recovery =
  orthography from worker source rows, never invented; route fields
  absent on all 78 rows — backfill from results.json at LAN);
  2 genuine same-voice/different-text pairs exist (it, pt);
  SW/XH/YO: no local rows; licence-clean pool selection owed.
- CI: gallery + lag-sweep tests registered (were Mac-only greens).

**Ordered LAN list (tonight):**
0. Stage-0 CPU (0 GPU-h): replay census L0-L3; PLAST auditor+screen;
   GENmimi paired-identity + lag diagnostics; KABIG dump audit
   (sigma_c/rho + MNAR); Tamil A0/Hindi calibration; EOS E1 census;
   gallery route backfill + missing_text recovery.
1. KAVEL-V1 generation (~0.3-0.6 GPU-h, after Stage-0 exit criteria).
2. PLAST L4-LRA (~0.7-1.4 GPU-h) ONLY if screen earns it (matched pool).
3. Tamil Gate-1 diagnostic AR read (~0.6-1.0 GPU-h, waived diagnostic)
   + A0 generations (eval-only band).
4. EOS E1/E2 CPU screens on existing captures (0 GPU-h).
5. Expressive battery inference-only generations (small; speaker
   identity resolution first).
6. SW/XH/YO gallery generations (<=1 GPU-h) + ASR/PER metrics pass.
7. Next acquisition training only after 0-6 (Amharic still BLOCKED-spec).
Budget unused this window (227.751/380 snapshot stands); STIT pin
8b9631f unchanged; dgx2/Duplex untouched.

**Addendum owner 2026-12-27 (interpretation of §13.39):** the ordered
list is a priority/dependency order, NOT a serial barrier. A filone
blocked on an artifact, calibration or speaker map does not stop
independent filoni: parallelize CPU, scoring, dataset prep, Neon
review and gallery while DGX1 runs experiments, and move to real
acquisitions as soon as their prerequisites pass (diagnostics alone
all night is not the goal). The SCREEN/FULL regression battery is a
permanent checkpoint/language-independent instrument. Verdicts stay
separate (acquisition / retention / EOS / composition / expressive
fidelity) — one positive metric never validates a whole capability.
Gallery and PDF are parallel deliverables, never prerequisites
blocking the research.

### 13.40 LAN night 2026-12-27→28 outcomes and next priorities

Receipt: `reviews/20261227_night2/NIGHT2_RECEIPT.md`; ledger S74-04..07
(471 findings). Budget 230.23/380 GPU-h (snapshot 23:23Z; night ≈2.1).

1. **KAVEL-V1 (Georgian ejectives):** labial EJ trait acquired at
   ≤500 steps, replicated 3 seeds (bootstrap lab deltas exclude 0;
   Manski@1.0 excludes 0 only seed 23). Velar EJ unestablished
   (n=17; D500 point-negative 2/3 seeds). Next: enlarged velar
   cell on the same frozen panel before any composition claim;
   cross-host (velar-as-held-out) design stays open.
2. **PLAST:** step-size screen + interp screen close the
   localization question in tested form — L3 (full-backbone,
   encoder+LM) remains the adoptable arm; L4/L4-LRA not adopted.
   Next plasticity question is retention-shaped (DE PER at dose),
   not subset-shaped.
3. **EOS/residual:** free-run residual readout FAILS G1 — the EOS
   tap itself carries completion (matched 0.835 = baseline).
   Serving-monitor route via frozen-state readout is closed in
   preregistered form; supervised progress induction (Level-II
   family, separate gates) remains the open EOS direction.
4. **Tamil retention Gate1 measured, FAIL in preregistered form**
   (same-night addendum): identity was recorded; failures were
   eval-bundle encoder mismatches (per-checkpoint matching bundle
   required, env + positional rev). R-AR: median paired Δ 0.000
   PASS leg, aggregate Δ +0.0033 FAIL leg, FS0 sanity clean.
   No material AR degradation detectable at n=60, but retention
   is not claimed PASS and TAMIL1 remains research-only. Next:
   larger paired AR panel to resolve the aggregate leg; clone
   scripts must assert substitutions (two silent clone defects
   this night).
5. **A0/Hindi probes inconclusive-small** (GEN retroflex cells
   below min_n; Hindi donor cells likewise). Next Tamil/Hindi
   readouts need larger panels or pooled lab-rate instruments,
   preregistered before generation.
6. **Deliverables:** 12-language gallery ZIP + refreshed overview
   PDF on the Mac (2026-12-27). dgx2 sync still pending (Duplex
   reservation); worker pipeline redeploy (S74-03) still owed.

### 13.41 Mac-only EOS redesign window 2026-12-28 (owner-frozen Dec-27 snapshot)

Evidence map (23 mechanisms, falsified-form vs family):
`reviews/20261228_eos/EOS_EVIDENCE_MAP.md`. Candidates + Neon
reconciliation: `reviews/20261228_eos/EOS_CANDIDATE_MECHANISMS.md`,
`reviews/20261228_eos/neon/RECONCILIATION.md`. Taxonomy/mitigation:
`reviews/20261228_forensics/` (S74-10). Temporal supervision +
rhythm transfer: `reviews/20261228_temporal/`. Acquisitions:
`reviews/20261228_acquisition/SHORTLIST2.md` (S74-09 Amharic
correction; KA-VEL2 measurement-only READY-FOR-LAN after census;
AM-EJ1 DESIGN-ONLY). Pipeline hardening: `experiments/nc1/clone_guard.py`
+ `tests/test_clone_guard.py` (16 tests reproducing the overnight
defect classes; worker redeploy still owed).

LAN priority order (next window):
- **P0** Neon #6: IPA-prefix attention-cursor diagnostic on existing
  captures (0.1–0.2 GPU-h), then on-manifold flow-feedback training
  screen (~2 GPU-h, matched control + retention guard).
- **P1** Factorised linguistic-completion × acoustic-ending heads
  (~1.5 GPU-h; taxonomy precondition met: 19.8% excess-silence).
  Causal terminal-silence gate (forensics mitigation.py) as
  serving comparator/baseline.
- **P2** Joint progress aux as Stop-Gradient Twin (~2 GPU-h),
  gated on words[] QA closure (C-3, incl. EN anomaly).
- Deferred/rejected: coupled boundary-into-acoustics, NeuTTS-style
  interleaved FSM (reject-for-now), recurrent in-loop state
  (reject-as-specified). Frozen-state monitors remain closed
  (S74-05/08); induced representations are the open direction.

### 13.42 EOS/temporal architecture round 2 (Mac-only, 2026-12-28) — Neon REVISE x5 adopted

Deliverables: `reviews/20261228_eos2/` (attention audit,
proto/ CPU P0+P1 prototypes 28 tests, forensics/ gate v2 23 tests,
temporal/ shared-state design + C-1 battery 7 tests, acquisition/
prep2, neon/ bundle+answer+reconciliation). Coordinator-verified:
58 new tests pass; Neon factual claims re-checked in source.

Adopted superseding LAN order (reconciliation table):
S0 revised attention diagnostic + SDPA fidelity/parity gate
(0.1–0.2 GPU-h) → M0/M1 on-manifold flow-feedback vs matched control
(~2 GPU-h, 2 seeds) → T-1 revised C-1 (+early-step M1-vs-M2 probe,
cfg=1; 0.5–1.0 GPU-h) → M2 factorised C×A|C with causal-A labels,
log-space loss, label-matched joint control, M2-drop vs M2-fact
readouts (1.5–3 GPU-h) → KA-VEL2 measurement-only after enriched
census (≥150 paired tokens/≥100 clusters; 120-sentence target
refuted). M3 combined only if M1 and M2 show distinct gains.
T-2 shared trunk deferred (trailing-acoustic shortcut removal +
C-3 words[] QA); standalone P2 subsumed as twin control arm.
Terminal-silence gate: serving DROP as specified (proxy85 not
servable; v2_energy1 recovers 46.14 s legit vs proxy 19.58 s);
diagnostic comparator only, tier-2 dead-air ceiling required.
Zero GPU-h spent; pin STIT 8b9631f; dgx2/Duplex untouched.

### 13.43 Continuation window 2026-12-28 (Mac-only recovery) — consolidated LAN plan, Neon round-3 REVISE x4 adopted

Recovery verdict: the five §13.41/13.42 workstreams (attention audit,
mechanism prototypes, terminal-silence forensics, temporal supervision,
acquisition prep) were committed (`18390657`, `cdf22c9e`) before the
session died; tree clean, ledger 476 consistent, 68 eos2 tests re-passed
in coordinator rerun. COMPLETE as Mac designs/prototypes; PARTIAL against
LAN readiness (Neon round-3 corrections now implemented in
`reviews/20261228_cont/eosfix/`, 30 tests; no LAN queue entries exist yet
for S0/M0/M1/M2 — entry generation via `experiments/nc1/entries.py` +
`clone_guard.py` is Stage-1 work). New this window: Arabic diagnosis
(`reviews/20261228_cont/arabic/`), expressive/fixed-Tv design
(`reviews/20261228_cont/expressive/`), acquisition re-audit
(`reviews/20261228_cont/acquisition2/`), Neon round-3 bundle+answer+
reconciliation (`reviews/20261228_cont/neon/`). Parents pinned: EOS line
(S0/M0/M1/M2/T-1) on **D3A3000**; Arabic/expressive/fixed-Tv on
**D3b@3000-R1** (`SEQSTEP5D3BAR-S23R1`). Findings do not transfer across
parents without re-measurement. Zero GPU-h spent; STIT pin `8b9631f`
unchanged; dgx2/Duplex untouched; Dec-27 PDF/gallery frozen, untouched.

LAN order (supersedes §13.42 order where they differ; dgx1 UPB only):

| Stage | Work | Parent | GPU-h est. | Status / gate |
|---|---|---|---|---|
| −1 CPU (Day-1 parallel, `$STAGE/cpu.sh`) | worker redeploy + hash/fingerprint verify (clone_guard, budget dedup, eosfix, census, analyzers); permanent EOS battery registration; Arabic §d.1–4 checks (D3b training-IPA inventory, serving `prompt_ipa` consumption, zipa REF floor); KA-VEL2 enriched census; Amharic `census_amharic.py` run | — | 0 | READY (specs+code this window); census counts BLOCKED-absent until run |
| 0 | EOS battery baseline on frozen parent; S0 revised (SDPA parity gate + per-head row-0 diagnostic via eosfix contract, realised content from audio, audio-aligned elapsed-clock baseline, GPU-buffered summaries) | D3A3000 | 0.3–0.6 + 0.3–0.5 (sync risk) | CONDITIONAL on Stage-−1 battery registration; null cursor ⇒ cursor gating dropped permanently |
| EOS-1 | M0/M1 on-manifold flow-feedback vs matched control, 2 seeds; 10–20-step timing pilot FIRST, then price (rollout 2–4× step cost) | D3A3000 | pilot + 2.5–5.0 envelope | CONDITIONAL: torch port of eosfix causal-A/factorised losses + reviewed M1 rollout hook owed before queueing |
| EXPR | fixed-Tv permutation (revised stats/controls) MERGED with T-1, shared ID cells; 12–16 texts | D3b@3000-R1 | 1.0–2.0 merged | CONDITIONAL: worker-tree hook lines re-verified at deploy; T-1 cells need prompt-speaker ID or stay INCONCLUSIVE |
| AR | Arabic arms A/B on powered panel (≥30 texts × ≥3 seeds, independent evaluator: competing-hypothesis alignment + calibrated ASR); arm C only if stress is trained+retained; arm D only via Stage-−1/OOD gates | D3b@3000-R1 | 0.8–1.5 | CONDITIONAL; falsification by δ_min upper-CI rule + 2×2 matrix (ARABIC_DIAG errata) |
| EOS-2 | M2 factorised C×A\|C (causal A, log-space, matched joint control) — only after EOS-1 outcome known | D3A3000 line | 2.5–4.0 if triggered | CONDITIONAL on EOS-1 + threshold calibration + deletion-tolerant C audit |
| KA | KA-VEL2 measurement-only generation on existing checkpoints (≥150 paired tokens/≥100 clusters) | existing ckpts | 0.5–1.2 | CONDITIONAL on enriched census (VE1 FLEURS remainder preferred; VE2 needs Data Collective pin) |
| — | AM-EJ1 training; T-2 shared trunk; standalone P2; terminal-silence serving gate | — | 0 | DESIGN-ONLY / DEFERRED / DROPPED-as-serving (diagnostic comparator only; tier-2 dead-air ceiling still owed) |

Every promoted candidate passes the permanent battery (multi-language,
≥2 gen seeds, internal-pause + quiet-ending + omission/repetition controls,
retention + EOS legs) before promotion, and EOS robustness is re-checked
after the next phonetic acquisition. Envelope if all conditional stages
fire: ~7.6–14.8 GPU-h against ~149.8 remaining at the §13.40 snapshot
(230.23/380; re-read the worker guard at LAN start). Queue entries are
generated only from these reviewed specs (no hand-cloned entries without
`clone_guard.verify_entry_before_queue`).

### 13.44 LAN night 2026-12-28/29 execution — Stage −1/0 done in part, order revised by Neon XHigh

Executed (dgx1 only; dgx2 untouched, symmetric redeploy still owed and
recorded as known asymmetry): checkout redeployed `cf47c500 → 499618b4`
(fast-forward after moving one byte-identical untracked collision aside to
`~/upb-runtime/aside-20261228-night/`), key-file SHA-256 verified vs Mac,
fingerprint py3.12.3/torch2.10.0+cu130, STIT `8b9631f3`, budget guard
COMPLETE **230.859/380** (149.141 remaining), disk 341G free, standalone
queue drained at start. Worker CPU smoke: 49 tests PASS (clone_guard +
eosfix + census). Receipts under `reviews/20261229_night/`.

Stage −1 CPU results: Amharic census two-build identical (16,866 rows /
493 speakers exact vs inherited; CH o1+o6 3,187 tokens passes its gate;
**QW = 1 token**; Q value UNFROZEN A1 — census ≠ readiness). KA-VEL2
census (counter validated 99/177/30/18 vs prep2): staged donor pool
exhausted — all 219 kʼ rows already used by KAVEL v1+v2, remaining supply
primary tokens = 0/150; FLEURS ka_ge absent from dgx1 cache and CV-ka
absent → KA-VEL2 BLOCKED-supply until download+rebuild (donor provenance
receipted CC-BY in `ka_donor.receipt.json`). Arabic §d: serving consumes
`prompt_ipa` only as a skip-guard (pinned bundle source); 0/10,074 train
rows carry stress → arm C dropped (provisional on R1.jsonl identity +
ipa-field checks, owed); zipa REF floor NOT run.

GPU Stage 0 (serial, all clone_guard-verified where nc1-generated):
`SA-N28-BATT-D3A3K` raw PASS and `SA-N28-BATT-D3BAR-EMA` PASS —
preserve-panel baselines measured (`stage0/BATTERY_BASELINE.md`):
D3BAR-EMA cap 4.79%, trail p50 0.84 s / p90 6.48 s / >5 s 11.7%;
D3A3K-raw cap 7.45%, p90 7.48 s; yo catastrophic on both (cap 33–42%),
it clean (p50 0.20 s); seed-discordant caps 8–12/94 pairs. S0 parity pair
`E0NONE` (running) + `E1ARMED` queued, plus `EPLAIN` (uninstalled
baseline) added after Neon XHigh showed the pair alone cannot close
gates (i)/(ii); gate (iii) SDPA fidelity (`|(w@v)−real_out|`) still owed
— cursor readouts stay PROVISIONAL until it exists. `BATT-D3A3K-EMA`
canonical baseline and `EB-TRIM-D3BAR-EMA` (E-B end_on_pause prompt-trim
A/B vs battery control; 94/94 prompts trimmed at speech_end+0.08 s) queued.

Independent reviews: upstream audit re-verified all eight PRs (#244
trail-trim debut, #309 bucketing, #311 prompt-trim+period-dropout, #319
min-6 public path, #334 end_on_pause, #353 Dora realign, #394/#397 loader
guards) with 7 corrections to the Dec-17 audit; largest divergences D1
(UPB trains whole files vs upstream last-word+0.2 s targets; SEQTRIM
prevention supported, cure inconclusive) and D3 (serving EOS fires on
CFG-guided z UPB never trains; measured cfg1→2 caps 54→1/100). Historical
negatives audit classified 47 experiments (13 valid-negative, 16 limited,
3 replication warrants R1/R2/R3 all CPU-first). R1(ii) executed: premise
holds in majority form at k=2 both panels, but PT carries a consistent
+13.5pp premature-band excess (inconclusive, n=18) — NEG-06 limited-scope;
R1(i) still owed. Neon XHigh (Helium unavailable in this agy install;
slug `gemini-4-neon-xhigh` verified — substitution declared) verdicts in
`review/NEON_NIGHT_RECONCILIATION.md`.

Revised order (supersedes §13.43 where in conflict): (0-GPU) cond/null/
guided decomposition on existing captures once instrumented traces exist
+ R1(i) + E-C trace count; (1) E-B readout; (2) **M0 vs D3-supervised**
(BCE on `out_eos(z_guided)` at cfg=2 on identical untrimmed data,
2 seeds, 300–500 steps — NOT a parent-only anchor) banking M0; (3) M1
on-manifold reusing M0 after torch port + review + valid S0; (4) Arabic
powered A/B only after CPU gates (R1.jsonl identity, ipa field, zipa REF
floor, frontend trace); (5) fixed-Tv after spec re-review with the
errata controls. **D1 dose-form continuation test KILLED** (reopen only
if D3+M1 fail on Type-A excess silence AND coda-safe aligned trimming
exists; then both-trimmed vs verbatim, never ≤0.25 s threshold tuning).
M2 unchanged (conditional after M1 outcome). GPU spent this night to
receipt time: two preserve baselines (~0.5 GPU-h guard estimates; actual
guard accounting at readout) + S0/E-B queue ~1.0 est. remaining ≈148.
Zero HF publication; Dec-27 deliverables frozen.

Night close-out (executed numbers): guard final **231.267/380**
used (night spend ≈0.41 GPU-h; remaining 148.733). Canonical
D3A3000-EMA baseline PASS (cap 5.85%, trail p90 6.08 s). S0 gates
(i)/(ii) PASS on outputs 3-way (100/100 bit-identical uninstalled vs
disarmed; fixed armed smoke 3/3 with 8,986 real calls after the
free-capture arming defect was found and fixed; synthetic proxy
fidelity 6/6 with a real GQA bug fixed) — in-situ gate (iii) and
full-panel armed re-run still owed, cursor readouts PROVISIONAL.
E-B prompt-trim: valid negative (paired median diff 0.0 s, tails
identical). Arabic powered panel: GEN ≈ REF on recogniser-measurable
classes (pharyngeal 4/6 both), emphatics unevaluable by XLSR and zipa
alike. Next in order: factorial branch-z decomposition entry (design
receipted) → torch port + review for M0 vs D3-supervised → M1 →
Arabic A/B after evaluator for emphatics exists (owner listening or
acoustic measures) → fixed-Tv. KA-VEL2 remains BLOCKED-supply (VE2
CV-ka license/download); AM-EJ1 DESIGN-ONLY (A1).

### 13.45 Permanent EOS architecture window 2026-12-29 — controller frontier measured, torture adoption test running

Owner brief (2026-12-29): bounded generation as a primary architectural
objective (no 5–20 s terminal tails, babble, caps); generation-control
contract with explicit states/invariants; Tracks A–E; keeper §8 fix;
permanent torture battery. Helium XHigh review adopted (layered order:
boundedness controller → D1 target-end hygiene → progress/event
shootout → M1 v2 on-manifold only if shootout fails); upstream audit
extended (pocket-tts-timestamped fork + issue #66) in
`reviews/20261229_night/upstream2/`.

Executed: keeper liveness/heartbeat/safe-renewal deployed on dgx1
(PATCHED, ledger S74-26; live-renewal proof still owed). Track A
CTRL94 paired validation complete (188 gens/arm): native trail>2s
12.77%; v1 controller 0.0% with 2/188 adjudicated content cuts; ONF
6.91% with 1 confirmed cut — RMS-activity frontier, neither config
jointly meets the release bars (ledger S74-25). S0 gate (iii): eager
clone NaN defect found/fixed (NaN-pre-filled KV caches), stop frames
identical 3/3 vs SDPA, strict 1e-3 full-trajectory criterion fails on
en as written (ledger S74-27). Torture battery v1 (308 held-out
items): panel prompt repair (102 rows), OFF/ON R2 evaluation COMPLETE
(616 gens): served trail>2s 0/616 all languages vs native 9.9%
(p99 21.9 s), served p95 1.04 s, adjudicated content cuts 11/616
(1.79%) — TORTURE_SPEC gates (1) PASS, (2)/(3) FAIL: v1 controller
NOT adopted as release fail-safe; frontier confirmed at scale.
No candidate promoted; no HF publication; Dec-27 deliverables frozen.

Order from here: (1) torture readout → adoption decision for the v1
fail-safe (fork-only until then); (2) D1-clean parent + z_cond
monotonic progress/event shootout (Tracks B/C2) pre-registered CPU-first;
(3) M1 v2 (frozen-head, free-running externally-labelled trajectories)
only on shootout failure; (4) Arabic emphatic evaluator or explicit
human-listening gate (recognisers cannot emit emphatic units);
(5) acquisitions (KA-VEL2 supply-blocked; AM-EJ1 design-only) each
through the permanent EOS/retention battery. Budget guard fresh
re-read 2026-12-29T10:20Z: 233.566/380 used, 146.434 remaining
(errata: intra-window 214.676/217.396 readings were a stale
2026-12-24 file read with wrong argv order; corrected in STATE).

### 13.46 C2 shootout executed — negative as tested; representation present-but-unused

The §13.45 order was executed through the shootout: trainer
revision r11 registered (stage C2PROG11; GUIDED10 correctly refused
the C2 checkout twice, 21-file pin after the progress_labels
refusal), Neon-High review with 5 blocking fixes, labeled
D1-clean pools (5323 rows), matched A0/A1 500-step arms, permanent
battery readout. Verdict NEGATIVE for the 500-step TF form:
kill(ii) fired (trail>2s diff −1.06pp CI [−4.26,+1.60] includes 0;
caps 3 vs 4), kill(iii) not fired (flow +1.04%), and kill(i)
measured afterwards — the progress head tracks remaining content
free-running at MAE 0.039 vs clock 0.144, so supervision induced a
real progress representation that stopping behaviour does not use
(heads were diagnostics-only). TF→FR shift remains the central
obstacle (M0/D3/C2 pattern). Next: own-preregistration mechanisms
only — M1 v2 on-manifold EOS supervision, or a head-wired bounded
controller variant — each with frozen falsifiers before training.
Receipts: C2POOL_RECEIPT, C2_ARMS_RECEIPT, C2_READOUT_RECEIPT;
ledger S74-28, G11-01.

### 13.47 Mac-only C3 preparation: progress head given a controller design, not yet stop authority on real audio

Five Mac subagent workstreams completed and coordinator-verified
(2026-12-29, zero SSH/GPU): C3 streaming controller + replay harness
(`reviews/20261229_c3/controller.py`, `replay.py`; presets A–F plus
matched clock control; hard bound, fail-closed uncertainty, bounded
recovery), C2 forensic audit, M1 v2 preregistration, Arabic/temporal
audit, upstream synthesis. Helium XHigh historical adjudication and
Neon High implementation review both completed and reconciled against
source (`reviews/20261229_c3/helium/HELIUM_RECONCILIATION.md`,
`neon/NEON_RECONCILIATION.md`); all six Neon blocking items fixed
(fail-closed signal validation, EOS re-arm, preset-F recovery entry,
−60 dBFS floor documented as a Track-A deviation, serving contract,
12 added pinning tests; suite 35/35 in `test_c3_controller.py`).
Helium's simplification is adopted: LAN priority is **C3-min**
(progress gate + short RMS hangover) after a Gate-0 CPU audit of the
C2CAP-S12 captures decides z_cond vs z_guided readout; ending/EOS
votes are ablation-only until C3-min is measured. Two ledger
corrections from the forensic pass: within-item AUC is degenerate
(S74-30; MAE carries the representation verdict) and the C2 pool
hard-dropped unaligned rows (S74-31; r12 adopts mask-not-drop). The
largest unexplained result in the shootout is now a preregistered
LAN experiment: control arm A0 improved p90 trail 6.26→3.10 s and
caps 10→4 with no progress loss (S74-29, falsifier H3).
Next LAN window is dependency-ordered in
`reviews/20261229_c3/LAN_PLAN.md` (r12 registration + redeploy →
Gate 0 → offline replay → live smoke with OFF parity → held-out
validation; H3 control and M1 v2 stages B+E in parallel; Arabic
A/B DESIGN-ONLY pending provenance and a human emphatic gate).
Budget unchanged: 233.566/380 GPU-h (146.434 remaining). Nothing in
this window ran on a worker; C3 is CPU-VERIFIED/SYNTHETIC-ONLY.

### 13.48 H3 investigation: C0→A0 gain is a pool confound; EOS-aware preprocessing contract v0.1 provisional

Five Mac subagents + Helium XHigh challenge + Neon implementation
review (2026-12-29, zero SSH/GPU; `reviews/20261229_h3/`). Exact
C0→A0 reconstruction: the control arm A0 trained on a pool that was
both D1-retrimmed (1281 rows, trail>0.25 s → cut at speech_end+0.1 s)
and CTC-filtered *pre-pool* (1698 rows rejected outright, against the
preregistered mask-not-drop), with pilot replay-language flag and
donor subset unrecorded. Mac Stage-0a paired recomputation confirms
the gain (−6.91pp trail>2s, McNemar 17v4 p=0.007, not yo-concentrated)
but attribution is a three-way confound; UPB's ramped EMA (~57-step
window at step 500, all replay repeats inside it) adds delivery
variance, and parent retention (1.7e-18 vs upstream 0.606) is recorded
UNTESTED — the drafted A0-raw falsifier for it was logically invalid
and is withdrawn (errata appended to PREPROCESS_AUDIT). Silence-prior
analysis: strong form refuted only relative to uncalibrated STIT
`speech_bounds` ends (verified in STIT source as an energy estimate,
not VAD); ordinary targets keep full tails as flow targets with EOS
positives diluted ~1:70–97 at weight 0.1. Permanent EOS-aware
preprocessing contract implemented as a fail-closed validator
(`preprocess_contract.py`, 24 tests; Neon ACCEPT WITH FIXES applied,
Helium amendments pinned: STIT-only corroboration, masked-row
quiet-final verification, sample-level trim provenance) — status
**provisional v0.1** until H3 attribution and per-language detector
calibration. Arabic/Italian preprocessing hypotheses mostly
code-closed against (no loudness stage; edges-only trim); the shared
first discriminator is the checkpoint `config.json` read (T0/P1).
LAN_PLAN step 5 rewritten to Helium's Stages 0–3 (preflight hard
gate → gen-only probes fused with Gate-0 → L2 first for the pure
`A0 − L2` trimming contrast → one contingent arm; happy path
≈0.85 GPU-h); M1 v2 stays sequenced after H3. Ledger S74-32/33.
Budget unchanged 233.566/380 GPU-h.

### 13.49 EMA audit: delivery-only ramped EMA, retention 1.7e-18 at acquisition forks; no causal role in trough/degradation

Mac-only (2026-12-29; `reviews/20261229_ema/`). Exact kernel
derived and test-pinned (`ema_diagnostics.py`, 51 tests): fresh
500-step fork parent contribution 1.669e-18 (ESS 106, mean age ~50)
vs fixed-0.999's 0.6064; true resume from step 3000 keeps 0.2504.
History: ramp born with EMA in `0e369e68`, never changed; Mixed era
had no EMA (raw delivery). Shadow never feeds training in acquire3;
C2 heads sit outside EMA. Evidence inventory: exactly one clean
paired RAW/EMA readout exists (D3A3000@3000 trail>2s −6.38pp,
seed-11-only; caps null); no paired retention/phonetic RAW-EMA
evidence exists anywhere. Helium verdicts adopted: early trough
untestable-as-stated/implausible-as-lag; late degradation
IMPLAUSIBLE (RAW@4k worse than EMA@4k in every cell — EMA mitigates);
EOS instability plausible only as secondary variance modifier;
simultaneous-gain delivery implausible for parent-interpolation
policies. LAN_PLAN gains Step 5b (E0 fused into P1, E-hist gen-only
reads of French/PV/N2 RAW checkpoints before any EMA arm, E3 deferred
to a calibrated r12 fork). No trainer policy changed. Ledger S74-34.

### 13.50 EOS by construction: H-v0/I-v1 withdrawn under Neon challenge; M-R2 adopted (R_cap+ Tier-1, G-50Hz-v2 Tier-2)

Mac-only architectural round (2026-12-29; `reviews/20261229_arch/`).
Helium round-1 ranked its own H-v0 (content-velocity ODE + Kalman
fusion + verifier) first and I (remaining-IPA-queue cross-attention
backbone, EOS deleted) third. Neon XHigh falsified H-v0 on
source/math (zero-inflated velocity target, unconstructible mode
labels, missing covariance, ratchet, fail-open tail, zero added exit
capability over G) and I as a Pocket migration (alignment machinery
destruction, RoPE/CFG asymmetry, alignment dependency); Helium
conceded point-by-point and withdrew both. Converged candidate
**M-R2**: Tier-1 C3-R_cap+ (capped-remaining-phones label at constant
1/12 end-resolution + fraction head for divergence + dual-regime
hangover + babble guard not conditioned on the ending head +
`out_eos` removed from the stop path) and Tier-2 G-50Hz-v2 decoupled
known-text verifier (Viterbi LLR, acyclic tracks, monotonic latch,
OOV wildcard). Coordinator DP prototype measured one more defect in
G-as-drafted: CTC phone-skip is free (zero-duration), making clean
omissions invisible to LLR and posterior alike — priced via a
minimum-duration `kappa_skip` prior in all tracks. Implemented and
tested this window: controller preset R, `capped_remaining` label,
`g50_dp.py` prototype (174-test Mac suite green). LAN_PLAN Step 6b
sequences Tier-1 frozen probe after Gate-0 (~0.3–0.5 GPU-h) and
Tier-2 offline falsification before serving (~1.5–2.5 GPU-h est.);
I-v2 clean-room deferred to an owner budget decision. Ledger S74-35.
Budget unchanged 233.566/380 GPU-h.

### 13.51 M-R2 consolidated: end-to-end protocol, DP v2 brute-force verified, validation ladder Stages 0–5

Mac-only (2026-12-29; `reviews/20261229_mr2/`). The M-R2 protocol is
now specified end-to-end (`MR2_PROTOCOL.md`): signal matrix,
mandatory-for-success rules per tier, out_eos with no authority,
continuous-DP run policy (prefix-filter argument: gating Tier-2
destroys path history), Mimi temporal facts verified in upstream
source (SEANet hop 320 → 75 Hz encoder embeddings, stride-6
downsample to 12.5 Hz latents; genuine 50 Hz-class information lives
in the decoded waveform and decoder-side 75 Hz activations, never in
interpolated latents), training contract (Tier-1 detached re-probes,
frozen Tier-2 with drift gates + recalibration-on-retrain + hash
pinning, IPA parity pin, negative VAD regimes, Track-C
diagnostic-only) and the permanent-resolution contract (hard
boundedness vs empirical completeness, coverage floor so a
FAILED-everything controller cannot pass). Helium+Neon reviews of
the DP prototype found and the rewrite fixed: wrong CTC transition
graph (skip charged on phone→phone arcs, geminates mergeable), a
latch any single omission dilutes past after 0.54 s, a shadow track
with no back-edge false-firing on clean speech after ~26 phones,
per-frame OOV wildcard pricing that pays users to skip long OOV
phones, and Tier-1 preemption of Tier-2 verdicts in the controller.
DP v2 (`g50_dp.py`) is exact against brute-force path enumeration
(<1e-9 on Viterbi max and Forward end-logsumexp), geminate-safe,
backtrace-latched (zero non-OOV skips, OOV occupancy, per-word/
window/mean floors); controller preset M2 integrates Tier-2
fail-closed with failover semantics. Suite 236 Mac tests green.
LAN_PLAN Step 6b rewritten as validation ladder Stages 0–5 (Gate-0 →
C3-min smoke → R_cap+ probe → G offline falsification → integrated
M-R2 vs native/RMS/C3-min → acquisition survival). Ledger S74-36
(PATCHED, not VERIFIED: thresholds uncalibrated, no trained
emissions). Default inference path unchanged; preset M2 opt-in.
Budget unchanged 233.566/380 GPU-h.


### 13.52 Final Mac-only overnight preparation (2026-12-29, Tracks A–F)

M-R2 is now integrated opt-in serving code, not just a protocol:
`runtime/cpe/neon_cpe/serving_mr2.py` (OFF delegates to the bridge
bit-exact; ON mirrors the loop with per-frame controller steps,
per-frame verifier feeding, receipts with termination
reason/source/completeness). Neon XHigh reviewed the actual
implementation: ACCEPT WITH FIXES, 11 blocking items (B1–B11) all
fixed pre-commit and re-tested (native-EOS authority opt-in,
verifier lookahead removed, unstepped drain yield removed,
finiteness before EOS logic, fail-closed controller loader,
2D-input and T==0 verifier guards, bench path sanitized).
Tiny-verifier bench (Track B): gru64 cheapest contextual candidate
(29,250 params, 1.44M MACs/s, 256 B/stream); feasibility only,
zero accuracy claim. Track C (universal phonetic verifier):
Helium XHigh NO GO for feature certification — marginal features
do not certify joint phone identity; U* needs categorical-group
redesign; emphasis scoring belongs post-alignment on (k,k+1)
pairs; revised 0-GPU-h probe queued behind the Stage-3 RT cache.
Helium also found two g50_dp.py bugs (OOV occupancy without VAD;
_word_llrs off-by-one) — fixed with regression tests. Track D
timestamps remain diagnostic-only until emission validation.
Overnight LAN runbook F0–F8 appended to
`reviews/20261229_c3/LAN_PLAN.md` (preflight hard gates incl. P1
checkpoint-config read and r12 registration, Gate-0, C3-min smoke,
H3, E-hist, R_cap+ POC, G calibration, integrated evaluation).
Status: CPU-VERIFIED (stubs/synthetic), NOT empirically validated;
default public inference unchanged; budget 233.566/380 GPU-h.

### 13.53 Overnight LAN 2026-12-29/30 — Gate-0 H1 fired, R_cap+ POC, H3 trimming credited, monitor fix

- **Gate-0 v2** (CPU, C2CAP-S12): fractional progress head separates pauses
  (pause-FT 0 grounded, dip 0) and beats causal clock pause-vs-terminal
  (paired ΔPR-AUC CI [+0.0026,+0.0355]) but windowed completion recall caps
  at 94% (τ=0.07) → **H1 fired permanently** (Helium adjudication): C3-min
  stop authority denied; dev replay retained as baseline-to-beat.
- **R_cap+ POC** (capped k=12 label, A1-matched, r11): battery ≈ A1 (all CIs
  include 0 vs A1), better than A0 only on trail>5s; torture OFF caps
  0.65% vs D3A3000 3.08%. Capped audit: terminal MAE .0139 vs frac .0322,
  pooled PR-AUC .956 vs clock .892, windowed recall still ≤94%.
- **M1 v2 head-level**: FR fine-tuning improves held-out FR MAE and dev
  replay (C@τ0.05 complete .952, cut 0) — rank-1 candidate is FR-heads
  wired into the controller on a powered locked panel (Helium), gated on
  live-smoke OFF parity.
- **H3 Stage-2**: L2 (A0 rows, untrimmed audio) vs A0: +7.45pp trail>2s
  (108% of verified C0→A0 gap) → terminal trimming credited; preprocessing
  contract direction supported.
- **Autonomy P0**: agent wake starved by downstream awk buffering (server
  pipeline healthy throughout). Fixed with unbuffered qwatch v2 + delivery
  smokes (initial lines, SIGKILL stream_ended) and keeper fail-closed on
  unreadable queue. Rules persisted in AGENTS (autonomous supervision).

### 13.54 Overnight LAN 2026-12-30 — FR-head live smoke parity, locked torture queued

- FR-wired live generation is now parity-clean: after fixing the FR head
  device placement and gating FR authority off the evaluator's 60-frame
  parity probe (`max_frames > 60`, same guard as the RMS controller), ON3
  passes with parity frames [34,34] and latent diff 0.0, exactly like OFF.
  All 12 smoke items stop via `controller_fr_progress` with latent prefixes
  identical to OFF up to the stop. Completeness remains unverified by the
  smoke itself.
- Server-side OFF torture readout (RCAP vs D3A3000, 616/arm): cap rate
  0.65% vs 3.08% and max trail 3.52s vs 5.52s favour RCAP, but paired
  trail>2s is +1.22pp with CI including 0 — mixed, not an EOS improvement
  claim.
- Locked FR torture queued on DGX1 (A1, 308 items, seeds 11/29): OFF/ON
  pairs plus a deterministic server-side readout entry, so scoring does not
  depend on agent wake-up. Gate interpretation waits for that readout
  (served trail, cut proxy, reasons by language); no threshold changes.

### 13.55 Overnight LAN 2026-12-30 — FR authority falsified; RMS12+veto8 locked eval

- **Locked FR verdict (616):** served trail perfect (max 0.56s, gt2 0) but
  cut3 18.51% — FR fractional-head stop authority at tau=0.07 is falsified.
  Cuts are exposure-independent (train/test/never 21.7/20.0/17.3%).
- **Root causes measured:** CTC unmapped dropout removed 11/12 xh training
  items (clicks); regularized/asymmetric/MLP refits under item-grouped CV
  do not rescue crossings (14.5–22.9%, same en items fail); attention
  text-cursor AUC 0.66 at pause-vs-terminal decision frames (< 0.80 kill).
  Helium XHigh (#4): HOLD backbone adaptation; fix readout/labels first.
- **Next candidate:** Track-A RMS hangover=12 frames (0.96s) with guided-EOS
  veto at -8, no absolute floor — selected by exact live-algorithm replay
  on dev captures (cut3 0/188; dev captures contain no >=0.96s internal
  pauses, so locked fresh-seed evidence is required). Live smokes RMS10/
  RMS12 PASS with bit-identical prefixes vs native OFF47.
- **Locked eval queued:** native OFF baselines seeds 47/71 PASS; RMS12 ON
  seeds 47/71 + server-side paired readout. Kill criteria: any
  FAILED_BOUNDED/NUMERICAL, served trail>2s rate >0.5%, or cut3 >2.5%.
  No threshold changes after seeing results; EOS remains unresolved until
  this readout passes.

### 13.56 Overnight LAN 2026-12-30 — RMS12 eval PASS on A1/RCAP; absolute-floor arm fails; v2 relative floor

- RMS12+VETO8 (hangover12, guided veto -8) passes the locked kill criteria
  on A1 seeds 47/71 (gt2 0/616, cut3 1.30%, no FAILED_BOUNDED) and on RCAP
  seeds 11/29 (gt2 0/616, cut3 2.11%). Neon XHigh review #2 confirms the
  numbers but places **HOLD for default serving**: median-collapse on
  non-zero silence floors, odd-frame stale veto release, max_frames<=60
  bypass, unverified streaming parity; CTC "0/8 damaged" downgraded to
  "0/8 missing sentence content" (2 rows clip 0.4-0.8s active tails).
- Controller fixes landed in the eval harness (configurable absolute/
  relative RMS floor, fresh-frame gating, try/finally capture cleanup).
  The **absolute -60dB floor arm fails** the locked proxy gate
  (cut3 3.41% > 2.5%) despite complete CTC transcripts on sampled cuts.
- Measured Mimi silence RMS ~3e-4 (-70dB) motivates candidate **v2**:
  hangover12 + guided veto -10 + relative floor 0.02xpeak (identical cuts
  to no-floor in exact replay; enter threshold above silence noise by
  construction). Locked v2 eval queued fresh seeds 83/97 (A1) plus
  RCAP/D3A3000 cross-checkpoint, each with server-side paired readout.
  Default-serving promotion still gated on the adversarial short/long-
  pause panel on the real serving path; native EOS repair (Track C)
  remains the open backbone problem.

### 13.57 Overnight LAN 2026-12-30 — final ledger of the night

- **Keeper renewal verified across a real expiry boundary:** worker
  expired 05:10Z with an entry finishing PASS at 05:10:34 and work
  pending; keeper cron restarted the worker at 05:20:01Z (new pid,
  expiry 13:20Z) and dispatched the pending entry. ~10 min idle gap
  (cron cadence), zero work lost. P0 monitoring failure class closed
  for this path; entry-creation dispatch bug (Mac-JSON readout entries
  failing with WORKER_EXCEPTION KeyError) remains as an operational
  defect — readouts were recomputed deterministically on CPU.
- **EOS outcome:** native EOS not repaired. FR fractional-head authority
  falsified (18.51% cuts). Serving controller v2 (hangover12, guided
  veto -10, relative RMS floor 0.02xpeak, fresh-frame gating) passes
  locked gates on A1 seeds 83/97 and RCAP, fails the proxy gate on
  A1 seeds 101/103 (yo-degeneracy-driven; non-yo 1.08%) and on D3A3000
  (5.03% + 1 explicit bounded failure; CTC-adjudicated content complete).
  Combined A1 v2: served trail>2s 0/1232 generations. Adversarial short
  panel passes (no hangs). Promotion to default serving remains gated
  on real-bridge integration plus long-pause/CFG strata (Neon HOLD).
- **Next highest-value actions:** (1) integrate v2 logic into the real
  serving bridge (controller.py preset lineage) with the relative floor
  and fresh-frame gating, then locked eval on the serving path;
  (2) register a content-based cut gate (CTC/PER adjudication) for future
  panels instead of the OFF-agreement proxy; (3) Track C prevention:
  end-aligned realized-progress supervision + H3 preprocessing contract;
  (4) fix queue entry creation for readout entries; (5) authoritative
  budget reconciliation from guard files (est. ~237-238/380 used).

## 14. Handoff 2026-12-30 (evening autonomous session; start here)

Authoritative detail lives in the receipts named below (local-only
`reviews/20261230_next/` unless marked public) and in `STATE.md`'s
2026-12-30 evening section; ledger ids S74-62…66. Budget at handoff:
**258.681/380 used, 120.819 remaining** (after 0.5 h stage reserve,
`standalone/budget.py` 18:39Z). DGX1 queue empty, no active processes.

### 14.1 Verified findings (MEASURED + independent review)

- **Keeper wake (S74-66, public `cbb93e58`/`c6183005`):** qadd wakes the
  lane keeper on append; controlled dead-worker/expiring-worker recovery
  demonstrated (single worker, no lost entries). `KEEPER_RECEIPT.md`.
- **Frozen stop heads (S74-63):** on uncensored captures with validated
  unconstrained-CTC labels (splice gate PASS), a frozen BCE-window linear
  head is indistinguishable from native EOS at A0-calibrated frozen
  τ*=−7.88 (identical cut3/trail on L2/ABS complete strata, McNemar
  discordant 0–2); clock_ipa frozen is decisively worse (trail 32–35%).
  Serving τ=−1 is far from frontier-optimal on complete strata
  (τ≈−7.9: trail 0–1.5% vs 18–25%). Helium delta: CONDITIONALLY
  CONFIRMED offline. `PROBE3_RECEIPT.md` (CORRECTION + probe3d sections).
- **P2 G1-lite (S74-65) — the surviving positive direction, bounded:**
  fv2 features predictable from frozen XLSR acoustics for unseen BASE
  phones (LOPO cos 0.844 vs 0.563 global-mean, 0.813 centroid-NN; 32
  phones). Explicitly NOT acoustic generalization in general: retrieval
  top-1 is 0.219 (neighborhood-level only), emphatics/clicks unassessed
  (XLSR alignment blind to them, G0 FAIL), no host holdout/twins. Full
  G1 owed before any certification claim.

### 14.2 Invalidated / retracted (do not reuse as evidence)

- Probe2 entirely (S74-62): right-censoring + leakage + forced labels.
  v1 L_FP collapse = gradient sign error (fixed; objective not falsified).
- Probe3 first run (peaks-only τ grid → AUF artifact: native/clock
  AUF=1.0 contradicted their own operating points; "BCE-allpost harmful
  trail 52–57%" and "head decisively beats native" both RETRACTED with
  the exact-grid rerun). All first-run numbers are void.
- L_FP superiority over BCE-window: not shown (CIs cover 0, cold K3/K4
  and warm-from-BCE-win included); deprioritize L_FP on simplicity —
  equivalence is NOT established (CIs wide).
- H3 trimming as a general/permanent effect: seed-23 measurement stands
  single-seed only; generalization and contract-promotion claims are
  retracted until F6 certification + replication pass (§14.3).

### 14.3 Negative / inconclusive results

- **H3 seed-29 replication (S74-64):** trimming effect did not replicate
  (RAW frames −4.26pp CI[−10.6,+1.6]; EMA +2.66pp opposite sign;
  aggregate INCONCLUSIVE). H3 stays single-seed evidence; permanent
  preprocessing contract blocked (also F6 open). `SEED29_RECEIPT.md`.

### 14.4 Open hypotheses (undecided, with the deciding test)

- H-A: native τ retuning (≈−7.9, maybe with debounce) is a safe serving
  improvement. Decided by: F6 human anchor + live closed-loop shadow
  test (pause/quiet-final strata, incomplete items, >30 s, new ckpts).
- H-B: frozen head/native signal tracks content vs clock. Decided by the
  same shadow test on rate-outlier + internal-pause strata (offline:
  both track; pause n≈11/arm thin).
- H-C: fv2 factorized emission beats closed-class for emphatics/clicks.
  Decided by full G1 (log-mel probes, plain-base alignment, host holdout).
- H-D: H3 trimming is a real but seed-variable effect. Decided only with
  F6-certified detectors + more seeds (owner budget decision).

### 14.5 Candidate next actions + binding pre-execution gate

**Owner listening gates promotion/release only. It is NOT a blocker for
independent research** — Candidates A/B proceed on their own evidence;
do not idle the research line pending the verdict.

- **Candidate A — live threshold-retuning shadow test (cheapest
  decisive).** Closed-loop, passive logging; arms τ∈{−1, −7.9 frozen,
  −7.9+debounce} × frozen bce_win shadow. Panel adds internal pauses
  ≥0.3–1.0 s, quiet finals, incomplete-prone prompts, >30 s, multiple
  seeds/prompts. Pre-registered gates on ALL strata incl. incomplete:
  pause false-stop, quiet-final clip, trail>2s, never_stop, worst-lang.
- **Candidate B — full compositional acoustic verifier (G1→G2→G3,
  CPU-first).** Full G1 host-transfer (kill: held-out-host AUROC <0.80;
  plain-base alignment for emphatics/clicks; reconcile `sˤ` cell), then
  G2 disjoint-DEV calibrated rehearsal, then G3 whole-path latency.
  No 8–20 GPU-h training before G1–G3 pass; V-B factorized fv2 emission
  redesign only after.
- **Candidate C — F6 human anchor (parallel, owner-paced).** Blocks
  promotion/certification, not research (spec in
  `F6_CALIBRATION_RECEIPT.md`).
- **Candidate D — H3 contract decision** only after A/B/C evidence +
  retention gates; no silent promotion.

**Pre-execution gate (binding; post-result review is not a substitute).**
Before any run >1 GPU-h or >1 h CPU, recorded in the receipt: (1)
independent mathematical review (Helium XHigh: formulation, metrics,
kill/keep written pre-results); (2) independent implementation review
(Neon/Helium reading actual code+tests: leakage, causality, censoring,
grid sufficiency, denominators); (3) finite-difference gradient checks
incl. boundary/extremes/parameter grads + sign-flip mutation must fail;
(4) end-to-end smoke through the real path at tiny scale (entry →
clone_guard → dispatch → readout files read; exit 0 ≠ pass), plus label
audit gates (splice etc.) green BEFORE the full run. Unpassed = 
PROVISIONAL regardless of results (probe2/probe3 lesson: never spend
GPU discovering CPU-catchable defects).
Rules unchanged: DGX1 only for UPB GPU; manifest-first private sync;
clone_guard on every entry; no default-on promotion, no HF publication,
no locked-gate edits without owner GO. Checkpoints: seed-29 arms and
CAPU captures under DGX1 `exp/nc1/` (`N28C2A0-S29`, `N28L2-S29{,S485}`,
`N28{A0,L2,ABS}CAP30U`); staging scripts `staging-next30/` (hashes in
receipts). HANDOFF.md at repo root is the one-page entry point.
