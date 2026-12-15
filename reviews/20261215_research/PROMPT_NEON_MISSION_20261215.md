You are Neon High (gemini-4-neon-high, effort high), independent ML/scientific co-investigator for UPB. Read-only: do not edit, run, queue or authorise. Confirm the END OF INPUT marker and file count first. Classify facts vs hypotheses; attack weak assumptions; propose your own mechanisms and experiments, not only reviews of ours.

MISSION CONTEXT: UPB's binding objective is one universal, compositional, controllable phonetic backbone learned from few representative languages - acquire new languages/traits with minimal (ideally zero) training when capabilities are present, retain, compose on unseen hosts, reuse across voices. UPB-7 (generation 0) and G1 (7 languages) are proof-of-concept anchors, not the destination. UPB100 is a research direction, not a promised result. Mixed23 is a historical comparator only, never the architecture. A +200 GPU-h envelope is authorised (380 cumulative, ~117 used); HF publications remain owner-GO.

MEASURED STATE (inlined receipts): French acquisition essentially complete by 250-500 steps (PER 0.104-0.115 vs parent 0.351, floor 0.178), degrading by 4k in RAW and EMA both seeds; Kabyle q consolidates 0.121 (parent) -> 0.576 (2k) -> 0.73-0.85 (4k); parent-panel retention intact at 500, mildly degraded at 4k; G1 text audit: every consonant feature pair has effective hosts 1.0-1.8 and ZERO valid held-out consonant composition cells, vs 20 valid held-out vowel cells; Probe P2: encoder output retains base identity after modifier projection in parent and acquired checkpoints alike (collapse is downstream); EOS/CFG: guidance is load-bearing for stopping (cfg=1: 54% caps). B1 (replay composition screen) is training now.

QUESTIONS:
1. ANCHOR INVESTMENT: design the measurement that decides continue-W2 vs new anchor from the English foundation. Specify measurable triggers/kill criteria both ways (retention ceilings, host-collapse from patching, vowel-cell composition, titration cost curves 100/250/500 steps per trait), and how to estimate marginal acquisition cost as a function of anchor host coverage BEFORE paying for a new anchor.
2. MARGINAL-VALUE SELECTION: critique/formalise selection of languages and samples by marginal phonetic information (modifier host coverage >=3, feature combos, phonotactics, prosody, speaker/acoustic diversity) over hours/counts. Propose the objective, a retrospective validation on existing G1/continuation data, and one prospective micro-pool experiment.
3. UPB100 PATHWAY: in-hull vs out-of-hull triage (zero-training diagnostic pass), lightweight language profiles vs backbone updates, cumulative ordering and consolidation (task-vector merges/patching), and what breaks first at scale (EOS caps by speaker/language already observed).
4. STAGED VISION: UPB -> multilingual phonetic ASR -> temporal-controller GRU -> composable multilingual S2S. Sanity-check this architecture direction against alternatives (direct S2S with phonetic bottleneck, diffusion/LLM controllers). For each stage: entry criteria measurable from UPB, exit criteria, principal risks. No implementation is authorised now - design only.
5. YOUR OWN AGENDA: the three highest-information experiments you would run next year toward this mission, rejecting any of our current directions you judge wrong, with budgets and falsification rules.

END OF INPUT follows the inlined files.

===== FILE: PLAN_SECTION0_MISSION.md =====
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


===== FILE: ECOSYSTEM.md =====
# UPB, STIT and mynah-s2s: responsibilities and interfaces (owner's decision, 2026-12-12)

> **Pins and installed revisions: `docs/PINS.md` is the canonical record (13 December 2026). Where a revision, pin or "installed" statement below differs from it, this file is historical.**

Three independent repositories. One implementation per function; a second copy is a defect. A fresh agent starting in
any of them finds the other two here. The same table is in STIT (`docs/related-projects.md`) and in mynah-s2s
(`docs/related-projects.md`).

| repository | owns | canonical entry points |
|---|---|---|
| **UPB** — https://github.com/mynah-org/upb | phonetic representation learning; training and acquisition; the phonetic encoder's architecture; research checkpoints; model consolidation and releases | `AGENTS.md`, `STATE.md`, `FINDINGS.md`, `docs/INDEX.md`, `docs/RELEASE_POLICY.md` |
| **STIT** — https://github.com/mynah-org/mynah-stit | reusable phonetic and acoustic analysis; evaluator calibration; identity and modifier measurements; dataset and supervision integrity; completion and EOS diagnostics; regression and evaluation tooling | its `AGENTS.md`, `docs/capabilities.md`, `stit capabilities` |
| **mynah-s2s** — https://github.com/mynah-org/mynah-s2s | runtime integration; streaming inference; serving and performance; duplex speech-to-speech | its `README.md`, `docs/architecture.md`, `docs/running.md` |

## STIT is a general toolkit; UPB runs two tracks on it (owner's direction, 2026-12-12)
STIT is model-agnostic speech analysis for real datasets AND generated audio: provenance, integrity, quality and
redundancy; phonetic and articulatory coverage; speaker, context, acoustic and prosodic diversity; silence,
segmentation, alignment and completion; objective-driven selection under an audio-hour budget (acquisition sets,
replay sets, matched random baselines); calibrated measurements and regression testing. External recognisers,
aligners and DSP tools stay behind its versioned runner interfaces with their calibration limits. It grows
incrementally from concrete experimental needs — no new framework.
UPB consumes it for Track S (supervised continual learning: `docs/SUPERVISED_TRACK.md`) and Track C
(compositionality: `docs/NEXT_CYCLE.md`) and for the promotion gates of a generation. Every evaluation limitation
UPB finds is a candidate STIT improvement; every validated STIT improvement reaches UPB and mynah-s2s at a pinned
commit. STIT `main` holds `stit.identity` (absolute identity with deletion accounting; the UPB identity tools'
successor) and `stit.select` (budgeted coverage selection with profiles) since 2026-12-12; both were corrected after
independent reviews on 2026-12-13. **The commit UPB uses today is named in `STATE.md`** (one place; a document
that quotes another commit describes the run it reports).

## Interfaces (explicit and versioned; no implicit cross-repository execution)
| from → to | interface | version today |
|---|---|---|
| STIT → UPB | STIT is installed as a package at a recorded commit (`standalone/install_stit.sh`; never imported from a sibling checkout); every job records the commit | new work: `main` @ `986d853`; historical R9 / R10 readouts: `ff68d3d` (kept, pinned, never updated in place) |
| UPB → STIT | a measurement that is not specific to one UPB experiment moves to STIT as a capability with fixtures, a calibration record and a regression case; UPB then calls STIT | candidates listed below |
| UPB → mynah-s2s | ONLY a published release (`docs/RELEASE_POLICY.md`): inference export + model card + reproducible inference example + the IPA input contract. The runtime never reads UPB's training tree | G0 (`pocket-tts-upb` `v0.1.0`): its minimal script uses the runtime's phoneme serving code with the Mixed23 backbone. G1 (UPB-native): no release; a loader for a backbone trained with the UPB encoder is not built in the runtime |
| mynah-s2s → UPB | nothing at run time. The phonetic feature schema (`upbn/schema_v3.py`) is the reference the runtime's G2P tables are checked against | schema v3 |

## When UPB exposes an evaluator limitation
Ask: is the fix reusable for another model or language? If yes it belongs in STIT. State of 2026-12-12:
| UPB-side tool or finding | reusable? | action |
|---|---|---|
| identity rule on recogniser posteriors, speaker-disjoint calibration (`experiments/r9/next/identity_calib.py`) | yes | **IN STIT** since `04d042e` (`stit.identity`: one against the rest, deletion accounting, negative controls, joint reading); UPB's script stays for the readouts made with it until the STIT pin is raised and the readouts are re-run |
| joint reading "marked AND identity" with twin false alarms (`joint_table.py`) | yes | **IN STIT** (`stit.identity.joint`) |
| spectral audit at token positions (`acoustic_audit.py`); every rule failed calibration | partly | STIT calibration case "acoustic place / sibilance rules rejected on Kabyle" (a recorded negative) |
| the q\|k pair probe marks tokens the calibrated rule does not judge q | yes | STIT regression case for the q\|k cell |
| completion rule that fails its controls on Kabyle | yes | the completion control set as a STIT capability (`docs/NEXT_CYCLE.md`, stage 4) |
| ħ\|h: too few plain h tokens to calibrate | data | a larger real-speech h set before any ħ statement |
The capability matrix: `docs/STIT_CAPABILITY_MATRIX.md`.

## Historical pins (never rewritten)
The evaluator bytes (`e1108354…`), the Kabyle probe scorer (`c9eca6c9…`), trainer revisions 3 / 4 / 5 (source lists
`3195989e…`, `b007b630…`, `473ee7de…`), STIT `ff68d3d` for the R9 / R10 readouts. Details: `docs/boundaries.md`,
`docs/reproducibility.md`, `docs/STANDALONE.md`.

## Cross-repository development workflow
A change that touches more than one project is made as separate, independently reviewed commits, in this order:
1. **Measurement first.** A reusable evaluator, calibration or integrity check is added to STIT with fixtures, a
   calibration record and a case; STIT's own tests pass without the other two repositories.
2. **Research second.** UPB raises its recorded STIT commit, re-runs the affected readouts and appends the new
   verdicts beside the old ones (a metric change is a new version; old verdicts stand).
3. **Release third.** UPB publishes a versioned release (inference export, model card, inference example, input
   contract). Research checkpoints never cross the boundary.
4. **Runtime last.** mynah-s2s adds or updates a loader against the published release tag only.
Rules: no import from a sibling checkout; no copied implementation (a second copy is a defect: move it and pin
it); every cross-project reference is a commit or a tag, never "latest"; each repository's tests and documents
must make sense to an agent that has only that repository.

===== FILE: R0_PARENT_RETENTION_20261215.md =====
# R0 parent baseline + retention closure — 2026-12-15

Status: `PROVISIONAL` (operational PASS; scientific promotion still requires
the codec/Gate-2 closure and Neon interpretation). Zero training. Parent
generations are inference-only on checkpoints already pinned in
`R0_PRELOCK_RECEIPT_20261215.md`; panels are the frozen R0 French (n=100)
and Kabyle (146 items / 33 q / 41 k tokens) panels.

## Encoder pin resolution (per checkpoint)

| checkpoint family | training-time encoder source | generation pin used |
|---|---|---|
| FX3/FX3b, K0L/K0Lb continuations | `e01aa348…` | `e58f996` (R0R5, PASS) |
| W2-HYBRID parent | `6e078808…` | `16ceef2` (R0P7) |

R0P6 (parent at `e58f996`) failed closed with CONTRACT_VIOLATION and is
preserved as a technical failure; R0P7 at `16ceef2` passed generation on
dgx (FR) and dgx2 (FR RAW, peer checkpoint file, SHA-256 prefix
`0eedf70c…` = W2 index). Queue SCORE entries for R0P7 did not execute
(dependency BLOCKED / worker exception); scoring was completed manually
with the same validated wrappers (`preserve_score.sh` SHA `d23ad76b…`,
Kabyle `run.sh score`), so no generation was repeated.

## French: parent vs continuations (EMA, matched panel, seed 11)

Corpus PER (real-speech floor 0.178, cap rows in parens): parent W2
0.351 (2/100); FX3 500/2k/4k = 0.104/0.109/0.144 (1/1/1);
FX3b 500/2k/4k = 0.105/0.109/0.143 (1/2/4).

Paired per-sentence change (STIT paired v3, candidate − parent, 100 units):

| comparison | mean ΔPER | 95% CI |
|---|---:|---|
| FX3-500 − W2 | −0.2472 | [−0.2623, −0.2319] |
| FX3-2k − W2 | −0.2397 | [−0.2553, −0.2235] |
| FX3-4k − W2 | −0.1911 | [−0.2207, −0.1492] |
| FX3-2k − FX3-500 | +0.0075 | [−0.0013, +0.0168] |
| FX3-4k − FX3-500 | +0.0561 | [+0.0272, +0.1015] |
| FX3b-2k − FX3b-500 | +0.0073 | [−0.0028, +0.0184] |
| FX3b-4k − FX3b-500 | +0.0717 | [+0.0223, +0.1433] |

Paired files (worker-local): dgx `paired_parent_fr_dgx.json`
SHA-256 `8a2ddce6…`, `paired_fr500_dgx.json` `2249cd0b…`; dgx2
`paired_fr500_dgx2.json` `d719ba10…`.

Reading: the parent cannot realise the French panel (0.35 vs floor 0.178);
500 steps of continuation already reach 0.104–0.105 — below the
real-speech floor, which forbids a naive "acquisition complete" claim
(speaking-rate/active-duration covariate required, see R0R5 readout).
2k adds nothing detectable over 500; 4k degrades significantly in both
seeds. Retention on parent languages is **not** measured by this panel
(it is the French target panel); historical continuation readouts reported
parent PER preserved on calibrated languages, still to be re-closed under
the current contract before any promotion.

## RAW vs EMA (parent, French)

Parent RAW (dgx2, peer checkpoint): corpus PER 0.368, cap 6/100;
per-sentence mean 0.3738 vs FX3b-2k EMA 0.1127 (Δ +0.2611). Parent EMA
per-sentence 0.3527. RAW continuations were not generated in this closure;
RAW checkpoint state exists (`model` + `ema` keys verified by mmap key
listing on FX3-500), so a RAW/EMA discriminator cell is feasible when the
next training block is designed. This readout does not separate RAW/EMA
for the continuation arms themselves.

## Kabyle: parent vs continuations (calibrated q|k cells, validated, AUC 1.0)

| arm | q judged marked (33 tok) | k judged marked — false alarm (41 tok) |
|---|---:|---:|
| W2 parent EMA 8k | 0.121 [0.029, 0.242] | 0.024 [0.000, 0.081] |
| K0L EMA 2k | 0.576 [0.419, 0.742] | 0.000 |
| K0Lb EMA 2k | 0.576 [0.429, 0.742] | 0.024 [0.000, 0.081] |
| real reference | 1.000 | 0.000 |

Acquisition over parent ≈ +0.455 q-recall at unchanged false alarm.
Parent probe rescored artifacts: dgx `R0P7-W2-KAB-EMA` probe/tokens
(2026-12-15, manual `run.sh score`, rc=0).

## Gate-0 CPU forensics (STIT pinned `8b9631f`, existing WAVs, 0 GPU-h)

Energy-estimate instruments (`stit.speech_bounds` + `stit.acoustic`, not
calibrated VAD), same 100-item French panel and references:

| arm | effective speech mean (s) | trail mean (s) | phones/active s⁻¹ | RMS dBFS mean |
|---|---:|---:|---:|---:|
| Real FR | 11.43 | 0.42 | 8.27 | −26.18 |
| W2 EMA parent | 8.77 | 1.09 | 10.85 | −27.58 |
| FX3 500 / 2k / 4k | 8.67 / 9.06 / 9.24 | 0.58 / 0.68 / 0.68 | 10.92 / 10.49 / 10.34 | −27.13 / −25.79 / −23.45 |
| FX3b 500 / 2k / 4k | 8.78 / 9.01 / 9.41 | 0.70 / 0.82 / 0.69 | 10.78 / 10.51 / 10.23 | −27.25 / −26.08 / −23.40 |

Readings (hypotheses, pending core-vs-tail edit split): generated speech
is *faster* than real (phones/active ≈10.2–10.9 vs 8.27), so the
sub-floor PER is not slow hyper-articulation; effective-speech ratio
gen/real is 0.76–0.82. Trail improves from parent (1.09 s) to continuations
(0.58–0.82 s) but stays above real (0.42 s). RMS level drifts upward with
exposure (−27.1 dBFS at 500 → −23.4 at 4k, both seeds), a concrete
overexposure correlate. Clip fraction is 0 everywhere. Worker receipts:
`fr_forensics_dgx.json` / `fr_forensics_dgx2.json` under
`readout-input-r0r5/` on each worker.

## Probe P2 — where the base lives in the encoder (CPU, PXZS1–4 + W2, Kabyle panel)

`encoder_context_probe.py` (identical script SHA on both workers), RAW
weights at 2k, frozen Kabyle panel. At the encoder `out` layer, for every
checkpoint (W2 parent included): plain base readback 1.00; marked-segment
base recovery raw 0.00 but **projected 1.00 for zˤ in all five checkpoints**
(PXZS1–4 and W2). The modifier sweep at `out` collapses raw recovery by
scale 0.75 in all checkpoints identically. Small mid-layer differences exist
(e.g. PXZS1 tˤ ctx1 raw 0.62 vs W2 1.00; PXZS1 zˤ ctx1 projected 0.09 vs W2
0.64) but no wholesale encoder information loss at acquisition.

Reading (PROVISIONAL): the encoder output retains base identity linearly
once the modifier direction is removed, in the parent and in every acquired
checkpoint alike. The strength>1.0 base collapse heard in audio is therefore
**not** encoder information loss at `out`; it is downstream interpretation
(backbone conditioning / dose geometry). The discriminating next step is
activation patching (encoder outputs are already adequate; patch backbone
blocks between PXZS and W2), not encoder retraining. Worker receipts:
`p2_probe_dgx.json`, `p2_probe_dgx2.json` under `readout-input-r0r5/`.

## CFG discriminator (FX3-500 at cfg=1.0, 2026-12-15)

Same checkpoint/panel/seed at cfg=1.0 (direct `run_generate.sh`, EMA):
corpus PER 0.168 but **54/100 items hit the 240-frame cap**, vs cfg=2.0
PER 0.104 with 1/100 caps. Guidance is therefore load-bearing for stopping
in this system, not only for intelligibility. Correction (Neon review):
0.168 must not be read as "near the real floor" — total edits rise 61%
(986 → 1585) with deletions ×2.58; the decomposition receipt
(`CFG1_VS_CFG2_DECOMP_20261215.md`) carries the corrected reading. The
cap explosion at cfg=1 supports testing decoupled flow/EOS guidance in E1
(`CFG-DeltaEOS`) before any serving-threshold change. Scored with
`UPB_PRESERVE_CONDITION=upb_true_cfg1`; the queued score entry failed on
the cfg2 condition default and was completed manually, no regeneration.

## Not verified here

Parent-language retention under the current contract, codec round-trip
closure per cell, RAW continuations, K0X/K0Xb@4000 (manifest solution:
frozen Kabyle panel SHA `2b27382d…`, queued only after budget/design
decision), and any causal mechanism for the 4k degradation. No checkpoint
is promoted by this receipt.

===== FILE: NEON_T1_DESIGN_20261215.md =====
**Input confirmation:** `END OF INPUT` marker confirmed. **6 inlined files** read in full:
1. `R0_R5_READOUT_20261215.md`
2. `R0_PARENT_RETENTION_20261215.md`
3. `R0_CONTINUITY_PREREG_PROPOSAL_20261215.md`
4. `NEON_R49_RECONCILIATION_20261215.md`
5. `MIT_COUNT_RECONCILIATION_20261215.md`
6. `STIT_INVENTORY_20261215.md`

---

## 0. Evidence Classification: Measured Facts vs. Unverified/Inconclusive vs. Hypotheses

### Measured Facts (all currently `PROVISIONAL` pending retention/codec closure)
1. **French acquisition & 4k degradation (EMA, frozen `n=100` panel, `upb_true_cfg2`, seed 11; real-speech diagnostic floor PER `0.177792`):**
   - `W2-HYBRID` parent EMA (8k, pin `16ceef2`): corpus PER `0.351`, per-sentence mean `0.3527`, caps `2/100`.
   - `W2-HYBRID` parent RAW (dgx2 peer): corpus PER `0.368`, per-sentence mean `0.3738`, caps `6/100`.
   - `FX3` EMA (pin `e58f996`): corpus PER `0.104` (500) → `0.108921` (2k) → `0.144416` (4k); caps `1/1/1`.
   - `FX3b` EMA (pin `e58f996`): corpus PER `0.105` (500) → `0.108709` (2k) → `0.143145` (4k); caps `1/2/4`.
   - Paired ΔPER (STIT paired v3, 100 units): `FX3-500 − W2 = −0.2472 [−0.2623, −0.2319]`; `2k − 500` is `+0.0075 [−0.0013, +0.0168]` (`FX3`) and `+0.0073 [−0.0028, +0.0184]` (`FX3b`); `4k − 2k` is `+0.048553 [0.019479, 0.093373]` (`FX3`) and `+0.064422 [0.018841, 0.129200]` (`FX3b`); `4k − 500` is `+0.0561 [+0.0272, +0.1015]` (`FX3`) and `+0.0717 [+0.0223, +0.1433]` (`FX3b`).
2. **French 4k degradation has BOTH a bulk shift AND a tail/insertion spike (existing zero-GPU edit diagnostic):**
   - Bulk shift: 60/100 (`FX3`) and 67/100 (`FX3b`) items worsen from 2k→4k; median ΔPER `+0.0245` / `+0.0201`; 10% trimmed mean `+0.0286` / `+0.0267`; cap-excluded mean `+0.0487` / `+0.0253`.
   - Edit breakdown (2k→4k): `FX3` ins/del/sub `262/176/590 → 386/234/743` (**+47% ins, +33% del, +26% sub**); `FX3b` `260/162/604 → 422/225/704` (**+62% ins, +39% del, +17% sub**).
   - Tail/EOS instability: the worst regression in *both* seeds is the exact same text (`fr__13634_14327_000098`), with erratic duration outcomes (`FX3`: 2.32 s / 29 frames → 8.56 s / 107 frames; `FX3b`: 19.2 s cap / 240 frames → 6.88 s / 86 frames).
3. **Kabyle calibrated `q|k` cell (validated, AUC 1.0, 33 `q` / 41 `k` scored tokens; K0L rescore unified with dgx probe):**
   - `W2` parent EMA 8k: `q = 0.121 [0.029, 0.242]`, `k` FA `= 0.024 [0.000, 0.081]`.
   - `K0L` EMA 2k: `q = 0.576 [0.419, 0.742]`, `k` FA `= 0.000`.
   - `K0Lb` EMA 2k: `q = 0.576 [0.429, 0.742]`, `k` FA `= 0.024 [0.000, 0.081]`.
   - Real reference: `1.000 / 0.000`.
4. **Operational & provenance facts:**
   - `W2` uses encoder pin `16ceef2` whereas `FX3/K0L` use `e58f996` (so `500 vs 2k vs 4k` comparisons are encoder-matched; `W2 vs FX3` spans the pin change).
   - `FX3-500` checkpoints retain both `model` (RAW) and `ema` state dicts.
   - Pinned STIT (`8b9631f`) already provides `acoustic`, `speech_bounds`, `eos_margin`, `ctc_tail`, `recognition`, `identity.calibrate`, `integrity`, `preflight`, `paired.compare`, and `scan`; only speaker embeddings and HTML/ZIP pack writers are absent.
   - `MIT_COUNT_RECONCILIATION` establishes `381` unsafe / `3,681` candidate-clean for `sidecar-v2` (byte-identical across workers); acoustic equivalence remains unverified and the CTC recognizer is blind to Xhosa clicks.
   - **Minor receipt discrepancy to verify:** `R0_R5_READOUT` lists the Kabyle 2k panel as `292 items` while `R0_PARENT_RETENTION` lists `146 items` (both report `33 q / 41 k` scored tokens — likely 146 utterances × 2 voices/arms, but verify denominator/pairing identity before computing paired `K0L − W2` CIs).

### Unverified / Inconclusive (Blocking Promotion or Mechanism Claims)
- Parent-language retention (all 7 G1 languages) under the current contract for `FX3/FX3b` and `K0L/K0Lb`.
- Codec round-trip calibration (Gate-2) per language/contrast cell.
- RAW weights for all continuations (`FX3/FX3b` at 500/2k/4k; `K0L/K0Lb` at 2k).
- Non-`q/k` Kabyle contrasts (e.g., `zˤ`), `K0X/K0Xb@4000`, and French per-contrast recall + twin false alarm.
- Speaking-rate, active-duration, and tail-vs-core edit decomposition on existing French WAVs.
- Upstream dataset receipts for the existing French and Kabyle training pools (incomplete per prompt; disqualifies promotion under `docs/reproducibility.md` until closed).
- R49/E0–E2/M/U remain HELD (`NEON_R49_RECONCILIATION_20261215.md`).

### Hypotheses (Not Established)
- All causal explanations below for French 4k degradation, French `<0.178` PER at 500 steps, EMA-vs-RAW dynamics, replay sufficiency, and UPB100 scaling strategies are **hypotheses** until tested by the discriminating experiments specified.

---

## Q1. Ranked Mechanisms & Cheapest Discriminating Experiments

### (a) French 4k Degradation

Notice two critical features in the data that constrain the mechanism space:
- Drift is **monotonic and starts before 2k** (`2k − 500` is `+0.0075` and `+0.0073` in both seeds before jumping `+0.0486` / `+0.0644` by 4k).
- The 2k→4k jump splits cleanly into a **bulk degradation** (60–67% of items worse, trimmed mean `+0.027–0.029`, substitutions +17–26%, deletions +33–39%) **plus a disproportionate insertion/duration tail** (insertions +47–62%, `fr__13634_14327_000098` exploding 2.32 s → 8.56 s, FX3b caps 1→2→4).

**Ranked Hypotheses:**
1. **Rank 1 (Primary): Overexposure / optimization drift under constant LR on a finite donor pool (jointly causing bulk acoustic drift and latent/stop-boundary destabilization).** Repeated constant-LR updates after French has already converged (≤500 steps) push the flow-matching velocity field and conditioning projections away from the pretrained Pocket TTS manifold. Even mild latent-norm or trajectory drift degrades core articulation (+17–39% sub/del) and triggers occasional runaway generations (+47–62% ins, caps).
2. **Rank 2: EOS / stop-head and trailing-hallucination instability (specifically driving the insertion surge and cap outliers).** Target-tail distribution mismatch or stop-head drift causes either failure to terminate (caps, 2.32 s → 8.56 s) or post-utterance babble that CTC transcribes as extra phones (+47–62% insertions). Unlikely to be the *sole* cause because bulk substitutions and deletions also rise on cap-excluded, trimmed utterances, but very likely the dominant driver of the severe tail.
3. **Rank 3: Insufficient / unbalanced replay causing shared-backbone representational drift (catastrophic interference).** If French updates dominate the gradient budget, shared phonetic/acoustic layers lose multi-lingual regularization, degrading *both* parent languages and French generalization to unseen texts/speakers. (Separable from Rank 1 by checking whether parent languages degrade in lockstep with French from 500→2k→4k.)
4. **Rank 4: EMA lag / basin-crossing averaging artifact.** EMA *lag* alone cannot cause monotonic degradation from a good 500-step model unless **RAW already degraded much earlier (e.g., 1k–2k)** and EMA merely delayed visibility of the collapse, OR RAW drifted across incompatible parameter basins between 2k and 4k so the EMA average sits in a high-loss ridge between them. Either way, RAW-vs-EMA is an essential diagnostic, not likely the standalone root cause.
5. **Rank 5 (Lowest for 4k degradation): Speaking-rate / recognizer-sensitivity artifact.** Faster speech at 4k could raise deletions/substitutions slightly, but cannot plausibly explain +47–62% insertions, doubling cap counts, or 2.32 s → 8.56 s elongation on the same sentence.

**Cheapest Discriminating Experiment for (a) — 0 GPU-h CPU first, then ~2.5–3.5 GPU-h inference-only (ZERO new training):**
1. **CPU Forensics (0 GPU-h, pinned STIT `8b9631f` via `$STAGE/cpu.sh`):**
   - Run `stit.scan` (`acoustic`, `speech_bounds`, `ctc_tail`, `recognition`) on the **existing** `W2`, `FX3` (500/2k/4k), `FX3b` (500/2k/4k), and `Real FR` WAVs.
   - Split edit increases (2k→4k) into **core-aligned edits** (between first and last aligned reference phone) vs **tail/head edits** (`ctc_tail`, audio energy after speech end), and compute `phones / active_speech_s`.
   - *Discrimination:* Tail-concentrated insertions + longer active tails → Rank 2 confirmed for the tail; core-utterance sub/del rise on normal-duration items → Rank 1/3 confirmed for the bulk; faster speech without tail babble → Rank 5.
2. **Existing-Checkpoint Inference (~2.5–3.5 GPU-h across dgx + dgx2):**
   - Generate & score `FX3` and `FX3b` **RAW** at `500, 2k, 4k` on the French panel (6 small runs).
   - Generate & score `FX3` **EMA** at `500, 2k, 4k` (plus `W2` EMA) on the **7-language G1 parent retention panel**.
   - *Discrimination:*
     - `RAW` already bad at 2k while `EMA` degrades at 4k → early overexposure masked by EMA lag.
     - `RAW` good at 4k while `EMA` degrades at 4k → EMA basin-averaging defect (Rank 4).
     - Both `RAW` and `EMA` degrade at 4k **AND** G1 parent PER degrades 500→2k→4k → replay deficiency / catastrophic drift (Rank 3).
     - Both `RAW` and `EMA` degrade at 4k on French **WHILE** G1 parent PER remains flat → constant-LR donor overfitting / French tail/EOS defect (Rank 1/2).

---

### (b) French Acquisition Completing by 500 Steps with PER (`0.104–0.105`) Below Real-Speech Floor (`0.178`)

This splits into two distinct phenomena: *(i) why PER beats human speech by 7.3 pp*, and *(ii) why convergence takes ≤500 steps whereas Kabyle `q` is 0.576 at 2k*.

**Ranked Hypotheses:**
1. **Rank 1 (for PER < 0.178): Hyper-articulation / canonical IPA realization + speaking-rate/noise asymmetry, amplified by `CFG=2` mode sharpening.** Real human French speech contains fast coarticulation, schwa elision, liaison variability, dialectal reduction, and recording noise — plus discrepancies between broad/canonical reference IPA and actual human pronunciation. A flow-matching TTS model conditioned *directly* on that exact reference IPA at `cfg=2.0` seeks the clean, unreduced, hyper-canonical mode of every phoneme, which a CTC recognizer scores *lower* in PER than natural human speech. **Critical consequence:** `0.104 < 0.178` does *not* prove naturalness or complete acquisition; it can indicate slowed, robotic, mode-collapsed realization.
2. **Rank 2 (for ≤500-step speed): High phonetic-space overlap with the 7-language G1 backbone (fast symbol/feature routing rather than de novo articulatory learning).** W2 already begins at `0.351` (far better than unaligned speech). Most French segments already lie inside or near the articulatory hull of `cs/en/hi/it/sw/xh/yo`; 500 steps primarily binds a small set of French-specific phonetic coordinates (e.g., `/ʁ/`, front-rounded `/y, ø, œ/`, nasal vowels, French stress/prosody) or updates unseen IPA-symbol/feature projections. By contrast, Kabyle `/q/` (and `zˤ`) is genuinely out-of-hull for G1, requiring slower acoustic carving.
3. **Rank 3 (Confound to rule out immediately): Train/eval leakage (speaker, text, or recording-domain overlap) or codec smoothing.** Because upstream French dataset receipts are incomplete, overlap between the French training pool and the 100-item eval panel has not been formally excluded here.
4. **Rank 4: Encoder-pin shift (`16ceef2` → `e58f996`) contributing to part of the `W2 → FX3-500` jump.** Unlikely to explain the bulk of `−0.247` ΔPER, but strictly unseparated until checked.

**Cheapest Discriminating Experiment for (b) — 0 GPU-h CPU + ~0.5–1.0 GPU-h inference:**
1. **CPU Forensics (0 GPU-h):**
   - Run `stit.preflight` / `stit.integrity` across the French training manifest and the 100-item French eval manifest (speaker ID, prompt ID, text n-gram overlap) → **immediately rules Rank 3 in or out**.
   - Compare `phones / active_speech_s`, `active_speech_s`, and `snr_db_est` of `FX3-500` vs `Real FR` (existing WAVs) → tests the speaking-rate/noise component of Rank 1.
   - Compute the **per-phoneme confusion delta** (`W2` errors vs `FX3-500` errors vs `Real FR` errors): if `Real FR` errors cluster on schwa/reduction/liaison while `FX3-500` realizes them literally → Rank 1 confirmed; if >60–70% of the `W2 → FX3-500` drop comes from a small set of French-specific symbols/features (`/ʁ/`, nasal vowels, `/y, ø, œ/`) → Rank 2 confirmed.
2. **Tiny Inference / Codec Check (~0.5–1.0 GPU-h):**
   - Score **codec round-tripped** real French reference WAVs with the exact same CTC recognizer (required for Gate-2 anyway) → separates codec smoothing from TTS canonicalization.
   - Run **1 inference pass** of `FX3-500` at `cfg=1.0` on the 100-item French panel (~0.15–0.20 GPU-h) → directly measures how much of the `0.104 vs 0.178` gap is `CFG=2` mode sharpening.

---

## Q2. Next Training Block Design (+ One Conditional Branch)

### Governance Prerequisite (Binding)
1. **Run Pre-Training Gate-0 first (~4–5 GPU-h, 0 training — detailed in Q4).** Do not spend 20–30 GPU-h training before knowing whether `FX3` already degraded parent retention and whether `FX3` RAW collapsed before 4k.
2. **Dataset Reproducibility Contract (`docs/reproducibility.md`):** Because upstream receipts for the existing French and Kabyle pools are incomplete, either (a) close their STIT-compatible upstream receipts on CPU before launching, OR (b) explicitly register this block as **`DIAGNOSTIC / MECHANISM-ONLY (NON-PROMOTABLE)`** — checkpoints may guide recipe design and conditional branching, but **cannot be promoted to a release candidate** until receipt-complete pools exist.

### Chosen Primary Training Block: `B1-REPLAY-TITRATION` (Combines Short Titration + Matched 50/50 Replay Screen to 4k)
**Why this beats the other standalone options:**
- Running **only** `100/250/500` titration leaves the 4k stability/replay question unanswered.
- Running **only** a `500/2k/4k` 50/50 screen misses the entire French acquisition curve (`0 → 500`).
- Running `T1-BAL` now violates `R0_CONTINUITY_PREREG_PROPOSAL` Decision Tree #4 (host/tail balancing is triggered *only* if plain continuation preserves parents yet shows calibrated host collapse — neither is established yet).
- **Critical methodological fix to the 50/50 comparison:** A 50/50 replay arm sees *fewer* French gradient updates per step than a low-replay control. Comparing only at equal total steps (e.g., 4k vs 4k) confounds **replay protection** with **reduced French exposure**. Therefore `B1` logs cumulative French updates/tokens and compares arms at **BOTH equal total steps (`500, 2k, 4k`) AND equal French-exposure steps** (e.g., `CTRL@2k` vs `BAL@4k`, `CTRL@250` vs `BAL@500`).

#### Specification of `B1-REPLAY-TITRATION`
- **Parent checkpoint:** `G1/W2-HYBRID` (pinned SHA-256, identical on both workers, encoder pin and weight basis locked in queue receipts; exact same pinned trainer & encoder across both arms).
- **Manifests:**
  - *Donor:* Frozen, hash-locked French training manifest (verified zero speaker/text overlap with the 100-item French eval panel via `stit.preflight`; STIT `prompt_quality`/`acoustic` scan recorded; tagged `NON-PROMOTABLE` if upstream receipt remains incomplete).
  - *Replay:* Frozen 7-language G1 training pool (`cs/en/hi/it/sw/xh/yo`), language-balanced (uniform 1/7 share per parent language), using **exact W2-training IPA parity** (do *not* mix in unvalidated MIT frontend changes inside a replay-isolation experiment).
- **Matched Arms (1 variable isolated — replay share):**
  - **Arm A (`CTRL-PLAIN`):** Exact historical `FX3` replay ratio and constant LR schedule on the current pinned trainer (reproduces `FX3` baseline on the identical code path).
  - **Arm B (`BAL-50-50`):** Identical parent, batch size, optimizer, and LR schedule; **50% French / 50% balanced 7-language G1 replay**.
  - *(Pre-registered Gate-0 adaptation rule: ONLY if Gate-0 proves `FX3` at 4k already preserves all 7 parent languages within `+0.015` ΔPER AND shows both RAW+EMA collapsing on French, swap Arm B to `BAL-50-50 + cosine LR decay to 0.1×` — otherwise keep LR identical so replay is cleanly isolated.)*
- **Steps, Seeds, Checkpoints:**
  - Mandatory **6-step smoke** per arm first (inspect actual output artifacts, not just rc=0).
  - Run to **4,000 steps**, **2 independent seeds** per arm (e.g., seeds 11 & 23, parallelized across `dgx` and `dgx2` under identical SHA-verified immutable staging trees).
  - Save **both `model` (RAW) and `ema`** at steps **`100, 250, 500, 1000, 2000, 4000`**.
- **Evaluation Contract (RAW + EMA):**
  - *French frozen panel (`n=100`, `upb_true_cfg2`):* RAW & EMA at all 6 checkpoints (`100, 250, 500, 1k, 2k, 4k`), reporting paired ΔPER vs `W2` and vs `t=500`, active-duration/speaking-rate ratio vs real speech, edit breakdown (core vs `ctc_tail`), and cap rate.
  - *French calibrated contrast cells (Rule 2 — recall AND twin FA):* At least two speaker-disjoint calibrated cells via `stit.identity.calibrate` (e.g., front-rounded vs unrounded `/y|i/` or `/ø|e/`, and nasal vs oral `/ɑ̃|a/` or `/ɔ̃|o/`), reporting target recall, twin false alarm, alignment coverage, paired common-sample deltas, and missing-sample bounds.
  - *Parent retention panel (7 G1 languages):* EMA at `500, 2k, 4k` and RAW at `500, 4k` (paired against `W2` baseline from Gate-0).
- **Codec-Cell Handling (Binding):**
  - Every language and contrast cell must pass real-speech + codec-round-trip calibration (`stit.identity.calibrate` AUC/threshold and codec PER floor).
  - Any cell failing codec/recognizer validity (e.g., Xhosa clicks where CTC cannot emit clicks) is explicitly classified **`INCONCLUSIVE`**, excluded from pass/fail promotion arithmetic, and routed to acoustic inspection — never silently dropped or treated as model pass/fail.
- **Pre-Registered Acceptance Gates (fail closed):**
  1. *French Acquisition (at best candidate operating point `t*`):* paired ΔPER (`cand − W2`) ≤ `−0.18` (95% CI upper `< −0.15`); active speech duration ratio within `[0.80, 1.25]` of real French reference; calibrated French contrast target recall ≥ `0.70` (or ≥ `+0.40` over `W2`) **AND** twin false alarm ≤ `0.05` (95% CI upper ≤ `0.10`), alignment coverage ≥ `0.95`.
  2. *Parent Retention (per calibrated G1 language — no macro-averaging hideouts):* paired ΔPER (`cand − W2`) 95% CI upper bound ≤ `+0.015` on **every** calibrated parent language, and macro-mean ΔPER ≤ `+0.008`.
  3. *EOS / Tail Stability (French + Parents):* cap rate ≤ `3%` (and paired increase vs `W2` ≤ `+1` item per 100); `SILENT TAIL` / premature-end increase ≤ `+2 pp`; no statistically significant increase in `ctc_tail` post-speech insertions vs `W2` or `t=500`.
  4. *4k Stability Criterion (comparing `4k` vs `500` within arm, and equal-French-exposure pairs):* non-degradation requires paired ΔPER (`4k − 500`) 95% CI upper ≤ `+0.010` on both RAW and EMA without cap/EOS regression.
- **GPU-h Budget for `B1`:**
  - Smoke (2 arms × 6 steps): `~0.2 GPU-h`.
  - Training (2 arms × 2 seeds × 4k steps): `~12–16 GPU-h` (hard cap `20 GPU-h`).
  - Evaluation (French RAW+EMA × 6 ckpts + Parent retention + French contrast probes): `~6–10 GPU-h`.
  - **Hard sub-budget ceiling for `B1`: `30 GPU-h`** (11.4% of remaining `263.1 GPU-h`).

#### One Conditional Branch (`B2` — Hard Ceiling `30 GPU-h`; ONLY ONE sub-branch executes)
- **Trigger A → `B2-A: SEQ-FR-KAB` (Cumulative Sequential Acquisition `W2 → FR(t*) → KAB`):**
  - *Trigger:* `B1` identifies a winning recipe & operating point `(recipe*, t*)` (expected `t* ∈ {250, 500, 1000}`) that passes **French acquisition + Parent retention + EOS gates** cleanly.
  - *Design:* Initialize from the winning `FR(t*)` checkpoint (both seeds). Train on **50% Kabyle / 50% balanced replay (7 G1 languages + French equally weighted)** for `2,000` steps (checkpoints `250, 500, 1000, 2000`, RAW+EMA; extend to `4k` *only* if `2k` is still improving `q` recall with zero French/parent/EOS regression).
  - *Gates:*
    - Kabyle calibrated `q|k`: `q` recall ≥ `0.55` (paired non-inferiority vs `K0L/K0Lb` `0.576`) **AND** `k` twin FA ≤ `0.05` (95% CI upper ≤ `0.10`), alignment coverage ≥ `0.95`. (`zˤ|z` reported *only* if Gate-2 passes; else `INCONCLUSIVE`.)
    - **French retention after Kabyle:** paired ΔPER (`FR→KAB − FR(t*)`) 95% CI upper ≤ `+0.015`; French contrast recall drop ≤ `0.05` with twin FA ≤ `0.05`.
    - **G1 7-language retention:** same per-language 95% CI upper ≤ `+0.015`.
    - **EOS gates:** same as `B1` across Kabyle, French, and G1.
- **Trigger B → `B2-B: SCHEDULE-EOS-FIX` (Only if `B1` fails stability in BOTH arms):**
  - *Trigger:* Even `BAL-50-50` degrades significantly between `500` and `4k` on both RAW and EMA (at equal French exposure) while preserving parent languages — proving replay alone does not fix constant-LR/EOS destabilization.
  - *Design:* Hold `SEQ-FR-KAB`. Test matched `BAL-50-50` with **cosine LR decay (to `0.1×` or `0.05×` over `1k`–`2k` steps) + warmup** (2 seeds, RAW+EMA at `100/250/500/1k/2k`), with identical `B1` gates.

#### Failure Interpretation Matrix
| Observed Outcome | Causal Interpretation | Next Action |
|---|---|---|
| `B1`: `BAL-50-50` passes at `t* ≤ 500` AND stays stable at `4k` (and at equal French exposure); `CTRL` degrades | Replay share was the primary stabilizer | Execute `B2-A (SEQ-FR-KAB)`; adopt 50/50 balanced replay as Track S default |
| `B1`: `BAL-50-50` looks better at `4k` vs `CTRL@4k`, **but degrades identically at equal French exposure** (`BAL@4k ≈ CTRL@2k` or worse) | Replay only dilated the exposure axis; root cause is target overexposure / constant LR | Do NOT claim replay solved 4k; pick optimal short `t*` (if `≤500` passed all gates) or run `B2-B` (LR decay) |
| `B1`: `RAW` degrades early (`500→1k/2k`) while `EMA` degrades later (`2k→4k`) | Optimization already diverges after `~500` steps; EMA only delayed visibility | Shorten continuation horizon (`100–500` steps) + add LR decay (`B2-B`) |
| `B1`: French passes at `250–500` with `PER < 0.178`, **but active duration > 1.25× real or contrast recall < 0.70 / FA > 0.05** | Metric artifact (slowed/hyper-articulated mode or high-frequency phone gain without true contrast acquisition) | Audit speaking-rate/CFG and contrast-targeted data before promoting |
| `B2-A`: Kabyle `q` reaches `≥0.55` (FA `≤0.05`) AND French + G1 stay within `+0.015` | Cumulative multi-hop acquisition is viable on a single shared backbone | Proceed to receipt-clean pools, composition re-test on the cumulative checkpoint, and UPB100 basis planning |
| `B2-A`: Kabyle `q` succeeds **but French forgets** (`ΔPER > +0.015`) while G1 stays intact | Newly acquired capabilities are less consolidated than anchor languages under equal replay weight | Test higher replay weight for recently acquired languages or brief joint multi-donor consolidation (small `G1.x` anchor refresh) |
| `B2-A`: Kabyle `q` stalls `<0.45` (worse than `K0L`) or `zˤ` collapses onto host `z` | Capacity/host-diversity ceiling in W2 backbone | Now (and only now) trigger `T1-BAL` (host/tail-balanced selection) or plan a new English-foundation multi-host anchor |

**Combined envelope for Gate-0 + B1 + B2:** `≤ 65 GPU-h` (preserving `~200 GPU-h` of the `263.1 GPU-h` remaining).

---

## Q3. Original Ideas Toward UPB100 (Without Per-Language Models or Heavy Training)

1. **Zero-Weight "Phonetic Projection Profiles" (Frontend Calibration) vs. Backbone Acquisition Triage:**
   - Separate a language's **articulatory primitives** (owned by the single shared backbone) from its **broad-IPA-to-narrow-phonetics realization rules** (allophony, vowel-space centering, consonant lenition, phonotactic duration scaling).
   - For any candidate language $L$ toward UPB100, run a **0-training diagnostic pass** on 50–100 sentences with the frozen backbone, then partition errors into **In-Hull** (articulatory primitives already spanned by the backbone) vs **Out-of-Hull** (genuinely missing features/combinations like `/q/`, `ˤ`, clicks, ejectives, tones).
   - For **In-Hull** languages (likely a large fraction of the 100-language ambition once a well-chosen ~15–20 language basis exists), build a **Lightweight Language Profile**: a declarative, MIT-licensed, zero-parameter narrow-IPA rewrite + prosodic-timing rule table at the frontend that maps $L$'s broad phonemes onto the exact universal phonetic coordinates the backbone already renders. Reserve backbone training strictly for **Out-of-Hull** capabilities (or tiny 100–250-step pooled multi-language feature-completion updates, never one 4k fine-tune per language).

2. **Minimum Spanning Phonetic Basis + Contrast-Dense Micro-Pools (Selection by Capacity, Not Hours):**
   - Select the next backbone languages via a **greedy covering design over the articulatory feature-pair graph**, with one strict compositionality rule: **every phonetic modifier** (nasalization, rounding, pharyngealization, palatalization, labialization, aspiration, gemination, tone) must appear across **≥3 distinct articulatory hosts** in the basis set. (1 host → atomic memorization; 2 hosts → dual prototypes; ≥3–4 hosts inside a compact backbone creates compression pressure toward a factored, reusable modifier representation.)
   - Within each chosen language, replace raw multi-hour Zipfian dumps (90% common vowels/coronals that drive the 4k overexposure seen in French) with **STIT-QC'd contrast-dense micro-pools** (15–45 min stratified by rare contrast × flanking-vowel host × utterance length × prompt/target tail profile).

3. **Sharper Causal Composition Tests on the 20 Valid Held-Out Vowel Cells (0 Training GPU-h):**
   - **2×2 Minimal-Pair Squares with Joint Host + Modifier Scoring:** For every held-out vowel cell `(X, +m)`, evaluate `{(X, -m), (X, +m), (Y, -m), (Y, +m)}` (where `(X, -m)` and `(Y, +m)` are trained). Require simultaneous (a) `+m` recall on `(X, +m)`, (b) low `+m` twin FA on `(X, -m)`, AND (c) **preserved host identity `X` vs `Y`** (acoustic formant F1–F2–F3 + calibrated STIT identity), directly catching *host collapse* (where the model cheats by outputting the seen neighbor `(Y, +m)`).
   - **Continuous Single-Feature Dose-Response Sweep:** Interpolate the single modifier coordinate in the phonetic encoder (`m ∈ {0.0, 0.25, 0.5, 0.75, 1.0}`) on held-out host `X`. A truly compositional backbone produces a **smooth, monotonic acoustic trajectory** along the modifier's acoustic correlate while keeping primary host formants stationary; a lookup-table model yields either a flat line or a sharp jump onto a memorized neighbor. Run under both donor-language and host-language voice prompts (enforcing Rule 3: report both absolute curves, never gap alone).

4. **Cross-Model Weight-Space & Activation Patching (Zero-Training Causal Localization):**
   - We already have `W2`, `FX3-500`, `FX3-4k`, and `K0L-2k` from one parent — a ready-made causal laboratory:
     - **Layer-wise Task-Vector Audit (0 GPU-h CPU):** Compute `Δ_FR500 = FX3-500 − W2`, `Δ_FR_deg = FX3-4k − FX3-500`, `Δ_KAB = K0L-2k − W2`, and `(EMA − RAW)` per module. Checking *which layers moved* in `0→500` (expected: phonetic encoder / conditioning / early cross-attention) vs `500→4k` (expected: late flow blocks / stop-head) immediately localizes where acquisition happens vs where instability grows.
     - **Zero-Training Task-Vector Merge (~0.5–1.0 GPU-h inference):** Test `W2 + α·Δ_FR500 + β·Δ_KAB` (full-model and layer-selective) on French + Kabyle `q/k` + G1 parent. If `cos(Δ_FR500, Δ_KAB) ≈ 0` and merging retains both capabilities, UPB can periodically consolidate parallel micro-acquisitions into one shared backbone cheaply; if specific layers collide, those layers identify the exact architectural bottleneck.
     - **Activation Patching `FX3-500 ↔ FX3-4k` (~0.5 GPU-h):** On the 10–15 worst-regressing French utterances (including `fr__13634_14327_000098`), patch encoder vs flow-block vs stop-head activations from `FX3-500` into `FX3-4k` to isolate the exact module causing 4k elongation and insertions.

5. **Sequencing Prompt Conditioning / EOS (`CFG-DeltaEOS`, Prompt Factorial) Relative to Training:**
   - **Do NOT serialize `B1` behind the full R49 runner rebuild, and do NOT launch a large G2/UPB100 anchor before closing EOS/prompt mechanics:**
     1. *Immediate (Gate-0):* Run pinned STIT `speech_bounds`/`ctc_tail` on existing `W2`/`FX3`/`FX3b` audio + one `FX3-500` `cfg=1.0` run.
     2. *Parallel with `B1` (CPU):* Repair the R49/E0–E2 preregistration and immutable staging runner (true teacher forcing in E1, seed 47, separated content vs acoustic speech-end in E0, lead+tail trim in E2).
     3. *After `B1`, BEFORE any expensive new anchor training:* Run repaired `CFG-DeltaEOS` and the Prompt Factorial — plus **test decoupled inference CFG (`CFG=2.0` on flow velocity, `CFG=1.0` on the stop/EOS head)**, a zero-training hypothesis that directly tests whether flow-guidance amplification pushes late-utterance states off the stop-head manifold.

---

## Q4. What to STOP Doing & Single Highest-Information Experiment in the Next 48h

### STOP Doing Immediately
1. **STOP running untitrated 4,000-step constant-LR continuations as a default recipe** (`FX3`/`FX3b` degraded significantly in both seeds; do not extrapolate 4k schedules to `K0X` or new languages until `B1` closes exposure/replay dynamics).
2. **STOP treating raw CTC PER — especially `PER < real-speech floor` — as sufficient evidence of acquisition or quality.** Always pair it with speaking-rate/active-duration ratio, codec round-trip floors, and Rule-2 contrast recall + twin false alarm (and mark recognizer-blind cells like Xhosa clicks `INCONCLUSIVE`).
3. **STOP launching new training while parent-language retention and RAW-vs-EMA remain unclosed on existing checkpoints.** Training blind to whether `FX3` forgot G1 wastes GPU-h testing the wrong hypothesis.
4. **STOP training prospective promotion candidates on pools with incomplete upstream dataset receipts.** Close receipts first or explicitly quarantine runs as non-promotable diagnostics.
5. **STOP using mutable staging roots or unverified per-worker scripts** (two operational confounds already occurred: Kabyle probe divergence between workers and `dgx2` EOS runner hash divergence).
6. **STOP writing custom audio/silence/EOS QC scripts** when pinned STIT (`8b9631f`) already implements `scan`, `acoustic`, `speech_bounds`, `eos_margin`, `ctc_tail`, `identity.calibrate`, and `preflight`.

### Single Highest-Information Experiment in the Next 48 Hours
**`R0-CLOSURE + WEIGHT-DELTA` (0 training GPU-h; `~4–5 GPU-h` inference-only on existing checkpoints + CPU forensics):**
- **Hours 0–4 (0 GPU-h CPU via `$STAGE/cpu.sh` + pinned STIT `8b9631f`):**
  1. Run `stit.scan` (`acoustic`, `speech_bounds`, `ctc_tail`, `recognition`), speaking-rate (`phones / active_speech_s`), core-vs-tail edit split, and per-phoneme confusion delta on existing `W2`, `FX3/FX3b` (500/2k/4k), and `Real FR` WAVs.
  2. Run `stit.preflight` for train/eval speaker & text overlap on the French and Kabyle pools, and verify the Kabyle `146 vs 292` item receipt count.
  3. Compute layer-wise weight-delta norms & cosine similarities for `FX3-500 − W2`, `FX3-4k − FX3-500`, `K0L-2k − W2`, and `EMA − RAW`.
- **Hours 4–16 (`~4–5 GPU-h` across `dgx` + `dgx2` in parallel, immutable SHA-verified runner):**
  1. **Parent-language retention** (7 G1 languages) on `W2` EMA, `FX3` EMA (`500, 2k, 4k`), and `K0L` EMA (`2k`).
  2. **Gate-2 codec round-trip calibration** (`stit.identity.calibrate` + codec PER floors) on French, Kabyle, and G1 parent panels.
  3. **`FX3` & `FX3b` RAW** (`500, 2k, 4k`) on the frozen French panel + `FX3-500` at `cfg=1.0` (1 run).
  4. *(Optional `+0.5 GPU-h`)*: 1 zero-training task-vector merge `W2 + (FX3-500 − W2) + (K0L-2k − W2)` on French + Kabyle `q/k` + G1 parent.
- **Hours 16–48:** Immediately commit the locked `B1-REPLAY-TITRATION` preregistration (informed by the Gate-0 parent-retention and RAW-vs-EMA verdict) and launch its 6-step smoke followed by the primary `B1` run on both GPUs.

---

## Scientific Verdict & Concrete Recommendations

**Verdict: `CONDITIONALLY READY FOR GATE-0 → B1` (HOLD new training until the `~4–5 GPU-h` Gate-0 closure completes; NO checkpoint promotion or release authorized from current `PROVISIONAL` readouts).**

1. **Execute `R0-CLOSURE + WEIGHT-DELTA` (`~4–5 GPU-h`) immediately** to close parent retention, Gate-2 codec floors, RAW-vs-EMA on `FX3/FX3b`, speaking-rate/CFG confounds, train/eval overlap, and layer-wise weight deltas.
2. **Pre-register and run `B1-REPLAY-TITRATION` (`≤ 30 GPU-h`)** right after Gate-0, evaluating `100/250/500/1k/2k/4k` (RAW+EMA) at **both equal total steps and equal French-exposure steps**, with Rule-2 French contrast recall + twin FA, per-language G1 retention bounds, and EOS gates; label `NON-PROMOTABLE` unless upstream French/Kabyle receipts are closed first.
3. **Gate `B2` (`≤ 30 GPU-h`) strictly on `B1`:** execute `B2-A (SEQ-FR-KAB)` if a stable non-forgetting French point exists; otherwise pivot to `B2-B (SCHEDULE-EOS-FIX)`.
4. **In parallel on CPU:** repair R49/E0–E2 (`NEON_R49_RECONCILIATION_20261215.md`), close upstream French/Kabyle dataset receipts, and verify the Kabyle `146 vs 292` item-count receipt note.
5. **Preserve `~200 GPU-h` of the remaining `263.1 GPU-h` envelope** for Track C held-out vowel composition, repaired EOS/prompt-factorial tests, and receipt-clean multi-host backbone scaling once continuation stability is causally solved.

===== FILE: FINDINGS.md =====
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

## MEASURED — M2b stop forensics (2026-12-14)

On the registered panel, the repaired evaluator joined 840 parent rows and
500 separate Kabyle rows with complete energy observations. Among 66 capped
parent observations, 63 were SILENT TAIL, 3 STALL and 0 BABBLE; per-system cap
rates were 3.57–19.05%. The 36 distinct capped parent items were only partly
shared across systems (20 unique to one system; 2 shared by all five). The
frozen conditional candidate is therefore STOP HEAD / INFERENCE RATE BOUND,
not alignment failure. This is measured for the STIT energy estimate and the
registered panel; it is not yet a broad model-level stopping claim because
the rate is conditional on a cap and the estimate is not VAD. The old M2
alignment-failure result is INVALID/SUPERSEDED; its wrong panel and defective
class contract are instrument failures, not model failures. Evidence:
`reviews/20261214_measures/M2b.md`.

## MEASURED — repaired ZS1 generation contract; INCONCLUSIVE phonetic reading (2026-12-14)

All three repaired generation entries were independently audited `VERIFIED` on
the same 464-row, 23-language panel with 928 records per arm. The earlier
source-hash failure was an evaluator defect and is superseded. The existing
free-CTC readout is `PARTIAL` (15/23 language floors pass). Its descriptive T
gaps are -0.037 (H), -0.047 (H2) and -0.032 (flat), but the `lg` floor is
broken, generated error below the real error is not success, and the prompts
are not a controlled cross-speaker test. The T result is therefore
INCONCLUSIVE, with no paired intervals or twin false-alarm control. No C-core
composition or C-mod acquisition claim is valid. Evidence:
`reviews/20261214_generation/RESULTS.md` and
`reviews/20261214_generation/NEON_ZS1_READOUT_REVIEW.md`.

## PROVISIONAL ACOUSTIC-ONLY — modifier dose response (2026-12-14)

On the existing C1 audio, with M000-anchored windows, PXZS2–4 show a
directional zˤ consonant-centroid shift at strength 1.5 of -3276, -3210 and
-3450 Hz; z shifts -683, -1238 and -766 Hz, and ðˤ shifts -1056, -959 and
-1200 Hz. The PXZS1 dose-specific token export is absent, but its checkpoint
and base generation exist. This establishes a dose-sensitive acoustic
direction under the current M000-anchored instrument, but the plain-z negative
control also moves at every strength. Host entanglement is therefore
INCONCLUSIVE; identity, codec validity and compositionality are not
established, and the export lacks calibrated decode symbols. Evidence:
`~/upb-runtime/audit/research_cpu_20261214/dose_cpu_fixed_m000_v3.json` on
worker 2, its SHA-256 and the full negative-control audit are recorded in
`reviews/20261214_generation/DOSE_AUDIT.md` and
`reviews/20261214_generation/RESULTS.md`.

## MEASURED / PROVISIONAL — context-aware encoder geometry (2026-12-14)

On 12 exact singleton-zˤ full-utterance rows per checkpoint, the Neon-reviewed
CPU probe passed strict EMA, target-only feature, and scale-1 forward parity
checks for PXZS1–4 and PYZS1–2. Post-encoder target angles were 0.777–0.927
rad at modifier scale 1.0 and 0.884–1.053 rad at 1.25. The 1.0→1.25 angle
increase was 0.108–0.127 rad. Context leakage was bounded and local: the
tabulated maximum adjacent-token displacement was roughly 15–23% of target
displacement at scale 1.0 (17–26% at 1.25), with smaller
two- and three-token effects. This is a representation-geometry finding only;
it does not establish acoustic identity, backbone entanglement, twin false
alarms or compositionality. The exact scope and worker artifact hashes are in
`reviews/20261214_generation/CONTEXT_GEOMETRY.md`.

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

## MEASURED on 2026-12-12 night, RAW weights (readout sections 32-35; read by hand beside real speech)
Everything in this block is on raw weights at a constant learning rate; nothing is on the export (EMA) weights, and
the anchor has not been read through the same generation path. No promotion rests on it.
- **Plain supervised Kabyle at 2,000 steps, two seeds** (`K0L`, `K0Lb`; section 34): joint zˤ 108 and 92 of 150
  (bar 100: met in one seed) — each seed about twenty tokens above its 1,000-step run (85, 72), the base at the
  level of real speech, the marking still short; plain twins kept (h 21 / 21 of 31, z 23 / 22 of 24, plain k judged
  q 2 and 3 of about 73, real speech 4); q judged q 0.49 and 0.48 of 434; separation of q from plain k d' 1.89 and
  1.69 against 1.53, 1.71, 0.85, 0.83 for the contrast arms trained from the anchor — **CORRECTED 2026-12-13
  (independent review, finding 10): the earlier wording "better than every contrast arm" was wrong as written:
  the second seed's 1.69 is below one contrast arm's 1.71, and in that seed plain k decoded as k is 44 of 73
  against the registered minimum of 45 (a failed twin prediction, section 34 of the readout). What holds: one seed
  above all four, the other above three of four, with no matched exposure and no paired uncertainty — not a
  recipe claim**; no calibrated parent language degraded. NOT established: that exposure explains the gap to the twin term
  (HYPOTHESIS; the matched comparisons are not run); full acquisition (q recall is half of real speech's).
- **French, one hour, two seeds** (sections 32, 32.3): acquired by the round's rule at 500 steps (error 0.135-0.146
  against a floor of 0.178 and 0.37 without French speech); WORSE at 1,000 steps in all four one-hour arms
  (0.157-0.196); three hours read best (0.101) and stop worst (32 of 188 parent-language generations at the cap,
  en 9, sw 9). Coverage selection: no advantage shown at one hour (−0.020 and +0.001 in the two seeds).
- **Retention through a second stage without the repulsive twin gradient** (revision-6 stage 2, ONE seed; section
  35): A is retained (joint 104 with the detached twin, 122 with the retention term, against 89 under revision 5)
  and plain k is not judged q (1 of 73 in both), although the same recipe judged 29 of 73 plain k as q when trained
  from the anchor. A diagnostic: the two changes are not separated, the recipe fails the plain-k rules from the
  anchor, and the difference between the two arms (18) is at the limit of what one seed shows.
- **Encoder geometry** (section 33): in every trained hybrid checkpoint read the modifier term is about 1.75 times
  the core's norm and a pharyngealised segment keeps 0.42-0.50 of its base's direction, falling with strength — the
  direction of the strength trade-off; the front normalisation is not the operative step (same cosine before and
  after), and the seed that lost its base is not distinguishable from the two that kept it. Not acoustics.

## Identifiability, feature interactions and host diversity (13 December 2026, night; details, tables and scripts: `PLAN.md` 13.1-13.12, `reviews/20261213_research/`)
Everything here comes from existing weights, texts and audio; no training was run. Signal measures are crude
(spectral centres and band shares in fixed windows); "four seeds" = the block-C1 arms `PXZS1-4`.
**RESULTS**
| finding | class and scope |
|---|---|
| Both encoders are near-additive maps of the articulatory features (hybrid: interaction residual 4 % of the core; a left-out phone predicted from the others with cosine 0.992; flat: 0.976) and one-feature neighbours are well apart (cosine 0.79 / 0.73) | MEASURED on the two parents' weights |
| The encoder input is the same in the four seeds to two decimals, while the acoustics of the held-out phone differ two- to fourfold: what differs is the backbone's response | MEASURED (weights + signal measures) |
| Held-out zˤ: decoded as its base z (110-117 of 150), not as the trained neighbour ðˤ; switching the modifier on moves the following vowel's spectral centre by −158 to −206 Hz, to the value of real emphatics (874 Hz real; 870-897 generated), smoothly with strength, saturating at the trained strength; voicing unchanged | MEASURED on existing audio, four seeds; EXPLORATORY as a claim (no codec round trip of the instruments, no listener) |
| Above the trained strength the held-out host loses its base (sibilance collapses; 4-36 of 150 decoded as z at 1.5) while the trained host ðˤ changes smoothly and keeps its base | MEASURED (recogniser and signal measures); ðˤ: 27 tokens per seed |
| On the consonant the model moves a sibilant more than real speech does (−427 to −954 Hz against −178 Hz real), by about what it applies to the trained non-sibilant host | MEASURED, between-sentence comparison for the real value |
| In the anchor's design every pair of consonant feature values is carried mostly by ONE dominant phone (effective number of hosts 1.0-1.8); by the strict criterion no consonant is a valid held-out cell, 20 vowels are | VERIFIED count on the training texts |
| The emphatic + sibilant pair was absent from block C1's training; for the zero-shot panel's unseen phones the absent pairs are listed per phone | VERIFIED count; its use as a predictor is a hypothesis |
| Trained consonant contrasts (voicing, manner, sibilance, velar / uvular) are separated in generated speech at least as well as in the panel's real recordings; no tested contrast loses separability through the codec round trip | MEASURED with crude measures; NOT informative for stops, which these measures barely separate on raw speech |
**HYPOTHESES (each with its test in `PLAN.md` 13.9)**
- A feature is learned as a host-independent causal effect only if the training design shows it varying independently of the other features (several hosts of comparable weight, several languages) and the objective or the interface penalises the confounded solution. Selection of languages, choice of held-out phones, encoder format and loss are four handles on this one condition.
- The collapse of the held-out host is due to (a) a confound learned by the backbone (emphatic seen only on non-sibilants) or (b) a pull towards the dominant trained emphatic host, with (c) dilution of the base by the fixed-norm format as an amplifier. The amended geodesic test separates (a, b) from (c); the arms `I9` and `I9-bal` separate "an invariance term is needed" from "balanced hosts suffice". Both arms are PROPOSALS awaiting the owner's decision.
- Coverage of feature-value pairs (and triples), with balanced hosts, predicts which unseen phones compose: a NECESSARY condition at most.
**LIMITS**
- One feature (emphasis), one language (Kabyle), one recipe, four seeds; the feature spreads onto the vowel — nothing here concerns a feature realised inside a fast segment (stop voicing, place), which is the mission's hard case.
- The recogniser and the probe are fragile on generated and codec audio (the sˤ probe fails on real speech; q's recall collapses on round-tripped audio although the signal measures do not move): every count from them is EXPLORATORY until an instrument passes a real-speech and codec validity gate.
- No listener has heard any of it.
**CORRECTED OR WITHDRAWN the same night**: "the averaged weights lag by 1,000 steps" (the decay is ramped: `upbn/train.py`); "q tested composition" — to be read precisely: where q was HELD OUT (the earlier core-lane test recorded as NEGATIVE below) the uvular place had no trained host at all, so that test was extrapolation to an untrained feature VALUE, not composition of trained values; where q was TRAINED (the Kabyle arms) it was supervised, and its low count there comes from a recogniser that is fragile on generated audio. Neither is evidence about composition; "block C1's sˤ counts" (invalid probe); "the cliff proves the non-sibilant confound" (the dominant-host alternative is open); symbol coverage and a single leverage number as selection criteria; the first stop-forensics verdict (`reviews/20261214_measures/EVALUATION.md`).

## What "validated" means today (do not overstate)
VALIDATED (scope-limited): modifier MARKING of held-out zˤ by the hybrid design (three seeds, two parents),
as an observed marking signal. The sˤ counts are not validated because the probe fails its real-speech calibration.
Marking is NOT a realised phoneme: with the base required, one seed of three is
at the flat arm's level. NOT validated: complete phoneme realisation (the base consonant degrades above
the trained modifier strength and is not z in the joint holdout), composition in the core lane, retention after a
second acquisition, stopping after a continuation, access from other voices. No checkpoint holds two acquired
capabilities; no ACQUISITION arm is a release candidate (`docs/GENEALOGY_AND_RELEASE_ROADMAP.md`). The anchor G1 itself is staged as the experimental preview `v0.2.0-preview.1` (13 December; `releases/v0.2.0-preview.1/DECISION.md`).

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

END OF INPUT
