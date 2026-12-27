# Tamil retroflex transfer — Mac-local analysis (2026-12-27 evening)

Status: ANALYSIS ONLY. Zero SSH/network/GPU/downloads used. Every number
is quoted from a local receipt cited as `path:line`; anything not in the
repo locally is labelled BLOCKED-absent, never estimated as fact.
Sources in full: `PLAN.md` §13.36, `reviews/20261226_night/NIGHT_NOTES.md`,
`reviews/20261226_night/ta_prep/TA_JOINT_PROBE_PLAN.md`,
`reviews/20261226_night/ta_prep/ta_screen_entries.py`,
`reviews/20261227_macwindow/CURRICULUM_DESIGN.md` §1/§3.2,
`reviews/20261225_phonetic/ATLAS.md`, `reviews/20261225_phonetic/SELECTION.md` §3.2,
`docs/MODEL_CAPABILITY.md`, `upbn/phonetics_v2.py`.
Companion: `RETENTION_PANEL_PREREG.md`, `REPLAY_AUDIT.md` (same directory).

**Top finding.** Tonight's screen proves *fast access* to one cell
(intervocalic voiceless retroflex stop identity) from 1,667 Tamil donor
rows within 100 steps, against a flat weak-partial FS0 parent. It does
**not** prove acquisition-from-zero, reuse-of-Hindi, contextual
adaptation, or compositional transfer — all four remain live because no
parent zero-shot Tamil cell, no Hindi-transfer arm, no held-out-context
arm, and no held-out-host arm was run. The replay pool the screen
inherited contains zero Arabic rows (§6), so AR retention under Tamil
training is currently unmeasured and, by the S72-07 precedent,
expected unprotected.

## 1. Theoretical vs observed retroflex inventory in UPB anchors

### 1.1 Anchors on the lineage to the Tamil screen

| checkpoint | languages / pool | retroflex-bearing member |
|---|---|---|
| G1 = W2-HYBRID @8000, sha `0eedf70c…` | 7 langs `cs en hi it sw xh yo`, 11,412 rows / 22.3 h, 64k draws (`ATLAS.md:35`) | hi only (1,518 rows, all FLEURS train; see below) |
| Mixed23 N@14250 (G0 backbone, NOT the G1 parent) | 23 langs incl. `hi` (`MODEL_CAPABILITY.md:12`) | hi only for stops/nasal; pl/ru `ʂ ʐ` (`DONOR_ATLAS.md` retroflex row) |
| TRIM25P → D3a@3000 = `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt` | DE→ES→PT (`ATLAS.md:37`) + CV17-ar (`ATLAS.md:38`) | pool adds de/es/pt/ar; retroflex mass unchanged (hi still sole carrier) |
| TAMIL1 donor (screen) | parent D3A3000, 500 steps, saves 100/250/500, seed 23 (`ta_screen_entries.py:147-154`) | + ta donor 1,667 rows (`NIGHT_NOTES.md:84-85`) |

G1 per-language rows (row-checked on worker, receipted locally):
cs 1,991; en 1,816; **hi 1,518**; it 2,000; sw 2,000; xh 348; yo 1,739;
total 11,412
(`reviews/20261221_trackc_review/export/releases/v0.2.0-preview.1/DATA_LICENCES.md:14-21`).
G1 hull measurement: 70 bases, 70 combos, 12 modifier names over those
11,412 rows (`ATLAS.md:48-50`). No retroflex token census *for the G1
11,412-row pool specifically* was found locally — see §1.3.

### 1.2 Segment inventories (schema vs labels)

Schema (a): `upbn/phonetics_v2.py` BASES carries retroflex place for
stop ʈ (voiceless) / ɖ (voiced) (`:98`), nasal ɳ (`:105`), fricatives
ʂ/ʐ (`:116`), approximant ɻ (`:127`), lateral ɭ
(`approximant+lateral`, `:130`); ʂ is the only retroflex fricative with
sibilant flag. The encoder schema therefore *represents* all six; the
question is (b) observed, (c) exposed, (e) learned (`ATLAS.md:10-18`
rung definitions, adopted throughout).

| segment | Mixed23 labels (unique) | G1 (b)/(c) | Tamil donor-atlas slice | Tamil screen donor (FLEURS letter route) |
|---|---|---|---|---|
| ʈ | 1,758 via hi (`ATLAS.md:147`) | (b)(c) YES via hi-in-hull; counts BLOCKED-absent (§1.3) | 3,134 (`SELECTION §3.2` via `CURRICULUM_DESIGN.md:458-461`) | present; ட always ʈ (`ta_donor_prep.py:67,107`) |
| ɖ | 697 via hi (`ATLAS.md:147`) | (b)(c) YES via hi; counts BLOCKED-absent | 4,771 (`CURRICULUM_DESIGN.md:458-461`) via ta3 G2P voicing rule | **0 by construction** — no letter route (`ta_donor_prep.py:281`) |
| ɳ | 559 via hi (`ATLAS.md:147`) | (b)(c) YES via hi | 2,055 (`DONOR_ATLAS` ʳ|n row) | present, ண CONFIRMED (`ta_donor_prep.py:68`) |
| ɭ | **none in Mixed23** (`DONOR_ATLAS` retroflex row: `–`) | (b) NO → (c) NO in G1 hull | 4,032 (`CURRICULUM_DESIGN.md:458-461`) | present, ள CONFIRMED (`ta_donor_prep.py:77`) |
| ɻ | **none in Mixed23** (`–`) | (b) NO → (c) NO in G1 hull; ta-only breadth | 1,099 (`CURRICULUM_DESIGN.md:458-461`) | present, ழ CONFIRMED (`ta_donor_prep.py:76`) |
| ʂ | 354 via hi (`ATLAS.md:147`) | (b)(c) YES via hi | 248 (`DONOR_ATLAS` ʂ|ʃ row) | Grantha ஷ PROVISIONAL, loanwords only (`ta_donor_prep.py:81`) |

Hindi anchor (G1's only retroflex carrier) therefore theoretically
offers ʈ ɖ ɳ ʂ (+ ʈʰ 141 unique in Mixed23, `SELECTION.md:196`) and
**cannot offer ɭ or ɻ at all** — they have no Mixed23/G1 labels
(`DONOR_ATLAS.md` retroflex row, L2 column `–` for both). Any ɻ/ɭ
capability in the parent would have to be backbone-pretraining residue
or encoder-feature generalisation, not hull exposure; the atlas grades
both `(e) UNKNOWN on G1 (no retroflex cell run on G1; hi row decides
nothing)` (`ATLAS.md:147`). The screen's approximant/lateral cells (§3)
must be read against that empty hull.

Tamil real-speech token census behind the calibrated probe (worker
extraction, 84,529 tokens, vocab sha `d732ab24…`): RET stop_voiceless
8,913; lateral 6,867; nasal 2,606; approximant 1,484
(`NIGHT_NOTES.md:159-161`). Donor prep for the screen: FLEURS `ta_in`
rev `70bb2e84`, staging-ta1 1,667 donor + 704 dev rows
(`NIGHT_NOTES.md:84-85`); panel = first 200 retroflex-bearing dev rows
(`ta_screen_entries.py:57-61`).

### 1.3 Observed exposure evidence available LOCALLY — and its precise absences

Available locally:
- Mixed23 unique-token counts above (ʈ 1,758 / ɖ 697 / ɳ 559 / ʂ 354;
  ʈʰ 141) from `ATLAS.md:147` + `DONOR_ATLAS.md` retroflex row.
- Position splits (Mixed23 hi): ʈ|t initial 219/760, medial
  1,126/3,515, final 413/934; ɖ|d initial 182/1,060, medial 318/898,
  final 197/346; ɳ|n initial 0/1,200, medial 302/4,439, final
  257/1,492 (`DONOR_ATLAS.md` App.A). Tamil (ta3 slice): ʈ|t initial
  63/1,788, medial 3,047/6,118, final 24/7 — i.e. Tamil ʈ is
  medial-dominant, Hindi ʈ is spread across positions (same App.A).
- G1 hi recogniser floor 0.547, PER 0.524 [0.507, 0.544], 60 utterances
  (`MODEL_CAPABILITY.md:31`): the hi row is at its own (very high)
  floor and `decides nothing` about retroflex competence
  (`MODEL_CAPABILITY.md:78`, `ATLAS.md:166-167` rule: hi/xh/yo PER lines
  must never be quoted as capability).

**BLOCKED-absent (exact gaps, do not fill by inference):**
1. **G1-pool hi retroflex census** (unique ʈ/ɖ/ɳ/ʂ tokens and draws in
   the 11,412-row / 64k-draw G1 training): no local file found. The
   coverage report is cited as `reviews/20261215_research/PHONETIC_COVERAGE_G1_20261215.md`
   (`ATLAS.md:48-49`) but that path does not resolve in this checkout
   (only an export copy under `reviews/20261221_trackc_review/export/`
   exists, with no per-language retroflex table located). Mixed23
   counts above are a *proxy from a different backbone*, not G1
   exposure. LAN check: worker-side `phonetic_coverage` re-run on the
   G1 train manifest + `exposure_replay` EXPECTED draws for
   SEQSTEP5D3AAR lineage (commands in `REPLAY_AUDIT.md` §4).
2. **Realised draws** for any retroflex segment in any checkpoint:
   `exposure_replay` kinds are EXPECTED/BOUND only without a validated
   counter dump (`CURRICULUM_DESIGN.md` §2.2 step 6); no realised dump
   for hi retroflexes exists locally.
3. **Parent zero-shot Tamil retroflex cell**: no D3A3000-generated
   Tamil panel readout exists locally (FS0 is 100 steps of replay-only
   continuation, not the parent; §3). This is the single most valuable
   missing measurement (§4, Arm A0).
4. **Hindi retroflex cell on any UPB checkpoint**: no calibrated
   hi ʈ|t / ɖ|d joint cell has been run (`ATLAS.md:147` (e) UNKNOWN;
   `MODEL_CAPABILITY.md:53` "Language-specific contrasts of the seven
   languages | NOT MEASURED in G1"). Without it, "Hindi capability"
   cannot be distinguished from "Hindi labels drawn".


## 2. Articulatory differences Hindi vs Tamil retroflexes

Repo schema collapses both languages onto identical BASES entries
(place=retroflex × manner × voicing, `phonetics_v2.py:98,105,116,127,130`).
The languages differ in which cells exist, how voicing/length are
realised, and which contexts carry the contrast. Probe consequences
follow each row.

| dimension | Hindi (G1 anchor carrier) | Tamil (screen donor) | probe consequence |
|---|---|---|---|
| Stop voicing | Phonemic 4-way per place: ʈ / ʈʰ / ɖ / ɖʱ (breathy written ʰ in hull labels, `ATLAS.md:60` ʰ-conflation warning; ʈʰ 141 unique Mixed23) | No aspiration contrast; voicing allophonic — intervocalic ʈ surfaces voiced/flapped, geminate ʈː stays voiceless | Screen cell is voiceless-letter ʈ intervocalic only; it cannot speak to ʈʰ/ɖʱ (Hindi) nor to realised voicing (Tamil). ɖ|d cell BLOCKED_NO_SOURCE (`NIGHT_NOTES.md:168-169`) |
| Geminate / length | No phonemic gemination (long ː in hi is vowel length) | Phonemic geminates ʈː ɳː ɭː etc.; letter route emits Cː collapsed to C span (`TA_JOINT_PROBE_PLAN.md:43,53-54`) | Geminates are a separate context class, never pooled into the singleton cell; tonight's cell is singleton intervocalic only |
| Nasal | ɳ phonemic (559 unique Mixed23; medial 302 / final 257) | ɳ phonemic (2,055 ta-slice tokens) | Shared cell exists, but Tamil ɳ|n is REJECTED on real speech (pooled+medial, `ATLAS.md:147`) and tonight's nasal cell FAIL_REAL as expected-fail control (`NIGHT_NOTES.md:168`) — no nasal claim either way |
| Lateral | No phonemic ɭ (retroflex lateral appears only marginally; hull has none) | ɭ phonemic (4,032 tokens; medial 2,941 / final 1,091 ta-slice) | ɭ has **zero Hindi donor mass to reuse**; lateral FAIL_REAL both calibrations tonight (`PLAN.md:1934-1935`) is a measurer block, not evidence about learnability |
| Approximant / flap | ɻ not phonemic (ɽ flap allophonic of /ɖ/); hull ɻ = 0 | ɻ phonemic, ta-only breadth (1,099 tokens; ழ CONFIRMED) | Same as ɭ: nothing to reuse from hi labels. Approximant cell is MARKING_LEVEL_MAX (PROVISIONAL twin cap, §3) — detection without joint identity |
| Fricative | ʂ from hi (354 unique; largely loanword/Sanskrit register) | ʂ Grantha loanwords only (248 tokens; ஷ PROVISIONAL) | ʂ|ʃ has NO CELL in either language (`DONOR_ATLAS` ʂ row); shared-place fricative transfer is untested |
| Context distribution | ʈ spread initial/medial/final (219/1,126/413); ɖ final-heavy (182/318/197) | ʈ medial-dominant (63/3,047/24); ɖ medial-dominant (96/4,592/83) (`DONOR_ATLAS` App.A) | Tonight's intervocalic-only cell sits in Tamil's densest context but Hindi's final/ɖ contexts are untested — context transfer (§4 Arm A5) is wide open |
| Orthography → IPA | hi hull labels via espeak/FLEURS route (exact G1 route receipted in `DATA_LICENCES.md` corpus check, segment-level route not locally tabulated) | Letter route: ட→ʈ always, no voicing rule; ~12 PROVISIONAL letters (ச, ந/ன, ர/ற, வ, Grantha) (`ta_donor_prep.py:59-96`) | Tamil pool is `CANDIDATE_RULE_EXECUTION_CLEAN` at best, never MIT-verified (`TA_JOINT_PROBE_PLAN.md:160-166`); PROVISIONAL twins excluded/capped by cell (§3) |

**Shared host/modifier/context/contrast structure.** Both languages
share: retroflex *place* as a core-lane value (not a modifier — unlike
ˤ/ʼ, retroflex is a BASES place, `phonetics_v2.py:98`), the stop pair
ʈ|t and ɖ|d as place twins, ɳ as place twin of n, intervocalic
position as the densest training context, and singleton (non-geminate)
realisation as the canonical cell. Neither language has retroflex
*modifier* composition (no ʲ/ʷ/ˤ on retroflex hosts in hull or donor);
the only compositional question is place×manner (stop/nasal/lateral/
approximant hosts of one place feature) and place×context — exactly
what §4 discriminates. Hindi additionally carries the laryngeal axis
(aspiration/breathiness) on retroflex hosts; Tamil carries the
quantity axis (gemination). Tonight's donor teaches neither axis
(letter route has no ʰ/ʱ and collapses Cː), so a JOINT pass on the
singleton voiceless cell is evidence about *place access*, not about
laryngeal or quantity composition.

## 3. Learned capability vs inventory presence: what the screen proves

### 3.1 The measured facts (frozen thresholds, h8 primary)

Calibration (real Tamil speech, sentence-disjoint, thresholds from
real dev only): stop_voiceless intervocalic **JOINT_CALIBRATED**
REAL AUC .995, BA .98, twin FA .013–.022, hull FA ~0
(`NIGHT_NOTES.md:162-164`; `PLAN.md:1928-1930`); codec tier h8
AUC-lo95 .965, BA .916, twin FA .045, hull FA .0025, OTHER-place AUC
.997 with place-identity gate True (`NIGHT_NOTES.md:111-113,155-158`;
`PLAN.md:1929-1931`); permutation null PASS, 0/1000 exceedances, null
mean .4996–.5002 (`NIGHT_NOTES.md:152-154`). Layer h8 selected on dev
for both calibrated cells (`NIGHT_NOTES.md:169-170`; `PLAN.md:1939`
"layer h8 primary (selected on dev)"). Approximant intervocalic
CALIBRATED_REAL_ONLY (AUC .982–.986, BA .94–.95) but verdict capped
MARKING_LEVEL_MAX by the PROVISIONAL twin route (ர/ற collision,
`TA_JOINT_PROBE_PLAN.md:69-73`; `NIGHT_NOTES.md:113-115`). Lateral
FAIL_REAL all layers (BA .71–.78, AUC .85–.89) and nasal FAIL_REAL —
both measurer-blocked (`NIGHT_NOTES.md:166-169`). Tamil PER floor
.479 > .40 INVALID_EVALUATOR with 0 retroflex phones emitted stands
unchanged (`CURRICULUM_DESIGN.md:462-464`); the probe calibrates
hidden-state joint identity and never rescues PER
(`TA_JOINT_PROBE_PLAN.md:89-92`). Claim ceiling per cell: stop =
JOINT_CALIBRATED, approximant = marking-level max, lateral/nasal =
no claim (`NIGHT_NOTES.md:107-110`).

Screen (500 steps, saves 100/250/500, 200-row retroflex-bearing panel,
single independent prompt — see confounders §3.3; fixed-sequence
500→250→100 interpretation, `PLAN.md:1940`):

| save | donor stop recall | FS0 stop recall | Δ (donor−FS0) | donor approximant | FS0 approximant | lateral (descriptive only) |
|---|---|---|---|---|---|---|
| 100 | .880 (BA .939) | .350 (BA .672) | +.530 | .833 | .778 (Δ +.056) | donor − FS0 +.152 |
| 250 | .940 (BA .968) | .316 | +.624 | .889 | .639 (Δ +.250) | Δ +.179 |
| 500 | .991 (BA .994) | .368 | +.624 | .889 | .667 (Δ +.222) | Δ +.357 |

Donor stop JOINT_CALIBRATED at every save with monotonic dose
(`NIGHT_NOTES.md:93-96`; `PLAN.md:1932-1933`); FS0 flat .316–.368 =
"weak partial parent realization, no acquisition without donor"
(`NIGHT_NOTES.md:101-102`; `PLAN.md:1937-1938`). Ledger S73-03 records
the same numbers as CONFIRMED with scope "intervocalic retroflex stop
identity acquired from 1667 donor rows within 100 steps (descriptive
dose curve, single seed); no lateral claim; no retention/transfer
claim" (`reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md:513`).

### 3.2 What this proves — and the four readings it does not separate

Proved (for the tested form only, repo rule 1): from parent D3A3000,
500 steps of Tamil donor training (share .25 recipe inherited from
KAEJ1, §6) yields generated intervocalic ʈ that a frozen,
codec-validated probe classifies as retroflex-stop identity (recall
+ twin FA + place identity all gated) at 100 steps already, while
matched replay-only continuation does not move. That is *access*
(evidence rung (e) for one cell, `ATLAS.md:16`), decisively above FS0.

Not separated — each predicts exactly this pattern:
- **Acquisition from zero.** The donor rows contain 8,913 real ʈ tokens
  behind the probe (donor prep census) — 100 steps at share .25 over
  1,667 rows is hundreds of draws of the target cell. Fast learning of
  a *new* place feature is possible; the screen has no zero-exposure
  control (e.g. a parent with retroflex labels stripped) to exclude it.
- **Reuse of pre-existing capability.** The parent already drew hi
  ʈ/ɖ/ɳ/ʂ labels through G1 + the cumulative lineage. FS0's flat
  .32–.37 (well above chance twin FA, BA .672 @100) is itself evidence
  the parent *partially realises* Tamil ʈ without any Tamil training —
  "weak partial parent realization" is the recorded reading
  (`NIGHT_NOTES.md:101-102`). Whether those .35 are hi-carried place
  features fired by Tamil vowels/prompts, or generic stop phonetics
  leaking through the probe, is undecided without Arms A0/A3 (§4).
- **Contextual adaptation.** The panel is retroflex-bearing rows only,
  read intervocalically. 100-step success concentrated in the trained
  context is equally consistent with "learned Tamil intervocalic ʈ
  phonetics" and with "re-tuned an existing place detector to one
  context". No initial/final/geminate readout exists.
- **Compositional transfer.** Only the trained host (ʈ) in the trained
  context was read at joint level. ɭ/ɻ (untrained hull hosts) are
  measurer-blocked/capped, ɖ has no source, ɳ failed — so
  place×manner composition has *no* joint readout tonight. Marking-
  level approximant movement (+.056→+.250) is detector evidence only
  (NDR-02: marking ≠ identity, `CURRICULUM_DESIGN.md:88-91`).

The `CURRICULUM_DESIGN.md` T2 reading stands: retroflexes in the
parent are **exposure-only** (labels drawn via hi, joint competence
never measured, `CURRICULUM_DESIGN.md:453-455`). Tonight upgrades
exactly one Tamil cell to (e)-adjacent access; it does not upgrade
the Hindi cells, which remain NO_EVIDENCE (`ATLAS.md:147`).

### 3.3 Confounders (each maps to a §4 control)

1. **Lexical / cognate overlap (FLEURS hi/ta).** Both donor pools are
   FLEURS (hi rows FLEURS train per `DATA_LICENCES.md`; ta screen
   FLEURS `ta_in` rev `70bb2e84`). FLEURS sentences are parallel
   across languages (same source sentences, translated) — Sanskrit-
   derived vocabulary (tatsama loans with genuine retroflexes) is
   shared. No local overlap audit (filename/text/segment n-gram join
   hi-train × ta-panel) exists; sentence-disjoint within ta does not
   exclude cross-lingual sentence twins. Control: §4 overlap audit +
   cognate-excluded panel subset.
2. **Vowel-context distribution.** Tamil ʈ is medial-dominant
   (3,047 medial vs 63 initial); the probe cell is intervocalic only.
   Neighbouring-vowel identity is not stratified in the screen readout
   (token JSONL carries prev/next, `TA_JOINT_PROBE_PLAN.md:145-147`,
   but no per-vowel recall is receipted locally). A vowel-specific
   shortcut (e.g. back-vowel coarticulation) would pass tonight's cell
   and fail elsewhere. Control: per-vowel-context recall table (§4).
3. **Single-voice prompt panel.** The 200-row panel shares **one**
   independent prompt donor (different recording/text enforced,
   `ta_screen_entries.py:62-76`; self-prompt defect fixed,
   `NIGHT_NOTES.md:87-89`). Speaker/voice generalisation is therefore
   untested (n_voices=1); repo rule 3 (donor-host gap) and the
   transfer-matrix `cross_speaker` axis both demand ≥2 voices. FS0's
   .35 could partly be prompt-voice familiarity. Control: ≥4-speaker
   prompt crossing (§4; `RETENTION_PANEL_PREREG.md` prompt rules).
4. **Panel selection (retroflex-bearing only).** Panel = dev rows
   containing ʈ/ɭ/ɳ/ɻ (`ta_screen_entries.py:25,58`), first 200 by
   filename. Twin FA is measured on probe negatives (real plain t +
   hull), not on generated plain-t Tamil sentences — generated-domain
   twin damage (does Tamil training make plain t sound retroflex?) is
   unmeasured. Coverage/alignment on GEN tokens and Manski bounds per
   rate are not receipted locally for the screen (probe JSONs are
   worker-side `staging-ta1/probe_gen_*.json` per ledger S73-03).
   Control: generated twin panel + common-sample paired readout (§4).
5. **Single seed, single dose trajectory.** Seed 23 only; saves are
   checkpoints along one trajectory (LR-schedule caveat form from
   `PREREG_V2.md` training contract). No seed-2 replication; claim
   ceiling "descriptive dose curve, single seed" (ledger S73-03).
6. **Replay inheritance.** The screen cloned KAEJ1 (zero-AR pool), not
   KAEJ2AR2 — see §6. AR retention under Tamil training is unmeasured;
   any future retention claim from these checkpoints carries the
   S72-07 caveat until `RETENTION_PANEL_PREREG.md` is run.

## 4. Discriminating LAN experiment (minimal design)

Goal: separate (i) acquisition-from-zero, (ii) reuse of pre-existing
(hi-carried) capability, (iii) contextual adaptation, (iv) compositional
transfer — with no causal attribution to Hindi without the matched
control. All readouts reuse existing machinery verbatim: Tamil joint
probe chain `ta_probe_extract.py → ta_probe_multiclass.py [--rt-tokens]`
(frozen REAL thresholds, codec gates judge GEN cells,
`ta_screen_entries.py:124-144`), permutation null `ta_permnull.py`
(0/1000 form), ka-style paired sentence-cluster bootstrap 10,000× +
Manski bounds (KABIG form, `PLAN.md:1906-1908`; `NIGHT_NOTES.md:46-49`),
and generation via `run.sh gen` at the training-time revision
(`ta_screen_entries.py:47-51` contract). Pre-register before queueing;
commit the preregistration before the run (AGENTS.md).

### 4.1 Arms (all from parent D3A3000 `checkpoint_003000`, EMA, seed 23 unless stated)

| arm | training | tests | discriminates |
|---|---|---|---|
| A0 Parent zero-shot (generation only, 0 GPU-h train) | none — generate D3A3000 on Tamil panel + Hindi retroflex panel | Tamil stop cell; Hindi ʈ|t, ɖ|d cells (new CPU calibration on hi real speech first, `DONOR_ATLAS` U4 recipe) | Gives the missing parent cell. If parent Tamil recall ≈ FS0 .35 and parent Hindi recall high → reuse candidate; if both ≈ FS0 → generic partial. **Without A0 every transfer reading is capped DESCRIPTIVE_NO_PARENT** (`CURRICULUM_DESIGN.md` §1.3) |
| A1 FS0 (exists) | replay-only, matched steps/pool/seed (have: .350/.316/.368) | same | continuation drift control (have) |
| A2 Donor full (exists) | Tamil donor 500 (have: .880/.940/.991) | same + held-out contexts/hosts below | acquisition/access (have) |
| A3 Hindi-only transfer (NEW, 1 train) | hi retroflex-dense slice only (FLEURS hi train rows containing ʈ/ɖ/ɳ, matched steps/share/seed/pool to A2; **zero Tamil rows**) | Tamil stop/approx/lateral cells + Hindi cells | **The causality arm.** Tamil gain without Tamil donor ⇒ hi-carried trait reused/adapted. No Tamil gain ⇒ Tamil donor rows (phonetics/contexts/cognates) did the work. No arm, no Hindi attribution |
| A4 Host-holdout (NEW, 1 train or readout-only) | Tamil donor with stop-cell rows excluded (approximant+lateral+nasal rows only), matched steps | stop cell (held-out host) + trained hosts | Compositional place×manner: held-out ʈ acquired without ʈ training ⇒ place composes across manners. (Readout-only variant: read A2's untrained-context cells first — cheaper, weaker) |
| A5 Context-holdout (readout on A2/A3, 0 GPU-h train) | — (same checkpoints) | initial / final / geminate ʈ cells (new per-context calibrations; ʈ|t precedent: medial .991 validated, pooled REJECTED — `TA_JOINT_PROBE_PLAN.md:29`) | Contextual adaptation: intervocalic-only pass + initial/final at parent level ⇒ context memorisation (H2 falsifier form, `CURRICULUM_DESIGN.md` §4) |

Minimal new GPU: A3 (1 training ≈ screen arm) + generations. A0/A5 are
generation+CPU on existing/frozen probes. A4 is the only other training
and can be deferred to a second stage if A3 is positive.

### 4.2 Panels, controls, metrics, gates

Panels (all frozen before generation, prompt ≠ target by construction):
- **Tamil panel v2**: ≥200 retroflex-bearing rows stratified by
  context (initial/medial/final/geminate) × neighbouring vowel, ≥4
  distinct prompt voices (crossed: each text × ≥2 prompts), plus a
  **generated twin panel** (plain-t Tamil sentences) for generated-
  domain FA — fixes confounders 2–4 (§3.3).
- **Hindi panel**: hi dev rows with ʈ/ɖ/ɳ, same stratification; needs
  CPU calibration of hi ʈ|t / ɖ|d joint cells on hi real speech
  (sentence-disjoint; codec tier) before any A0/A3 reading counts —
  0 GPU-h, sequenced first (`DONOR_ATLAS` U4: "validate the Tamil ʈ/ɖ
  probes on real Hindi speech").
- **Overlap audit (CPU, before queueing)**: filename / normalised-text /
  IPA n-gram join hi-train × ta-panel; report cognate-twin subset and
  read A3 Tamil gain on the disjoint subset separately (confounder 1).

Metrics per cell (ka/Tamil forms, never pooled across contexts):
recall at frozen threshold + twin FA + hull FA + place-identity
(other-place) leg; coverage + Manski bounds `[hit/read,
(hit+read−scored)/read]`; paired donor−FS0 and A3−A1 deltas with
sentence-cluster bootstrap 10,000× (seed fixed in prereg); per-vowel-
context recall table; EOS co-primary (caps/premature/late vs parent).
Gates copied from probe plan §2: real AUC ≥.90, BA ≥.85, FA_twin ≤.05,
FA_hull ≤.10; codec RT AUC-lo95 ≥.80, BA ≥.75, FA_twin ≤.15
(`TA_JOINT_PROBE_PLAN.md:77-87`). Acquisition PASS form (pre-register
the numbers; suggested, ka-shaped): Δrecall vs matched FS0 ≥ +.30 with
CI-lo ≥ +.20 **and** twin FA ≤ .05 (real) / ≤ .15 (codec) on common
samples. Transfer PASS (A3): Tamil Δ vs A1 meets the same form with
Hindi donor cell itself PASS (donor-floor rule — gap uninterpretable
if donor not acquired, `CURRICULUM_DESIGN.md` §1.3). Composition PASS
(A4/A5): held-out cell meets acquisition form while trained cells stay
joint (base intact).

Decision table (pre-register verbatim):

| outcome | reading |
|---|---|
| A0 Hindi high, A0 Tamil ≈ FS0, A3 Tamil PASS | hi-carried place reused + adapted to Tamil contexts (transfer, tested form) |
| A0 both low, A2 PASS, A3 fail | Tamil-donor acquisition; hi labels alone insufficient — acquisition-from-zero *for this recipe* (zero = parent state, still not pretraining-zero) |
| A2 intervocalic PASS, A5 initial/final fail | contextual adaptation only; per-context minima required (`CURRICULUM_DESIGN.md` §4 H2) |
| A4 held-out ʈ PASS without ʈ training | place composes across manner (H3-positive for place axis) |
| A3 Tamil PASS only on cognate-overlap subset | lexical-overlap artefact; disjoint-subset reading governs |
| Twin FA explodes with AUC flat (any arm) | marking shortcut; close form, detector ≠ identity |

### 4.3 Cost estimate (labelled estimate class, precedent-based)

Precedent: Tamil screen charged band ≈2–4 GPU-h for donor+FS0 incl.
generation/readout across three saves (`TA_JOINT_PROBE_PLAN.md:189-192`;
realised loop ~0.25 GPU-h at matched ka doses, charged ~1.3 h train +
~0.3 h gen per arm to 1000 steps in the ka form). LAN minimal:
A0 generations (2 panels × 2 checkpoints ≈ 0.6 GPU-h) + A3 training
(500 steps ≈ 0.7–1.3 GPU-h charged) + A3 generations + CPU calibrations
(0 GPU-h) ≈ **2.5–4 GPU-h total**; A4 adds ≈1.5–2 GPU-h if run.
Quote the charged band until `acquisition_cost` records the series
(`TA_JOINT_PROBE_PLAN.md:192-193` rule). Ceiling 380 GPU-h unchanged
(`PLAN.md:1902-1904`: 227.751/380 at last gate); replay minima
precondition from `CURRICULUM_DESIGN.md` §2.2.5 applies before queueing
— which requires closing §6 first (AR-protected pool for any new arm).

## 5. Reuse shortlist: which languages/capabilities share this representation

Inventory-gap driven (hull = G1/D3A3000 lineage; donor = measured
slice). Retroflex place trait holders per `DONOR_ATLAS.md` retroflex
row: Mixed23 hi only (pl/ru ʂʐ fricatives aside); candidates
**ta ml pa te bn ur sd**, ɻ ta-only. Ranked by (gap × readiness):

1. **Malayalam (ml)** — same Dravidian retroflex system incl. ɭ/ɻ/ɳ +
   geminates; IndicVoices ml 339,508 / _R 31,106 (`SELECTION.md:170-173`).
   Floor UNKNOWN (must be measured CPU-first); probe portability from
   ta is the cheapest reuse test after A3. If A3/A4 show place
   composition, ml is a listening-light access case (~100-step class).
2. **Telugu (te) / Kannada (kn-era te row)** — Dravidian retroflex
   stops/nasal/fricative (ʂ|ʃ row candidates `te`); same IndicVoices
   family. No local floor/probe receipt — CPU floor first.
3. **Punjabi (pa) / Bengali (bn) / Urdu (ur) / Sindhi (sd)** —
   Indo-Aryan retroflex stops incl. aspirated/breathy ʈʰ ɖʱ hosts
   (hi ʈʰ 141 already in hull labels). Reuse tests the *laryngeal*
   composition Tamil cannot (aspiration on retroflex hosts); measurer
   NONE today (VOT unbuilt, `SELECTION.md` §3.5 Gujarati note) — blocked
   on instrument, not on representation.
4. **Gujarati (gu) breathy × retroflex** — bʱ dʱ ɟʱ ɡʱ + ʈʰ novelty
   (`SELECTION.md:193-198`); IndicVoices_R gu only 1,129 train rows
   (`docs/datasets/REGISTRY.md:130-132`) — needs IndicVoices proper +
   STIT QC + VOT instrument. Highest cost; deferred behind the VOT build.
5. **Hindi itself (more data)** — the donor-language control capability:
   a calibrated hi ʈ|t/ɖ|d joint cell (§4) retroactively grades the
   hull's retroflex exposure-only state and anchors every transfer gap
   (`DONOR_ATLAS` redundancy row: "the Tamil L12 probe recipe
   re-validated on Hindi real speech"). Zero new language risk; do first.

Non-reuse (explicit): ɻ reuse beyond ta/ml is unsupported (ta-only in
Mixed23 candidate list); ʂ|ʃ reuse has no validated cell in any
language; geminate-retroflex (ʈː) reuse is blocked on the class-blind
duration instrument (`ATLAS.md:149` geminate NONE usable) in every
candidate language. Any shortlist promotion before §4 A3 reads out
would repeat the S73-03 scope error (transfer claimed from a single-
language screen).

## 6. Replay audit (summary — full audit in REPLAY_AUDIT.md)

The Tamil screen's training entries clone `SA-E1-DGX-KAEJ1-TRAIN2`
(donor) and `SA-E1-DGX-KAEJ1FS02-TRAIN` (FS0)
(`ta_screen_entries.py:45-46`), and `train_entry()` replaces only gate
stage, donor/dev/receipt paths, donor language, run name, steps and
saves (`ta_screen_entries.py:86-94`) — **the replay manifest is never
replaced**. KAEJ1's replay is `staging-step4/replay_pvdeespt_trim.jsonl`
(3,021 rows, 10 languages en/it/hi/xh/yo/sw/cs/de/es/pt, **zero AR
rows**, `PREREG_V2.md:47`; `PREREG_V3_ARMITIGATION.md:6-8`;
`REPLAY_DESIGN.md:204`), whereas the AR-protected KAEJ2AR2 uses
`staging-ka1/replay_plusar.jsonl` (3,381 rows = 3,021 + 360 AR,
expected ≈639 AR draws/1000 steps, `ka_armit_entries.json:5`;
`REPLAY_DESIGN.md:204-205`). The Tamil screen therefore inherited the
**KAEJ1→KAEJ2AR2 omission pattern verbatim**: AR retention ran with
zero replay protection. No local copy of either manifest exists in
this checkout (`REPLAY_AUDIT.md` §2 search log; `REPLAY_DESIGN.md:511-514`
same finding) — the inheritance is proved from the builder code, the
worker-side census is BLOCKED-absent with an exact LAN checklist
(`REPLAY_AUDIT.md` §4). Consequence: TAMIL1 checkpoints carry an
unmeasured AR-retention risk (S72-07 archetype: donor dose-dependent
AR dPER +.022/+.042/+.062 at zero AR draws, restored to 0.0000 median
with ≈639 draws, `CURRICULUM_DESIGN.md` §1.6); `RETENTION_PANEL_PREREG.md`
is the required readout before any promotion language.

## NOT verified

- G1-pool hi retroflex token/draw census; realised exposure for any
  retroflex segment (§1.3 gaps 1–2). Mixed23 counts are a different
  backbone's labels, not G1 exposure.
- Parent (D3A3000) zero-shot Tamil/Hindi retroflex cells (Arm A0 not run).
- Hindi joint cells (ʈ|t, ɖ|d) on any checkpoint; hi/ta lexical-overlap
  rate; per-vowel-context screen recalls; generated-domain twin FA.
- Lateral/approximant joint identity (measurer-blocked/capped); ɖ cell
  (no source); geminate and initial/final contexts.
- Worker-side replay census for the as-run Tamil screen (manifest
  absent locally; builder-code inheritance proved, counts on worker).
- Screen generalised beyond seed 23 / single prompt voice / 200-row
  retroflex-bearing panel.

## Amendment 2026-12-27 evening (Neon Q1, coordinator-adopted; governs §4 ordering)

1. **A3/A4 deferred behind 0-train-GPU diagnostics.** Before any new
   training: (i) A0 parent zero-shot on Tamil under both default/unk and
   `hi` language conditioning (`lang_film` confound: A2 trains a `ta`
   row via `add_language`, `acquire3.py:541-544`; A0/A3 have none) plus
   calibrated Hindi ʈ|t / ɖ|d cells; (ii) reverse-transfer read of
   existing TAMIL1@500 on Hindi ʈ|t and ɖ|d; (iii) A5 context holdout on
   TAMIL1@500 prioritizing voiceless geminate ʈː vs tː; (iv) generated
   plain-t twin FA + Manski bounds; (v) FLEURS hi/ta sentence-ID overlap
   audit (ID-level, not only text/IPA n-grams).
2. **A3 reframed:** it tests *marginal Hindi-dose* transfer on an
   already-Hindi-trained parent. A3 FAIL does not falsify pre-existing
   G1-Hindi reuse in A2, and A3 PASS is the informative direction only.
   The ட→ʈ intervocalic allophony (voiced/flapped [ɖ/ɽ] vs Hindi
   voiceless [ʈ]) must be accounted for before any A3 reading counts.
3. **A4 dropped until measurable:** non-stop Tamil hosts are
   FAIL_REAL/ marking-capped, so A4 cannot meet its own donor-floor
   rule; dropping every ட-bearing sentence also biases selection.
