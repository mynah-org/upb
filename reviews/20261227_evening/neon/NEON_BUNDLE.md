You are an independent scientific co-investigator reviewing UPB (a compact
shared phonetic backbone TTS lineage built on Pocket-TTS/Mimi latents).
Read-only review: do not propose editing files or running commands; judge
the documents below. Confirm the END OF INPUT marker and the file count in
your first line. Separate measured facts from hypotheses. End with a clear
verdict per question (Q1-Q4) and one overall verdict.

Context facts (measured, verified by the coordinator):
- Tamil retroflex stop screen: donor recall .880/.940/.991 at 100/250/500
  steps vs FS0 control .350/.316/.368 (JOINT_CALIBRATED cell, frozen REAL
  thresholds, h8 backbone features on generated audio; permutation null PASS).
- The Tamil screen builder cloned the ka screen entries and never replaced
  the replay manifest: the pool inherited is the zero-Arabic pool
  (3,021 rows, 0 AR) that a prior ka run (KAEJ1) degraded Arabic with
  (dose-dependent, FS0 0.000); the AR-protected pool (+360 AR rows) was
  built for KAEJ2AR2 from that lesson. Worker census pending.
- Plasticity matrix DE->ES (500 steps, 2 seeds): L4 full fine-tune ES
  .0889/.0890 DE .1113/.1202; L3 selective-freeze ES .0881/.0922,
  DE .1060/.0978 (paired vs L4: ES -0.0026/+0.0056, DE -0.0040/-0.0209);
  L1 encoder-only ES .1287/.1281 (insufficient both seeds) with best DE
  retention .0835/.0843. Code audit: encoder trains in all scopes;
  backbone LR 1e-5, encoder LR 2e-4 (AdamW, wd 0, per-group clip 1.0);
  L3 freezes layers 1-12 + flow_net, trains layers 0,13-23 + out_eos.
  Adoption gates (prescribed): ES noninferiority +0.015 AND DE superiority
  (point <= -0.015, paired CI-hi < 0) both seeds, hitmax veto. DE
  superiority met in 1/2 seeds only.
- Domain shift (PT, Mimi latents, broad classes): RT->RT AUC .868,
  RT->GENflow .446 (inversions), RT->GENmimi .511, GENmimi->GENmimi .527.
  Residual-content probe (backbone taps, teacher-forced): primary matched
  AUC 1.000 but no lift over acoustic Z ceiling (0.928); margins fail.

Q1 (Tamil transfer): The design separates acquisition-from-zero, reuse of
Hindi-carried capability (Hindi-only training arm A3, zero Tamil rows),
contextual adaptation, and compositional transfer (host/context holdouts),
with a parent zero-shot cell (A0) currently missing. Is this the minimal
discriminating design? What confounders remain (cognate overlap, single
prompt voice history, selection effects)? Is the Hindi-arm interpretation
sound given the parent already contains Hindi anchor training?

Q2 (zero-AR inheritance): Given builder-proved zero-AR replay for the
Tamil screen from an AR-bearing parent, how should the retention panel be
ordered and gated? Should TAMIL1 checkpoints be treated as research-only
until AR retention is measured? Any further consequence for the fast
acquisition claim (100-step .880) itself?

Q3 (plasticity): Under AdamW with per-group clipping, freezing cannot
change per-parameter step size on shared parameters, only total
displacement. Proposed discriminating arm: L4 with backbone LR scaled by
the measured update-norm ratio alpha (L4-LRA), same dose/seeds, decision
rule pre-registered. Is this the right minimal control, or is there a
cleaner one (e.g. matching total displacement post-hoc via interpolation)?
What would falsify "selective freezing helps" here?

Q4 (EOS/domain-shift): E1 trains the residual head on free-running
captures (deployment domain) vs TF-carried arm; E2 repeats RT->GEN
transfer in backbone L12 space vs Mimi latents on identical items. Tamil
GEN readouts already transfer in backbone h8 space at frozen REAL
thresholds while Mimi latents are near-chance. Is the
representation-space hypothesis the right reading, and are E1/E2 the
experiments that decide it? What alternative explanation survives?

Keep answers decisive but proportionate: adopt / revise / reject per
question with the single most important correction each.

=== FILE 1: tamil/TAMIL_TRANSFER.md ===

=== FILE 1: tamil/TAMIL_TRANSFER.md ===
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

=== FILE 2: tamil/RETENTION_PANEL_PREREG.md ===
# Tamil retention panel — preregistration-ready spec (2026-12-27 evening)

Status: SPEC ONLY (preregistration-ready; commit before queueing per
AGENTS.md). Zero SSH/GPU used to write it. Purpose: measure what
500 steps of Tamil retroflex donor training (TAMIL1) did to the
capacities its parent D3A3000 already held — above all Arabic, which
ran with zero replay protection (`REPLAY_AUDIT.md` §1). No promotion
language follows from this panel's PASS alone (screen ≠ promotion;
`PREREG_V2.md` claim ceilings).

## 0. Lineage (exact checkpoints)

- **Parent (control, paired baseline):**
  `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt` (D3A3000, sha prefix
  `cdcf1bf1…`, `ATLAS.md:38`) = TRIM25P (DE→ES→PT cumulative,
  `ATLAS.md:37`) + CV17-ar natural dose 3000. EMA weights (KAEJ recipe
  form, `PREREG_V2.md` training contract).
- **Donor (test):** TAMIL1-S23 checkpoint_000500 (500 steps; saves
  100/250/500 exist — primary readout at 500, dose descriptives at
  100/250). **FS0 control:** TAMIL1FS0-S23 checkpoint_000500
  (replay-only matched; have Tamil cells, need AR/ES/DE/PT legs).
- Trainer revision: as-run screen under PLAST9/r9 gate
  (`ta_screen_entries.py:86`; `PLAN.md:1942-1950` S72-12) — record
  as-run rev + config sha on worker before generating (cross-revision
  caveat form, `NIGHT_NOTES.md:184-186`). Generation via `run.sh gen`
  at training-time revision (`ta_screen_entries.py:47-51`).

## 1. Critical capacities and panels (by reference; worker manifests)

All panels are existing worker eval manifests — spec by reference,
hash-pinned at queue time (AGENTS rule 10). Sizes are as-built;
enlarged forms noted where the 100-item diagnostic is underpowered.

| leg | capacity at risk (parent evidence) | panel (manifest by reference) | n | metric |
|---|---|---|---|---|
| R-AR (primary) | AR contrasts acquired at D3A: q\|k (.446 D3a / .502 D3b PASS §59 form, `ATLAS.md:88`), ʕ\|ħ retained-form PASS .938–.969 (`ATLAS.md:108`), AR PER PASS 0.259–0.280 (`ATLAS.md:108-109`); EOS pathology inherited (PV late .42–.47, PT premature .24–.32 — co-primary guardrail, §3) | `ar_donor/dev.jsonl` retention panel, seed 11 (disjoint from the 360-row replay subsample by construction, `PREREG_V3_ARMITIGATION.md:34,43`) + enlarged q panel if available (213 marked/81 spk form, `ATLAS.md:88`) | 100 diagnostic (`ARMITIGATION_READOUT.md:10` ar_nat 100 items); enlarged preferred | paired collapse-PER vs parent (median + aggregate, `PREREG_V3` mitigation form) + q\|k / ʕ\|ħ probe legs where calibrated |
| R-ES | ES acquired (PER at floor; ɾ\|r etc. REJECTED cells — PER leg only, `ATLAS.md:126`) | `exp/s1/es_dose/eval_manifest.jsonl` (`ka_ret_dees_entries.py:30`), seed 11, `--languages es` | 100 rows (diagnostic; NOT §62 500-item dual-bulk, builder docstring) | paired PER vs parent (PLAST form) + EOS |
| R-DE | DE acquired: PER at floor @100, ç\|x contrast @500 codec-included (`ATLAS.md:124`); step-2 erosion precedent Δ+0.037 (`ATLAS.md:131-132`) | `exp/s1/de_dose/eval_manifest.jsonl` (`ka_ret_dees_entries.py:30`) | 100 rows | paired PER vs parent + ç leg if panel carries tokens |
| R-PT | PT acquired step-3 (nasal marking retained 0.772 SEQSTEP3; binary identity UNKNOWN, `ATLAS.md:127`); PT premature-EOS fragility (caps step3 s23 5 / s11 12, `ATLAS.md:134-135`) | `exp/s1/pt_dose/eval_manifest.jsonl` (`ka_ret_pt2_entries.py:25`; plain-eval clone — FREECAP template must NOT be reused, v1 rc6 lesson ibid.) | 100 rows, seed 11 | paired PER vs parent + premature-EOS leg (§3) |
| R-TA (donor-cell retention) | Tamil stop JOINT_CALIBRATED (have); approximant marking-capped; lateral FAIL_REAL | Tamil panel v2 per `TAMIL_TRANSFER.md` §4.2 (200-row as-run panel minimum; stratified v2 preferred) read on TAMIL1@100/250/500 vs FS0 + parent-A0 if generated | 200 as-run | joint recall + twin FA per cell/context (probe gates §2); lateral descriptive only |
| R-EOS (guardrail, all legs) | D3A EOS gates HALTED promotion (`ATLAS.md:38,109-111`): caps8 2.26% > 2.0% FAIL | standard panels' EOS traces (caps/premature/late vs parent) | per leg | breach @500 ⇒ STOP-harm form |

Floors (100-row panels, EMA): de .109, es .109, pt .223, fr .178
(`ATLAS.md:118-119`) — all ≤.30 quotable. Tamil PER floor .479 INVALID
— no Tamil PER leg (probe legs only, `TA_JOINT_PROBE_PLAN.md:89-92`).
AR floor: use the panel's own real-speech floor measured CPU-first on
worker (gate form `CURRICULUM_DESIGN.md` §1.4 G-floor); if > .40 the
AR PER leg is INVALID_EVALUATOR and only probe legs (q|k, ʕ|ħ) decide.

## 2. Gates (explicit; paired vs parent; write before results)

Primary form per retention leg = **paired vs parent on common items**
(same manifest/seed/prompts; per-item pairing, PLAST `plast_paired_delta.py`
form). Noninferiority (NI) margins are copied from measured precedents,
not invented:

- **R-AR PASS:** median paired ΔPER (donor−parent) ≤ **+.010** AND
  aggregate error delta ≤ 0 form (mitigation PASS form,
  `PREREG_V3_ARMITIGATION.md` readouts) AND FS0AR-analog sanity
  (TAMIL1FS0 AR median Δ ≤ +.010 — pool/continuation alone must not
  explain damage). Unmitigated S72-07 reference: median +.062 / +306
  errors — a Tamil reading near that is FAIL, not "small drift".
  q|k leg (where calibrated): recall NI margin **−0.10** vs parent
  point estimate with twin FA ≤ .05 (probe real gate,
  `TA_JOINT_PROBE_PLAN.md:78`).
- **R-ES / R-DE / R-PT PASS:** paired ΔPER point ≤ **+.015** (PLAST NI
  margin, `PLAN.md:1920`; `NIGHT_NOTES.md:141` CI-hi touches +.015
  form) — pre-register whether CI-hi ≤ +.015 is also required
  (recommended: point gate primary, CI reported; PLAST seed23 ES
  +0.0056 [−0.0027,+.0150] precedent). Hit-max-frames: no veto
  (PLAST form) but reported.
- **R-TA PASS (donor-cell retention of the screen claim):** stop cell
  stays JOINT_CALIBRATED at 500 on frozen thresholds (real gates
  AUC ≥.90 / BA ≥.85 / FA_twin ≤.05 / FA_hull ≤.10; codec RT lo95 ≥.80 /
  BA ≥.75 / FA_twin ≤.15, `TA_JOINT_PROBE_PLAN.md:77-87`) with recall NI
  **−0.10** vs as-run screen point (.991 @500 → ≥ .891). Approximant
  capped at marking-level regardless of numbers. Lateral: FAIL_REAL
  stays "no claim" — a lateral PASS on this panel would require
  recalibration, not a gate exception.
- **Conjunctive rule:** retention PASS requires R-AR + (R-ES ∧ R-DE ∧
  R-PT) + R-TA-stop. Any leg INCONCLUSIVE (floor invalid, coverage
  shortfall with Manski bounds including failure, missing cell) blocks
  the conjunctive PASS exactly like FAIL (`acquisition_cost` fail-closed
  form, `CURRICULUM_DESIGN.md` §1.5) — report leg-level verdicts beside
  the conjunctive verdict, never averaged away.
- **EOS STOP-harm:** caps8 > 2.0% or premature/late breach vs parent
  beyond parent's own D3A pathology levels (`ATLAS.md:109-111`) at
  500 ⇒ no extension, no seed 2 (STOP-harm form,
  `CURRICULUM_DESIGN.md` §2.3). EOS is never fixed by threshold fudge
  (S72-09 form).

Seeds: training seed 23 (as-run; single-seed ceiling stated). Generation
seed 11 for AR/PT legs (panel-built form) and the panel's built-in seed
for DE/ES dose panels — **record the actual seed per leg in results.json**;
generation seeds ≠ training seeds (`ATLAS.md:43-44` distinction). A
second-seed (11) TAMIL1 replicate is out of scope here (promotion-path
requirement, not retention readout).

## 3. Prompt-voice rules (binding)

1. **Independent prompt, never target:** prompt recording ≠ target
   recording and prompt text ≠ target text (Tamil self-prompt defect
   lesson, `NIGHT_NOTES.md:87-89`; builder enforcement
   `ta_screen_entries.py:62-76`). Assert on every manifest row at
   build time; 0 admissible rows ⇒ fail closed, do not patch prompts
   ad hoc.
2. **Same prompts across parent/donor/FS0** (paired design); prompt
   voice(s) frozen in the panel manifest by reference (sha).
3. **Cross-voice minimum:** ≥2 distinct prompt speakers per leg for
   any PASS (repo rule 3; allocator `speaker_min_per_language ≥ 4`
   default for pools, `CURRICULUM_DESIGN.md` §2.2.5 — panel floor 2
   stated here as the weaker panel rule, 4 preferred). The as-run
   Tamil panel's single prompt (`ta_screen_entries.py:65-76`) is below
   this floor: R-TA on the as-run panel alone caps at "single-voice"
   in the claim line.
4. **No level normalisation** hiding defects (AGENTS.md listening-pack
   rule, applied to readout audio); corpus recordings never presented
   as consented public voices.

## 4. Execution shape (worker chain; coordinator queues)

Entries mirror proven builders — do not hand-write new shapes:
DE/ES via `ka_ret_dees_entries.py` swaps (manifest/out/languages,
parent/D1000/FS0 triple, `ka_ret_dees_entries.py:28-42`) retargeted to
TAMIL1@500 / TAMIL1FS0@500 / D3A3000; PT via `ka_ret_pt2_entries.py`
plain-eval clone (never FREECAP capture mode); AR via the
`PREREG_V3` AR-panel form (seed 11, paired vs parent); Tamil via
existing GEN/SCORE entries (`ta_screen_entries.py:100-144` shapes).
Chain TRAIN→GEN→SCORE with SHA-256 per script (rule 10); readout on
worker, never left for the Mac. Cost: generation-dominated,
≈0.3 GPU-h per 100-item leg-arm (PLAST gen form) → 4 legs × 3 arms +
Tamil ≈ **2–4 GPU-h** labelled estimate (charged band; CPU scoring
0 GPU-h). Budget guard COMPLETE read before queueing; ceiling 380
unchanged.

## 5. Failure interpretation table (pre-registered)

| outcome | reading | next step (not automatic) |
|---|---|---|
| R-AR FAIL dose-like (FS0 intact, donor degraded) | S72-07 repeat under Tamil donor: zero-AR replay left AR unprotected | AR-protected replaypool (`replay_plusar` form) + matched FS0AR; do not extend Tamil dose |
| R-AR FAIL + FS0 FAIL equally | continuation/pool drift, not donor interference | pool/EOS track owns; Tamil claim unaffected but promotion blocked |
| R-AR PASS, R-ES/DE/PT FAIL (any) | partial tradeoff (Pareto form S72-10) | replay minima per capability (`CURRICULUM_DESIGN.md` §2.2.5); no promotion language |
| R-TA-stop FAIL on re-read (same ckpt) | screen readout fragility (threshold/prompt/coverage) | audit coverage/Manski + prompt crossing before any retrain |
| EOS breach any leg | STOP-harm | close dose line; EOS track owns |
| Floor INVALID on any leg | that leg INCONCLUSIVE by construction | probe legs only / CPU instrument first; never quote PER |
| All PASS | Tamil 500-step retention-clean *at diagnostic n=100 + single training seed* | promotion-path design still needs §62 dual-bulk 500-item form + seed 2 (`PREREG_V3` H2 outstanding) — this panel promotes nothing alone |

## NOT verified

- Worker manifest hashes/sizes/seeds as-run (spec by reference;
  pin at queue time). AR panel enlarged-form availability on dgx1.
- TAMIL1 as-run trainer revision/config sha (worker-side read, §0).
- Any retention number: no leg above has been run for TAMIL1 locally.
- Whether 100-item legs have power for the +.015 NI margin on DE/ES/PT
  (PLAST precedent CIs ±~.01 at n=100 — borderline; pre-register the
  CI reporting rule in §2 before seeing results).

=== FILE 3: tamil/REPLAY_AUDIT.md ===
# Replay-pool audit for the Tamil screen — Mac-local (2026-12-27 evening)

Status: AUDIT ONLY. Zero SSH/network/GPU used. Question: did the Tamil
retroflex screen (TAMIL1 donor + TAMIL1FS0, 500 steps, seed 23) train
with an AR-protected replay pool, or did it inherit the KAEJ1
zero-AR pool (`replay_pvdeespt_trim`, 3,021 rows, 0 AR rows) that
KAEJ2AR2 was built to fix (S72-07)?

**Verdict (builder-code proof): inherited zero-AR pool.** The screen
builder clones the KAEJ1 entries and never replaces the replay
manifest (§1). The worker-side as-run census is **BLOCKED-absent**
locally (§3–§4): no `replay_pvdeespt*.jsonl` / `replay_plusar*.jsonl`
exists in this checkout. Do not quote AR retention for TAMIL1
checkpoints until §4 is run and `RETENTION_PANEL_PREREG.md` reads out.

## 1. Inheritance chain (file-level proof)

1. Screen templates are KAEJ1, not KAEJ2AR2:
   `reviews/20261226_night/ta_prep/ta_screen_entries.py:45-46` —
   donor from `SA-E1-DGX-KAEJ1-TRAIN2`, FS0 from
   `SA-E1-DGX-KAEJ1FS02-TRAIN` ("Clones the proven ka screen shapes",
   `:4-6`).
2. `train_entry()` transforms exactly: gate stage VELDIST8→PLAST9,
   donor/dev/receipt `staging-ka1/`→`staging-ta1/`, donor language
   ka→ta, run name, steps 1000→500, saves 100/250/500/1000→100/250/500
   (`ta_screen_entries.py:86-94`). A repo-wide search for
   `REPLAY|replay` in that file returns **zero hits** — `UPB_REPLAY_MANIFEST`
   and `--replay-languages` pass through unchanged from the KAEJ1
   template commands.
3. KAEJ1's replay (frozen contract): `staging-step4/replay_pvdeespt_trim.jsonl`,
   languages en,it,hi,xh,yo,sw,cs,de,es,pt, max-replay-rows 4000
   ("identical to D3a", `reviews/20261225_phonetic/PREREG_V2.md:47`).
   Verified composition: 3,021 rows over sw/it/cs/pt/de/hi/en/yo/es/xh,
   **ZERO ar rows** (`reviews/20261225_phonetic/PREREG_V3_ARMITIGATION.md:6-8`;
   `reviews/20261226_macwindow/REPLAY_DESIGN.md:17,204`).
4. The AR-protected successor is a *different* manifest+entry set:
   KAEJ2AR2 commands pin
   `UPB_REPLAY_MANIFEST=/home/gabriele/upb-runtime/staging-ka1/replay_plusar.jsonl`
   with `--replay-languages …,ar`
   (`reviews/20261226_armitigation/ka_armit_entries.json:5`), built by
   appending a deterministic stride subsample (~360 rows, train file
   only, panel-disjoint, 62 speakers) to the 3,021-row base = 3,381
   rows (`reviews/20261225_phonetic/ka_replay_plusar_build.py:1-11`;
   `REPLAY_DESIGN.md:204`). Expected AR draws at the KAEJ recipe
   (D=6,000): 6000×360/3381 ≈ **639** (`REPLAY_DESIGN.md:205`).
5. Tamil screen dose is 500 steps (vs KAEJ 1000), so even under the
   protected pool the Tamil E[AR draws] would be ≈320 (D≈3,000 at
   share .25/batch 8 form) — but under the as-built inheritance it is
   **0**. The allocator audit independently records the 11-language
   protected composition (…+ar = 11 languages, 3,381 rows) vs the
   10-language base (`reviews/20261226_night/ALLOCATOR_AUDIT_PLAN.md:61-63`).

Caveat stated plainly: step 2 proves the *builder* inherited KAEJ1's
command strings. That the worker queue executed those strings
unmodified (no coordinator hand-edit) is itself a worker-side fact —
checklist item L1 (§4) closes it by reading the as-run
`staging-ta1/ta_screen_entries.json` + train `config.json` on dgx1.

## 2. Local search log (what was looked for, what exists)

Searched (Mac-local, this checkout): `replay_pvdeespt`, `pvdeespt`,
`replay_plusar`, `allocator_audit_out`, staging lists under
`reviews/`, `docs/`, `experiments/`, `PLAN.md`, `STATE.md`,
`FINDINGS.md`; filesystem glob for `replay_pvdeespt*.jsonl` /
`replay_plusar*.jsonl` (repo-wide `find`).

Found locally:
- Builder + prereg + design records (§1 items 3–4) and entry JSONs
  pinning the protected path (`ka_armit_entries.json:5,32`).
- Receipt stubs only: `REPLAY_DESIGN.md:511-514` already records
  "no usable replay/donor pool manifest exists locally…
  (`replay_pvdeespt_trim.jsonl`, `replay_plusar.jsonl`, `ka_donor.jsonl`
  are absent (only `…receipt.json` stubs under
  `reviews/20261221_trackc_review/export/…/20261219_step4prep/`)".
  Worker staging files named there: `staging-ka1/replay_plusar.jsonl`
  (3,381 rows incl. `duration`), 360-row AR subsample receipt,
  `staging-ka1/ka_donor.jsonl`.
- Allocator-audit plan expecting `staging-ka1/replay_plusar.jsonl`
  (wc -l = 3381) and a KAEJ2AR2 `config.json` with D=6000 steps
  (`ALLOCATOR_AUDIT_PLAN.md` §3 steps 0–1) — **prepared, not yet run**
  (its own status line); no `allocator_audit_out/` census was found
  locally.

Not found locally (BLOCKED-absent inputs to any numeric census):
- `replay_pvdeespt_trim.jsonl`, `replay_pvdeespt.jsonl` (untrimmed),
  `replay_plusar.jsonl` — zero files repo-wide.
- `staging-ta1/ta_screen_entries.json` (as-run Tamil entries),
  TAMIL1/TAMIL1FS0 train `config.json`, exposure receipts — worker-only
  (`NIGHT_NOTES.md` records outcomes; ledger S73-03 cites worker
  `staging-ta1/probe_*.json`).

## 3. Consequence (S72-07 archetype, measured precedents)

Zero-AR-replay KAEJ1 degraded AR dose-dependently (paired median
dPER +.022/+.042/+.062 at D250/D500/D1000; FS0 0.000 — donor-caused,
not drift); +360 AR rows (≈639 draws) restored AR completely (median
0.0000, aggregate −0.0053 vs +306 errors unmitigated)
(`CURRICULUM_DESIGN.md` §1.6; `PLAN.md` §13.31 S72-07 form;
`ALLOCATOR_AUDIT_PLAN.md` §1 anchors: 306 excess errors, vowel-
dominant +155). The Tamil screen ran the same unprotected shape for
500 steps from the AR-bearing parent D3A3000. **No AR numbers for
TAMIL1 exist locally — inventing any (draws, dPER, frame share) would
violate the task and repo rule 1.** Frame exposure (duration-weighted,
post-crop) of any AR rows is likewise unmeasured
(`REPLAY_DESIGN.md` §6 item 1).

## 4. LAN checklist (exact commands, worker via cpu.sh — coordinator runs)

Prerequisite: symmetric staging + hash-pin both workers (AGENTS rule
11); all CPU Python via `$STAGE/cpu.sh` (`$STAGE=~/fable-upb-staging`,
`docs/dgx.md`). Record every sha256 + interpreter/library fingerprint.

```bash
# L0 pin + locate (stop on mismatch)
export STAGE=$HOME/fable-upb-staging
cd ~/upb && git status --short && git log -1 --oneline
sha256sum reviews/20261226_night/ta_prep/ta_screen_entries.py \
  experiments/prosody/exposure_replay.py experiments/r9/next/exposure_audit2.py
ls -la ~/upb-runtime/staging-ta1/ ~/upb-runtime/staging-step4/ ~/upb-runtime/staging-ka1/

# L1 as-run replay manifest (the decisive read)
grep -o 'UPB_REPLAY_MANIFEST=[^ ]*' ~/upb-runtime/staging-ta1/ta_screen_entries.json | sort -u
# expect (inheritance hypothesis): .../staging-step4/replay_pvdeespt_trim.jsonl
# any other value refutes §1 step 5 — record it, do not paper over
CFG=$(find ~/upb-runtime/exp/nc1/TAMIL1-S23 -name config.json | head -1); echo $CFG
grep -o '"replay[^"]*":[^,}]*' "$CFG" | head -20   # manifest, languages, max rows, steps, share

# L2 language census of the as-run pool (CPU, manifest-only)
$STAGE/cpu.sh ~/upb/reviews/20261226_night/allocator_audit_prep/config_check.py "$CFG" /tmp/ta_config_check.json  # D assertion (adapt path if absent; else read config fields directly)
python3 -c "import json,collections; rows=[json.loads(l) for l in open('<ASRUN_REPLAY>') if l.strip()]; c=collections.Counter(r.get('language') for r in rows); print(sorted(c.items())); print('total',len(rows)); print('ar_rows',c.get('ar',0))"
# also: wc -l <ASRUN_REPLAY>; sha256sum <ASRUN_REPLAY>  (expect 3021 / 3381 + hashes)

# L3 expected exposure (allocator/exposure_replay forms, EXPECTED kind only)
$STAGE/cpu.sh ~/upb/experiments/prosody/exposure_replay.py --help   # confirm flags on deployed rev
# run with the TAMIL1 train config + as-run pool; record E[draws] per
# language + per critical segment (ar q/ʕ/ħ/ʔ; hi ʈ/ɖ/ɳ) labelled EXPECTED.
# APPLY THE 500-STEP D: do not reuse the 1000-step 639 figure.

# L4 frame exposure (duration-weighted, post-crop) — still open locally
python3 -c "import json; rows=[json.loads(l) for l in open('<ASRUN_REPLAY>') if l.strip()]; d=[r.get('duration') for r in rows]; print('duration present', sum(x is not None for x in d), '/', len(rows))"
# if durations present: sum by language; note crop (max_seconds/prompt_seconds)
# raises cropping_uncertainty only (CURRICULUM §2.2 step 6) — no invented correction.

# L5 close the loop
# compare L1/L2 against §1; then run RETENTION_PANEL_PREREG.md readouts
# (AR leg first). File census JSON + sha256s beside this audit.
```

Acceptance: L1 value + L2 counts + L3 EXPECTED draws receipted with
hashes on dgx1 (mirrored dgx2). Until then the correct citation is
"builder-proved zero-AR inheritance; worker census BLOCKED-absent".

## NOT verified

- As-run queue strings / train configs for TAMIL1-S23 / TAMIL1FS0-S23
  (worker-only; checklist L1).
- Any Tamil-screen AR draw count, frame share, or dPER (no local
  manifest, no retention readout run).
- Whether a coordinator hand-edit replaced the replay manifest
  post-build (would refute §1 consequence — L1 settles it).
- Allocator-audit execution (`allocator_audit_out/` absent locally).

=== FILE 4: plasticity/PLASTICITY_AUDIT.md ===
# PLAST DE->ES plasticity matrix — trainer-code audit (step-size confounder)

Date: 2026-12-27. Scope: Mac-only code audit of the current checkout (`upbn/acquire3.py`,
`upbn/train.py`, `upbn/objective3.py`, `upbn/encoder.py`, `upbn/schema_v3.py`), which the
night notes record as == trainer revision r9 / stage PLAST9 pin (`PLAN.md` §13.36;
`reviews/20261226_night/NIGHT_NOTES.md` PLAST gate-defect section). No SSH, no GPU, no worker
files were touched. Every worker-side fact that the Mac checkout cannot show is labelled
**BLOCKED-absent** with a LAN retrieval item in §6.

Measured matrix under audit (`PLAN.md` §13.36, `NIGHT_NOTES.md` PLAST readouts): parent
DEACQ-S{11,23} `checkpoint_000500`, `--parent-weights ema`, 500 steps, donor es, share 0.25.
L4 joint: ES .0889/.0890, DE .1113/.1202. L3 selective (layers 0,13-23): ES .0881/.0922,
DE .1060/.0978 (DE superiority vs L4 met at seed 23 only: −0.0209 [−0.0312,−0.0112]; seed 11
−0.0040 CI includes 0). L1 encoder-only: ES .1287/.1281 (acquisition fails), DE .0835/.0843
(best retention). Adoption gates NOT fully met; step-size confounder check owed.

## 1. Exactly which parameters train under each scope

Scope handling is `set_scope` (`upbn/acquire3.py:183-203`), called at `acquire3.py:639-640`
after the codec is frozen (`acquire3.py:637-638`). It returns `[p for p in model.parameters()
if p.requires_grad]` — that list, and only that list, enters the backbone optimizer group
(`acquire3.py:643-645`). The encoder is handled separately and is **always fully trainable in
every scope**: `encoder_params = list(enc.parameters())` (`acquire3.py:641`) and the
`upb_encoder` group is inserted unconditionally (`acquire3.py:642`). "L1 encoder-only" therefore
means: backbone entirely frozen + the whole UPB encoder trainable. It does not mean a reduced
encoder.

- **encoder (L1):** `set_scope` freezes every model parameter first (`acquire3.py:186-187`) and
  neither the `joint` nor the `selective` branch runs, so the returned backbone list is empty
  (`acquire3.py:196-203`). The backbone optimizer group is then omitted entirely
  (`acquire3.py:643-644`: `if backbone:`). Trainable = all encoder parameters only, including
  the FiLM row added for es before the optimizer is built (`acquire3.py:537-544`;
  `upbn/encoder.py:257-284` — the new `lang_film.w` row replaces the old parameter object
  inside the not-yet-built optimizer, zero-init or `init_from` mean).
- **selective (L3 = layers 0,13-23 + default modules):** only `fl.transformer.layers[i]` for the
  listed layers (`acquire3.py:197-199`; ranges parsed by `upbn/acquire.py:109-117`) plus the
  `--selective-modules` backbone modules (`acquire3.py:200-202`; default `"out_eos"`,
  `acquire3.py:102-103`; module→attribute map at `acquire3.py:60-61`: flow_net, input_linear,
  out_norm, out_eos, speaker_proj_weight, bos_emb/bos_before_voice). Everything else in the
  backbone stays frozen: layers 1–12, `flow_net`, `input_linear`, `out_norm`, `speaker_proj`,
  `bos_*`, `z_proj`, `conditioner.*`. Note `flow_net` is frozen in L3: the flow head that
  consumes the conditioning vector `z` does not move.
- **joint (L4):** every model parameter is unfrozen (`acquire3.py:189-191`), then
  `conditioner.embed.weight` is re-frozen because the encoder bypasses it (`acquire3.py:192`;
  same in `upbn/train.py:497`), and any `--freeze-modules` are frozen (`acquire3.py:193-195`;
  default empty, `acquire3.py:104`). So L4 trains the entire backbone except the bypassed text
  embedding table. One correction to the naive reading: the learned flow loss weight
  `model.flow.w_s_t` is **not** a parameter in this trainer at all —
  `objective3.fix_flow_weight` (`upbn/objective3.py:62-74`, called at `acquire3.py:497`)
  replaces it with constant buffers (`objective3.py:40-59`), so it can never enter an optimizer,
  a clipped group, or the EMA; an assert guards this (`acquire3.py:648`).
- **Frozen-but-optimizer-registered: none.** Unlike a naive "mask the gradients" implementation,
  frozen backbone tensors are excluded from the optimizer at construction (the group is built
  from the `requires_grad` list). They receive no AdamW moments, no weight decay, and no EMA
  shadow (EMA `named` = trainable backbone + all encoder, `acquire3.py:646-649`). There is no
  scope in which a frozen tensor silently decays or drifts. The anchor teacher, when used, is
  likewise fully frozen and asserted (`acquire3.py:581-584`); PLAST entries' anchor settings are
  worker-side (BLOCKED-absent, §6).
- Encoder internals that train in all arms (`upbn/encoder.py:169-202` for hybrid_v3:
  `additive`, `modifier`, `mod_gate`, `mod_scale`, `inter_in/out`, `front_norm`,
  `lang_film.{w,basis_gamma,basis_beta}`, `ctx_blocks`, `out_norm`, `out_proj`, `out_gain`).
  The atomic PAD row has zero gradient by `padding_idx` (`encoder.py:176`); <unk> trains.

## 2. Learning rates, schedules, weight decay, AdamW hyperparameters (from code)

Optimizer construction (`acquire3.py:642-645`): two groups —
`backbone`: lr=`--lr-backbone` (default **1e-5**, `acquire3.py:141`), weight_decay=`--weight-decay`
(default **0.0**, `acquire3.py:145`); `upb_encoder`: lr=`--lr-encoder` (default **2e-4**,
`acquire3.py:142`), weight_decay hard-coded **0.0** (`acquire3.py:642`). AdamW is constructed
with `betas=(0.9, 0.95)` and nothing else (`acquire3.py:645`), so eps is the PyTorch default
**1e-8**, amsgrad off, maximize off. (The joint trainer `upbn/train.py:502-505` uses the same
betas; its CLI defaults differ — lr_backbone 5e-5, lr_encoder 5e-4, weight-decay 0.01 backbone
only, `train.py:76-82` — but PLAST arms ran `acquire3`, so acquire3 defaults are the reference.
Whether the PLAST entries overrode any of these is worker-side: BLOCKED-absent, §6.)

Two consequences matter for the confounder analysis. First, the encoder's per-parameter step is
nominally **20× the backbone's** at defaults (2e-4 vs 1e-5), in every arm identically — the
encoder is the fast-moving part even in L4. Second, AdamW's update is `lr · m̂/(√v̂+eps)`
per parameter: after bias correction the per-parameter step magnitude is ~lr regardless of how
many parameters are trainable. Freezing layers does **not** shrink the step of the parameters
that remain trainable; it shrinks the *support* of the update (and thus its total norm,
roughly ∝ √N_trainable for comparable per-parameter steps).

Schedule: each step sets group lr = base · `lr_factor(step, steps, warmup, lr_min_ratio)`
(`acquire3.py:830-832`; `upbn/train.py:165-173`): linear warm-up over `--warmup` steps
(default 100, `acquire3.py:144`), then cosine decay to `lr_min_ratio` × peak (default **1.0**,
`acquire3.py:143` — i.e. **constant** after warm-up unless the entry overrode it). The schedule
is a function of global step only, identical across scopes. EMA decay default 0.999 with the
standard early-step ramp `min(decay, (1+step)/(10+step))` (`train.py:176-177`; `acquire3.py:147,649`).

## 3. Gradient clipping: per-group, and how freezing changes whether it binds

PLAST does **not** use one joint global-norm clip. Each step clips the backbone list and the
encoder list **separately**, each to the same `--clip` threshold (default **1.0**,
`acquire3.py:146`): `clip_grad_norm_(backbone, clip)` and `clip_grad_norm_(encoder_params, clip)`
(`acquire3.py:866-870`; same pattern in `train.py:623-624`, whose docstring states the per-group
contract, `train.py:10`). `clip_grad_norm_` computes the L2 norm over the listed tensors only
and rescales all of them by `clip/(norm+1e-6)` iff the norm exceeds the threshold. Frozen
tensors are not in the list and carry no `.grad` (`requires_grad=False`), so clipping never
rescales frozen gradients — there are none.

The interaction with scope is the opposite of the usual worry. The backbone clip norm is the
norm over the *trainable backbone subset*: L3's subset (12 of 24 layers + out_eos) has a
structurally smaller total norm than L4's full backbone at comparable per-tensor gradients, so
the clip binds **less often** in L3; in L1 the backbone clip is skipped entirely
(`gn_b = 0.0`, `acquire3.py:866`). The encoder clip is the same list and threshold in all arms,
but the encoder's gradients are not the same: they flow backward through a frozen backbone in
L1/L3 and through a moving backbone in L4, so their norms can differ by arm. Telemetry records
exactly the needed evidence, per group, before clipping — `grad_norm_backbone`,
`grad_norm_encoder`, `grad_norm_by_group` (per-layer norms via `objective3.py:516-537`), and
`clipping` shares/maxima since the last report (`acquire3.py:206-227, 864-879`, logged at steps
≤10 and every 50) — but those logs are worker-side (BLOCKED-absent, §6).

One AdamW subtlety the analysis must respect: a *constant* rescaling of a group's gradients
mostly cancels in `m̂/(√v̂+eps)` once √v̂ ≫ eps=1e-8, so steady-state per-parameter steps are
nearly clip-invariant; clipping mainly bites during transients, direction changes, and whenever
the clip factor varies step to step. "L4 clips more, therefore takes smaller steps" is therefore
not, by itself, a valid quantitative story under AdamW — it must be checked in measured update
norms (§5), not inferred from clip shares.

## 4. Effective exposure: identical by construction across arms

The step loop (`acquire3.py:828-885`) is scope-independent. Rows per step:
`n_donor = round(batch_size × donor_share)` donor rows drawn first, then
`batch_size − n_donor` replay rows (`acquire3.py:674, 834`), recorded in the run config as
`donor_rows_per_step`/`replay_rows_per_step` (`acquire3.py:694`). With share 0.25 the donor and
replay counts per step are the same integers in L1, L3, and L4 given the same `--batch-size`
(entry value worker-side, BLOCKED-absent). Sampling is permutation-with-replacement-cycle per
pool (`acquire3.py:720-729`) driven by Python `random` seeded with `--seed` (`acquire3.py:453`),
and all arms at seed 11 (resp. 23) consume the streams identically: scope changes no RNG draws
(the forward graph, dropout, flow noise are the same; frozen parameters are still in the
graph). So arms at the same seed see the same batches in the same order — well matched, and
not a confounder source.

Forward/backward cost and graph are also scope-independent: every arm computes the full
transformer + flow-net forward (`objective3.py:105-168`) and backpropagates through it; in
L1/L3, gradients still flow through frozen layers as activations (parameter grads are simply
not materialised where `requires_grad=False`). `flow_batch_multiplier` (default 1 in acquire3,
`acquire3.py:135`; the target repeat is at `objective3.py:158-159`) multiplies flow draws per
row identically across arms. Twin/contrast and retain passes, if the entries enabled them
(`acquire3.py:633, 841-860`), would likewise be scope-independent in count — their PLAST
settings are worker-side (BLOCKED-absent). Checkpoint saves: `--save-every` default
`"250,500,1000"` plus the final step (`acquire3.py:150, 452`); whether 100-step saves exist
depends on the entry override (BLOCKED-absent, §6) — the auditor in §5 handles whatever saves
are present.

## 5. Step-size confounder analysis: can reduced effective step size alone explain L3's DE edge?

Short answer: the naive form of the confounder ("L3 moves less, so DE survives") is **not**
well-defined under this optimizer, and the refined form is testable only with measured update
norms. Three facts from the code discipline the argument:

1. **Per-parameter step size is the same on shared parameters.** L3 and L4 use the identical
   `--lr-backbone`, schedule, clip threshold, and AdamW state size per trained tensor
   (§2–§3). A layer-13 tensor in L3 takes the same ~lr-sized AdamW steps as the same tensor in
   L4 (gradients differ only because the rest of the network around it moves differently).
   Freezing layers 1–12 and `flow_net` removes their displacement; it does not scale down the
   displacement of layers 0, 13–23, or `out_eos`. So "reduced effective step size" cannot mean
   per-parameter step size on the trained subset — that is unchanged by construction.
2. **What does shrink is total backbone displacement** ‖Δ_backbone‖₂ (support ∝ √N) and,
   functionally, the drift of the DE conditioning path through the frozen middle stack. The
   observed DE-retention ordering L1 (.0835) < L3 (.0978–.1060) < L4 (.1113–.1202) is monotone
   in backbone support, which is consistent with **both** hypotheses: (H-size) DE retention is
   a function of how much the backbone moved in total; (H-loc) DE retention benefits
   specifically from keeping the middle layers + `flow_net` fixed while adapting layer 0, the
   late layers, and the EOS head. L1's ES failure at the *fast* encoder LR (20× backbone,
   §2) already shows pure step-size stories are incomplete on the acquisition side: the arm
   with the largest per-parameter steps (encoder at 2e-4) still cannot acquire ES, while L3
   matches L4 on ES with half the backbone support. Acquisition evidently needs backbone
   movement in specific places, not just enough movement somewhere.
3. **The measured edge itself is seed-fragile.** The DE superiority criterion was met at seed
   23 (−0.0209, CI excludes 0) and not at seed 11 (−0.0040, CI includes 0) (`PLAN.md` §13.36).
   Any confounder explanation must also explain why the edge appears in one seed only — a pure
   dose effect (half support in both seeds) predicts a same-signed edge in both seeds, with
   seed 11 merely noisier; the audit cannot resolve this from code. That is a measurement
   question for §6–§7, not a code fact.

**Discriminating predictions (to be settled by measurement, §7):** Under H-size, a joint arm
whose backbone LR is scaled so its *measured* total backbone update norm matches L3's should
reproduce L3's DE retention (and roughly L3's ES). Under H-loc, that dose-matched joint arm
should retain DE like L4 (worse than L3) despite equal total movement, because its movement is
spread over all layers including the ones L3 freezes. The auditor (`plast_update_audit.py`,
this directory) supplies the measured norms the scaling is computed from, per seed, at saves
100/250/500; it also verifies the scope contract directly (frozen tensors bit-identical to the
parent — any `frozen_but_moved` entry would invalidate the arm's scope claim independent of
this analysis).

What the worker-side progress/telemetry logs need to show (all currently BLOCKED-absent, §6):
(a) `progress.jsonl` donor_dev vs replay_dev trajectories (`acquire3.py:751-761`): L3 should
reach L4's donor_dev flow level at a similar step (acquisition not slowed by freezing), while
its replay_dev drift stays smaller — the loss-space analogue of the PER result; if instead L3's
donor_dev lags L4's early and only catches up, part of the DE edge may be "less trained overall
by step 500", which the PER snapshot alone cannot separate. (b) `train_telemetry.jsonl`
`grad_norm_backbone`/`clipping.backbone.clipped_share` (`acquire3.py:866-879`): if L4's backbone
clip binds on a large share of steps while L3's rarely binds, the *effective gradient* dose
differs beyond support size and must be folded into the §7 scaling (the auditor's measured
‖Δ‖ already includes all such effects, which is why the control is scaled on measured Δ, not
on clip shares). (c) `grad_norm_by_group` per layer (`objective3.py:530-537`): if L4's layers
1–12 carry large gradient norms, their freezing in L3 removes a large-magnitude displacement
direction (supporting a localization reading); if they carry negligible gradient, H-size and
H-loc become nearly indistinguishable at this dose and the control's expected separation shrinks.

## 6. BLOCKED-absent (worker-only) unknowns and LAN retrieval checklist

Not available on the development Mac; every item below is required before the §7 control's
scaling factor and the §5 log readings can be computed. Retrieve on the worker (dgx1) via
`$STAGE/cpu.sh` for Python, read-only file copies/summaries only — no checkpoint bytes need to
move for items 1–4; item 5's auditor run reads checkpoints in place on the worker.

1. **BLOCKED-absent — exact PLAST train entry commands/configs.** For each of the 6 arms:
   `exp/nc1/PLAST-L{1,3,4}-S{11,23}/train/config.json` (records every locked option:
   `--lr-backbone`, `--lr-encoder`, `--warmup`, `--lr-min-ratio`, `--clip`, `--weight-decay`,
   `--batch-size`, `--donor-share`, `--flow-batch-multiplier`, twin/anchor weights,
   `save_every`, `trainable_backbone_parameters`, `layers_trained`, `modules_trained` —
   `acquire3.py:676-714`). This settles whether acquire3 defaults held or were overridden.
2. **BLOCKED-absent — `train_telemetry.jsonl` and `progress.jsonl` per arm** (same dirs;
   schemas at `acquire3.py:751-761, 864-885`). Extract the §5(a–c) series; do not retrain.
3. **BLOCKED-absent — checkpoint inventory per arm** (`checkpoint_*.pt` present: 0/100/250/500?)
   and the parent DEACQ-S{11,23} `checkpoint_000500` paths/SHAs (`config.json` `parent` block).
4. **BLOCKED-absent — deployed-tree hashes.** SHA-256 of the worker's deployed
   `upbn/{acquire3,train,objective3,encoder,schema_v3}.py` vs this Mac checkout, to confirm
   the r9 pin equality this audit assumes (`PLAN.md` §13.36 records PLAST9 pinning HEAD;
   symmetric-deployment rule: hash + environment fingerprint, not commit alone).
5. **BLOCKED-absent — auditor run on worker checkpoints** (CPU, `$STAGE/cpu.sh`):
   `python3 plast_update_audit.py --parent <DEACQ-S{seed}/checkpoint_000500.pt> --parent-weights ema --arm L3-S{seed}-500=<path>:scope=selective:layers=0,13-23:modules=out_eos --arm L4-S{seed}-500=<path>:scope=joint --arm L1-S{seed}-500=<path>:scope=encoder --out <receipt>.json`
   for every available save (100/250/500). Outputs needed: backbone ‖Δ‖ and per-module
   update-to-weight per arm/seed/save (the §7 α), encoder ‖Δ‖ comparability across arms, and
   empty `frozen_but_moved`/`missing_in_arm` (accounting for the `lang_film.w` shape growth,
   reported under `shape_mismatch`).

## 7. Matched-update control design (minimal discriminating arm)

**One arm, not a sweep: L4-LRA** — the L4 joint configuration with only `--lr-backbone` scaled
by a factor α chosen from measured update norms so that the control's total backbone
displacement matches L3's. Encoder LR, schedule, clip, batch, share, seed, steps, and readout
protocol are cloned verbatim from the PLAST-L4 entry. Why this direction and not the mirror
(L3 with compensated LR): raising L3's LR to reach L4's total ‖Δ‖ would overshoot the
per-parameter steps on L3's already-shared layers (the very quantities §2 shows are currently
equal), confounding support with dose on the trained subset; scaling L4 down keeps every
per-parameter step ≤ the original and changes exactly one thing — total backbone dose at full
support. α per seed s ∈ {11, 23}:

    α_s = ‖Δ_backbone(L3, s, step 500)‖₂ / ‖Δ_backbone(L4, s, step 500)‖₂

from `plast_update_audit.py` (raw weights vs `--parent-weights ema` parent; backbone =
checkpoint `model` state only). Sanity bound: α should land near √(N_L3/N_L4) ≈ 0.7 if
per-parameter steps are comparable; a value far outside [0.3, 1.0] signals clip/schedule
overrides in the entries and must be resolved from `config.json` (§6 item 1) before queueing —
it is not itself evidence.

Dose validity gate (pre-registered): after training, re-run the auditor on L4-LRA. If its
measured ‖Δ_backbone‖ at 500 deviates from L3's target by >20%, the arm is **dose-invalid**
(AdamW/clip nonlinearity absorbed the scaling) — record it as such; it neither confirms nor
refutes either hypothesis, and no α re-tuning sweep is authorised by this design.

Entry-command template (clone shape from the PLAST-L4 TRAIN entry under gate PLAST9; replace
the bracketed values with that entry's verbatim flags — exact manifests/paths are
BLOCKED-absent, §6 item 1):

    env UPB_GATE_STAGE=PLAST9 <run.sh train invocation of SA-E1-DGX-PLAST-L4-S{11,23}-TRAIN, verbatim except:>
      --scope joint \
      --parent <DEACQ-S{seed}/checkpoint_000500.pt> --parent-weights ema \
      --donor-language es --donor-share <PLAST value, 0.25> \
      --steps 500 --seed <11|23> \
      --lr-backbone <α_s × PLAST --lr-backbone> \
      --out exp/nc1/PLAST-L4LRA-S{seed}/train

followed by the standard readout chain cloned as in
`reviews/20261226_night/plast_readout_entries.py` (ES500-GEN/SCORE + DE500-GEN/SCORE,
GEN → TRAIN, SCORE → GEN, EMA weights, n=100 panels, PLAST9 gate). Runs: 2 (seeds 11 and 23,
same seeds as the matrix — matched seed is what makes the paired comparisons below paired).
Cost: 2 × 500-step trains + readouts, same order as one PLAST seed set (~0.7 GPU-h by the
night's budget snapshots, `PLAN.md` §13.36); zero if §6 item 1 shows `--lr-backbone` was
already scope-dependent (it must not be — if it was, the matrix itself is confounded and this
control is replaced by a config correction, escalated to the coordinator, not silently run).

**Decision rule (pre-registered, paired per-item deltas on the n=100 panels, same bootstrap
as `plast_paired_delta.py`):** Let ΔDE(X,Y) = DE PER(X) − DE PER(Y), negative = better retention.

- **H-size supported** if ΔDE(L4-LRA, L3) has point within ±0.015 (the matrix's NI margin) with
  CI including 0 at both seeds, **and** L4-LRA ES is noninferior to L4 (paired point ≤ +0.015)
  at both seeds: at matched total backbone dose, joint support buys nothing on DE.
- **H-loc supported** if ΔDE(L4-LRA, L3) > +0.015 point with paired CI-lo > 0 at seed 23 **and**
  same-signed point at seed 11 (the mirror of the matrix's adopted both-seeds bar, `PLAN.md` §13.36), with
  L4-LRA ES noninferior to L4: equal total movement, worse retention when the movement is
  spread over the layers L3 freezes — the benefit is where the updates are, not how big they are.
- **Else inconclusive** (including any dose-invalid outcome, §7 gate): no Track-S adoption claim
  for selective scope on DE-retention grounds; L3 remains usable only where its ES
  noninferiority alone justifies it. No gate threshold in this rule may be moved after seeing
  results; a failed verdict is kept and the corrected reading appended, per repo rules.

Secondary reads (same runs, no extra GPU): encoder ‖Δ‖ comparability across L1/L3/L4/L4-LRA
(excludes an encoder-dose path to the DE ordering); per-layer ‖Δ‖ at 100/250/500 (does L3's
edge open early, while layers 1–12 in L4 are still near-init, or grow with dose?); the §5
telemetry series for L4-LRA vs L4 (clip-share change under scaled LR).

## 8. Auditor deliverable and verification status

`plast_update_audit.py` (this directory): CPU-only, streams one checkpoint at a time (mmap
load, state dicts released between arms), computes per-module ‖Δ‖ and update-to-weight for
backbone and encoder, checks trainable coverage against the scope spec by name (mirroring
`acquire3.py:183-203` and `objective3.py:516-527` grouping), applies the `--parent-weights ema`
overlay (`acquire3.py:460-469`), and tolerates the `lang_film.w` growth from `add_language`.
Verified on this Mac: `python3 plast_update_audit.py --selftest` → 9 PASS lines + `PASS all`
(synthetic tensors: layer/module classification, frozen-moved flagging, update-to-weight
identity, encoder-always-trains, joint/encoder classification, spec parsing); plus an
end-to-end synthetic-checkpoint run (parent EMA overlay, selective spec, frozen layer flagged,
`lang_film.w` shape mismatch recorded) — the auditor's measured layer norm 0.2 = 0.1·√4 matched
the hand computation (an initial hand expectation of 0.4 in the probe was the probe's error,
not the auditor's).

NOT verified here: everything worker-side (§6); whether PLAST entries overrode any acquire3
default; the actual α values; GPU-path behaviour of the trainer (CPU code reading only —
`requires_grad`/optimizer semantics are PyTorch contracts read from source, not executed on
GPU); and the PER matrix itself, taken as recorded in `PLAN.md` §13.36 / `NIGHT_NOTES.md`.

=== FILE 5: EOS_DOMAINSHIFT_NOTES.md ===
# C — EOS residual-content + domain-shift verification (Mac-only, 2026-12-27)

Scope: verify tonight's numbers from local receipts, separate what domain
shift explains from what it does not, and specify at most two discriminating
LAN experiments (both CPU-only on existing captures, 0 GPU-h). Sources:
`reviews/20261226_night/DOMSHIFT_VERDICT.md` + `domshift_v1.json`,
`reviews/20261226_night/NIGHT_NOTES.md` (residual screen line),
`reviews/20261227_macwindow/RESIDUAL_HEAD_NOTES.md` (design + synthetic
verification), PLAN §13.36.

## Verified numbers

Domain-shift decisive control (protocol PASS, replica gates exact;
PT, speaker-disjoint, frozen RT-trained heads):

| train→test | mean AUC (6 broad contrasts) |
|---|---|
| RT→RT (Mimi latents, real speech) | 0.868 |
| RT→GENflow (native flow latents) | 0.446 (several contrasts inverted, CIs < 0.5) |
| RT→GENmimi (GEN audio re-encoded) | 0.511 (all contrasts chance) |
| GENflow→GENflow | 0.828 |
| GENmimi→GENmimi | 0.527 |
| GENflow→GENmimi / GENmimi→GENflow | 0.517 / 0.618 |

Diagonal renorm does not recover RT→GENflow. Domain classifier
RT-vs-GENflow frame .736 / utterance .827.
**H1 (acoustic realization) supported, H2 (normalization path) rejected as
primary** — for MIMI-LATENT broad-class probes at ±1-frame windows.

Residual-content screen (PT diagnostic run, worker receipt
`staging-step4/residual_pt_v1.json`, bootstrap 200; numbers via
NIGHT_NOTES, NOT re-read from the JSON on this Mac):
G1 FAIL on margins only — best plan L20|ridge primary matched AUC 1.000
(lo95 1.0) but Z|ridge ceiling 0.928 (margin 0.072 < 0.15); active
contrast margin 0.096 < 0.15 over eos_logit_raw. Diagnostic only
(dur_prior baseline absent). Arm-level values beyond these margins are
from the worker receipt, not re-read on this Mac.

## What domain shift does and does not explain

1. **Explains:** M3 REAL→GEN latent-probe collapse (.36–.43) and
   RT-trained latent verifier failure on generated audio. RT-space
   verification of generated content at frame level in Mimi latents is
   invalid; the flow-latent geometry is systematically misaligned
   (inversions), not just noisy.
2. **Does not explain:** the residual screen's margin failure. That run
   is teacher-forced/free-run captures in BACKBONE taps (L12/L20/Z):
   plan AUC 1.000 shows remaining-content information is present in
   TF taps; the failure is that Z (acoustic latent) is nearly as
   informative (0.928), so no plan *lift* is demonstrated. In TF, Z at
   frame t is conditioned on the ground-truth prefix — an acoustic
   ceiling inflated by teacher forcing, not a domain-shift artefact.
3. **Representation dependence (new tonight):** Tamil GEN readouts
   verify generated content at JOINT_CALIBRATED level using BACKBONE
   h8 features extracted from generated waveforms at frozen REAL
   thresholds (stop recall .880@100 → .991@500 vs FS0 .35–.37). The
   generated waveform *does* realize phonetic identity decodably in
   backbone-encoder space while Mimi latents of the same audio are
   near-chance for broad classes (GENmimi→GENmimi .527). Domain shift
   is therefore representation-specific: latent-space probes need
   GEN-domain training; backbone-tap probes transfer REAL→GEN at
   least for the Tamil stop cell. Do not generalize either result
   across spaces.

## Discriminating experiments for next LAN window (both 0 GPU-h, existing captures)

### E1 — Residual head in the deployment domain (free-run trained vs TF-carried)

- **Question:** does a plan lift over the Z ceiling exist in
  free-running generation, or was TF AUC 1.000 an artefact of
  teacher-forced acoustics?
- **Design:** existing FREECAP/pt free-run captures + EOSORACLE labels
  (pathset per domshift_v1.json inputs). Arms: (a) heads trained on
  free-run captures (speaker-disjoint split per residual screen
  union-find), evaluated on held-out free-run speakers; (b) TF-trained
  carried arm (best TF plan tap) evaluated on the same free-run test
  (G2b-form, proper free-run labels only). Same gates as the screen:
  matched AUC ≥ 0.80, lo95 ≥ 0.75, margin over best baseline (incl. Z
  ceiling) ≥ 0.15, active-contrast co-gate. Bootstrap ≥ 1000.
- **Decision:** (a) passes ⇒ plan readout exists in deployment domain,
  residual head viable as serving-side monitor (with NeyTTS-style FSM
  governance still separate). (a) fails with Z ≈ plan ⇒ remaining
  content is acoustics-bound from the backbone's own history; serving
  verification should be acoustic/backbone-verifier style (Tamil
  pattern), not a plan head. (b) ≫ (a) would indicate TF-specific
  leakage inflating the original screen.
- **Cost:** CPU minutes–1 h on worker via cpu.sh; captures exist.

### E2 — Representation-space cross-domain ablation (same items, three spaces)

- **Question:** is REAL→GEN transfer a property of backbone space
  (vs Mimi latents), on identical items/labels?
- **Design:** PT phone-span broad-class probes from TFPROBE-M1
  captures (RT sidecar labels exist): spaces = (i) Mimi latents RT,
  (ii) backbone L12 taps RT (same frames), each trained RT→tested GEN
  (GEN audio re-encoded for (i) as in domshift GENmimi cell; GEN
  backbone taps from FREECAP gen captures for (ii)), plus GEN→GEN
  controls. Speaker-disjoint, frozen thresholds from train side.
- **Decision:** backbone RT→GEN ≈ GEN→GEN ≫ latent RT→GEN confirms
  representation-space hypothesis and justifies backbone-tap verifiers
  (residual E1 taps, Tamil-style heads). Backbone RT→GEN also
  collapsing would refute the Tamil generalization beyond its cell
  (Tamil used a different encoder frontend + joint-identity readout —
  recorded as the alternative explanation to eliminate).
- **Cost:** CPU only; all captures/labels already on worker
  (TFPROBE-M1/FREECAP per domshift inputs).

Explicitly not proposed: new residual-head architectures, serving
controllers, or NeuTTS-event heads — E1/E2 decide whether any of those
is worth building. Historical falsifiers respected: variant-(a)
wrong-plan generations are faithful to the wrong plan (deranged cells
≈0.50 expected, not a specificity failure); oracle suppression and
M3 word-level results stand as measured.

## NOT verified on this Mac

- Residual receipt JSON itself (worker `staging-step4/residual_pt_v1.json`)
  — numbers above are from NIGHT_NOTES transcription; re-read at LAN.
- Whether FREECAP free-run captures carry working oracle labels for
  E1's exact cell schema (domshift inputs suggest yes; census at LAN).
- Tamil extractor frontend identity vs TFPROBE backbone taps
  (same encoder family assumed from pipeline code paths; E2 tests it).

=== FILE 6: KAVEL_V1_PREREG.md ===
# KAVEL-V1 preregistration — prospective blind velar ka panel (draft for LAN)

Status: PREREGISTRATION DRAFT (Mac-only). No generation authorized until
Stage-0 preconditions below are met and the panel manifest SHA is committed.
Design basis: Neon Q1 (`reviews/20261226_night/neon_nextcycle/RECONCILIATION.md`
§Adopted Q1), KABIG outcome (PLAN §13.36): lab ejective acquisition CONFIRMED
(FS0→D500 Δ+0.271 CI [0.143, 0.400]; FS0→D1000 +0.427 [0.292, 0.552], all legs
PASS); vel INCONCLUSIVE-power (39 selected tokens, 3 clusters, coverage <
Manski decisiveness); conjunctive lab+vel gate FAIL recorded (power failure,
not capability evidence). Frontier (B1) training remains HELD.

## Stage-0 preconditions (0 GPU-h, before panel freeze)

1. **KABIG dump audit** (worker, cpu.sh): per-cluster velar deltas,
   σ_c and ICC ρ measurement, explanation of 13 tokens/cluster
   (30 sentences × 3 seeds = 90 candidates → 39 selected: coverage loss
   breakdown by cause). Output updates the panel sizing below; if
   ρ > 0.3, unique-sentence count rises to 150.
2. **Checkpoint identity**: parent/donor checkpoint paths + SHA-256 recorded
   in an amendment to this file (FS0 control = D3A3000-era parent;
   D500/D1000 = ka-acquired checkpoints of the KAEJ2AR2 lineage used by
   KABIG — exact run names from worker registry, verified, not assumed).
3. **Pool audit**: source sentence pool for velar ka items (same pool family
   as KABIG vel panel) inventoried locally on worker; licence/route status
   recorded per item.

## Panel

- **110–130 unique velar sentences** (target 120), KABIG-disjoint at
  sentence level (no normalized-text overlap with the KABIG vel panel),
  velar-ejective contrast-bearing (same selection rule as KABIG vel cell,
  applied blind to outcomes).
- Frozen by SHA-256 manifest committed to the repo BEFORE any generation.
  Manifest records: sentence id, text, IPA + route, source pool id,
  selection-rule version.
- Generation: 3 fixed generation seeds × 120 sentences per checkpoint arm.
- Arms (no new training): FS0 control, D500, D1000 (identities per Stage-0.2).
  Lab control cell: KABIG lab panel reused as-is (known PASS) for the
  conjunctive gate; no new lab generation.

## Readout and gates (frozen here)

- Existing calibrated ka probe cells (lab/vel; thresholds from the frozen
  probe calibration, unchanged). Cluster bootstrap by sentence (10 000 reps),
  Manski missing-sample bounds, paired FS0-relative deltas per arm.
- **Decisiveness preconditions:** coverage ≥ 0.74 (Neon derivation for
  Manski decisiveness at δ≈0.35); ≥ 100 sentence clusters with selected
  tokens; Δ CI halfwidth ≤ 0.15.
- **Primary endpoint:** velar Δrecall D500−FS0 and D1000−FS0 with twin-FA
  legs as in KABIG (all legs must PASS for a capability claim).
- **Conjunctive gate (retained):** lab PASS (known) AND vel decisive.
  Outcomes: vel PASS → velar acquisition confirmed at panel scope;
  frontier eligibility decision returns to owner (training still needs
  its own preregistration). Vel decisive FAIL → capability absent at
  D500/D1000 dose (panel artefact excluded by preconditions).
  Preconditions unmet → INCONCLUSIVE-power recorded, panel resized once
  with new SHA (no gate weakening).

## Cost and failure interpretation

- Generation: ~360 items × 3 arms ≈ 0.3–0.6 GPU-h (KABIG precedent);
  readout CPU-only. No training.
- Failure modes: coverage < 0.74 → selection-rule audit before any
  re-panel; ρ underestimated → Stage-0 sizing wrong, resize; probe
  recalibration need → STOP (no recalibration inside this preregistration).

## NOT verified

Checkpoint identities (Stage-0.2), pool licence/route per item,
σ_c/ρ values (Stage-0.1), worker readout entry hashes. This draft does
not authorize generation.

=== FILE 7: CURRICULUM_UPDATE.md ===
# Capability-driven curriculum — update with 2026-12-26 night evidence (Mac-only)

Delta over `reviews/20261227_macwindow/CURRICULUM_DESIGN.md` (design reused,
not rewritten). Evidence classes per AGENTS rule 1. TAMIL1 is **not** an
official parent until retention (below) passes.

## Capability state after the night (measured)

| capability | state | evidence |
|---|---|---|
| ka labial ejective (trait) | ACQUIRED-CONFIRMED | KABIG: FS0→D500 Δ+0.271 [0.143,0.400], FS0→D1000 +0.427 [0.292,0.552], all legs PASS; FS0→AR2 +0.448 |
| ka velar ejective | INCONCLUSIVE-power | 39 tokens / 3 clusters; ASP-FA diagnostic 0.373→0.015 (not a gate leg) |
| Tamil retroflex stop (intervocalic) | ACQUIRED-fast, retention PENDING | JOINT_CALIBRATED; donor GEN rec .880/.940/.991 @100/250/500 vs FS0 .350/.316/.368; perm-null PASS |
| Tamil retroflex approximant | MARKING_LEVEL_MAX | calibrated only at marking level |
| Tamil lateral ɭ | MEASURER-BLOCKED | FAIL_REAL; no claim |
| DE→ES acquisition cost | L4 full-FT baseline | PER ES .0889/.0890, DE .1113/.1202 (2 seeds) |
| Selective freezing (L3) | CONDITIONAL | ES .0881/.0922 (NI gate ok); DE superiority ≤−0.015+CI-hi<0 in 1/2 seeds; step-size confounder OPEN (audit this window) |
| Encoder-only (L1) | INSUFFICIENT (ES, both seeds) | ES .1287/.1281 despite best DE retention .0835/.0843 |
| Capability replay allocator | DIAGNOSTIC-ONLY | real audit: divergence/repetition rules fail; repetition cap owed |
| PT nasalization acoustic leg | INCONCLUSIVE-measurer (§69/69b/69c superseded by S69-04) | lv60 span bug; Part A requires re-evaluation with fixed spans |

## Updated acquisition logic

1. **Retention before lineage.** Tamil stop acquisition at 100 steps is the
   cheapest confirmed acquisition curve so far (FS0 flat ≈0.32–0.37 argues
   against a strong pre-existing realization, but does not prove Hindi-anchor
   transfer — discriminating design in this window's Tamil deliverable).
   TAMIL1 becomes a parent candidate only after the preregistered retention
   panel (AR-inclusive, replay audited) passes.
2. **Trait-first expansion.** The labial ejective result supports trait-level
   acquisition (host-general Δ) over language-level acquisition. Next
   trait candidates ranked by (new trait × host coverage) / (steps × measurer
   risk): velar ejective decisiveness (KAVEL-V1, panel-only, no training) →
   Amharic ejective/gemination system **only after** the fidel→IPA route
   arbitration is resolved from verifiable linguistic sources (currently
   BLOCKED-spec: eSpeak orderings disagree; no route invented).
3. **Plasticity gating.** No L3 adoption claim until the matched-update
   control separates localization from step-size. Curriculum cost model
   therefore keeps L4 pricing until then.
4. **Replay.** Allocator remains diagnostic; the owed repetition cap and
   AR-omission guard (KAEJ precedent) are preconditions for any
   capability-weighted replay claim. Tamil retention panel replay audit
   (this window) checks whether the omission repeated.

## Next-acquisition ranking (LAN order)

1. KAVEL-V1 velar panel (0 training, decisiveness for an existing trait).
2. Tamil retention panel (gate for lineage promotion).
3. Matched-update PLAST control (one arm; prices all future acquisitions).
4. Amharic route arbitration (text-only) → contrast-dense screen if resolved.
5. EOS E1/E2 diagnostics (CPU, existing captures) — independent of 1–4.

## NOT verified

ρ/σ_c sizing for KAVEL-V1 (Stage-0 dump audit owed); Tamil replay AR
content (worker manifest); L3 step-size confounder (audit running);
Amharic fidel ordering arbitration (no authoritative source consulted yet).

=== FILE 8: pipeline/PIPELINE_AUDIT.md ===
# Pipeline audit — hardening from the 2026-12-26 night defects (PLAN §13.36)

Mac-only change, zero SSH/GPU/downloads. Owned files: fix in
`experiments/r9/qdryrun.py`, new `standalone/cmdrender.py`, new
`experiments/r9/next/panel_validate.py`, new `tests/test_qdryrun_render.py`,
this audit. No queue entry, builder in `reviews/`, deployed ledger or worker
code beyond the `qdryrun.py` fix was touched.

## 1. Defect table

| # | Night defect | Root cause (file:line) | Prevention implemented | Remaining risk |
|---|---|---|---|---|
| D1 | `qdryrun.py` crashes on worker: `AttributeError` at the `module_from_spec` call | `experiments/r9/qdryrun.py` `main()` (pre-fix lines 139-141): `spec_from_file_location` infers the loader from the suffix, so an extensionless worker copy returns `spec=None` and `module_from_spec(None)` dies with `'NoneType' object has no attribute 'loader'`. Reproduced locally: suffixless path -> `spec=None` -> same AttributeError; `.py` paths (all existing tests) never hit it | Explicit `SourceFileLoader` fallback when the inferred spec/loader is `None`; usage error and missing-source guard return exit 2 with a message instead of a traceback; regression tests (synthetic queue+entries dry run, extensionless source, usage) in `tests/test_qdryrun_render.py` | Deployed worker copies stay pre-fix until the next sync; a candidate source missing the `simulate()` API (`WAITING`, `DEFAULT_ALLOW`, `admission`, `apply_reconciliation`) still fails loud — intended |
| D2 | Tamil SCORE entries die at launch: worker `KeyError` / `WORKER_EXCEPTION`, empty run dirs (brace escaping) | Worker formats every string field once: `standalone/queue_worker.py:156-158` (`interpolate` -> `value.format(**ctx)`), ctx at `:283`. A literal `{"status": ...}` in the inline results writer is parsed as a format field; the builder's own `.format` ate one more escaping level (fixed form: `reviews/20261226_night/ta_prep/ta_screen_entries.py:136-139`) | New `standalone/cmdrender.py`: `render_command` (validate-then-format, `ValueError` never bare `KeyError`), `validate_command` (problems list vs the full worker ctx), `escape_literal` (shell-literal -> stored form). Exact Tamil case tested end-to-end: single-brace flagged, doubled form renders to a working `python3 -c` writer. Existing gate unchanged: `experiments/nc1/entry_preflight.py:395-415` (`format_braces`) | Builders not yet migrated to `escape_literal` (hand quadruple-bracing remains error-prone); `entry_preflight` checks `command`/`result_file` only, while the worker also formats `env` (`queue_worker.py:286`), `preflight` (`:318`), `source_identity` (`:297`) and `expect` (`:338`) |
| D3 | Tamil panel self-prompt: `prompt == target` on every row -> 0 admissible rows | Panel rows carried the target recording as their own prompt; pinned eval rejects it: `scripts/eval_upb_native.py:105-106` (`select_prompt` -> `prompt_is_target_recording`, realpath comparison) | New `experiments/r9/next/panel_validate.py` (fail-closed, exit 2): `realpath(prompt_audio) != realpath(audio)`, `prompt_ipa != ipa` when present, `prompt_source_filename != filename` when present, unique `filename`, audio+prompt existence, required fields + prompt admissibility mirroring `select_prompt` (`scripts/eval_upb_native.py:99-116`), incl. `self_prompt`/`split` overlap. Synthetic self-prompt panel fails; fixed panel passes (tests) | Paths are checked as written on the validating machine: a panel carrying worker `$HOME` paths must be validated on a worker (or path-rebased) — on the Mac it correctly fails closed with "audio not found", in the wrong venue |
| D4 | Stale GEN dirs / failed-attempt `results.json` residue blocks retries and misleads readouts | The worker's stale guard (`standalone/queue_worker.py:334`, result mtime < start-1s -> `STALE_RESULT`) only fires at read time, after the run; residue sitting in a gen dir before launch is invisible to it | `panel_validate.py --gen-dir DIR`: pre-existing `DIR/results.json` is a violation by default (`--gen-dir-warn-only` downgrades to a warning); tested both modes | Only `results.json` is checked; other residue (partial wavs, stale `eval_manifest.jsonl`) is still caught only by the GEN entry's `expect` counts after the fact |
| D5 | PLAST run-name collision: L1/L3/L4 (both seeds) shared run names -> same exp dirs | Queue entries cloned with identical run names/paths | No code change in scope; existing prevention stands: `experiments/nc1/entry_preflight.py:442-447` (`output_unique`) | Output paths are derivable only for known templates; raw-shell entries degrade to warnings |
| D6 | PLAST GEN contract violation: eval rev `e58f996` bundle vs current training sources -> `CONTRACT_VIOLATION` rc2, 0 audio | GEN entries pinned a stale eval revision (trainer sources had moved) | No code change in scope; night-of fix was procedural (GEN rev retargeted to the training checkout; same alignment rule adopted by the Tamil builder) | No preflight compares GEN rev against the TRAIN entry's revision — proposed follow-up check in `entry_preflight` |
| D7 | Stale worker copy of `ta_probe_multiclass.py` (`KeyError codec` on small cells); repo itself carries two worker lineages | Deployed trees drift from the Mac checkout with no mechanised comparison. `scripts/queue_worker.py` is safeguards v3 ("not deployed until reviewed"); `standalone/queue_worker.py` is safeguards v2 and is what `standalone/start_worker.sh` runs — tests load the `scripts/` copy, production runs the other | None implemented (no-SSH scope); detector design in §3 | High until the detector is deployed; testing one copy while deploying the other remains possible |
| D8 | Trainer pins r7/r8 photograph `e58f996`-era sources; current checkout refused fail-closed (finding S72-12) | Gate stage pins stale file hashes; registration lagged the checkout | Night-of fix stands (revision r9 + stage PLAST9 registered; deployed ledgers patched surgically). Reconciliation procedure for the resulting ledger divergence: §4 | Deployed finding count (428) trails the repo (464) until §4 is executed on a worker |

## 2. Canonical chain contract: train -> gen -> score

One interpolation contract governs every entry, before any stage semantics:
the worker applies `str.format(**ctx)` **once** to every string field
(`command`, `env`, `preflight`, `source_identity`, `expect`, `result_file`),
with ctx = root/evac/coord/runtime/run_dir/python/pocket/training/metadata/
host (`standalone/queue_worker.py:283,286,297-338`). Stored literals must
therefore double their braces; builder templates that format need one level
more. `standalone/cmdrender.py` is the reference implementation of this pass.

- **TRAIN** (`run_train.sh` / `acquire3.py`): the gate stage pins the trainer
  revision's file hashes fail-closed — a checkout newer than the pin refuses
  (D8). The entry writes a *fresh* `{run_dir}/results.json` (mtime >= start,
  else `STALE_RESULT`, `queue_worker.py:334`); `expect` verification decides
  `artifact_state=READY`; PASS requires rc 0 + fresh result + verified
  artifacts + a `pass_statuses` match.
- **GEN** (`run.sh gen` / `run_generate.sh`): `depends` on TRAIN; the eval
  revision must equal the training-time sources (D6); the panel must satisfy
  the prompt contract — every row admissible under
  `scripts/eval_upb_native.py` `select_prompt` (independent prompt recording
  and text), enforced pre-launch by `panel_validate.py` (D3); output dir
  unique per arm/save (D5); distinct `--seed` values (the evaluator appends,
  a duplicate silently doubles records).
- **SCORE** (`preserve_score.sh` / probe tools): `depends` on GEN; the
  `ARM@GENPATH` argument must equal the GEN entry's actual output directory;
  the scoring condition must equal the GEN cfg's condition (default
  `upb_true_cfg2`); the inline results writer is the brace-escaping hotspot
  (D2). `requires` pins (`artifact_state`, `run_id`, `result_sha256`) are
  checked at admission; a missing dependency or producer BLOCKs the entry at
  admission — never a silent hang — and reconciliation propagates the block
  with its kind (RETRYABLE / DEFINITIVE / TRANSITIVE).

## 3. Mac/worker divergence detector (design only — not deployed here)

AGENTS rule 10 already requires recording the SHA-256 of every deployed
script per worker before queueing; D7 shows manual recording drifts. The
detector mechanises it as a hash manifest over the whole deployed tree:

- **Manifest** (generated on the Mac from the tested tree, committed):
  `{"repo_commit": "<sha>", "files": {"<repo-relative path>": "<sha256>"}}`
  covering at minimum `standalone/queue_worker.py`, `standalone/cmdrender.py`,
  `standalone/run_train.sh`, `standalone/run_generate.sh`,
  `standalone/run_score.sh`, `scripts/eval_upb_native.py` (+ its bundle rev),
  `experiments/r9/qdryrun.py`, every path named by any queued entry's
  `source_identity`, and `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.json`.
  Generation is one stdlib `hashlib` pass over the listed paths — trivial,
  deliberately not a new tool file in this change.
- **Check** (on each worker, before any queueing): `sha256sum` each manifest
  path in the deployed tree and diff; any mismatch or missing file = deploy
  nothing, name the divergent paths. Per-entry `source_identity` checks
  (`check_source_identity.py`) remain the runtime backstop for single entries.
- **Repair**: redeploy from the manifest's recorded commit, only into an idle
  worker (no RUNNING entry from that tree), then re-check. Two lineages in-repo
  (`scripts/` v3 vs `standalone/` v2, D7) must be resolved — one canonical
  worker source — before the manifest can name "the" worker file honestly.

## 4. Ledger divergence: deployed 428 vs repo 464 — reconciliation procedure

Counted on the Mac for this audit: repo `AUDIT_LEDGER.json` holds **464**
findings. At the night snapshot it was 461 vs 427 deployed (dgx1), with the
dgx2 mirror at 428 after the surgical r9 registration; repo `tree_digest`
`79cc46fa...` vs deployed `64cbbf6e...` (NIGHT_NOTES 2026-12-26). Wholesale
deploy of the rebuilt ledger is forbidden: recomputing `tree_digest` breaks
the TESTS-REPO evidence pointers. **The deployed ledger was not edited by
this change.** Procedure, executed later on a worker by the coordinator:

1. Diff finding-id sets and per-id fields between repo and deployed ledgers
   (read-only); classify each difference: repo-only / deployed-only /
   same-id-divergent.
2. Repo-only findings: register on the worker by surgical patch preserving
   `final_revision` (precedent: `r9_register_deployed.py`, night of 12-26).
3. Deployed-only findings: upstream them into
   `reviews/20261210_neon_r3_audit/build_ledger.py` **first**, rebuild, then
   surgical-apply. Never edit the deployed ledger alone — it would be
   overwritten by the next rebuild and the finding lost.
4. Same-id divergences: resolve in `build_ledger.py` (the source), never in
   either generated file.
5. Re-run the worker tests that TESTS-REPO points at to regenerate evidence
   on the final revision; rebuild; require "ledger consistent".
6. Record both counts and digests in `STATE.md` at each step.

## 5. Verification (Mac, this change)

`python3 -m pytest tests/test_qdryrun_render.py -q` — observed:

```
...............                                                          [100%]
15 passed in 0.26s
```

Neighbouring regressions: `tests/test_queue_safeguards_v3.py -k dry_run` ->
`2 passed, 26 deselected`; `tests/test_nc1_entry_preflight.py -k brace` ->
`2 passed, 20 deselected`; `py_compile` clean on all three files.

NOT verified: worker-side behaviour of the `qdryrun.py` fix (no SSH in
scope — the extensionless-source path is proven on the Mac against a local
copy only); `panel_validate.py` against a real worker-path panel (needs a
worker venue, D3); migration of existing builders to `cmdrender` (separate
change, needs review); divergence detector and ledger reconciliation
(design/procedure only, §3-§4); GPU paths untouched.

END OF INPUT
