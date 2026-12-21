# UPB capability matrix (assembled 2026-12-21 from existing receipts)

**Promotion is HALTED on the EOS gate** (clean-EOS diagnose fails at every AR dose;
PV late-stop inherited, PT premature-stop training-modulated — `D3_REPORT.md` "EOS
trajectory"; `EOS_MECH_RECEIPT.md`). No row below lifts that halt; EOS is stated
here once and not repeated per cell. The AR recipe is frozen at D3a-3000-natural
per §59 branching (`docs/SUPERVISED_TRACK.md` §62 outcome).

**Scope.** Tip lineage: W2-HYBRID (G1) → DE → ES → PT (trimmed 25% replay,
TRIM25P) → AR natural dose (B3b@2000 → D3a@3000, seed 23; seed-11 replica on the
54-panel). Rows judged at the tip or at the named step checkpoint where the next
step did not re-measure. G1-baseline rows say so. Every status traces to a named
receipt section; a claim is never upgraded beyond its receipt estimand (marking
≠ realised identity; provisional probe form ≠ quotable codec tier).

**Status definitions.** `ACQUIRED` — trained in lineage, preregistered gate PASS
at the named checkpoint (scoped to the receipt estimand where the gate column
says so). `PRESERVED` — retained through later steps/dose, dual-bulk or retained
form PASS. `TRANSFERRED-zero-shot` — parent with no donor training already at the
calibrated floor/access criterion (PER level unless stated).
`COMPOSITIONAL-tested` — controlled holdout with a calibrated estimand executed;
verdict (including NEGATIVE/INCONCLUSIVE legs) in the gate column.
`UNMEASURED` — no validated measurement exists in the consulted receipts
(descriptive numbers, if any, are quoted as such). `INSTRUMENT-INVALID` — probe
attempted but fails real-speech/codec calibration or has no valid evaluator; no
identity claim is possible from it.

**Method notes.** First-pass D3 "endpoint" cells ran @2000 (S62-04); only the
corrected @3000 readouts are cited (`HARVEST_NOTES.md`; `D3_REPORT.md` "True
@3000 endpoints"). §62 seed-11 cell was not generated (54-panel .593 only —
`STATE.md` §61/§62 outcome). Caps8 on D3 arms and the §62 FA cluster CI-up are
NOT MEASURED / CP fallback (`D3_REPORT.md` "NOT verified") and appear in no gate
below. Ledger: 437 findings; NC1 stage carries 13 unresolved incl. S62-04
PATCHED (corrected entries PASS — `AUDIT_LEDGER.md` header + S62-04 row);
SEQ46-01/02/03 CONFIRMED (superseded §37 verdicts — corrected arms cited instead);
NDR-01 PATCHED, NDR-02/D12-10 CONFIRMED (marking≠identity limits in rows 29–36).

Sources: `STATE.md`, `FINDINGS.md`, `docs/SUPERVISED_TRACK.md` §§56–62 (plus
§§11, 31, 39, 42, 49 for step designs/readouts they cite),
`docs/MODEL_REGISTRY.md`, `docs/MODEL_CAPABILITY.md` §§2–4.1,
`reviews/20261220_s61prep/D3_REPORT.md` + `HARVEST_NOTES.md`,
`reviews/20261221_eosmech/EOS_MECH_RECEIPT.md`,
`reviews/20261221_overview_v3/RECEIPT.md`, `reviews/20261210_neon_r3_audit/AUDIT_LEDGER.md`.

## Matrix

| Row | Status | Evidence pointer | Panel / seed / n | Gate verdict | Date |
|---|---|---|---|---|---|
| cs — intelligibility (PER vs floor) | ACQUIRED | `docs/MODEL_CAPABILITY.md` §§2, 4.1 (G1 EMA) + PV PASS `D3_REPORT.md` True @3000 | Matched 12/lang × seeds 11+29; G1 std eval 46 utts | PASS — at floor (0.211 vs 0.211); retained at tip (PV valid-only PASS) | 2026-12-12; tip 2026-12-21 |
| en — intelligibility (PER vs floor) | ACQUIRED | `docs/MODEL_CAPABILITY.md` §§2, 4.1 + PV PASS `D3_REPORT.md` | Matched 12/lang × seeds 11+29; 60 utts | PASS — at floor (0.206 vs 0.239); retained at tip | 2026-12-12; tip 2026-12-21 |
| it — intelligibility (PER vs floor) | ACQUIRED | `docs/MODEL_CAPABILITY.md` §§2, 4.1 + PV PASS `D3_REPORT.md` | Matched 12/lang × seeds 11+29; 56 utts | PASS — at floor (0.173 vs 0.178); retained at tip | 2026-12-12; tip 2026-12-21 |
| sw — intelligibility (PER vs floor) | ACQUIRED | `docs/MODEL_CAPABILITY.md` §§2, 4.1 + PV PASS `D3_REPORT.md` | Matched 12/lang × seeds 11+29; 42 utts | PASS — at floor (0.261 vs 0.298); retained at tip (note +0.08 loss at K0X@4000, §16.1 — not tip recipe) | 2026-12-12; tip 2026-12-21 |
| hi — intelligibility (validated) | UNMEASURED | `docs/MODEL_CAPABILITY.md` §4.1 (floor 0.531); §11 rule 1 via `SUPERVISED_TRACK.md` §20 | Matched 12/lang × seeds 11+29; 60 utts | NO-GATE — floor >0.30 ⇒ UNCALIBRATED, row decides nothing; excluded from PV valid-only at tip | 2026-12-12 |
| xh — intelligibility (validated) | UNMEASURED | `docs/MODEL_CAPABILITY.md` §4.1 (floor 0.348); clicks acoustic-only `SUPERVISED_TRACK.md` §23 | Matched 12/lang × seeds 11+29; 60 utts | NO-GATE — UNCALIBRATED (floor >0.30); no PER-validated claim; clicks never PER-judged | 2026-12-12 |
| yo — intelligibility (validated) | UNMEASURED | `docs/MODEL_CAPABILITY.md` §4.1 (floor 0.454) | Matched 12/lang × seeds 11+29; 60 utts | NO-GATE — UNCALIBRATED (floor >0.30); intelligibility claim not validated (stopping: header) | 2026-12-12 |
| DE — overall PER acquisition @500 | ACQUIRED | `STATE.md` NIGHT-1 (§31 readout); `SUPERVISED_TRACK.md` §31 gates | 100-row panel; train seeds 11+23; gen seeds 11+29 | PASS — 0.226→0.079/0.082 @500 vs FS0 0.205 (within 0.05 of floor + paired < W2/FS0) | 2026-12-16/17 |
| DE — ç\|x identity acquisition | ACQUIRED | `FINDINGS.md` Night-6 ç\|x + Day-3 EXP; `SUPERVISED_TRACK.md` §31 cell, §49 EXP | EXP panel 210 x tokens / 615 ç; seeds 11+23 lineages | PASS (EXP+paired form) — recall quotable 0.99+; codec FA 4/210, paired ΔFA −0.0048; n=70 absolute FA NOT quotable (cxreview) | 2026-12-18/19 |
| DE — ç\|x retention through ES/PT/AR steps | PRESERVED | `FINDINGS.md` Day-3 EXP on TRIM25P-S11; `D3_REPORT.md` DE PASS @3000 | EXP 210/615 (s11 lineage); D3 panels seed 23 | PASS — EXP absolute both rules (arm 600/615, x 5 codec); paired Δrecall −8 tok, speaker CI ∋0; DE dual-bulk PASS at tip | 2026-12-19; tip 2026-12-21 |
| DE — retention (PER) through ES/PT/AR steps | PRESERVED | `SUPERVISED_TRACK.md` §49 Step-3/EXP + §62 outcome; corrected replay `FINDINGS.md` Night-6 | Paired vs step-2 parent; seeds 11+23 lineages | PASS (corrected recipe) — step-3 Δ −0.0023/+0.0005; tip DE dual PASS. Initial no-DE-replay SEQ Δ+0.037 (§34) superseded — SEQ46-01 | 2026-12-18; tip 2026-12-21 |
| DE — vowel length ː identity | INSTRUMENT-INVALID | `SUPERVISED_TRACK.md` §31 DE bullet | — (65,125 ː tokens in pool; no panel) | NO-GATE — "no validated instrument ⇒ INCONCLUSIVE" (§31); no length claim | 2026-12-16 |
| DE — final devoicing identity | UNMEASURED | `SUPERVISED_TRACK.md` §31 DE bullet | — | NO-GATE — label-categorical only until a voicing probe is calibrated (§31); never probed | 2026-12-16 |
| ES — overall PER access / acquisition | TRANSFERRED-zero-shot | `SUPERVISED_TRACK.md` §31 ES bullet (ZS1 PER 0.132 vs floor 0.146); `STATE.md` NIGHT-1 | Zero-shot 16 utts (floor); trained 100-row panel, seeds 11+23 | ACCESS at PER level — W2 already at floor; trained flat ~0.09 from 100 steps. No acquisition claim beyond access (contrast cells: next row) | 2026-12-16/17 |
| ES — ɾ\|r + lenition β\|b, ð\|d, ɣ\|ɡ identity | INSTRUMENT-INVALID | `STATE.md` NIGHT-2 ("ES cells INCONCLUSIVE"); `SUPERVISED_TRACK.md` §31 primary cells | 100-row panel, seeds 11+23 (cells uncalibrated) | NO-GATE — cells uncalibrated; continuancy instrument missing (`STATE.md` Next blockers). INCONCLUSIVE, not a model fail | 2026-12-16/17 |
| ES — retention (PER) through PT/AR steps | PRESERVED | `SUPERVISED_TRACK.md` §49 Step-3 readouts; `D3_REPORT.md` ES PASS @3000 | Paired vs step-2 parent; seeds 11+23 | PASS — step-3 s23 +0.0015, s11 +0.0079 marginal (CI-upper 0.0025); tip ES dual PASS | 2026-12-18; tip 2026-12-21 |
| PT — overall PER acquisition | ACQUIRED | `SUPERVISED_TRACK.md` §39 gates + §49 Step-3 readout; `FINDINGS.md` Night-6 | Donor 196 rows/28 spk; eval floor 0.223–0.229; seeds 11+23 lineages | PASS (§39 form) — step-3 PT 0.240–0.242 both lineages; W2 zero-shot 0.367 | 2026-12-17/18 |
| PT — nasal marking detection (hidden probes) | ACQUIRED | `FINDINGS.md` PT nasal probes (reviewed); §57 readout Day-3 | Fresh eval speakers; codec tier; AUC CI-lowers ≥0.968 | PASS as marking/detection only — quotable incl. codec; SEQSTEP3 retains ɐ̃ marking 0.772. Marking ≠ realised twin identity (next row) | 2026-12-18/19 |
| PT — nasal realised twin contrast ɐ̃\|ɐ | UNMEASURED | `FINDINGS.md` §57 + twin-separation funnel; `SUPERVISED_TRACK.md` §57 | Funnel 88 pairs (285 nasal-context tokens); §57 15 pairs planned, 5/30 aligned | NO-GATE for binary identity — clean separation 0/88; oral twin in nasal context realised nasal-like (6/285 separate); binary flips undefined, continuous scores only | 2026-12-19 |
| PT — ũ identity | INSTRUMENT-INVALID | `FINDINGS.md` PT nasal probes ("ũ identity blocked") | Fresh eval speakers (probes above) | NO-GATE — blocked, CPU fix specified; only the marking legs are quotable | 2026-12-18 |
| PT — retention through AR natural dose @3000 | PRESERVED | `D3_REPORT.md` True @3000 + §62; `SUPERVISED_TRACK.md` §60 outcome | Dual-bulk Q3 vs parent+anchors; seeds 23 (B3b/R1) + 11 replica | PASS at tip recipe — D3a −0.0056, D3b −0.0189, B3b −0.0094, R1 +0.0020 pooled. Enrichment arms A1/A2/B1/B2 FAILED (§§58–59) — recipe-scoped PASS | 2026-12-20/21 |
| FR — overall PER dose curve | ACQUIRED | `STATE.md` coordinator takeover (FX3/FX3b curve); `SUPERVISED_TRACK.md` §17 rules | 100 sentences × gen seeds 11+29; floor 0.178; train seeds 11/23-equiv. (FX3/FX3b) | PASS @500–2k — 0.104/0.109 @500/2k, degrades @4k (0.144, paired CI>0). Operating point 500–2k only | 2026-12-15 |
| FR — nasal / front-rounded per-phone identity | UNMEASURED | `SUPERVISED_TRACK.md` §11 "Not measured in this round"; §29 gate (ii) without reported pass | 100-sentence panel (PER-level only in cited readouts) | NO-GATE — needs calibrated rule per sound (§11); no per-phone identity verdict in §§56–62 receipts | 2026-12-12 |
| AR — overall PER acquisition | ACQUIRED | `D3_REPORT.md` True @3000 (AR pooled PASS); `SUPERVISED_TRACK.md` §62 outcome | AR panel vs ARFS0 zero-shot; seeds 23 + 11 (R1 0.2594) | PASS — D3a 0.2658, D3b 0.2604, B3b 0.2588 (≤ floor+0.05, paired < ARFS0) | 2026-12-21 |
| AR — q\|k @3000 natural dose | ACQUIRED | `D3_REPORT.md` dose curves + §62; `HARVEST_NOTES.md` curves; `SUPERVISED_TRACK.md` §62 | 54-panel (54 marked/24 spk) + enlarged 213 marked/81 spk (extension 159/71 spk); seeds 23, 11-replica (54-panel) | PASS (§59 form, provisional-codec probe tier §56) — §62 full+extension: D3a .446 ΔCI-lo +.338, D3b .502/+.386, FA ≤.038; dose +.103 97.5% CI excl. 0; context +.056 incl. 0 INCONCLUSIVE (tie-break D3a). @500 was .074 (step-4) | 2026-12-19 → 2026-12-21 |
| AR — ʕ\|ħ retention | PRESERVED | `D3_REPORT.md` §62 (ʕ retained); `SUPERVISED_TRACK.md` §§59–60 ʕ forms | Same AR panels; seeds 23 + 11 | PASS (retained form, quotable incl. codec §56) — B3b .938, R1 .969; §62 Δrec +.025/+.051 vs parent; curve rec .92–.97 AUC .98–1.0 | 2026-12-20/21 |
| AR — ħ\|h identity | INSTRUMENT-INVALID | `STATE.md` DAY-2 (5); `FINDINGS.md` Day-3 step-4 ("codec REJECTED"); `SUPERVISED_TRACK.md` §56.1 | AR probe panels (descriptive only) | NO-GATE — codec REJECTED; too few h on real speech (`FINDINGS.md` calibration). Descriptive only, no claim | 2026-12-18/19 |
| AR — sˤ probe leg | INSTRUMENT-INVALID | `SUPERVISED_TRACK.md` §56.1 ("diagnostic-only per codec tier"); `FINDINGS.md` Limits (sˤ probe fails real speech) | AR500/ARFS0 wavs, post-hoc CPU scoring | NO-GATE — diagnostic-only; probe invalid on real speech (12% FP on real tokens, `STATE.md` M1). No sˤ identity claim | 2026-12-19 |
| KAB — zˤ seen joint identity (marked + decoded z) | ACQUIRED | `SUPERVISED_TRACK.md` §16.1 Block N2 (EMA, gated); `FINDINGS.md` RAW 2k block | 150 tokens (24 plain twins); seeds 20261209/10 (K0X/K0Xb) | PASS — @3k 116/121, @4k 110/117 of 150, twins intact (real 121); rule ≥100 both seeds | 2026-12-13 |
| KAB — sˤ seen joint identity | INSTRUMENT-INVALID | `SUPERVISED_TRACK.md` §16.1 second reading (counts 37/39 of 57); `FINDINGS.md` "sˤ counts not validated" + Withdrawn | 57 tokens; seeds 20261209/10 @4000 | NO-GATE — counts at real level (39) exist but probe fails real-speech calibration; block-C1 sˤ counts withdrawn. No validated identity | 2026-12-12/13 |
| KAB — q seen validated identity | UNMEASURED | `FINDINGS.md` CALIBRATED block + D12-10 (`AUDIT_LEDGER.md`); `SUPERVISED_TRACK.md` §16.1 q counts | 434 q tokens (433 scored); K0X/K0Xb EMA | NO validated gate — joint 120/121 @4k (<½ real 261), judged-q 0.49@2k; probe cell needs calibration case, seen-arm q UNVERIFIED (D12-10 CONFIRMED) | 2026-12-12/13 |
| KAB — plain twins h/z/k (plain supervision) | PRESERVED | `FINDINGS.md` RAW 2k block (K0L/K0Lb); Day-3 §30.1 context | h 31, z 24, k 73 tokens; 2 seeds | PASS (plain supervision) — h 21/21, z 23/22 kept; k judged-q 2–3/73. Twin-term arms destroyed h (0–1/31, D12-16) — recipe-scoped | 2026-12-12 |
| KAB — held-out zˤ composition (marking + joint) | COMPOSITIONAL-tested | `FINDINGS.md` MEASURED 2026-12-12 §§17–27; `docs/MODEL_REGISTRY.md` anchor scope | 150 marked/24 plain; 3 acq. seeds × 2 parents (hybrid) | SPLIT — marking PASS replicated (hybrid−flat +0.63/+0.49/+0.69); joint-with-base NOT replicated (seed 2 at flat level). Marking validated; realised phoneme not | 2026-12-12 |
| KAB — held-out sˤ composition | INSTRUMENT-INVALID | `FINDINGS.md` Held-out sˤ + "hybrid advantage measured for zˤ only" | 57 marked/45 plain; 1–3 seeds | NO-GATE — probe fails real-speech calibration; hybrid−flat +0.10 [−0.06,0.27] neither difference nor equivalence. No claim | 2026-12-11/12 |
| KAB — held-out q core-lane composition | COMPOSITIONAL-tested | `FINDINGS.md` NEGATIVE 2026-12-12 | 54-panel ancestor; hybrid parent 1, 1 seed | NEGATIVE (tested form) — held-out q 0.05 vs parent 0.09 (donor-seen 0.78). Qualifier: untrained feature VALUE (extrapolation), not composition of trained values | 2026-12-12 |
| KAB — ħ Capability B | INSTRUMENT-INVALID | `FINDINGS.md` afternoon block ("NO valid evaluator"); `SUPERVISED_TRACK.md` §16 rule 2 note | ħ sub-panel (control reads 0.70, needs ≤0.4) | NO-GATE — "nothing is claimed about it" (`FINDINGS.md`). No evaluator, no claim | 2026-12-12 |
| ZS1 — unseen all-S languages, validated transfer (T) | UNMEASURED | `FINDINGS.md` ZS1 block (INCONCLUSIVE); `SUPERVISED_TRACK.md` §20 T reading | 464 rows/23 langs, 928 records/arm; 1 gen seed, ≤24/lang | NO validated gate — descriptive T gaps −0.037/−0.047/−0.032 only; lg floor broken, no paired intervals/twin FA. INCONCLUSIVE receipt | 2026-12-14 |
| ZS1 — C-core/C-mod composition (real languages) | UNMEASURED | `FINDINGS.md` ZS1 block ("No C-core/C-mod claim is valid"); `SUPERVISED_TRACK.md` §20.1 | Same 464-row panel; readable types ≥20 tok (free-CTC PARTIAL 15/23 floors) | NO validated gate — INCONCLUSIVE; prompts not controlled cross-speaker test. No composition claim from ZS1 | 2026-12-14 |
| PT-ANCHOR — FR-parent facilitation of PT acquisition | UNMEASURED | `SUPERVISED_TRACK.md` §42 (design + Stage-0 screen only) | Stage-1 arms s11 (W2/DE_R1/FR_R1 → PT), saves 50–500 | NO readout in consulted receipts — Stage-0 screen met (FR−DE −0.0223) but causal Stage-1 outcome unreported. No claim | 2026-12-17 (design) |

Cell counts (39 rows): ACQUIRED 12 · PRESERVED 6 · TRANSFERRED-zero-shot 1 ·
COMPOSITIONAL-tested 2 · UNMEASURED 10 · INSTRUMENT-INVALID 8.

## Which cells an E4 outcome could change

E4 (duration-matched replay weighting for long PT utterances / EOS-countdown
conditioning, GPU only after E1–E3 — `EOS_MECH_RECEIPT.md` Consequence;
`reviews/20261220_s61prep/EOS_MECHANISM_DESIGN.md` E4) acts on the training
distribution, because E3 falsified the head locus (parent-head swap on child
states changes premature counts by zero; heads unmoved, cos 0.9999984). E1
concentrates premature-stop elevation in the longest-content tercile.

- **No segment-identity status changes by itself.** DE ç|x, ES access, PT nasal
  marking, AR q|k/ʕ|ħ, KAB and ZS1 rows stand or fall on their probes, which
  E4 does not re-estimate. In particular E4 cannot create the missing ħ\|h,
  sˤ, ES-cell, DE-length, PT-binary-twin or ũ measurements.
- **Header + tip re-measurement.** If (and only if) an E4 checkpoint also
  re-passes clean-EOS diagnose, caps8, and the full dual-bulk panel, the header
  halt could lift to a promotion-candidate *design* (remaining Neon #15 gates:
  receipts/IPA provenance, specification review — `SUPERVISED_TRACK.md` §61.4).
  The cells that would then need re-measurement on the E4 checkpoint are the
  tip retention/acquisition rows: cs/en/it/sw, DE ç\|x retention, DE/ES
  retention, PT retention, AR PER, AR q\|k, AR ʕ\|ħ. Their statuses would carry
  to the new checkpoint only via those re-passes; a failure on any leg keeps
  the recipe frozen at D3a-3000-natural and the halt in place.
- **PT premature-stop is the E4-sensitive estimand** (present from step 1000,
  long-item concentrated, training-modulated — `D3_REPORT.md`;
  `EOS_MECH_RECEIPT.md` E1). Success would change the EOS trajectory numbers,
  not any matrix status above; failure closes the duration-weighting candidate
  and leaves the dedicated-mechanism branching (§59) as the record.

## Gaps that block capability claims

1. **EOS clean gate (header).** PV late .42–.47 and PT premature .24–.32 at all
   D3 doses; caps8 on D3 arms NOT MEASURED; §62 FA cluster CI-up falls back to
   CP bound (`D3_REPORT.md`). No promotion-candidate design until diagnose +
   caps8 + dual-bulk all pass on one checkpoint.
2. **Two-seed enlarged-panel evidence.** Seed-11@3000 q .593 is 54-panel only;
   the §62 (213) seed-11 cell was not generated (`STATE.md` §61/§62). Gate-1
   (2-seed q+PT) is complete on the 54-panel, not on §62.
3. **Uncalibrated anchor floors.** hi/xh/yo real floors 0.53/0.35/0.45 exceed
   0.30 ⇒ UNCALIBRATED; G1 per-language contrasts NOT MEASURED
   (`docs/MODEL_CAPABILITY.md` §3). No validated intelligibility or contrast
   claim for these three at any checkpoint.
4. **Invalid instruments (no claim possible).** ħ\|h (codec REJECTED), sˤ probe
   (fails real-speech calibration), Kabyle ħ Capability B (no valid evaluator),
   PT ũ (blocked). Counts exist for some; none is evidence.
5. **Missing instruments.** ES ɾ/lenition cells uncalibrated (continuancy
   instrument missing), DE vowel length and final devoicing (no validated
   instrument/probe), FR per-phone nasal/front-rounded identity (no calibrated
   per-sound rule in cited receipts).
6. **Marking ≠ identity.** PT binary twin identity has no clean-pair estimand
   (0/88); §57 is continuous-score causality only and its mismatched-donor
   falsifier is INCONCLUSIVE on the PTACQ pool / off-manifold (FT3) — scaled
   falsifier owed (`FINDINGS.md` §61 Track C). Kabyle held-out zˤ joint-with-base
   fails in 1/3 seeds; q\|k AR pass is on the provisional-codec form (§56),
   weaker than the quotable ʕ\|ħ tier; Kabyle seen-q remains unverified (D12-10).
7. **No listening evidence.** Naturalness, speaker preservation/similarity and
   long utterances (>19 s) are NOT MEASURED for the tip lineage (overview
   `RECEIPT.md` NOT-verified; `docs/MODEL_CAPABILITY.md` §3). PER at floor is
   not a listening claim.
8. **Exploratory transfer/composition unvalidated.** ZS1 T and C readings are
   INCONCLUSIVE receipts (broken floors, uncontrolled prompts); PT-ANCHOR
   Stage-1 has no reported readout. Zero-shot composition on real languages
   remains an open Track-C question, re-tested per generation — not a matrix
   capability today.

## NOT verified in this assembly

- Receipts were read as written; no generation, scoring, listening or worker
  check was run. Ledger PATCHED items (incl. S62-04) are cited as patched, not
  independently re-verified here.
- Panels/seeds/n are copied from the cited sections; where a receipt omits n
  (e.g. tip PV panel size) the cell says so instead of inventing a count.
- The E4 section is prospective: E4 has not run (design + E1–E3 only,
  `EOS_MECH_RECEIPT.md` dated 2026-12-21T03:35Z).

## E4 measured outcome (2026-12-21 night, addendum)

E4 (duration-weighted PT replay) measured: retention/acquisition
guardrails PASS identical to D3a; EOS premature NOT materially reduced
(0.238 vs 0.280 judged). No capability-matrix cell changes status:
the EOS promotion gate remains the blocker for the AR tip rows, and
the E4 checkpoint is a diagnostic arm, not a candidate. Caps8 leg for
D3a@3000: standard panel PASS, 8-seed pooled 2.26% FAIL vs <=2.0%.
