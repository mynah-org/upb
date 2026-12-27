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

## Amendment 2026-12-27 evening (Neon Q2, coordinator-adopted; governs over §2 where they conflict)

1. **Fail-fast sequential execution** (replaces run-all-legs): Gate 0 =
   `REPLAY_AUDIT.md` §4 L0–L3 census (0 GPU-h). Gate 1 = **R-AR + paired
   R-EOS only**, on TAMIL1@500 and TAMIL1FS0@500 (reuse hash-identical
   D3A3000 AR generations if present). Gate 1 FAIL ⇒ STOP: no DE/ES/PT GPU
   spent (optional AR-only read of TAMIL1@100 to test whether the
   100-step save escaped damage). Gate 2 (Gate 1 PASS only) = R-PT, R-DE,
   R-ES, **R-HI (new leg)**, R-TA v2 multi-voice.
2. **R-HI leg added:** calibrated Hindi ʈ|t and ɖ|d joint probes (parent
   and child, paired) — Hindi is the only lineage language sharing ʈ/ɳ
   symbol IDs with Tamil; direct interference is a first-order risk the
   original leg set omitted.
3. **R-EOS rewritten paired:** STOP-harm now triggers on **paired delta
   vs parent** (caps8/premature/late beyond parent levels), not the
   absolute 2.0% — D3A3000 itself sits at 2.26%, so the absolute form
   breached on the parent. Absolute caps8 ≤ 2.0% remains a separate
   promotion blocker, never a retention-leg trigger.
4. **R-AR gate statistically repaired:** aggregate ≤ 0 replaced by paired
   NI form — median ΔPER ≤ +.010 AND aggregate Δ ≤ +.010 with CI-hi
   ≤ +.015; q|k and ʕ|ħ legs get explicit NI margins (recall −0.10 vs
   parent as drafted for q|k; same form for ʕ|ħ if calibrated).
5. **DE/ES/PT n=100:** PASS requires CI-hi ≤ +.015 (not point-only);
   point ∈ (0, +.015] with CI-hi > +.015 ⇒ `RETENTION_SCREEN_PROVISIONAL`
   with pre-registered n=500 escalation, never a silent PASS.
6. **TAMIL1 status:** strictly research-only, never a lineage parent,
   until Gate 1 + Gate 2 pass under this amendment; if L1 confirms
   0 AR rows, any future anchor must be retrained on `replay_plusar.jsonl`
   (the .880@100 curve is measured for the zero-AR recipe only).
