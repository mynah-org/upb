# Per-acquisition regression battery — consolidation spec (2026-12-27 prep)

Status: DESIGN + PREP ONLY (Mac-local, zero SSH/GPU/downloads used to
write it). This battery is **not a new framework**: it is a spec
(`battery_spec.json`, instantiated per acquisition) plus entry
templates/builder (`battery_entries.py`) that clone the existing
readout/entry machinery inventoried in §1. Gates are copied verbatim
from their precedents (§3); where a precedent was amended, the
amendment governs and is cited. Nothing here has run yet — every leg
is READY-template or BLOCKED until its worker inputs are pinned (§7).

## 1. Inventory — existing machinery reused (cite before reuse)

| machinery | file | reuse in this battery |
|---|---|---|
| PLAST GEN+SCORE entry cloning | `reviews/20261226_night/plast_readout_entries.py:2-8,40-75` (clones `SEQDEES11R` E500/DE500 GEN/SCORE, fixes the `gen_fr500e` clone bug, strips run-state fields, wires GEN→TRAIN, SCORE→GEN, backs up the queue) | `gen_score` mode template shape |
| PLAST paired PER delta | `reviews/20261226_night/plast_paired_delta.py:2-8,29-48` (per-item PER = edits/ref_len by filename, 10,000-rep bootstrap seed 23, hit-max counts, missing pairs reported never imputed) | paired-PER leg readout (PLAST-shaped `*_preserve/recognition.json`) |
| PLAST aggregate table | `reviews/20261226_night/plast_readout_table.py:1-13` (PER+CI+hitmax+floor per arm/lang, MISSING never invented) | SCREEN summary glance only, never a gate |
| Canonical paired recognition | `experiments/nc1/paired_recognition.py:1-15,42-47` (STIT paired core, sentence units, missing `hit_max_frames` is an error, uncalibrated languages kept out of ALL_CALIBRATED) | preferred paired-PER readout when the recognition.json shape matches; `plast_paired_delta.py` remains the legacy item-bootstrap form — record which one decided each leg |
| KA retention entries DE/ES | `reviews/20261225_phonetic/ka_ret_dees_entries.py:1-12,22-55` (plain-eval clone of `KAEG-PARENT`, manifest/out/languages swapped to `exp/s1/{de,es}_dose/eval_manifest.jsonl`, parent/D1000/FS0 triple; explicitly 100-item diagnostic, NOT §62 dual-bulk) | `plain_eval` mode; FULL DE/ES legs |
| KA retention entries PT v2 | `reviews/20261225_phonetic/ka_ret_pt2_entries.py:1-12,28-48` (plain-eval clone; FREECAP capture template must NOT be reused — v1 rc6 lesson) | FULL PT leg |
| KA retention entries AR/PT v1 | `reviews/20261225_phonetic/ka_retention_entries.py:1-11` (`FREECAP-PT` / `ARORACLE-NAT` clones, parent controls pre-exist) | AR template precedent only; PT leg uses the v2 plain-eval form above |
| KA retention/EOS analyzer | `reviews/20261225_phonetic/ka_retention_analyze.py:1-11,82-88,119-143` (collapse-PER vs first arm paired by filename + EOS duration-ratio bands / cap rate from eval records) | EOS bands + paired collapse-PER support readout (CPU, `cpu.sh`) |
| KABIG readout form | `reviews/20261226_night/ka_readout2.py` (per-token dump retrofit) + `reviews/20261226_night/ka_paired_bootstrap.py:1-50` (sentence-cluster bootstrap 10,000× seed 23, Manski bounds, fail-closed dump parity) + outcome record `reviews/20261226_night/NIGHT_NOTES.md` KABIG section (lab CONFIRMED, vel INCONCLUSIVE-power at 3 clusters, conjunctive FAIL recorded) | generalization/context + donor-cell probe legs; power-short cell = INCONCLUSIVE, never negative |
| Tamil screen entries | `reviews/20261226_night/ta_prep/ta_screen_entries.py:1-19,45-51,62-81,92-94,100-144` (donor/FS0 clones, saves 100/250/500, prompt≠target enforcement at build, GEN `gpu_h=0.3`, SCORE CPU `gpu_h=0.0`) | SCREEN donor-leg shape + cost precedent |
| Tamil retention prereg + amendment | `reviews/20261227_evening/tamil/RETENTION_PANEL_PREREG.md` §1–§5 and Amendment lines 158–186 (fail-fast Gate 1/2, R-HI leg, paired EOS, repaired AR gate, CI-hi rule) | FULL tier structure and every FULL gate below |
| Replay audit (S74-01) | `reviews/20261227_evening/tamil/REPLAY_AUDIT.md` §1 (builder-proved zero-AR inheritance), §4 L0–L5 (exact LAN census commands) | Gate 0 precondition, §4 |
| Acquisition cost | `experiments/prosody/acquisition_cost.py:2-23,116-135,163-170` (imports `retention_curves.evaluate_gates`, never reimplements gates; missing/INCONCLUSIVE blocks `first_promotion_pass`; `first_candidate` is a screening knee, explicitly NOT a pass) + `experiments/prosody/retention_curves.py` | F-COST leg |
| EOS trace summary | `experiments/nc1/eos_trace_summary.py:1-15,48-67,111-113` (per-frame stop logit vs measured speech end; caps/premature-sweep; completeness enforced) | S-EOS / F-EOS readout (CPU over existing traces) |
| EOS offline ROC | `experiments/prosody/eos_offline_roc.py` (premature/late classification vs reference triggers) | available EOS instrument where traces+references exist; not a separate battery entry |
| Exposure audit | `experiments/prosody/exposure_replay.py:1-40` (EXPECTED/BOUND/REALISED/UNKNOWN labels; without `--realised` never REALISED), `experiments/r9/next/exposure_audit2.py:1-25` (encoder-segment presence, every phone field scanned), `reviews/20261226_night/allocator_audit_prep/census.py:1-10` (holder census) | Gate 0 sizing + F-EXPOSURE receipt leg |
| Panel validator | `experiments/r9/next/panel_validate.py:1-37` (fail-closed: required fields, prompt≠target recording/text, unique filenames, audio exists) | precondition §4 step 3 |
| Queue/budget | `docs/STANDALONE.md` (standalone queue, `qadd.py`, run_train/run_generate budget contract), `experiments/r9/qadd.py:1-4` (flock, refuses duplicates/unknown deps), `standalone/budget.py:5-16` (fails closed; refuses standalone queues holding non-`SA-` entries) | §5 execution; **battery entry ids must start `SA-`** |

Deliberately NOT reused: any new evaluator, threshold, or gate number.
A leg whose measurer is uncalibrated (no floor/calibration receipt) is
marked **INCONCLUSIVE-by-construction** in the spec and can never PASS —
it is reported, not dropped.

## 2. Two tiers and stop rules

**SCREEN (always first, cheap).** Donor cell at every save of the
training run itself (100/250/500) vs matched FS0, EOS on the donor
panel, PER-floor validity. Purpose: kill a dead arm for ~1 GPU-h
before any retention GPU is spent.

Stop rules (any one stops the battery; later tiers get no GPU):
1. Gate 0 replay census FAIL → STOP before GPU (S74-01 archetype).
2. Donor primary-dose gate FAIL, or INCONCLUSIVE-by-construction on a
   leg that was required to be calibrated → STOP.
3. EOS paired STOP-harm breach at primary dose → STOP-harm (no dose
   extension, no second seed, no threshold fudge).
4. PER floor invalid → that PER leg INCONCLUSIVE-by-construction
   (probe legs may still decide); never quote PER.

**FULL (only for SCREEN-pass candidates).** Fail-fast sequential form
(amendment): Gate 1 = primary critical-language retention leg +
paired EOS; Gate 1 FAIL → STOP, no further legs spent. Gate 2 =
remaining lineage legs + shared-symbol leg + donor-cell re-read +
generalization/context cells where calibrated + voice spot check +
cost accounting. Conjunctive rule verbatim in spirit:
FULL PASS requires the primary leg AND every lineage leg AND the
donor-cell leg; any INCONCLUSIVE blocks the conjunctive PASS exactly
like FAIL, with leg verdicts reported beside it (`RETENTION_PANEL_PREREG.md:80-85`).

## 3. Per-leg table (gates verbatim; amendment governs conflicts)

| leg | capability | panel (by reference) | metric | gate form (verbatim precedent) | failure interpretation |
|---|---|---|---|---|---|
| S-DONOR | donor cell acquired at 100/250/500 vs FS0 | donor panel (e.g. `staging-ta1/ta_panel.jsonl`, `ta_screen_entries.py:57-81`) | probe recall+twin FA at frozen thresholds and/or paired PER | per-acquisition prereg text copied into the spec; Tamil precedent: Δrecall vs FS0 ≥ +.30, CI-lo ≥ +.20, twin FA ≤.05 real / ≤.15 codec (`TAMIL_TRANSFER.md:346-349`); KABIG lab precedent: CI-lo > +.20 (`NIGHT_NOTES.md` KABIG) | donor≈FS0 at primary dose ⇒ no acquisition; STOP. Dose descriptives at 100/250 never re-gate post hoc |
| S-EOS | stopping on donor panel | same generations as S-DONOR (records + traces) | cap (`hit_max_frames`) paired vs parent; premature/late (`eos_trace_summary.py`) | paired-vs-parent STOP-harm (amended; absolute caps8 ≤2.0% is a separate promotion blocker) (`RETENTION_PANEL_PREREG.md` Amendment:3) | breach ⇒ STOP-harm; EOS track owns, never threshold-fudged |
| S-FLOOR | PER measurer validity | real-speech floor panel per language | real-speech PER floor | floor >.30 ⇒ UNCALIBRATED/INVALID_EVALUATOR (`SUPERVISED_TRACK.md:223` form; `RETENTION_PANEL_PREREG.md:43-48` incl. AR >.40 probe-only special case) | invalid ⇒ PER leg INCONCLUSIVE-by-construction |
| F-RET-AR (primary; clone per critical language) | critical-language retention | AR retention panel seed 11 (`RETENTION_PANEL_PREREG.md:36`) | paired collapse-PER (median+aggregate) + calibrated contrast probes | median ΔPER ≤+.010 AND aggregate Δ ≤+.010, CI-hi ≤+.015; probe recall NI −0.10, twin FA ≤.05 (Amendment:4) | donor↓+FS0 intact ⇒ unprotected-replay interference (S72-07 form); both↓ ⇒ pool/continuation drift, promotion still blocked |
| F-RET-ES/DE/PT | lineage retention | `exp/s1/{lang}_dose/eval_manifest.jsonl` n=100 seed 11 (`ka_ret_dees_entries.py:30`, `ka_ret_pt2_entries.py:25`) | paired PER vs parent +EOS; contrast probe only if panel carries tokens AND calibrated | **CI-hi ≤ +.015 required**; point∈(0,+.015]+CI-hi>+.015 ⇒ `RETENTION_SCREEN_PROVISIONAL` + pre-registered n=500 escalation (Amendment:5 — supersedes the original point-only form) | any FAIL with primary PASS ⇒ partial tradeoff; no promotion language |
| F-RET-HI (shared-symbol) | donor-sharing symbol interference | hi retroflex panel, calibrated on hi real speech first | joint probe recall+FA, paired parent/child | recall NI −0.10 vs parent, twin FA ≤.05 where calibrated (Amendment:2) | FAIL ⇒ add language to replay critical set for any retrain |
| F-GEN-CONTEXT | held-out context generalization | held-out context panel if one exists | per-cell/context recall+FA, cluster bootstrap + Manski (KABIG form) | per-acquisition prereg verbatim (KABIG: CI-lo ≥+.20 + measurer legs, conjunctive across places) | trained-context-only ⇒ marking-bound; few clusters ⇒ INCONCLUSIVE-power, not negative |
| F-VOICE | voice-conditioning independence | donor texts × ≥2 prompt speakers crossed | donor−FS0 delta per voice | pre-register per-voice (or voice-stratified) PASS form; ≥2 speakers minimum for any PASS, single-voice caps the claim (`RETENTION_PANEL_PREREG.md:109-115`) | voice-only effect ⇒ prompt familiarity, not capability |
| F-COST | cost-to-first-pass | joins SCREEN/FULL reports over 100/250/500 saves | `acquisition_cost.py` milestones | missing/INCONCLUSIVE blocks promotion pass like FAIL; `first_candidate` ≠ pass (`acquisition_cost.py:13-15,116-135`) | no pass ⇒ cost reported null, never invented |
| F-EXPOSURE | pool exposure receipt (support, not conjunctive) | as-run donor+replay manifests/config | EXPECTED draws + segment presence | no PASS gate; REALISED label only with a trainer counter dump (`exposure_replay.py:1-40`) | expected-0 critical exposure predicts retention FAIL from the pool |

Conflicts resolved by the amendment (recorded so no implementer
re-litigates them): DE/ES/PT point-only → CI-hi form; EOS absolute
2.0% trigger → paired-vs-parent trigger; AR aggregate ≤0 → paired NI
form. All three are `RETENTION_PANEL_PREREG.md` Amendment lines
171–182.

## 4. Preconditions — fail-fast order (all 0 GPU-h, before any entry)

Run in this order on the worker; stop at the first failure. The order
is cheapest-and-most-discriminating first: a refused budget/entry
costs seconds, a failed census costs minutes, GPU costs hours.

0. **Budget + disk + identity.** Budget guard must READ COMPLETE for
   the tier estimate (ceiling unchanged by this battery); ≥100 GB free
   (`docs/dgx.md`); `date -u` + queue state read on the worker.
1. **Replay census (Gate 0, the S74-01 lesson).** The as-run replay
   manifest's languages must be a **superset of the lineage critical
   set**, each critical language >0 rows. A builder cloned from a
   template must assert this — a cloned template silently inherits
   the template's pool (`REPLAY_AUDIT.md` §1: zero hits for `replay`
   in the screen builder). Verify (worker, CPU):
   ```bash
   grep -o 'UPB_REPLAY_MANIFEST=[^ ]*' <ASRUN_ENTRIES.json> | sort -u
   python3 reviews/20261227_prep/battery/battery_entries.py check-replay \
       <ASRUN_REPLAY_MANIFEST.jsonl> ar,de,es,pt,hi   # <-- lineage critical set
   # equivalent one-liner census (REPLAY_AUDIT.md §4 L2 form):
   python3 -c "import json,collections; rows=[json.loads(l) for l in open('<ASRUN_REPLAY>') if l.strip()]; c=collections.Counter(r.get('language') for r in rows); print(sorted(c.items())); print('total',len(rows))"
   ```
   Exit ≠0 or any critical language missing/zero ⇒ STOP. Also record
   manifest SHA-256 + row count and EXPECTED draws at the **as-run** step
   count (`exposure_replay.py`; never reuse another run's dose figure).
2. **Measurer floors/calibration (CPU first) per leg.** Real-speech
   PER floor per panel language; probe calibration receipts (frozen
   thresholds, AUC/BA/FA on real speech). Uncalibrated ⇒ pre-mark the
   leg INCONCLUSIVE-by-construction in the spec *before* GPU spend.
3. **Panel validation.** `panel_validate.py` exit 0 on every manifest
   — this includes prompt≠target recording and prompt≠target text,
   unique filenames, audio existence (`experiments/r9/next/panel_validate.py:7-25`):
   ```bash
   $STAGE/cpu.sh experiments/r9/next/panel_validate.py <PANEL.jsonl>
   ```
   0 admissible prompt rows ⇒ fail closed; never patch prompts ad hoc.
4. **Checkpoint identity.** SHA-256 + weight form (EMA/raw) + trainer
   revision/config SHA recorded for parent, every donor save used,
   and FS0 (`RETENTION_PANEL_PREREG.md` §0 cross-revision caveat form).
   Generation must use the training-time revision (`run.sh gen` route,
   `ta_screen_entries.py:47-51`), asserted in the GEN template.
5. **Pin + dry-run.** SHA-256 of every deployed script on the worker
   vs the locally tested revision (AGENTS rule 10, symmetric both
   workers), then `qdryrun.py` on the emitted entries before `qadd`.

## 5. Exact LAN command sequence (worker; coordinator queues)

Assumes the instantiated spec is committed and deployed (rule 11:
same tree both workers, update only an idle worker). `$STAGE` =
`~/fable-upb-staging` (`docs/dgx.md`); standalone queue =
`~/upb-runtime/queues/standalone.json` (`docs/STANDALONE.md`).
Replacement values in `<...>` come from the instantiated spec.

```bash
# --- on dgx1 (or dgx2), in ~/upb (checkout, never the repo tops) ---
export STAGE=$HOME/fable-upb-staging
cd ~/upb && git status --short && git log -1 --oneline && date -u
df -h ~ | tail -1                                   # >=100 GB free required

# Gate 0 (step 1 above) + panel validation (step 3) + floors (step 2, CPU):
$STAGE/cpu.sh reviews/20261227_prep/battery/battery_entries.py check-replay \
    <ASRUN_REPLAY_MANIFEST> <CRITICAL_LANGS_CSV>
for P in <PANEL1.jsonl> <PANEL2.jsonl>; do
  $STAGE/cpu.sh experiments/r9/next/panel_validate.py "$P" || exit 2
done
sha256sum <PARENT_CKPT> <DONOR_CKPT_100> <DONOR_CKPT_250> <DONOR_CKPT_500> <FS0_CKPT>

# Budget pre-read for the SCREEN estimate (exit 0 = fits; standalone/budget.py:5):
python3 standalone/budget.py <SCREEN_ESTIMATE_H e.g. 1.2> /tmp/batt_budget_screen.json || exit 2

# Emit entries (builder reads LIVE queue templates; writes OUT only, never the queue):
$STAGE/cpu.sh reviews/20261227_prep/battery/battery_entries.py \
    reviews/20261227_prep/battery/<INSTANTIATED_SPEC>.json \
    ~/upb-runtime/queues/standalone.json /tmp/batt_screen_entries.json \
    --tier SCREEN --replay-manifest <ASRUN_REPLAY_MANIFEST> --check-panels

# Dry-run, then add (qadd refuses duplicates / unknown deps by construction):
python3 experiments/r9/qdryrun.py standalone/queue_worker.py \
    ~/upb-runtime/queues/standalone.json
python3 experiments/r9/qadd.py ~/upb-runtime/queues/standalone.json < /tmp/batt_screen_entries.json
python3 experiments/r9/qstat.py ~/upb-runtime/queues/standalone.json
```

GPU generations run only as queue entries (budget guard inside
`run_generate.sh`/`run_train.sh`, `docs/STANDALONE.md`); CPU scoring
via `$STAGE/cpu.sh` entries or suffix commands in SCORE entries.
Readouts after SCREEN (worker, CPU, over the generated dirs):

```bash
# paired PER (PLAST shape) and/or EOS bands + collapse-PER (ka forms):
$STAGE/cpu.sh reviews/20261226_night/plast_paired_delta.py <NC1_DIR> <ARM_A> <ARM_B>
$STAGE/cpu.sh reviews/20261225_phonetic/ka_retention_analyze.py \
    /tmp/batt_retention.json PARENT=<PARENT_EV> DONOR=<DONOR_EV> FS0=<FS0_EV>
# EOS traces (only where eos_traces.jsonl + STIT observations exist):
$STAGE/cpu.sh experiments/nc1/eos_trace_summary.py /tmp/batt_eos.json \
    <MANIFEST.jsonl> <OBSERVATIONS.jsonl> PARENT=<PARENT_GEN> DONOR=<DONOR_GEN> FS0=<FS0_GEN>
```

SCREEN verdict → only on PASS, repeat emit with `--tier FULL`
(Gate 1 legs first), then the KABIG-form bootstrap for probe legs:

```bash
$STAGE/cpu.sh reviews/20261226_night/ka_paired_bootstrap.py --help   # confirm flags on deployed rev
# cost accounting last, over the joins of all reports above:
$STAGE/cpu.sh experiments/prosody/acquisition_cost.py --help         # confirm flags on deployed rev
```

No polling loops: one waiter, completion notification (AGENTS.md
adaptive-wait rule). Readouts run on a worker, never left to the Mac.

## 6. Cost estimates (labelled ESTIMATE-precedent, never measurements)

This battery has never run; every number below is borrowed from a
named precedent and labelled as such. Training cost belongs to the
acquisition run, not the battery.

- **SCREEN ≈ 1.2 GPU-h ESTIMATE** = donor GEN at 100/250/500 (3×0.3)
  + FS0@primary (1×0.3); +0.6 if FS0 at every save. Basis:
  `ta_screen_entries.py:121` (`gpu_h=0.3` per GEN entry) and `:144`
  (SCORE `gpu_h=0.0`); Tamil screen charged band ~2–4 GPU-h for
  donor+FS0 including training (`TAMIL_TRANSFER.md:367`). EOS/floor
  legs: CPU-only, 0 GPU-h.
- **FULL ≈ 2–4 GPU-h in the Tamil shape** (4 lineage legs × 3 arms +
  donor re-read), formula **~0.3 GPU-h per 100-item leg-arm × arms ×
  legs** → 3–8 GPU-h for a full lineage (`RETENTION_PANEL_PREREG.md:130-133`).
  Corroboration: KABIG 389-item generations took ~21–22 min per arm
  (`NIGHT_NOTES.md` KABIG section) ≈ 0.35 GPU-h/100 items.
- F-COST / F-EXPOSURE: CPU-only, 0 GPU-h (pure manifest/report joins).

## 7. Builder (`battery_entries.py`) — what it does and does not do

Trivially feasible, therefore built — but deliberately narrow:

- `check-replay MANIFEST lang,...` — Gate 0 census (stdlib only).
- `emit SPEC QUEUE OUT [--tier] [--replay-manifest] [--check-panels]` —
  clones `plain_eval` (KAEG-PARENT substitution form) and
  `gen_score` (PLAST/Tamil GEN+SCORE form) entries from the **live
  worker queue**, asserts every substitution lands, strips run-state
  fields, wires depends, refuses duplicates/unknown deps/unresolved
  `<...>` placeholders, and writes an OUT_ENTRIES file only (never
  touches the queue — `qadd` stays the coordinator's step, exactly as
  in `ka_ret_dees_entries.py` / `ta_screen_entries.py`).
- `cpu_only` legs emit nothing: EOS/cost/exposure commands consume
  outputs that exist only after generation, so §5 gives their command
  templates and the builder lists them as skipped. Inventing their
  flag strings at emit time would be a new, untested shape — refused.

Verified on the Mac with a synthetic queue/spec/panels (plain_eval +
gen_score emission, Gate 0 pass/fail, template-refusal, placeholder
refusal, panel_validate gate); **not** verified against any live
worker queue, template string, or real panel (§8).

## 8. READY / BLOCKED per element

| element | status |
|---|---|
| `battery_spec.json` template + `battery_entries.py` + this doc | READY (Mac files exist; builder synthetic-tested) |
| Entry shapes (plain_eval, gen_score), paired readouts, KABIG bootstrap, EOS summary, cost tool, exposure tools, panel_validate | READY—code exists in repo (cited §1); worker deployment/hash-pin is a §4 step 5 check, not re-proven here |
| Live queue templates (`KAEG-PARENT`, PLAST GEN/SCORE ids) | BLOCKED—absent locally by design (live queue is worker-only); builder fails closed without them |
| Panels/manifests, replay pool, checkpoints, floors, traces for any future acquisition | BLOCKED—worker-held, by reference only; pin hashes at instantiation |
| F-VOICE multi-voice crossed panel; F-GEN-CONTEXT held-out panel; F-RET-HI hi calibration | BLOCKED until built/calibrated on worker; until then those legs are INCONCLUSIVE-by-construction |
| Any battery number (cost or capability) | NOT measured — §6 values are labelled precedent estimates |

## NOT verified

- Builder against a live worker queue or any real template string
  (synthetic fixtures only); `qdryrun`/`qadd` on emitted battery
  entries; symmetric deployment of this directory on dgx1/dgx2.
- Worker manifest hashes/sizes/seeds, as-run replay pool and trainer
  revisions for any acquisition (Gate 0/step 4 receipts pending).
- Flags of `ka_paired_bootstrap.py` / `acquisition_cost.py` CLIs are
  cited from their docstrings; §5 runs `--help` on the deployed
  revision before use rather than trusting this doc.
- Whether `gen_score` SCORE templates on the live queue still match
  the PLAST/Tamil shapes assumed in §1 (builder asserts substitutions,
  but a changed template body is a worker-side read).


## Coordinator amendment 2026-12-27 (Neon Q4 adopted; governs §2-§4 gates)

1. **Track-S hard gates vs Track-C scoping legs split** (AGENTS two-track
   rule): promotion-blocking conjunctive set = donor acquisition,
   retention legs with calibrated measurers, EOS paired gate, replay
   census. F-GEN-CONTEXT / F-VOICE / uncalibrated F-RET-HI are
   claim-scoping only: INCONCLUSIVE caps the claim, never blocks a
   Track-S promotion. (Removes the current permanent-block contradiction.)
2. **Gate 0 strengthened:** per critical language, EXPECTED replay draws
   >= pre-registered minimum m_c scaled to dose (precedent: protected
   pool ~360 AR rows ≈639 draws at D=6000; 1-row pools FAIL). Census
   command unchanged.
3. **SCREEN adds donor-vs-parent** alongside donor-vs-FS0 (a donor that
   merely preserves parent while FS0 drifts must not pass as
   acquisition); FS0-vs-parent reported as drift control.
4. **Estimator/CI pinned:** primary = sentence-mean paired PER
   (plast_paired_delta form), corpus-aggregate (paired_recognition)
   sensitivity only; NI gate = 95% two-sided CI-hi <= +.015.
   Provisional rule completed: point <= +.015 with CI-hi > +.015
   (any sign of point) => RETENTION_SCREEN_PROVISIONAL + n=500
   escalation; never hard-fail on CI width alone at n=100.
5. **S-EOS numeric paired gate (coordinator-proposed defaults, ratify
   in prereg):** STOP-harm if paired Δcaps8 > +2.0pp OR Δpremature
   > +5pp vs parent on common items (absolute caps8 <=2.0% remains a
   promotion blocker only, parent itself at 2.26%).
6. **Canary legs:** en/fr/it PER+EOS measured and reported at FULL;
   block only on catastrophic paired regression (point > +.05);
   yo EOS monitored descriptively (known 19/60 baseline fragility).
7. **Dose selection:** primary dose pre-registered (suggested @500);
   @100/@250 passes are early-stop evidence only, multiplicity noted.
