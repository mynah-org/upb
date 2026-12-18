# Step-3 second-seed (SEQSTEP3-S11) + plain-replay attribution control (SEQREPLAYC-S11) — CPU only (2026-12-18)

Two paired readouts in one CPU-only pass, mirroring
`reviews/20261218_step3readout/REPORT.md` §A (step-3) and the step-2 screen
`reviews/20261217_seqdereplay/REPORT.md`. No GPU job queued; no queue entry
created or modified; no manual `preserve_score.sh` was needed (every needed
recognition file was produced by a PASS queue entry and read here — §A0/§B0;
the A-PV recognition arrived via the single ≤600 s wait-check, FOUND
02:03:08Z, §A0). All analysis Python ran
on the workers via `~/fable-upb-staging/cpu.sh` after
`cd ~/upb && . standalone/env.sh`. Worker writes were scratch only
(`/tmp/step3s11_20261218/` on dgx and dgx2): native arms read in place through
symlinks in a scratch mirror, cross-worker recognition/config/telemetry files
copied as real files and SHA-256-verified identical to source (§Appendix).
Deliverables in this dir: this report, `analyze_step3s11.py`,
`analyze_replayc.py`, and per-arm subdirs `step3s11/` and `replayc/`
(`summary.json`, `unpaired.csv`, `paired_de.csv`, `paired_es.csv`,
`paired_pt.csv` (A only), `paired_pv.csv`, `telemetry_rows.csv`,
`paired_stit.json`, `paired_stit_pv.json` (A only)).

Naming (verified, not assumed): the coordinator spelling **SEQQDEREPLAY λ1 s11**
is the worker dir **SEQDEREPLAY-S11** (single Q) — the SEQSTEP3-S11 train
config parent path names `SEQDEREPLAY-S11/train/checkpoint_000500.pt`
(§A0/§A1), and the SEQREPLAYC-S11 config rows match that arm's config exactly
(replay 2583 rows, de 484, λ_vel 1.0, λ_eos 0.01 in the λ1 arm).

**Status: PROVISIONAL.** Both are single-seed (s11) diagnostics under the
§49/§50 preregistration (`docs/SUPERVISED_TRACK.md` §49–50): A is the
second-seed replication of the SEQSTEP3-S23 chain (promotion still requires
the §37-family gates on the step-3 checkpoint itself); B is the attribution
control separating flow-replay from anchoring in the step-2 gain. All
§37/§39 bounds below are the analog forms used in the s23 readout, applied by
analogy (§49 defines the readouts, not new numeric gates).

---

# A. SEQSTEP3-S11 — third cumulative step DE→ES→PT, second seed (dgx)

## A0. Scoring state

All nine SEQSTEP3-S11 entries PASS on dgx: TRAIN 01:38:18Z, DE500 GEN/SCORE
01:41:33Z/01:44:21Z, ES500 GEN/SCORE 01:47:22Z/01:49:59Z, PT500 GEN/SCORE
01:53:31Z/01:56:24Z, PV500-GEN PASS **02:00:35Z**, PV500-SCORE PASS
**02:03:05Z** (2026-12-18 UTC, standalone queue). The PV recognition was
absent at first check (PV GEN RUNNING, 107/188 wavs); the single ≤600 s
wait-check (25 s cadence, label-only) found it at **02:03:08Z**, three seconds
after the SCORE PASS — queue-produced, no manual scoring. Unpaired tasking
quantities from the artifacts (`step3s11/unpaired.csv`): DE pooled PER 0.0811
caps 8, ES 0.0986 caps 0, PT 0.2410 caps 3.

## A1. Config verify (from `SEQSTEP3-S11/train/config.json`, this run)

| field | value | expected (tasking/prereg §49–50) |
|---|---|---|
| `replay_languages` | `en,it,hi,xh,yo,sw,cs,de,es` | incl. `de,es` ✓ |
| `replay_rows` | **2824** | 2824 (same step-3 manifest as s23) ✓ |
| `replay_rows_by_language` | cs 340, **de 484**, en 327, **es 241**, hi 284, it 373, sw 360, xh 70, yo 345 | de/es present ✓ |
| `donor_rows` / `donor_language` | **194** / `pt` | 194 ✓ |
| `anchor_vel_weight` (λ_vel) | **1.0** (null prob 0.0) | 1.0 ✓ |
| `anchor_eos_weight` / `anchor_z_weight` | 0.01 / 0.0 | ✓ |
| `donor_share` / `seed` / `steps` | 0.25 / 11 / 500 | ✓ |
| parent | `SEQDEREPLAY-S11/train/checkpoint_000500.pt`, EMA, sha256 **`21cdf992167014d964676f3e9ed7b5df0c098731cbe2b76beb8818fe50da15aa`** | file hashed in place: identical ✓ |
| replay manifest | `staging-step3/replay_dees.jsonl` sha `b415a6e4…` | same sha as s23 ✓ (file hashed) |
| donor manifest | `pt_dose/R1.jsonl` sha `e86516cf…` | ✓ (file hashed) |

All checks pass exactly; the replay/donor manifests are byte-identical to the
s23 chain (same sha256), so the only lineage differences vs SEQSTEP3-S23 are
the parent checkpoint (s11 step-2 arm vs s23 step-2 arm) and the seed.
Telemetry (context, MEASURED): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.00804 (step-3 s11) vs 0.00781 (its step-2
parent) — same aggregate anchor dose, as designed (`telemetry_rows.csv`).

## A2. Paired retention vs step-2 parent (SEQDEREPLAY-S11 λ1)

Primary CIs: deployed STIT paired tool (percentile bootstrap, 10000 reps);
independent bootstrap in `analyze_step3s11.py` (20000 reps, seed 20261217)
agrees to ≤0.0004 on every contrast. Units = sentences; coverage 1.000 both
sides throughout.

| panel | step-3 mean PER (pooled) | parent mean PER (pooled) | paired Δ 95% CI (STIT) | units W/T/B | caps step-3/parent |
|---|---|---|---|---|---|
| DE500 | 0.0835 (0.0811) | 0.0830 (0.0784) | **+0.0005 [−0.0073, +0.0086]** | 44/18/38 | **8 / 2** |
| ES500 | 0.1016 (0.0986) | 0.0937 (0.0899) | **+0.0079 [−0.0011, +0.0175]** | 50/13/37 | 0 / 0 |

Reading (MEASURED):
- **DE retention (PER): PASS under the §37-family analog bound** (point
  ≤ +0.015 and CI-upper ≤ +0.020): point +0.0005, CI-upper +0.0086 — DE PER
  replicates the s23 result (−0.0023) at parent parity. **DE caps are the
  debit: 8 vs parent 2** (6 candidate-only / 0 baseline-only cap sentences;
  sentence-wise sign p = 0.0312) — a cap regression the s23 chain showed only
  mildly (5 vs 1, p = 0.125).
- **ES retention: PASS under the same analog bound, with a thin margin**:
  point +0.0079 (0.0071 under the point bound), CI-upper +0.0175 (0.0025
  under the CI bound). The nominal worsening is larger than s23's +0.0015 and
  the CI includes −0.001: retention within the analog bound is shown,
  equivalence to the parent is not. (Step-3 ES absolute pooled 0.0986 sits
  above the 0.095 step-2 acquisition-gate value; that gate form does not
  apply to a retention Δ, and is noted only so the absolute level is not
  misread as a pass at the step-2 level.)

## A3. PT acquisition

Step-3 PT500: pooled PER **0.2410**, mean-utterance 0.2405, caps 3/100, valid
language, COMPLETE.

References: real-speech floor **0.223–0.229** (`docs/SUPERVISED_TRACK.md` §39,
as in the s23 readout; underlying receipt not re-derived here — NOT verified
beyond the §39 statement); **PTACQ-S11 direct acquisition** (W2 parent, same
PT donor/panel/seed, dgx2 recognition copied hash-verified, measured here):
pooled 0.2255, mean-utt 0.2268, caps 1/100 — identical to the s23 readout's
reference values; **PTFS0-S11 control** (donor share 0, copied likewise):
pooled 0.3654, mean-utt 0.3640, caps 3/100.

| contrast (paired, 100/100 units, coverage 1.000) | Δ mean PER 95% CI (STIT) | caps step-3/ref |
|---|---|---|
| step-3 PT vs PTACQ11 direct reference | **+0.0136 [+0.0003, +0.0268]** | 3 / 1 |
| step-3 PT vs PTFS0 control | **−0.1235 [−0.1428, −0.1040]** | 3 / 3 |

Reading (MEASURED):
- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  0.2405 ≤ 0.223+0.05 = 0.273 (margin 0.033). Paired vs FS0 CI entirely below
  0 (−0.1235) ✓. PT replicates the s23 acquisition almost exactly
  (mean-utt 0.2405 vs s23 0.2416; vs FS0 −0.1235 vs −0.1224; pooled 0.2410 in
  both chains).
- The small measured cost vs the dedicated PTACQ11 arm (+0.0136, CI entirely
  above 0) bundles parent lineage (cumulative DE→ES vs W2) and the joint
  replay/anchor recipe (seed is matched at 11 here); reported as a reference
  gap, not attributed. Caps are not a PT problem (3/100, same as FS0, vs
  PTACQ's 1). §39's promotion caveats stand unchanged (nasal cell INCONCLUSIVE
  there; PER alone never promotes).

## A4. PV panel vs step-2 parent

PV500 scored (188 items / 94 units; valid = cs, en, it, sw, xh; hi, rw, yo
invalid — identical set in both arms).

| scope | paired Δ vs parent (STIT) | caps step-3 / parent |
|---|---|---|
| Macro (valid langs, unweighted) | **+0.0104**, CI-upper **+0.0237** (own stratified bootstrap +0.0233) | — |
| Pooled valid (120 items) | +0.0104 [−0.0039, +0.0237] | **12 / 5** |
| Pooled all-lang (188 items) | +0.0049 [−0.0059, +0.0147] | 24 / 16 |

Per-language Δ (valid, own bootstrap): cs +0.0108, en +0.0260, it +0.0015,
sw +0.0141, xh −0.0003 — the en interval excludes 0 on the own bootstrap
([+0.0038, +0.0525] at 12 units) but straddles it on the STIT t-interval
([−0.0028, +0.0547]); all other languages straddle 0 on both.

Reading (MEASURED):
- **PV macro: FAIL under the §37 analog bound** (CI-upper ≤ +0.020): upper
  +0.0237 exceeds the bound by 0.0037 (point +0.0104 itself is inside +0.015;
  the failure is the CI-upper clause). PV PER retention is **not** intact at
  s11 on this form — unlike s23 (−0.0024, CI-upper +0.0088, PASS).
- **Caps: valid-only 12 vs parent 5** (cs 2, en 5, it 1, sw 2, xh 2 vs parent
  en 4, it 1) — **FAIL-analog by nine items** against ≤3, and +7 over the
  parent (sentence-wise 6 worse / 1 better, p = 0.125). All-lang 24 vs 16
  (yo 10 vs 9). The parent's own valid caps at s11 are 5 (tasking value
  verified), already above the ≤3 analog; step-3 roughly doubles that.

## A5. Cumulative verdict (step 3, s11) + seed replication vs SEQSTEP3-S23

**Does step-3 retain DE+ES while acquiring PT at s11? On the preregistered
§49 readout quantities: YES for DE PER retention and PT acquisition, only
marginally for ES PER retention, and NO for PV retention — so the cumulative
claim does not seed-replicate as a whole.**

| §49 quantity | s11 result | s23 chain (reference) | analog bound | verdict (s11) |
|---|---|---|---|---|
| DE retention ΔPER vs step-2 | +0.0005 [−0.0073, +0.0086] | −0.0023 [−0.0081, +0.0034] | point ≤+0.015, CI-up ≤+0.020 | **PASS — replicates** |
| ES retention ΔPER vs step-2 | +0.0079 [−0.0011, +0.0175] | +0.0015 [−0.0073, +0.0094] | same analog | **PASS, thin margin — replicates weakened** |
| PT acquisition | 0.2405 mean-utt; vs floor within 0.05 ✓; vs FS0 −0.1235 CI<0 ✓ | 0.2416; vs FS0 −0.1224 | §39 gate form | **PASS — replicates near-exactly** |
| PV macro Δ vs step-2 | +0.0104, CI-up +0.0237 | −0.0024, CI-up +0.0088 | CI-up ≤+0.020 | **FAIL-analog — does not replicate** |
| PV caps valid-only | 12 (parent 5) | 5 (parent 3) | ≤3 | **FAIL by 9 — does not replicate** |
| DE caps | 8/100 (parent 2) | 5/100 (parent 1) | — | **worse in both seeds; s11 6/0 sentences p=0.031** |
| Caps explosion? | DE 8/100, ES 0/100, PT 3/100, PV-valid 12/120 items | DE 5, ES 2, PT 3, PV-valid 5 | — | **No blow-up, but a real DE/PV cap regression at s11** |

Evidence class: MEASURED on the two chains/panels. Scope limits (binding):
(i) DE/ES retention CIs straddle or nearly touch zero — retention *within
the analog bounds* is shown, equivalence to the parent is not; (ii) the ç|x
cell was **not** run on step-3 DE generations in this readout, so DE
retention here is PER-level only (ç retention NOT verified); (iii) PT
promotion remains blocked by the uncalibrated nasal cell (§39) and by §49's
own "diagnostic" label; (iv) the s11 PV failure is a seed-level result: the
two chains differ in parent checkpoint and seed only (manifests byte-identical,
§A1), so "step-3 retains PV" is a one-seed (s23) statement, now contradicted
at s11 on the analog form — reported as NOT seed-replicated, not as a
mechanism claim about either seed.

---

# B. SEQREPLAYC-S11 — plain DE-inclusive replay, anchors OFF (dgx2)

## B0. Scoring state

All seven SEQREPLAYC entries PASS on dgx2: TRAIN 01:39:52Z, DE500 GEN/SCORE
01:43:08Z/01:45:55Z, E500(ES) GEN/SCORE 01:48:56Z/01:51:34Z, PV500 GEN/SCORE
01:55:25Z/01:57:40Z (2026-12-18 UTC, standalone queue read at readout time).
DE/ES/PV recognitions are queue-produced COMPLETE/PARTIAL files read here; no
manual scoring; no generation repeated. Cross-worker baselines (DEACQ-S11 DE/PV
and SEQDEREPLAY-S11 λ1 DE/ES/PV recognition + configs + telemetry) were copied
dgx→dgx2 into the scratch mirror, SHA-256-verified identical to the dgx
sources (§Appendix).

## B1. Config verify (from `SEQREPLAYC-S11/train/config.json`, this run)

| field | value | expected (tasking/§50) |
|---|---|---|
| `replay_languages` | `en,it,hi,xh,yo,sw,cs,de` | incl. `de` ✓ |
| `replay_rows` / `de` rows | **2583** / **484** (cs 340, en 327, hi 284, it 373, sw 360, xh 70, yo 345) | 2583 / 484 ✓ (identical pool to the λ1 corrected arm) |
| `anchor_vel_weight` (λ_vel) | **0.0** | 0 ✓ |
| `anchor_vel_null_prob` | 0.0 | — |
| `anchor_eos_weight` | **0.0** | 0 ✓ |
| `anchor_z_weight` | 0.0 | 0 ✓ |
| `donor_rows` / `donor_language` / share | **241** / `es` / 0.25 | ES R1 donor ✓ |
| `seed` / `steps` | 11 / 500 | ✓ |
| parent | `DEACQ-S11/train/checkpoint_000500.pt`, EMA, sha256 **`540bfcdbe9cbcad7e87508c15d3b1fe73e4ac8ac68abe55a8b4f23dabff50fb6`** | `540bfcdb…` ✓ (file hashed on both workers: identical) |
| replay manifest | `seqrep_replay/replay_mixed.jsonl` sha `ebbbd45f…` | ✓ (file hashed) |
| donor manifest | `es_dose/R1.jsonl` sha `849d1c47…` | ✓ (file hashed) |

All checks pass exactly: SEQREPLAYC is the exact SEQDEREPLAY-λ1 recipe with
the two anchor weights set to 0 (vel **and** eos — the bundle caveat of §B4)
and nothing else changed (same parent, donor, replay pool incl. de 484, seed,
steps). Telemetry corroborates the off state: the 20 recorded rows carry **no
anchor keys at all** (no anchor pass is logged), and late (step ≥50) median
`flow` is 0.3071 vs the λ1 arm's 0.3073 — the plain-replay arm trains the same
flow objective at the same late magnitude (`telemetry_rows.csv`).

## B2. DE retention: flow-replay alone vs the anchoring bundle

Primary CIs: deployed STIT paired tool (`experiments/nc1/paired_recognition.py`,
percentile bootstrap, 10000 reps); independent bootstrap in
`analyze_replayc.py` (20000 reps, seed 20261217) agrees to ≤0.0003 on every
contrast. Units = sentences; coverage 1.000 both sides throughout.

| contrast (candidate − baseline) | mean PER cand (pooled) | mean PER base (pooled) | paired Δ 95% CI (STIT) | units W/T/B | caps cand/base |
|---|---|---|---|---|---|
| **SEQREPLAYC vs DEACQ parent** | 0.0873 (0.0852) | 0.0835 (0.0790) | **+0.0038 [−0.0040, +0.0118]** | 45/15/40 | 4 / 3 |
| **SEQREPLAYC vs SEQDEREPLAY λ1** | 0.0873 (0.0852) | 0.0830 (0.0784) | **+0.0043 [−0.0031, +0.0124]** | 48/20/32 | 4 / 2 |
| (reference: λ1 vs parent, step-2 readout §1) | 0.0830 (0.0784) | 0.0835 (0.0790) | −0.0005 [−0.0047, +0.0036] | 46/9/45 | 2 / 3 |
| (reference: λ1-noDE-replay vs parent, step-2 readout §1) | 0.0979 | 0.0835 | +0.0144 [+0.0051, +0.0237] | 60/9/31 | 8 / 3 |

Reading (MEASURED):
- **Plain corrected replay alone retains DE at parent parity within noise.**
  SEQREPLAYC vs parent +0.0038 passes the §37-analog DE bound (point ≤ +0.015
  and CI-upper ≤ +0.020; margins 0.0112 / 0.0082) — the same bound the λ1
  corrected arm passes at −0.0005. DE caps 4 vs parent 3 (no cap signal in
  either direction; sentence-wise 3 worse / 2 better, p = 1.0).
- **The anchoring bundle (λ_vel 1.0 + λ_eos 0.01 on top of corrected replay)
  adds a small, non-significant DE improvement:** SEQREPLAYC − λ1 = +0.0043,
  CI straddling 0 ([−0.0031, +0.0124]), sign p 0.093; λ1 caps 2 vs 4.
  Equivalently the λ1 bundle buys −0.0043 [−0.0124, +0.0031] relative to
  plain replay. Against the two reference arms the point-estimate
  decomposition of the corrected-replay gain (λ1-noDE +0.0144 → λ1-corrected
  −0.0005, total −0.0149) is: flow-replay on DE rows alone recovers
  +0.0144 → +0.0038 (−0.0106, ~71% of the point gain), and the anchoring
  bundle contributes the remaining ~29% (−0.0043). That split is
  point-estimate arithmetic across three arms sharing parent/panel/seed —
  **not** a CI on the share: the SEQREPLAYC−λ1 CI above is the honest
  statement, and it includes both zero and a benefit as large as +0.0124.

## B3. ES acquisition and PV retention

ES500 (SEQREPLAYC): pooled PER **0.0948**, mean-utterance 0.0991, caps 0/100,
valid, COMPLETE. Against the §37 ES gate form (pooled ≤ 0.095): **PASS by
0.0002 pooled** (mean-utterance 0.0991 exceeds 0.095 — the gate is stated on
the pooled corpus rate in the step-2 readout, and is reported both ways here).
Paired vs λ1 ES (same 100 items, coverage 1.000): mean-utt Δ **+0.0054
[−0.0029, +0.0139]** (STIT; own bootstrap +0.0054 [−0.0028, +0.0142]), sign
p 0.598, caps 0 vs 0; λ1 ES pooled 0.0899 (rechecked). Plain replay acquires
ES essentially as well as the anchored arm; the nominal +0.005 cost of
switching the anchors off is not significant and no equivalence is claimed.

PV500 scored (188 items / 94 units; valid = cs, en, it, sw, xh; hi, rw, yo
invalid — identical set in all arms):

| scope | Δ vs parent (STIT) | Δ vs λ1 (STIT) | caps replayc / parent / λ1 |
|---|---|---|---|
| Macro (valid, unweighted) | **−0.0034**, CI-upper **+0.0107** (own stratified +0.0104) | −0.0059, CI-up +0.0053 (own +0.0053) | — |
| Pooled valid (120 items) | −0.0034 [−0.0194, +0.0107] | −0.0059 [−0.0181, +0.0053] | **4 / 1 / 5** |
| Pooled all-lang (188 items) | +0.0040 [−0.0081, +0.0158] | −0.0038 [−0.0127, +0.0049] | 14 / 8 / 16 |

Per-language Δ vs parent (valid): cs +0.0002, en −0.0116, it +0.0175,
sw +0.0099, xh −0.0331 — all CIs straddle 0 at 12 units (own bootstrap;
STIT t-intervals agree in sign).

Reading (MEASURED):
- **PV macro: PASS under the §37 analog bound vs parent** (CI-upper ≤ +0.020:
  +0.0107, margin 0.0093) and nominally better than λ1 (−0.0059, CI straddling
  0). PER-level PV retention does not need the anchors in this arm.
- **Caps: valid-only 4 vs parent 1** (en 2, it 1, sw 1) — **FAIL-analog by
  one item** against ≤3, but *fewer* than the λ1 arm's 5 (the same sole clause
  that fails the λ1 screen). All-lang 14 vs parent 8 / λ1 16 (yo 8/6/9).
  Sentence-wise vs parent 3 worse / 0 better (p = 0.25): item-count level,
  not an explosion, and not an anchoring benefit (λ1 is worse on caps here).

## B4. Attribution verdict (step-2 retention gain: flow-replay vs anchoring)

**Flow-replay on DE rows alone carries the step-2 DE-retention gain at s11;
the velocity+eos anchoring bundle adds at most a small, here-non-significant
further improvement.** Evidence: (i) SEQREPLAYC (DE replay, anchors off) sits
at +0.0038 [−0.0040, +0.0118] vs parent — inside the §37-analog bound with
comfortable margins — where the no-DE-replay anchored arm (λ1-noDE) was
+0.0144 [+0.0051, +0.0237]; (ii) the head-to-head SEQREPLAYC − λ1 = +0.0043
CI includes 0, so the residual anchoring contribution is MEASURED-small and
INCONCLUSIVE as a nonzero effect; (iii) ES and PV-macro need no anchoring
either (ES pooled 0.0948 ≤ 0.095 PASS; PV macro vs parent −0.0034 PASS-analog),
and PV caps are if anything fewer without anchors (4 vs λ1's 5, parent 1).

Binding caveats on this verdict:
1. **Bundle**: SEQREPLAYC turns off *both* λ_vel and λ_eos (and λ_z was
   already 0). "Anchors off" therefore bundles velocity distillation with the
   eos anchor 0.01; the +0.0043 residual cannot be assigned to velocity vs
   eos. The §37 DE/PER quantities are insensitive to that split here, but the
   caps/EOS pathway is exactly where an eos-anchor effect would hide, and
   caps move the other way (4 without vs 5 with) at n=120 items.
2. **Single seed/panel** (s11, DE500/PV500): the −0.0043 residual is within
   seed noise; the seed-lottery precedent (§37-family s23 confirm) forbids
   generalising the split beyond s11. Equivalence of plain replay to λ1 is
   NOT established (CIs straddle 0 on both sides) — the claim is "no
   measurable anchoring benefit needed for the gated PER quantities on this
   panel/seed", not "anchors are inert".
3. SEQREPLAYC still fails the PV-caps clause-analog (4 > 3 vs parent 1), so
   like the λ1 arm it is not a §37 pass as written; the attribution result
   does not promote any arm.

Evidence class: MEASURED paired contrasts on this panel/seed; the ~71/29
split is a descriptive point-estimate decomposition (no CI on the share).

---

# C. NOT verified / limits (both readouts)

- **No listening** in either readout; all quantities are recogniser-mediated
  (PER/caps). The ç|x cell was **not** run on SEQSTEP3-S11 DE generations or
  on SEQREPLAYC DE generations in this readout — DE retention here is
  PER-level only (ç retention NOT verified for either new arm).
- A: single s11 chain (second seed of the lineage); DE/ES CIs may straddle
  zero (retention within analog bounds, not equivalence). PT floor
  0.223–0.229 taken from §39's statement; its underlying real-speech receipt
  was not re-derived here (PTACQ11's measured pooled on dgx2 is
  corroboration, not the floor itself). §39's nasal-cell promotion block and
  §49's diagnostic label are unchanged by this readout.
- B: single s11 arm; the attribution residual (+0.0043) is inside its CI
  including zero — INCONCLUSIVE as a nonzero anchoring effect, and the
  vel/eos bundle cannot be separated (§B4). PV per-language CIs at 12 units;
  invalid languages (hi/rw/yo) excluded from macro and historical caps.
- Recognition files taken as produced by PASS queue entries; scored-EMA
  checkpoint hashes beyond config parentage + the hashed parent checkpoints
  (§A1/§B1) not re-verified; §37-family analog bounds are the preregistered
  form for the step-2 family, applied to step-3/attribution by analogy.
- Worker scratch `/tmp/step3s11_20261218/` on dgx/dgx2 (only copied
  scripts/extracts and symlinks; no deployed tree touched) was removed after
  readout and verified absent; nothing outside the scratch dirs and this
  deliverable dir was written.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/step3s11_20261218/` (scripts + hash-verified copies;
no deployed tree touched). Script SHA-256 local≡worker: `analyze_step3s11.py
bca74f97…`, `analyze_replayc.py f4753b16…`. Cross-copy source→destination
SHA-256 (all identical): dgx2→dgx `PTACQ recog 3e1182ff…`, `PTFS0 recog
dfa59ad0…`, configs `223a2e0a…`/`4e89c1c3…`; dgx→dgx2 `DEACQ DE recog
139f76f9…`, `DEACQ PV recog 7abe6287…`, `λ1 DE recog bc4ead7b…`, `λ1 ES recog
9e6bf94e…`, `λ1 PV recog f05270ac…`, configs `f286a2cd…`/`e9bad049…`,
telemetry `a906934f…`/`541c8357…`. Parent checkpoints hashed in place:
SEQSTEP3-S11 parent `21cdf992…` (dgx), SEQREPLAYC parent `540bfcdb…`
(identical on dgx and dgx2); manifests hashed in place (§A1/§B1). The only
wait was the single ≤600 s label-only file-presence watcher for the
SEQSTEP3-S11 PV recognition (25 s cadence); no manual scoring.

```
# dgx2 (B): own paired readout + STIT cross-check
$C analyze_replayc.py /tmp/step3s11_20261218/nc1 /tmp/step3s11_20261218/out
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $C ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/step3s11_20261218/paired_stit_replayc.json \
  replaycDE_vs_parent=... replaycDE_vs_l1=... replaycES_vs_l1=... \
  replaycPV_vs_parent=... replaycPV_vs_l1=...

# dgx (A): own paired readout + STIT cross-checks (PV scored 02:03:05Z; the
# single wait-check FOUND the recognition at 02:03:08Z, before this run)
$C analyze_step3s11.py /tmp/step3s11_20261218/nc1 /tmp/step3s11_20261218/out
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $C ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/step3s11_20261218/paired_stit_step3s11.json \
  step3s11DE_vs_step2parent=... step3s11ES_vs_step2parent=... \
  step3s11PT_vs_ptacq11=... step3s11PT_vs_ptfs0=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $C ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/step3s11_20261218/paired_stit_pv_step3s11.json step3s11PV_vs_step2parent=...
```

No cross-worker JSON copy was needed beyond the hash-verified recognition
copies above: every recognition file was read by analysis running on the
worker holding it (native in place via symlink, or the verified copy).
