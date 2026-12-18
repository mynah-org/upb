# SEQSTEP3L2-S11 — step-3 λ_vel=2.0 caps screen (§51), paired readout — CPU only (2026-12-18)

Paired CPU-only readout of **SEQSTEP3L2-S11** (dgx; exact SEQSTEP3-S11 recipe
with `λ_vel=2.0`), mirroring `reviews/20261218_step3s11/REPORT.md` §A (the
λ1 s11 chain) and `reviews/20261218_step3readout/REPORT.md` §A (the s23
chain). No GPU job queued; no queue entry created or modified; no manual
scoring. All analysis Python ran on dgx via `~/fable-upb-staging/cpu.sh`
after `cd ~/upb && . standalone/env.sh`. Worker writes were scratch only
(`/tmp/step3l2_20261218/` on dgx): native arms were read in place through
symlinks in a scratch mirror, the PT reference recognitions/configs were
copied from dgx2 as real files and SHA-256-verified identical to source
(§Appendix). The scratch dir was removed after the readout and verified
absent. Deliverables in this dir: this report, `analyze_step3l2.py`,
`summary.json`, `unpaired.csv`, `paired_de.csv`, `paired_es.csv`,
`paired_pt.csv`, `paired_pv.csv`, `telemetry_rows.csv`, `paired_stit.json`,
`paired_stit_pv.json`.

Naming (verified, not assumed): the tasking spelling “step-2 parent
SEQQDEREPLAY-S11” is the worker dir **SEQDEREPLAY-S11** (single Q) — the
SEQSTEP3L2-S11 train config parent path names
`SEQDEREPLAY-S11/train/checkpoint_000500.pt` (§1).

**Status: PROVISIONAL.** Single-seed (s11) diagnostic under the §51
preregistration (`docs/SUPERVISED_TRACK.md` §51): the λ=2 caps screen on
the s11 lineage that failed the PV caps/macro analogs at λ=1. The
§37-family bounds below are the analog forms used in the s23/s11 step-3
readouts (§51 lists them explicitly for this arm).

**Headline (MEASURED):** λ=2 at step 3 fixes the PV *macro PER* clause
(CI-upper +0.0164 vs the λ1 chain’s +0.0237 FAIL) and improves ES PER
retention, but it does **not** cure the PV caps: valid-only caps are
**11 vs parent 5** and vs λ1-step3 **12** — essentially unchanged, and
8 items over the §51 ≤3 bound. The step-2 λ=2 caps cure (5→0 at step 2,
s11) does not replicate at step 3. **§51 joint verdict: FAIL (§5).**

---

## 0. Scoring state

All nine SEQSTEP3L2-S11 entries PASS on dgx (standalone queue, read at
readout time; 2026-12-18 UTC):

| entry | started | finished (PASS) |
|---|---|---|
| TRAIN | 02:22:21Z | 02:34:20Z |
| DE500-GEN / SCORE | 02:34:21Z / 02:37:39Z | 02:37:37Z / 02:40:23Z |
| ES500-GEN / SCORE | 02:40:24Z / 02:43:29Z | 02:43:28Z / 02:46:07Z |
| PT500-GEN / SCORE | 02:46:08Z / 02:49:36Z | 02:49:35Z / 02:52:38Z |
| PV500-GEN / SCORE | 02:52:39Z / 02:56:53Z | 02:56:51Z / **02:59:23Z** |

The PV `recognition.json` (SEQSTEP3L2-S11PV500-EMA_preserve) was present at
the first check of this readout (03:16Z) — i.e. the queue’s own PASS at
02:59:23Z produced it, as tasking anticipated. **No wait-check was needed
and none was used**; no manual scoring; no generation repeated. Unpaired
tasking quantities from the artifacts (`unpaired.csv`): DE pooled PER
0.0821 caps 8, ES 0.0879 caps 3, PT 0.2449 caps 3.

## 1. Config verify — λ_vel is the only change vs SEQSTEP3-S11

Full-config diff (`summary.json: config_diff_L2_vs_L1_excl_out`, every
top-level and nested field compared between
`SEQSTEP3L2-S11/train/config.json` and `SEQSTEP3-S11/train/config.json`,
excluding `out`, the arm directory name): **exactly two differing leaves,
both the same field** — `anchor_vel_weight` 2.0 vs 1.0, and
`options.anchor_vel_weight` 2.0 vs 1.0. Nothing else differs.

| field (SEQSTEP3L2-S11 config) | value | expected | check |
|---|---|---|---|
| `anchor_vel_weight` (λ_vel) | **2.0** (null prob 0.0) | 2.0 ✓ | sole diff vs λ1 |
| `anchor_eos_weight` / `anchor_z_weight` | 0.01 / 0.0 | ✓ | identical to λ1 |
| `replay_languages` | `en,it,hi,xh,yo,sw,cs,de,es` | incl. `de,es` ✓ | identical |
| `replay_rows` / by language | **2824** (cs 340, de 484, en 327, es 241, hi 284, it 373, sw 360, xh 70, yo 345) | 2824 ✓ | identical |
| `donor_rows` / `donor_language` / `donor_share` | **194** / `pt` / 0.25 | 194 ✓ | identical |
| `seed` / `steps` | 11 / 500 | ✓ | identical |
| parent | `SEQDEREPLAY-S11/train/checkpoint_000500.pt`, EMA, sha256 **`21cdf992167014d964676f3e9ed7b5df0c098731cbe2b76beb8818fe50da15aa`** | same step-2 parent as λ1 ✓ | file hashed in place on dgx: identical |
| replay manifest | `staging-step3/replay_dees.jsonl` sha **`b415a6e4…`** | same as λ1/s23 ✓ | file hashed in place: identical (also the config’s `manifests_sha256`) |
| donor manifest | `pt_dose/R1.jsonl` sha **`e86516cf…`** | ✓ | file hashed in place: identical (also config’s `manifests_sha256`) |

All checks pass exactly: this is a clean single-variable λ contrast
against SEQSTEP3-S11 (same parent checkpoint, manifests, seed, steps and
every other config leaf; §Appendix for the entry-command diff).

Telemetry (context, MEASURED; §6): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.01171 (λ2 step-3) vs 0.00804 (λ1 step-3).

## 2. DE / ES paired retention — vs step-2 parent and vs λ1 step-3

Primary CIs: deployed STIT paired tool (percentile bootstrap, 10000 reps,
`paired_stit.json`); independent bootstrap in `analyze_step3l2.py`
(20000 reps, seed 20261217) agrees to ≤0.0004 on every FULL-panel contrast
below. Units = sentences; coverage 1.000 both sides throughout.

| panel / contrast (candidate − baseline) | L2 mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (STIT) | units W/T/B | caps L2/base |
|---|---|---|---|---|---|
| DE vs step-2 parent | 0.0851 (0.0821) | 0.0830 (0.0784) | **+0.0021 [−0.0045, +0.0085]** | 41/23/36 | **8 / 2** |
| DE vs λ1 step-3 | 0.0851 (0.0821) | 0.0835 (0.0811) | +0.0016 [−0.0053, +0.0081] | 47/18/35 | 8 / 8 |
| ES vs step-2 parent | 0.0906 (0.0879) | 0.0937 (0.0899) | **−0.0031 [−0.0096, +0.0035]** | 34/23/43 | 3 / 0 |
| ES vs λ1 step-3 | 0.0906 (0.0879) | 0.1016 (0.0986) | **−0.0111 [−0.0201, −0.0029]** | 36/15/49 | 3 / 0 |

Reading (MEASURED):

- **DE retention vs step-2 parent: PASS under the §37-family analog bound**
  (point ≤ +0.015 and CI-upper ≤ +0.020): point +0.0021, CI-upper +0.0085 —
  at parent parity within noise, like both λ1 chains (s11 +0.0005, s23
  −0.0023). **The λ contrast on DE PER is null**: λ2 − λ1 = +0.0016, CI
  straddling 0, sign p 0.224. Equivalence is not claimed either way.
- **DE caps remain the debit, unchanged by λ**: 8 vs parent 2 (6
  candidate-only / 0 baseline-only cap sentences, sign p = 0.0312), and
  8 vs λ1-step3’s 8 (3 worse / 3 better sentences, p = 1.0). The DE cap
  regression seen at λ1 s11 (8 vs 2) replicates at λ2 exactly in count.
- **ES retention vs step-2 parent: PASS under the same analog bound, now
  with a comfortable margin** (point −0.0031, CI-upper +0.0035): λ1 s11
  was +0.0079 with CI-upper +0.0175 (thin). **The λ contrast on ES PER is
  the one measurable λ effect in this readout**: λ2 − λ1 = −0.0111, CI
  entirely below 0 on the bootstrap ([−0.0201, −0.0029] STIT; own
  [−0.0205, −0.0030]), although the sign test is not significant
  (p 0.193; 36 worse / 49 better of 100 units). Reported as a measured
  paired contrast on this panel/seed, not a mechanism claim.
- **ES caps are a small new debit at λ2**: 3 vs parent 0 and vs λ1 0
  (3 candidate-only sentences, p = 0.25) — item-count level, against the
  PER improvement above.

## 3. PT acquisition — vs λ1 step-3 and §39 floor form

Step-3 λ2 PT500: pooled PER **0.2449**, mean-utterance **0.2456**, caps
3/100, valid language, COMPLETE.

References: real-speech floor **0.223–0.229** (`docs/SUPERVISED_TRACK.md`
§39, as in the s23/s11 readouts; underlying receipt not re-derived here —
NOT verified beyond the §39 statement); **PTACQ-S11 direct acquisition**
(dgx2 recognition copied hash-verified): pooled 0.2255, mean-utt 0.2268,
caps 1/100; **PTFS0-S11 control** (donor share 0, copied likewise):
pooled 0.3654, mean-utt 0.3640, caps 3/100.

| contrast (paired, 100/100 units, coverage 1.000) | Δ mean PER 95% CI (STIT) | caps L2/ref |
|---|---|---|
| λ2 PT vs λ1 step-3 PT | +0.0051 [−0.0105, +0.0200] | 3 / 3 |
| λ2 PT vs PTACQ11 direct reference | +0.0187 [+0.0034, +0.0334] | 3 / 1 |
| λ2 PT vs PTFS0 control | −0.1184 [−0.1386, −0.0986] | 3 / 3 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  0.2456 ≤ 0.223+0.05 = 0.273 (margin 0.0274 on the conservative lower
  floor end; λ1 s11 margin was 0.033). Paired vs FS0 CI entirely below 0
  (−0.1184) ✓.
- **The λ contrast on PT is null**: λ2 − λ1 = +0.0051, CI straddling 0
  ([−0.0105, +0.0200], sign p 1.0, caps 3 vs 3). PT acquisition replicates
  across λ at this dose (λ1 s11 mean-utt 0.2405, λ2 0.2456, s23 0.2416).
- The cost vs the dedicated PTACQ11 arm (+0.0187, CI entirely above 0)
  persists at λ2, marginally larger than at λ1 (+0.0136); it bundles
  parent lineage and the joint recipe and is not attributed (§2’s PT
  references share seed 11). §39’s promotion caveats stand unchanged (the
  PT nasal cell remains the blocker; PER alone never promotes — §5).

## 4. PV panel — vs step-2 parent (gate) and vs λ1 step-3 (λ contrast)

PV500 scored (188 items / 94 units; valid = cs, en, it, sw, xh; hi, rw, yo
invalid — identical set in all arms). Valid languages carry equal units
(12 each), so the macro (unweighted) point equals the pooled-valid point;
both CIs are reported (STIT pooled-calibrated bootstrap and the own
stratified bootstrap), as in the prior readouts.

| scope | Δ vs step-2 parent (STIT) | Δ vs λ1 step-3 (STIT) | caps L2 / parent / λ1 |
|---|---|---|---|
| Macro (valid, unweighted) | **+0.0050**, CI-upper **+0.0164** (own stratified +0.0160) | −0.0054, CI-up +0.0067 (own +0.0057) | — |
| Pooled valid (120 items) | +0.0050 [−0.0064, +0.0164] | −0.0054 [−0.0169, +0.0067] | **11 / 5 / 12** |
| Pooled all-lang (188 items) | +0.0018 [−0.0072, +0.0106] | −0.0031 [−0.0123, +0.0059] | 26 / 16 / 24 |

Per-language Δ vs parent (valid; own bootstrap CIs all straddle 0 at
12 units): cs +0.0003, en +0.0129, it +0.0042, sw −0.0145, xh +0.0220.
Per-language Δ vs λ1 (valid): cs −0.0105, en −0.0131, it +0.0028,
sw −0.0285 (own CI [−0.0512, −0.0061] excludes 0 at 12 units; STIT t
[−0.0548, −0.0022] likewise), xh +0.0223 — all others straddle 0.

Caps by language (L2 / λ1 / step-2 parent):

| lang | L2 | λ1 | parent | | lang | L2 | λ1 | parent |
|---|---|---|---|---|---|---|---|---|
| cs ✓ | 1 | 2 | 0 | | hi ✗ | 1 | 0 | 1 |
| en ✓ | 5 | 5 | 4 | | rw ✗ | 3 | 2 | 1 |
| it ✓ | 1 | 1 | 1 | | yo ✗ | 11 | 10 | 9 |
| sw ✓ | 2 | 2 | 0 | | **valid total** | **11** | **12** | **5** |
| xh ✓ | 2 | 2 | 0 | | **all-lang total** | **26** | **24** | **16** |

Reading (MEASURED):

- **PV macro PER vs parent: PASS under the §51 clause** (CI-upper
  ≤ +0.020): +0.0164 STIT / +0.0160 own stratified, margin ≈0.004. This
  repairs the λ1 s11 failure (+0.0237) on the PER clause — but the λ
  contrast itself (−0.0054 vs λ1, CI straddling 0, sign p 0.119) is not a
  measurable PER improvement; the clause flip is a point+CI shift across
  two single-seed arms, reported as such.
- **PV caps: FAIL by eight items.** Valid-only 11 vs parent 5 (sentence-
  wise 6 worse / 0 better, p = 0.0312) and vs the §51 bound ≤3; vs
  λ1-step3 12 it is **−1 item** (sentence-wise 3 worse / 4 better,
  p = 1.0) — no caps cure. All-lang caps are worse than λ1 (26 vs 24;
  yo 11 vs 10, rw 3 vs 2, hi 1 vs 0 offsetting cs 1 vs 2). The en block
  (5 caps) is identical in both λ arms and was already 4 in the parent;
  sw/xh carry 2 caps each in both λ arms, where the parent carried 0.
- So at step 3 the λ=2 caps screen **does not replicate** the step-2
  result it was premised on (λ2 cured PV caps 5→0 at step 2 s11, §51):
  here λ2 moves valid caps 12→11 against λ1 on the same parent/seed.

## 5. §51 gate verdicts (itemized) + joint statement

Gates as written in §51 (`docs/SUPERVISED_TRACK.md` lines 2293–2295) and
the tasking: “PV caps valid-only ≤3 and macro CI-upper ≤+0.020, DE/ES
retention analogs, PT §39-form”, with the ç EXP cell required “for any λ2
candidate before promotion use”.

| §51 clause | bound | λ2 s11 result | verdict |
|---|---|---|---|
| PV caps valid-only | ≤3 | **11** (parent 5, λ1 12) | **FAIL by 8** |
| PV macro Δ vs step-2, CI-upper | ≤ +0.020 | +0.0164 STIT (+0.0160 own stratified); point +0.0050 | **PASS** (margin ≈0.004) |
| DE retention Δ vs step-2 (analog form) | point ≤+0.015, CI-up ≤+0.020 | +0.0021 / +0.0085 | **PASS** (DE caps 8 vs 2 remain a debit, not a §51 numeric clause) |
| ES retention Δ vs step-2 (analog form) | same | −0.0031 / +0.0035 | **PASS** |
| PT acquisition (§39 form) | within 0.05 of floor 0.223–0.229; vs FS0 CI<0 | 0.2456 (margin 0.0274 to 0.273); −0.1184 CI<0 | **PASS** |
| ç|x cell on EXP panel (pre-promotion; §51) | EXP absolute + paired forms per cxreview §6 | **not run in this readout** | **NOT VERIFIED** |
| PT nasal cell (§39 promotion block) | calibrated cell required | **not run here; INCONCLUSIVE per §39** | **NOT VERIFIED / blocking** |

**Joint statement.** Does λ2 at step 3 produce a §37-analog-clean s11
lineage checkpoint, modulo the ç EXP and PT-nasal legs (neither run
here)? **No.** Even granting those two legs sight-unseen, the §51 joint
gate fails on its first clause: PV valid-only caps are 11 against the
≤3 bound (and +6 over its own step-2 parent). The other four measured
clauses pass (PV macro PER, DE PER, ES PER, PT §39-form — the first of
these being the clause λ1 failed), so the failure is caps-specific, not
a PER failure; and the DE caps debit (8 vs parent 2, identical to λ1)
stands alongside it. The λ2-at-step-3 arm is therefore **not** a
§37-analog-clean checkpoint and not promotable on this evidence; the
ç-EXP and PT-nasal legs remain additionally required before any
promotion use of any λ2 candidate (§51), independently of this FAIL.

Evidence classes: all Δ/caps above MEASURED on this single s11
parent/panel/seed (the λ contrast is single-variable in config, §1);
the ES-PER λ improvement is a measured paired contrast whose bootstrap
CI excludes 0 while its sign test does not — reported with both.
Equivalence claims: none (every null λ contrast above straddles 0).

## 6. Telemetry — velocity-anchor dose vs λ1 step-3 (context)

Late (step ≥50) medians over the 10 late logged rows of each 20-row
telemetry file (`telemetry_rows.csv`; context only, not a gate):

| arm | `anchor_vel` | `anchor_vel_ratio` | `anchor_vel_weighted_ratio` | `flow` |
|---|---|---|---|---|
| SEQSTEP3L2 (λ=2) | 0.001668 | 0.005853 | **0.011707** | 0.2922 |
| SEQSTEP3-L1 (λ=1) | 0.002329 | 0.008036 | 0.008036 | 0.2918 |
| SEQDEREPLAY-S11 step-2 (λ=1) | 0.002298 | 0.007806 | 0.007806 | 0.3073 |

Reading (MEASURED, descriptive): doubling λ did not double the realised
weighted dose — the raw anchor loss fell (median `anchor_vel` ratio
λ2/λ1 ≈ 0.72) so the weighted ratio is ≈1.46× the λ1 step-3 median, at an
essentially identical late `flow` (0.2922 vs 0.2918). Consistent with the
stronger pull holding the child closer to the parent on replay rows; no
mechanism claim is made from 10 late rows.

## 7. NOT verified / limits

- **No listening** in this readout; all quantities are recogniser-mediated
  (PER/caps). The ç|x cell was **not** run on SEQSTEP3L2-S11 DE
  generations (neither EXP-panel nor eval100 form) — DE retention here is
  PER-level only (ç retention NOT verified). The PT nasal cell was not run
  (§39 block stands). Both legs are required before promotion use (§51)
  and are independent of the caps FAIL above.
- Single s11 chain and single panels/seeds: the λ contrasts are
  config-single-variable (§1) on one parent/seed; DE/PT/PV null contrasts
  straddle 0 (no equivalence shown), and the ES λ contrast, while
  CI-excluding-0 on the bootstrap, is one arm pair on one panel.
  PV per-language CIs rest on 12 units; invalid languages (hi/rw/yo) are
  excluded from macro/valid caps and reported separately in §4.
- PT floor 0.223–0.229 taken from §39’s statement; its underlying
  real-speech receipt was not re-derived here (PTACQ11’s measured pooled
  0.2255 on dgx2 is corroboration, not the floor itself).
- Recognition files taken as produced by PASS queue entries (§0); the
  candidate checkpoint’s own SHA-256 was not re-hashed (parent checkpoint
  and both manifests were hashed in place, §1); generation provenance
  beyond the queue PASS + config parentage was not re-audited.
- §37-family analog bounds are the preregistered §51 form for this arm,
  applied as written; no bound was adjusted after seeing results.
- Worker scratch `/tmp/step3l2_20261218/` on dgx (copied script/extracts
  and symlinks; no deployed tree touched) was removed after readout and
  verified absent; nothing outside the scratch dir and this deliverable
  dir was written. No commit made (subagent readout).

---

# Appendix — commands executed (dgx via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx `/tmp/step3l2_20261218/` (script + hash-verified copies +
symlinks to the deployed `~/upb-runtime/exp/nc1` arms; no deployed tree
touched). Script SHA-256 local≡worker: `analyze_step3l2.py 2ecd60f9…`.
Config-diff evidence for the single-variable claim: the deployed entry
files `reviews/20261215_research/SEQSTEP3S11_ENTRIES_20261218.json` vs
`SEQSTEP3L2_ENTRIES_20261218.json` differ only in arm names/paths and
`--anchor-vel-weight 1.0` → `2.0` (TRAIN command), and the runtime configs
diff to exactly that field (§1). Cross-copy source→destination SHA-256
(all identical): dgx2→dgx `PTACQ recog 3e1182ff…`, `PTFS0 recog
dfa59ad0…`, configs `223a2e0a…`/`4e89c1c3…`. Hashed in place on dgx:
step-2 parent checkpoint `21cdf992…`, replay manifest `b415a6e4…`, donor
manifest `e86516cf…`. No wait was used: PV recognition present at first
check (§0).

```
# dgx: own paired readout (incl. config diff + telemetry)
$C /tmp/step3l2_20261218/analyze_step3l2.py /tmp/step3l2_20261218/nc1 /tmp/step3l2_20261218/out
# dgx: STIT cross-checks
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $C ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/step3l2_20261218/paired_stit.json \
  l2DE_vs_step2parent=... l2DE_vs_l1=... l2ES_vs_step2parent=... l2ES_vs_l1=... \
  l2PT_vs_l1=... l2PT_vs_ptacq11=... l2PT_vs_ptfs0=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src $C ~/upb/experiments/nc1/paired_recognition.py \
  /tmp/step3l2_20261218/paired_stit_pv.json l2PV_vs_step2parent=... l2PV_vs_l1=...
```

Every recognition file was read by analysis running on dgx (native arms in
place via symlink, PT references as the verified copies above); no
generation was repeated and no score was produced manually.
