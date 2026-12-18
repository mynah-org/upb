# Trim / Prop25 / EXP23 paired readouts — CPU only (2026-12-18)

Three paired readouts in one CPU-only pass. No GPU job queued; no queue entry
created or modified; no manual scoring (every recognition file was produced by
a PASS queue entry and read here; EXP23R-SCORE finished during a single
≤600 s wait-check, below). All analysis Python ran on the workers via
`~/fable-upb-staging/cpu.sh` after `cd ~/upb && . standalone/env.sh`
(the `$STAGE` alias is unset there; `~/fable-upb-staging` is the deployed
staging root). Worker writes were scratch only (`/tmp/trimprop20261218/` on
dgx and dgx2). Scripts copied to scratch were SHA-256-verified identical to
the local copies (§Appendix). Cross-worker baseline copies (dgx→dgx2 for B)
were hash-verified identical at source, locally, and on dgx2 (§B0).
Deliverables in this dir: this report; scripts `analyze_trimprop.py`,
`caps_typea.py`, `exp23_sanity.py`, `spec_*.json`; per-arm outputs under
`A/`, `B/`, `EXP23/` (`summary.json`, `unpaired.csv`, `paired_de.csv`,
`paired_es.csv`, `paired_pv.csv`, telemetry, STIT cross-checks, caps CSVs,
apply JSONs, gen summaries).

**Status: PROVISIONAL.** All three are single-seed (s11 / s23) screens on
their preregistered panels (§52/§53; §49 EXP form). §37-family bounds are the
preregistered gate form for this family. λ1 baseline identity (measured here,
§A0): the λ_vel=1.0 arm's directory is `SEQDEREPLAY-S11` on dgx
(`SEQQDEREPLAY2-S11` on dgx is the λ=2.0 arm — a different recipe; all
"vs λ1" contrasts below use `SEQDEREPLAY-S11`).

---

# A. SEQTRIM-S11 — trimmed manifests, λ1 recipe (dgx, §52)

Arm: exact SEQQDEREPLAY λ=1 recipe (parent DEACQ-S11@500 EMA, ES donor
share 0.25, 500 steps, seed 11) with §44-trimmed donor+replay manifests.
Single variable vs λ1 = target-end trimming.

## A0. Scoring state + cross-copy hashes

DE/ES/PV recognition present with `recognition.complete` markers for TRIM,
λ1 and parent (statuses: DE/ES COMPLETE, PV PARTIAL — hi/rw/yo invalid, as
in every readout of this family). Queue-entry PASS states themselves were
taken from the coordinator's tasking and NOT re-read from the queue files
(NOT-verified, §C).

## A1. Config verify (from `SEQTRIM-S11/train/config.json`, this run)

| field | TRIM | λ1 (`SEQDEREPLAY-S11/train/config.json`) | expected (§52) |
|---|---|---|---|
| parent | DEACQ-S11@500 EMA sha `540bfcdb…` | identical | identical ✓ |
| `anchor_vel_weight` (λ) | **1.0** | 1.0 | 1.0 ✓ |
| `anchor_vel_null_prob` / `anchor_eos_weight` / `anchor_z_weight` | 0.0 / 0.01 / 0.0 | identical | ✓ |
| `donor_share` / `seed` / `steps` | 0.25 / 11 / 500 | identical | ✓ |
| `replay_rows` (trainer-effective) | **2583** | 2583 | 2583 ✓ |
| `replay_rows_by_language` | cs 340, **de 484**, en 327, hi 284, it 373, sw 360, xh 70, yo 345 | identical | de present ✓ |
| `donor_rows` / `donor_language` | 241 / es | 241 / es | ✓ |
| replay manifest | `staging-trim2/replay_trim.jsonl` sha **`0ea6b94f…`** (2824 lines) | `exp/s1/seqrep_replay/replay_mixed.jsonl` sha `ebbbd45f…` | `0ea6b94f` ✓ |
| donor manifest | `staging-trim2/es_dose/R1.jsonl` sha **`c047bd4d…`** (241 lines) | `exp/s1/es_dose/R1.jsonl` sha `849d1c47…` | `c047bd4d` ✓ |

Coordinator's exposure_contract PASS is corroborated: de replay rows present
(484) in both arms. The only config differences are the two manifest paths
(and donor_seconds 3428.9 trimmed vs 3520.8 untrimmed — the trimming itself).
Telemetry (context, MEASURED): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.00781 (TRIM) vs 0.00781 (λ1) — same aggregate
anchor dose, as designed (`A/telemetry_rows.csv`).

## A2. DE retention: vs parent AND vs λ1 (trimming single-variable contrast)

| panel | TRIM pooled / mean-utt PER | baseline pooled / mean-utt | paired Δ 95% CI (own boot, 20000) | STIT tool CI | caps TRIM/base |
|---|---|---|---|---|---|
| DE500 vs parent DEACQ-S11 | 0.0820 / 0.0857 | 0.0790 / 0.0835 | **+0.0022 [−0.0062, +0.0110]** | +0.0022 [−0.0063, +0.0111] | 5 / 3 |
| DE500 vs λ1 SEQQDEREPLAY | 0.0820 / 0.0857 | 0.0784 / 0.0830 | **+0.0027 [−0.0050, +0.0108]** | +0.0027 [−0.0052, +0.0109] | 5 / 2 |

Units 100, coverage 1.000 throughout; W/T/B vs parent 48/8/44.
Reading (MEASURED):
- **Vs parent: PASS under §37** (point ≤ +0.015 and CI-upper ≤ +0.020):
  point +0.0022, CI-upper +0.0110 (margins 0.0128 / 0.0090). DE retention
  intact on this panel/seed; CI straddles 0 (parity-within-noise, not proven
  equivalence).
- **Vs λ1 (the trimming contrast): no measurable trimming cost on DE PER.**
  Δ +0.0027 with CI [−0.0050, +0.0108] straddling 0; units 46 worse / 45
  better. Trimming neither helps nor hurts DE PER detectably at n=100.
- DE caps 5/100 vs parent 3, λ1 2 — item-count level (same 5 filenames are
  Type-A silent caps, §A5; the familiar `de__5424_10388_*` set).

## A3. ES acquisition (vs λ1)

| arm | ES pooled PER | ES mean-utt PER | caps |
|---|---|---|---|
| TRIM | **0.0940** | 0.0974 | 0/100 |
| λ1 | 0.0899 | 0.0937 | 0/100 |

Paired TRIM−λ1: **+0.0038 [−0.0029, +0.0109]** (STIT agrees), 48/16/36,
coverage 1.000, caps 0 vs 0.
Reading (MEASURED): §37's ES leg is "ES PER ≤ 0.095". On the pooled-PER form
used for every prior ES reading in this family (verified here: SEQDIST-S11's
quoted 0.0883 is its pooled `per`, mean-utt 0.0910), TRIM **passes by
0.0010** — a 1-token-scale margin. On the mean-utterance form it reads
0.0974, i.e. **fails by 0.0024**. The leg is therefore metric-sensitive at
the margin and is reported as such (see verdict table); the paired ΔCI
straddles 0, so trimming does not measurably degrade ES either.

## A4. PV panel vs parent (macro + caps)

| scope | paired Δ vs parent (own stratified boot) | caps TRIM / parent / λ1 |
|---|---|---|
| Macro (valid langs cs,en,it,sw,xh) | **+0.0036**, CI-upper **+0.0146** | — |
| Pooled valid (120 items) | +0.0036 [−0.0076, +0.0150] | **0 / 1 / 5** |
| Pooled all-lang (188 items) | −0.0002 [−0.0099, +0.0095] (STIT) | 5 / 8 / 16 |

Per-language Δ vs parent (valid): cs −0.0032, en −0.0044, it +0.0052,
sw +0.0236, xh −0.0030 — CIs straddle 0 at 12 units (sw nominal only).
Vs λ1: macro +0.0012, CI-upper +0.0111; pooled-valid caps 0 vs 5 (all five
λ1 valid caps resolved; STIT sign p 0.0625 at sentence level).
Reading (MEASURED):
- **PV macro: PASS** (CI-upper +0.0146 ≤ +0.020, margin 0.0054).
- **Caps: valid-only 0 — passes the §37 ≤3 gate and beats the λ1 number
  (5) outright.** All-lang caps 5 (all yo, invalid language) vs parent 8,
  λ1 16. This is the first s11 screen in the family with zero valid PV caps
  alongside intact PER.

## A5. ç recall on DE500 wavs (existing wavs, cxreview chain) + Type-A caps

Chain identical to triage Item 4 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` → `identity_calib.py apply --one-vs-rest`,
both calibrations; exporter coverage 296/296 tokens, 226 ç + 70 x read both
arms). Recall only is gated at n=226 ç (x FA at n=70 reported as counts, no
verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / selected | recall | x judged (counts only) |
|---|---|---|---|---|
| **TRIM** | real −3.8497 | **226/226** | **1.0000 PASS** | 2/70 |
| **TRIM** | codec −3.7168 | **226/226** | **1.0000 PASS** | 2/70 |
| λ1 (reference) | real / codec | 224/226 | 0.9912 | 2/70, 1/70 |

**ç recall PASS (≥0.95) under both rules, with the full 226/226** — the
acquired ich-Laut is retained at selected-token precision; trimming costs
nothing on the contrast either (λ1 reference 224/226 measured here).

Type-A check (`caps_typea.py`, triage v2 rule verbatim; continuous metrics
in `A/caps_dgx.csv`): TRIM DE caps **5/5 valid Type A** (all `A_silent`,
trails 7.8–10.6 s, HIGH evidence) — separable late-EOS, text complete.
TRIM PV caps are 5 yo items (invalid language): v2 A3/B2, quality LOW —
**INCONCLUSIVE** (recogniser uncalibrated), excluded from the claim, as in
triage. λ1 reference re-classified here: PV valid caps 5/5 v2-Type-A
(agrees with triage), DE 2/2 Type A. Trails across all 28 dgx capped items
min 6.98 s. Trimming did not change the cap *type* — remaining caps are
still silent-after-completion EOS-margin failures.

## A6. Verdict vs §37 (incl. caps clause)

| §37 quantity | result | bound | verdict |
|---|---|---|---|
| DE retention ΔPER vs parent | +0.0022 [−0.0062, +0.0110] | point ≤+0.015, CI-up ≤+0.020 | **PASS** |
| ç recall / x FA (QUOTABLE cell) | recall 226/226 both rules; x 2/70 counts only (EXP-scale cell not run on TRIM gens) | recall ≥0.95 | **PASS (recall leg)** |
| ES PER | pooled 0.0940 ≤0.095 (mean-utt 0.0974) | ≤0.095 | **PASS on pooled form (margin 0.0010); FAIL on mean-utt form — metric-sensitive** |
| PV macro Δ vs parent | +0.0036, CI-up +0.0146 | CI-up ≤+0.020 | **PASS** |
| PV caps valid-only | **0** (parent 1, λ1 5) | ≤3 | **PASS** |
| Trimming cost (vs λ1) | DE Δ +0.0027 CI∋0; ES Δ +0.0038 CI∋0; PV caps 0 vs 5 | — | **No measurable PER cost; caps improve 5→0** |

**Overall §37: PASS** on the family's established pooled-ES form, with the
ES margin (0.0010 pooled) and the mean-utt reading (0.0974) stated plainly
as the one soft leg. Evidence class: MEASURED on this single s11 chain.
Scope limits: (i) s11 only — §37's s23 confirmation remains owed before any
promotion use; (ii) equivalence to λ1/parent is NOT established anywhere
(CIs straddle 0; retention is *within bounds*); (iii) the ç|x absolute cell
here is the eval100 recall leg only (FA waits for an EXP-scale run on TRIM
generations, as in step3readout B); (iv) DE caps 5/100 are real item-level
Type-A costs inside clean PER numbers.

---

# B. SEQPROP25R-S11 — 25% proportional replay pool (dgx2, §53 Q1 screen 1)

Arm: exact SEQQDEREPLAY λ=1 recipe with a deterministic 25% proportional
stratified replay pool (selection by sha256(filename) within language),
matched 3000 draws. Endpoint (§53): paired DE Δ CI-upper ≤ +0.020,
ES ≤ 0.095, PV macro CI-upper ≤ +0.020, caps reported. Branch: PASS →
10% screen + coverage-selected 25%; FAIL → coverage-selected 25% next.

## B0. Scoring state + cross-worker copies

PROP DE/ES/PV recognition present (`recognition.complete`; COMPLETE/COMPLETE/
PARTIAL). dgx2 has no DEACQ-S11 or λ1-s11 generations, so the five baseline
recognition files + two config files were copied dgx→dgx2 (via the dev
machine) into scratch mirror `/tmp/trimprop20261218/nc1mirror/` at identical
relative paths; SHA-256 verified identical at dgx source, after local
transfer, and on dgx2 (L1 DE `bc4ead7b…`, ES `9e6bf94e…`, PV `f05270ac…`;
parent DE `139f76f9…`, PV `7abe6287…`; configs `e9bad049…`/`f286a2cd…`).
PROP paths in the mirror are symlinks to the deployed tree (read-only use).
B paired numbers are therefore bit-identical to running them on dgx.

## B1. Config verify (from `SEQPROP25R-S11/train/config.json`, this run)

| field | actual | expected (tasking §53) |
|---|---|---|
| pool file `staging-prop25/replay_prop25.jsonl` sha `49b52473…` | **647 lines**, per-lang cs85 de121 en82 hi71 it94 sw90 xh18 yo86, 647 unique filenames | exactly the expected 647 ✓ |
| `replay_rows` (trainer-effective) | **629** | 647 ✗ (−18) |
| `replay_rows_by_language` | cs85, **de111**, en82, hi71, **it86**, sw90, xh18, yo86 | de121/it94 ✗ (de −10, it −8; rest exact) |
| `dropped_prompt` | [0, 0, **18**, 0] | accounts for the −18 exactly |
| λ / eos / z / share / seed / steps | 1.0 / 0.01 / 0.0 / 0.25 / 11 / 500 | ✓ |
| parent | DEACQ-S11@500 EMA `540bfcdb…` | ✓ (same as λ1/TRIM) |
| donor | es R1, 241 rows, `exp/s1/es_dose/R1.jsonl` | ✓ |

Mechanism (code-read, MEASURED counts): `dropped_prompt[2]` is the replay
prompt-assignment drop count (`assign_independent_prompts`, acquire3.py:531)
— in a 25% pool, rows whose speaker has no second utterance in-pool get no
independent prompt and are dropped at admission (de 10, it 8; every caption
row audios exist, durations ≤20 s — checked on dgx2). So the *trained* pool
is a 629-row effective pool (24.4% of 2583), not 647. All contrasts below
are vs that effective pool; the discrepancy is a pool-construction fact to
fix in the 10%/coverage arms (prompt-aware selection), not a readout defect.
Telemetry (context, MEASURED): late median `anchor_vel_weighted_ratio`
0.0106 (PROP) vs 0.0078 (λ1) — same λ, slightly higher realised ratio on the
smaller pool.

## B2. DE retention (primary endpoint) + pool-shrinkage cost

| contrast | PROP pooled/mean-utt | baseline pooled/mean-utt | paired Δ 95% CI (own) | STIT CI | caps PROP/base |
|---|---|---|---|---|---|
| vs parent DEACQ-S11 | 0.0824 / 0.0851 | 0.0790 / 0.0835 | **+0.0015 [−0.0050, +0.0081]** | +0.0015 [−0.0051, +0.0081] | 4 / 3 |
| vs λ1 (full pool) | 0.0824 / 0.0851 | 0.0784 / 0.0830 | **+0.0021 [−0.0039, +0.0080]** | +0.0021 [−0.0040, +0.0080] | 4 / 2 |

Units 100, coverage 1.000; W/T/B vs parent 43/14/43.
Reading (MEASURED):
- **Primary endpoint PASS:** CI-upper +0.0081 ≤ +0.020 with margin 0.0119;
  point +0.0015. Quarter-pool replay retains DE within parent-parity noise.
- **Pool-shrinkage cost ≈ 0 measured:** PROP−λ1 Δ +0.0021, CI straddles 0
  and its upper (+0.0080) is well inside any ±0.02 practical band. Cutting
  the replay pool 2583→629 effective rows costs no detectable DE PER at
  n=100 on this seed. (Equivalence is NOT established — CI includes
  −0.004; the statement is "cost below detection at this n", per §37 form.)

## B3. ES + PV

ES: PROP pooled **0.0901** / mean-utt 0.0942, caps 0 — **both forms ≤0.095
PASS** (margins 0.0049 / 0.0008). Paired PROP−λ1 **+0.0005 [−0.0078, +0.0093]**
(STIT agrees), 40/15/45.
PV vs parent: macro **+0.0069, CI-upper +0.0171 ≤ +0.020 PASS** (margin
0.0029 — the thinnest margin of this readout); pooled-valid caps **0/120**
(parent 1, λ1 5); pooled-all caps 10 (all yo invalid) vs parent 8, λ1 16.
Per-language valid Δ vs parent: cs +0.0116, en −0.0017, it +0.0065,
sw +0.0163, xh +0.0019 (12 units each, all CIs straddle 0). Vs λ1: macro
+0.0045, CI-upper +0.0159.
Reading (MEASURED): PV PER retention holds at quarter pool, but the macro
CI-upper margin (0.0029) is thin and cs/sw nominal deltas are the largest in
the family so far — the 10% screen should expect the PV leg, not DE, to be
the binding constraint.

## B4. ç recall (DE500 wavs) + Type-A caps

Same cxreview chain as §A5 (296/296 tokens read):

| arm | rule | ç judged / selected | recall | x (counts only) |
|---|---|---|---|---|
| **PROP** | real | **223/226** | **0.9867 PASS** | 2/70 |
| **PROP** | codec | **222/226** | **0.9823 PASS** | 2/70 |

Type-A (`B/caps_dgx2.csv`): PROP DE caps **4/4 valid Type A** (`A_silent`,
trails 7.1–10.6 s, HIGH); PROP PV caps 10 yo (invalid): v2 A6/B4 LOW —
INCONCLUSIVE. DE caps 4/100 vs parent 3, λ1 2.

## B5. Branch verdict per §53

| §53 endpoint | result | bound | verdict |
|---|---|---|---|
| DE Δ CI-upper vs parent | +0.0081 (point +0.0015) | ≤ +0.020 | **PASS** |
| ES PER (pooled/mean-utt) | 0.0901 / 0.0942 | ≤ 0.095 | **PASS (both forms)** |
| PV macro CI-upper vs parent | +0.0171 | ≤ +0.020 | **PASS (margin 0.0029)** |
| Caps (reported) | PV valid 0 (≤3-form ✓); DE 4; PV all-lang 10 (yo) | reported | — |
| ç recall (DE500) | 0.9867 real / 0.9823 codec | ≥0.95 (context) | **PASS** |

**Branch: PASS → queue the 10% screen + coverage-selected 25% (Q1d)** per
§53. Qualifications carried into those arms: (i) trained pool was 629
effective rows (prompt-drop −18) — apply prompt-aware selection or ship the
drop explicitly; (ii) PV macro margin is thin (0.0029) with cs/sw nominal
regressions; (iii) single s11 seed, equivalence to λ1 not established.

---

# C. EXP23 ç|x contrast — seed-23 replication (dgx, §49 form)

EXPSEQDEREPLAY-S23R-EMA (arm: SEQQDEREPLAY-lineage s23 checkpoint,
EXP274 gens) vs parent EXPDACQ-S23-EMA (DEACQ-S23 checkpoint), both EMA,
on the locked EXP panel (`staging-exp/exp_de274.jsonl`, 274 files).
Primary rule (locked prereg §49): codec calibration threshold **−3.7168**;
real −3.8497 sensitivity. Absolute cell: recall ≥0.95 (≥585/615 ç) AND
FA ≤0.05 (≤10/210 x) on selected denominators (cxreview §6.4). Mirrors
`reviews/20261218_step3readout/` B (s11: arm codec FA 4/210 PASS,
parent 5/210 PASS).

## C0. Scoring state

All four EXP23 entries PASS on dgx (tasking); EXPDACQ-S23 recognition was
already present at readout start. EXPSEQ23R-SCORE: `recognition.json` was
absent at first check (18:08Z, only `recognition_input.json`/`log` present);
the single allowed wait-check (sleep 270 s, ≤600 s bound) found
`recognition.json` (998 KB) + `recognition.complete` at **18:13:33Z** — no
manual scoring, no generation repeated, no further polling.

## C1. Recognition sanity (both arms, 274 files)

Both arms COMPLETE, seed 23 gens, `de` valid, 274/274 items, coverage
1.000, 0 only-one-side (`EXP23/exp23_sanity.json`, `paired_stit_exp23.json`):

| arm | pooled PER | mean-utt PER | caps |
|---|---|---|---|
| EXPDACQ-S23 parent | 0.0855 | 0.0890 | 5/274 |
| EXPSEQ23R arm | 0.0832 | 0.0861 | 1/274 |

Paired PER (arm − parent, 274 units): **−0.0029 [−0.0073, +0.0014]** (own
bootstrap; STIT −0.0029 [−0.0072, +0.0014] agrees; sign p 0.44; caps 1 vs 5,
both-cap 1, base-only 4). The arm is nominally better on EXP PER and caps;
neither is significant at this n.

## C2. Contrast export + coverage contract

Identical chain to step3readout B / cxreview: `make_panels.py gen` joins
274/274 wavs per arm to `exp_de274.jsonl`; `contrast_export.py --pairs
"ç:x"` (pinned xlsr-53 `2c733782…`, STIT pin `8b9631f`, neutral ç→x timing)
reads **825/825 selected tokens (coverage 1.000)** in both arms — ç 615/615,
x 210/210, exactly the cxreview §5 text-side counts; 255/274 files ok, 19
no-token files, 0 abstentions (`EXP23/gen_exp_*.summary.json`).
`identity_calib.py apply` and the independent `sens_cx.py` port agree on
every judged count below (parent codec 594/7, real 596/14; arm codec
608/9, real 608/11).

Coverage contract (cxreview §6.4; `EXP23/cx_sensitivity.csv` `diag` rows;
primary shares on selected denominators — read = selected on both arms, so
selected/read shares coincide numerically):

| arm | seg | selected | read | unread | NO_EVIDENCE | files | speakers | tokens in cap files |
|---|---|---|---|---|---|---|---|---|
| EXPDACQ23 parent | ç | 615 | 615 | 0 | 8 | 238 | 16 | 9 (5 files) |
| EXPDACQ23 parent | x | 210 | 210 | 0 | 6 | 133 | 15 | 8 (4 files) |
| EXPSEQ23R arm | ç | 615 | 615 | 0 | 6 | 238 | 16 | 3 (1 file) |
| EXPSEQ23R arm | x | 210 | 210 | 0 | 2 | 133 | 15 | 4 (1 file) |

All rows `status=ok` (0 other). NO_EVIDENCE tokens (p(ç) below the 0.001
floor in-window) stay in the selected denominator, never judged. Cap-file
tokens judged: parent ç 9/9 both rules, x 0/8 both rules; arm ç 3/3 both
rules, x 1/4 both rules — cap-exclusion changes nothing at the primary rule
(arm codec FA excl. cap files 8/206 PASS; parent 7/202 PASS) and at the real
rule moves the arm to 10/206 (boundary pass) with the parent still failing
(14/202). x concentration is text-fixed, identical both arms (133 files,
15 speakers).

## C3. Absolute + paired dual reporting (cxreview §6)

Absolute cell on EXP (selected denominators; recall ≥0.95 ⇔ ≥585/615;
FA ≤0.05 ⇔ ≤10/210):

| arm | rule | ç recall | x FA | absolute cell |
|---|---|---|---|---|
| **EXPSEQ23R arm** | **codec −3.7168 (PRIMARY)** | **608/615 = 0.9886 PASS** (+23 tok) | **9/210 = 0.0429 PASS** (1 tok under) | **PASS both legs** |
| EXPSEQ23R arm | real −3.8497 (sensitivity) | 608/615 = 0.9886 PASS | 11/210 = 0.0524 **FAIL by 1** | FA FAIL |
| EXPDACQ23 parent | codec −3.7168 (PRIMARY) | 594/615 = 0.9659 PASS (+9 tok) | 7/210 = 0.0333 PASS (3 tok under) | PASS both legs |
| EXPDACQ23 parent | real −3.8497 (sensitivity) | 596/615 = 0.9691 PASS | 14/210 = 0.0667 FAIL by 4 | FA FAIL |

Paired vs parent (EXPSEQ23R − EXPDACQ23, common-read = all 615 ç / 210 x;
McNemar exact; file/speaker cluster bootstrap 20000 reps, seed 20261218 in
`sens_cx.py`; `cx_sensitivity.csv` `paired` rows):

| seg | rule | Δ share (discord. arm-only/parent-only) | McNemar p | file-cluster 95% CI | speaker-cluster 95% CI |
|---|---|---|---|---|---|
| ç recall | **codec (primary)** | **+0.0228** (+14 tok; 17/3) | **0.0026** | [+0.0095, +0.0371] | [+0.0030, +0.0471] |
| ç recall | real | +0.0195 (+12 tok; 15/3) | 0.0075 | [+0.0065, +0.0331] | [+0.0015, +0.0414] |
| x FA | **codec (primary)** | **+0.0095** (+2 tok; 6/4) | 0.7539 | [−0.0195, **+0.0390**] | [−0.0323, **+0.0427**] |
| x FA | real | −0.0143 (−3 tok; 7/10) | 0.6291 | [−0.0534, +0.0237] | [−0.0588, +0.0231] |

Reading (MEASURED counts/deltas):
- **Absolute (primary codec rule): both arms PASS both legs on EXP in seed
  23**, as they did in seed 11 — the eval100 pathology (parent failing
  absolute FA) does not reproduce at n=210 under the locked primary rule.
  Margins are thinner than s11: arm FA 9/210 sits **1 token** under the cap
  (s11 arm: 4/210, 6 under); parent recall 594/615 sits 9 over (s11: 602,
  17 over). Under the real-rule sensitivity both arms fail FA (arm by 1
  token, parent by 4) — rule choice still moves both absolute verdicts.
- **Paired retention (primary): no measurable FA degradation.** ΔFA is
  +2 tokens (p = 0.75) with both cluster-CI uppers under +0.05
  (+0.0390 file / +0.0427 speaker); recall Δ is +14 tokens, significant on
  both clusterings (lowers +0.0095/+0.0030). Against cxreview §6.2's
  *proposed* paired bounds (ΔFA point ≤ +0.01 and both CI-uppers ≤ +0.05;
  recall Δ point ≥ −0.02 and CI-lowers ≥ −0.05) the arm satisfies every
  clause under the primary rule — the ΔFA point (+0.0095) by 0.0005 —
  and under the real sensitivity on the FA uppers (+0.0237/+0.0231).
  Those bounds remain a proposal (§49 locked the absolute thresholds and
  the dual-reporting form), so this is "satisfies the proposed form".
- Concordance: arm EXP PER (−0.0029) and caps (1 vs 5) are also nominally
  better than parent (§C1), so the contrast result is not bought with
  general DE quality.

## C4. Threshold sensitivity ±0.3 (flip points only, no branching)

Grid: ±0.30 around each fitted threshold (step 0.05) + swapped-half points
(`cx_sensitivity.csv` `sweep` rows). Recall never binds (ç judged
591–608/615 ≥0.961 across the whole grid, both arms). All movement is the
FA leg. First passing grid threshold (scanning upward from codec−0.30):
parent **−3.7668 (codec−0.05)**, 12 x at −3.8168 → 9 x at −3.7668; arm
**−3.8168 (codec−0.10)**, 12 x at −3.8668 → 10 x at −3.8168. Both pass at
the primary point −3.7168 and at both swapped-half points (−2.6355/
−2.1868: parent ç 593/591, x 0; arm ç 606/606, x 2).

Flip-point facts (reported, not branched on): both flips (−3.8168 arm,
−3.7668 parent) sit **inside** the cxreview codec speaker-bootstrap
interval ([−3.8610, −2.9358]): under §6.3's proposed form ("if the absolute
verdict flips inside the primary rule's speaker-bootstrap interval, the
cell verdict is INCONCLUSIVE by rule") both EXP23 absolute cells would
read INCONCLUSIVE — stated as the §6.3-form reading for the coordinator,
not applied here as a locked gate. The s11 arm's flip (−3.9168) sat below
that interval; the s23 arm's does not.

## C5. Seed-replication verdict vs s11 EXP

| cell (primary codec) | s11 (step3readout B) | s23 (this readout) | replicates? |
|---|---|---|---|
| Arm absolute | PASS (ç 610/615, FA 4/210) | **PASS (ç 608/615, FA 9/210)** | YES — both legs, both seeds |
| Parent absolute | PASS (ç 602/615, FA 5/210) | **PASS (ç 594/615, FA 7/210)** | YES — both legs, both seeds |
| Paired ΔFA (primary) | −1 tok, p=1.0, uppers +0.0196/+0.0227 | +2 tok, p=0.75, uppers +0.0390/+0.0427 | YES — no measurable degradation either seed |
| Paired Δrecall (primary) | +8 tok, p=0.057 | +14 tok, p=0.0026 | YES — arm recall ≥ parent both seeds |

**Replication verdict: PASS.** The §49 absolute EXP cell passes for both
arms in both seeds under the locked primary rule, and the paired
no-degradation reading replicates. Qualifications (MEASURED): (i) s23
margins are 1-token (arm FA) to 9-token (parent recall) — the cell is
passing but not comfortable; (ii) under the real-rule sensitivity s23
fails FA on both arms (s11 arm passed real 6/210, parent failed 12/210) —
the sensitivity leg does NOT replicate for the arm; (iii) under the §6.3
proposed flip rule both s23 absolute cells would be INCONCLUSIVE (flips
inside the bootstrap interval), whereas the s11 arm's PASS stood — the
replication is of the locked-rule verdict, not of bootstrap-robustness.
Evidence class: MEASURED counts/deltas on this s23 chain; speaker-cluster
CIs rest on 15–16 speakers (coarse).

---

# D. NOT verified / limits (all readouts)

- No listening anywhere; all quantities are recogniser-mediated (PER/caps)
  or window-posterior constructs (ç|x). Generated-vs-codec domain gap for
  the codec rule remains unmeasured (cxreview F5).
- Queue-entry PASS states taken from tasking/artifacts
  (`recognition.complete` markers verified present); queue JSON states not
  independently re-read. Checkpoint hashes beyond config parentage not
  re-verified (parent sha `540bfcdb…` read from each arm's config).
- A/B: single s11 chains. All ΔCIs straddle 0 where parity is claimed —
  retention *within the §37/§53 bounds* is shown, equivalence is not.
  §37's s23 confirmation (A) and seed replication (B, beyond this s11
  screen) remain owed before any promotion use. ES A-leg is
  metric-sensitive (pooled PASS by 0.0010 / mean-utt FAIL by 0.0024);
  B's ES passes both forms.
- A5/B4: eval100 ç recall only (296 tokens); x FA counts at n=70 carry no
  verdict by design (cxreview). EXP-scale FA cell run only for C.
  Type-A legs reuse triage v2 thresholds verbatim (disclosed operators;
  per-item continuous metrics in the caps CSVs); invalid-language caps
  (yo/hi/rw) are LOW-quality/INCONCLUSIVE everywhere.
- B pool: trainer-effective 629 vs 647-row pool file (prompt-drop mechanism
  code-read from acquire3.py:531, counts measured; the per-row drop list
  was not exported by the trainer — de10/it8 attribution is from the
  per-language config counts minus manifest counts).
- C: EXP generations scored as produced (all entries PASS per tasking;
  EXP23R recognition verified by the single wait-check, §C0). Speaker-
  cluster CIs rest on 15–16 speakers (coarse percentile bootstrap —
  cxreview §8). McNemar assumes token independence given discordance;
  cluster CIs are the companion. The §6.2 paired bounds and §6.3 flip
  rule are cxreview proposals, not §49-locked gates; §49 locked the
  primary rule (codec −3.7168) and the absolute thresholds. Threshold
  bootstrap interval quoted from cxreview §3.2 (same calib files); not
  re-estimated on EXP23 tokens. Token-level extracts (`gen_exp_*.jsonl`)
  stayed in worker scratch; reproducible from Appendix commands.
- Worker scratch `/tmp/trimprop20261218/` on dgx/dgx2 (scripts, mirror
  copies, token extracts) left in place for reproducibility (no deployed
  tree touched); nothing outside scratch + this dir was written. No commits.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/trimprop20261218/` (scripts + cx chain copies from
this repo, SHA-256 verified identical to local: `analyze_trimprop.py
8d3da8d1…`, `caps_typea.py 63ccd0a7…`, `exp23_sanity.py 9cb6c166…`,
`contrast_export.py 8c029a0b…`, `make_panels.py d34fd0b2…`, `sens_cx.py
7bcf8c48…`, `calib_codec_de_cx.json ee3ab2b5…`, `calib_de_cx.json 4c1b232e…`;
deployed `identity_calib.py 4a9628a7…` identical local≡both workers).
Cross-worker copies for B (§B0) hash-verified at all three points.
EXP23R-SCORE: single label-only wait-check (sleep 270 s ≤600 s bound) found
`recognition.json` + complete marker at 18:13:33Z; no manual scoring.

```
# dgx (A): own paired readout + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh analyze_trimprop.py spec_dgx.json ~/upb-runtime/exp/nc1 outA
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outA/paired_stit_A.json \
  trimDE_vs_parent=... trimDE_vs_L1=... trimES_vs_L1=... trimPV_vs_parent=... trimPV_vs_L1=...
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  caps_typea.py --spec spec_caps_dgx.json --nc1 ~/upb-runtime/exp/nc1 --out outA/caps_dgx.csv
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  <ARM>DE-EMA/gen_de500/wav genpanel_de500_<arm>.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_<arm>.jsonl gen_de500_<arm>.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_<arm> \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out gen_de500_<arm>.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  apply_de500_<arm>_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  <arm>=<abs path gen_de500_<arm>.jsonl> --one-vs-rest

# dgx2 (B): same, root = scratch mirror (hash-verified dgx copies + PROP symlinks)
~/fable-upb-staging/cpu.sh analyze_trimprop.py spec_dgx2.json /tmp/trimprop20261218/nc1mirror outB
... (STIT paired + caps_typea + ç DE500 for PROP, same forms)

# dgx (C): EXP23 sanity + exports + calib apply + sensitivity
~/fable-upb-staging/cpu.sh exp23_sanity.py ~/upb-runtime/exp/nc1 outEXP
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outEXP/paired_stit_exp23.json \
  exp23r_vs_parent23=EXPSEQDEREPLAY-S23R-EMA/.../recognition.json:EXPDACQ-S23-EMA/.../recognition.json
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/staging-exp/exp_de274.jsonl \
  ~/upb-runtime/exp/nc1/<EXP_ARM>-EMA/gen_expde274/wav genpanel_exp_<arm>.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_exp_<arm>.jsonl gen_exp_<arm>.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name exp_de_<arm>_s23 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out gen_exp_<arm>.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  apply_exp_<arm>_{codec,real}.json calib_{codec_,}de_cx.json "ç,x" \
  <name>=<abs path gen_exp_<arm>.jsonl> --one-vs-rest
~/fable-upb-staging/cpu.sh sens_cx.py sweep --out cx_sensitivity.csv \
  --arm expdacq23_parent=gen_exp_parent23.jsonl:<parent recognition.json> \
  --arm expseq23r_arm=gen_exp_arm23r.jsonl:<arm recognition.json>
~/fable-upb-staging/cpu.sh sens_cx.py paired --boot 20000 --out cx_sensitivity.csv \
  --pair exp23r_vs_parent23=gen_exp_arm23r.jsonl@gen_exp_parent23.jsonl
```

No cross-worker JSON copy was needed for the EXP arm itself (C entirely on
dgx); the B mirror copies (§B0) are the only cross-worker transfers, all
SHA-256-verified. Token-level extracts (`gen_*.jsonl`) remained in worker
scratch; reproducible from the commands above.
