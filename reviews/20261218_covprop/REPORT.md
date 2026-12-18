# COV25 / PROP10 / STEP3TRIM paired readouts — CPU only (2026-12-18)

Three paired readouts in one CPU-only pass. No GPU job queued; no queue entry
created or modified; no manual scoring (every recognition file used here was
produced by a queue entry and read here — §0). All analysis Python ran on the
workers via `~/fable-upb-staging/cpu.sh` after `cd ~/upb && . standalone/env.sh`
(the `$STAGE` alias is unset there; `~/fable-upb-staging` is the deployed
staging root). Worker writes were scratch only (`/tmp/covprop20261218/` on dgx
and dgx2; left in place for reproducibility). Scripts copied to scratch were
SHA-256-verified identical to the local copies (§Appendix). Cross-worker
baseline copies (dgx→dgx2 for A/B parent, dgx2→dgx for C PT references) were
hash-verified identical at source, locally, and at destination (§0).
Deliverables in this dir: this report; scripts `analyze_covprop.py` (verbatim
copy of `reviews/20261218_trimprop/analyze_trimprop.py`), `caps_typea.py`
(verbatim copy), `spec_*.json`, `organize_outputs.py`; full worker summaries
`summary_dgx2.json` / `summary_dgx.json` and full caps files
`caps_dgx2_full.csv` / `caps_dgx_full.csv` at top level; per-arm outputs under
`A/` (SEQCOV25-S11), `B/` (SEQPROP10-S11), `C/` (SEQSTEP3TRIM-S11):
arm-filtered `unpaired.csv`, `paired_de/es/pt/pv.csv`, `telemetry_rows.csv`,
`caps.csv`, STIT paired JSONs, ç apply JSONs and gen summaries (filtering is
mechanical row selection by `organize_outputs.py`, no recomputation).

**Status: PROVISIONAL.** All three are single-seed (s11) screens on their
preregistered panels (§52–§54; §37-family bounds are the preregistered gate
form for this family, applied to step-3 by analogy as in the s11 step-3
readout). λ1 baseline identity (as established in trimprop §A0): the
λ_vel=1.0 step-2 arm's directory is `SEQDEREPLAY-S11` on dgx.

## 0. Scoring state, wait-check, cross-copy hashes

Label-only queue read at 19:28Z (standalone queues, both workers):

- **SEQCOV25-S11 (dgx2): all 7 entries PASS** (TRAIN 18:48Z … PV-SCORE
  19:06:30Z). DE/ES/PV `recognition.complete` present.
- **SEQPROP10-S11 (dgx2): TRAIN/DE GEN+SCORE/E GEN PASS; E500-SCORE RUNNING;
  PV500 GEN/SCORE PENDING.** ES recognition completed ~19:28Z during this
  readout (DE/ES legs therefore read in run 1); PV recognition arrived before
  the caps run (~19:36Z) and was read in the final run.
- **SEQSTEP3TRIM-S11 (dgx): TRAIN/DE/ES GEN+SCORE PASS; PT500-GEN RUNNING;
  PT/PV SCORE PENDING.** PT recognition arrived before the caps run (~19:36Z);
  PV was still absent then.

The single allowed wait-check was taken as one sleep of 300 s (≤600 s bound,
19:36→19:41Z) followed by one label-only presence check: at **19:41:43Z**
STEP3TRIM PV + PT and PROP10 PV all show `recognition.json` +
`recognition.complete`. No manual scoring, no generation repeated, no further
polling. Final entry-level PASS timestamps for the four late entries
(PROP10 E/PV SCORE, STEP3TRIM PT/PV SCORE) were **not** re-read from the queue
files after completion (NOT-verified, §D); completion is verified by the
markers above.

Cross-copy hashes (SHA-256, identical at source / local copy / destination):
dgx→dgx2 DEACQ DE `139f76f9…`, PV `7abe6287…`, config `f286a2cd…`;
dgx2→dgx PTACQ `3e1182ff…`, PTFS0 `dfa59ad0…` (each matching the values on
record in trimprop/step3s11). Mirror roots (`/tmp/covprop20261218/nc1mirror/`)
hold symlinks to the deployed tree for native arms and the verified copies
above, so A/B numbers are bit-identical to running them on dgx.

---

# A. SEQCOV25-S11 — coverage-selected 25% pool (dgx2, §53 screen 2)

Arm: exact SEQQDEREPLAY λ=1 recipe (parent DEACQ-S11@500 EMA, ES donor share
0.25, 500 steps, seed 11) with the greedy segment+bigram coverage pool
(`reviews/20261218_cov25prep/`). Primary contrast per tasking:
COV25 − PROP25R at matched row counts; parent contrast for the §53 endpoint
form.

## A1. Config verify (from `SEQCOV25-S11/train/config.json`, this run)

| field | COV25 actual | PROP25R reference | expected |
|---|---|---|---|
| pool file `staging-cov25/replay_cov25.jsonl` sha `5ea311af…` (hashed in place) | **647 lines**: cs85 de121 en82 hi71 it94 sw90 xh18 yo86 | 647, same per-lang counts | cs85 de121 en82 hi71 it94 sw90 xh18 yo86 ✓ (cov25prep §1/§3) |
| `replay_rows` (trainer-effective) | **627** | 629 | pool − prompt-drops |
| `replay_rows_by_language` | cs85, **de107**, en82, hi71, **it88**, sw90, xh18, yo86 | de111, it86 (rest identical) | de121/it94 minus prompt-drops ✓ |
| `dropped_prompt` | [0, 0, **20**, 0] | [0, 0, 18, 0] | accounts for −20 (de −14, it −6) |
| λ_vel / eos / z / share / seed / steps | 1.0 / 0.01 / 0.0 / 0.25 / 11 / 500 | identical | ✓ |
| parent | DEACQ-S11@500 EMA `540bfcdb…` | identical | ✓ |
| donor | es R1, 241 rows, `849d1c47…` | identical | ✓ |

So the trained pools are matched to within 2 rows (627 vs 629 effective;
de 107 vs 111). The prompt-drop mechanism is the same as PROP25R's
(`assign_independent_prompts`; rows whose speaker has no second utterance
in-pool are dropped at admission) — prompt-aware selection was not applied in
either arm, symmetrically. Telemetry (context, MEASURED): late (step ≥50)
median `anchor_vel_weighted_ratio` 0.0126 (COV25) vs 0.0106 (PROP25R) — same
λ, slightly higher realised ratio on the coverage pool.

**Duration confound (MEASURED, cov25prep §3, restated because it binds this
verdict):** greedy coverage prefers long rows. Pool unique seconds are
6495.4 s (COV25) vs 5377.6 s (PROP25) — **+20.8%** — and mean row words
20.7 vs 17.0. Rows and draws (3000 matched) are equal; **duration-weighted
exposure is not**: every replay draw from COV25 carries ~21% more unique
audio/text on average. Any COV25 advantage could therefore be exposure, not
coverage; conversely the absence of an advantage below occurred *with* that
tailwind.

## A2. DE retention: vs parent AND vs PROP25R (the coverage contrast)

| panel | COV25 pooled / mean-utt PER | baseline pooled / mean-utt | paired Δ 95% CI (own boot, 20000) | STIT tool CI | caps COV/base |
|---|---|---|---|---|---|
| DE500 vs parent DEACQ-S11 | 0.0807 / 0.0847 | 0.0790 / 0.0835 | **+0.0012 [−0.0041, +0.0065]** | +0.0012 [−0.0041, +0.0065] | 5 / 3 |
| DE500 vs PROP25R | 0.0807 / 0.0847 | 0.0824 / 0.0851 | **−0.0004 [−0.0060, +0.0054]** | −0.0004 [−0.0060, +0.0055] | 5 / 4 |

Units 100, coverage 1.000 throughout; W/T/B vs PROP25R 44/14/42.
Reading (MEASURED):
- **Vs parent: PASS under the §53 endpoint form** (CI-upper ≤ +0.020):
  CI-upper +0.0065 (margin 0.0135), point +0.0012. Quarter-pool coverage
  replay retains DE at parent parity within noise.
- **Vs PROP25R (coverage vs proportional at equal rows): no measurable
  advantage.** Δ −0.0004 with CI [−0.0060, +0.0054] straddling 0. The CI
  bounds any coverage benefit at ≤0.0060 PER and any harm at ≤0.0054 — a
  small-difference statement, **not equivalence** (the interval includes both
  signs; superiority would require the CI to exclude 0 on the benefit side,
  which needs an effect larger than this panel resolves at n=100). With the
  +20.8% duration tailwind (§A1) the nominal −0.0004 cannot be attributed to
  symbolic coverage in any case.

## A3. ES acquisition (paired vs PROP25R)

| arm | ES pooled PER | ES mean-utt PER | caps |
|---|---|---|---|
| COV25 | **0.0902** | 0.0933 | 3/100 |
| PROP25R | 0.0901 | 0.0942 | 0/100 |

Paired COV25−PROP25R: **−0.0009 [−0.0076, +0.0056]** (STIT agrees), 39/19/42,
coverage 1.000. Reading (MEASURED): §37/§53 ES leg (≤0.095) **PASS on both
forms** (pooled margin 0.0048; mean-utt margin 0.0017). No detectable ES
difference between selection rules (CI ∋ 0). Debit: ES caps 3 vs 0
(sentence-wise 3 worse / 0 better, STIT sign p = 0.25 — item-count level;
all 3 Type-A HIGH, §A5).

## A4. PV panel vs PROP25R and vs parent (macro + caps)

| contrast | macro Δ (own stratified boot) | STIT pooled-valid | caps valid-only COV/base | caps all-lang COV/base |
|---|---|---|---|---|
| vs PROP25R | **−0.0017**, CI-upper **+0.0074** [−0.0111, +0.0074] | −0.0017 [−0.0113, +0.0077] | **8 / 0** | 19 / 10 |
| vs parent DEACQ | **+0.0052**, CI-upper **+0.0149** [−0.0055, +0.0149] | +0.0052 [−0.0056, +0.0153] | **8 / 1** | 19 / 8 |

Per-language valid Δ vs PROP25R (12 units each, all CIs straddle 0):
cs −0.0170, en −0.0037, it +0.0014, sw +0.0025, xh +0.0082. Vs parent:
cs −0.0054, en −0.0054, it +0.0079, sw +0.0188, xh +0.0101.
Reading (MEASURED): PV **PER retention holds on both contrasts** (macro
CI-uppers +0.0074 / +0.0149 ≤ +0.020). The debit is caps: **8 valid caps vs
PROP25R's 0 and parent's 1** (en 2, it 2, sw 3, xh 1; all 8 v2 Type-A HIGH
silent-tail, §A5). PROP25R's clean PV caps do not survive the coverage pool on
this seed — the one quantity where the two 25% pools measurably differ, and
it goes against coverage selection.

## A5. ç recall on DE500 wavs + Type-A caps

Identical cxreview chain to trimprop A5 (296/296 tokens read both arms'
references; here COV25 gens): `make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x) →
`identity_calib.py apply --one-vs-rest`, both calibrations. Recall only is
gated at n=226 ç (x FA at n=70 reported as counts, no verdict, per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **COV25** | real −3.8497 | **224/226** | **0.9912 PASS** | 4/70 |
| **COV25** | codec −3.7168 | **224/226** | **0.9912 PASS** | 2/70 |
| PROP25R (reference, trimprop B4) | real / codec | 223/226, 222/226 | 0.9867 / 0.9823 | 2/70, 2/70 |

**ç recall PASS (≥0.95) under both rules.** Type-A (`A/caps.csv`):
COV25 DE caps **5/5 valid Type A HIGH** (`A_silent`, trails 7.1–10.2 s);
ES caps 3/3 Type A HIGH (trails 8.6–9.6 s); PV valid caps 8/8 Type A HIGH
(trails 12.8–16.8 s). PV invalid-language caps (yo 11) LOW INCONCLUSIVE.
Cap *type* is unchanged — silent-after-completion EOS-margin failures — but
their count on PV/ES rose vs PROP25R on this seed.

## A6. Verdict — does coverage beat proportional at equal rows?

| §53/tasking quantity | result | bound | verdict |
|---|---|---|---|
| DE Δ vs parent (endpoint form) | +0.0012, CI-up +0.0065 | CI-up ≤ +0.020 | **PASS** |
| DE Δ COV25−PROP25R (equal rows) | −0.0004 [−0.0060, +0.0054] | superiority needs CI<0 (benefit side) | **No advantage shown** (CI ∋ 0; benefit ≤0.0060 bounded) |
| ES PER | pooled 0.0902 / mean-utt 0.0933 | ≤ 0.095 | **PASS (both forms)**; paired Δ ∋ 0; caps 3 vs 0 |
| PV macro vs PROP25R / parent | −0.0017 (up +0.0074) / +0.0052 (up +0.0149) | CI-up ≤ +0.020 | **PASS (PER)** |
| PV caps valid-only | **8** (PROP25R 0, parent 1) | reported; ≤3-form | **FAIL-form (8 > 3)** |
| ç recall (DE500) | 224/226 both rules | ≥ 0.95 | **PASS** |

**Answer: NO — coverage selection does not beat proportional selection at
equal rows on this screen.** DE Δ CI straddles 0 (no superiority, no
equivalence claim), ES/PV PER are at parity, ES/PV caps are worse (3/0,
8/0), and the comparison is additionally confounded *in COV25's favour* by
+20.8% unique pool seconds (§A1) — so even the nominal −0.0004 DE point
guarantees nothing about coverage per se. Evidence class: MEASURED paired
contrasts, single s11 seed/panels. Scope: a larger coverage effect (≤0.006
PER) is not excluded by n=100; the claim licensed here is "no advantage
shown at this resolution, with a caps debit", per §53's branch form. (The
§53 branch itself — PASS on DE/ES/PV-PER endpoints → screens run — was
already discharged by PROP25R in trimprop B; this readout is the Q1d
coverage comparison, not a promotion gate.)

---

# B. SEQPROP10-S11 — 10% proportional pool, minimum-replay probe (dgx2, §54)

Arm: exact SEQQDEREPLAY λ=1 recipe with a deterministic 10% proportional
stratified pool (selection by sha256(filename) within language, as §53),
matched 3000 draws. Tasking branch criteria: DE Δ CI-upper ≤ +0.020 (vs
parent), ES ≤ 0.095, PV macro CI-upper ≤ +0.020; if PASS, recommend 5% probe
or stop. Shrinkage contrast vs PROP25R (trimprop B, §53 screen 1) throughout.

## B1. Config verify (from `SEQPROP10-S11/train/config.json`, this run)

| field | PROP10 actual | expected (tasking §54) |
|---|---|---|
| pool file `staging-prop10/replay_prop10.jsonl` sha `85d082d8…` (hashed in place) | **258 lines**: cs34 **de48** en33 hi28 it37 sw36 xh7 yo35 | 258 rows, de≈48 ✓ |
| `replay_rows` (trainer-effective) | **227** | 258 minus prompt-drops |
| `replay_rows_by_language` | cs34, **de26**, en33, hi28, **it28**, sw36, xh7, yo35 | de48 minus drops → **26** (−22) |
| `dropped_prompt` | [0, 0, **31**, 0] | accounts for −31 (de −22, it −9) |
| λ / eos / z / share / seed / steps | 1.0 / 0.01 / 0.0 / 0.25 / 11 / 500 | ✓ |
| parent / donor | DEACQ-S11 EMA `540bfcdb…` / es R1 241 rows | ✓ |

Material fact: the prompt-drop mechanism that cost PROP25R 18 rows costs
PROP10 **31 rows concentrated in de** — 46% of the de pool rows (singleton
speakers at 10% sampling) never train. The *trained* de replay is therefore
26 rows = 5.4% of the de source pool (484), and the trained pool overall is
227 rows = 8.8% of the 2583-row effective full pool, not 10%. All contrasts
below are vs that effective pool; the "10%" label overstates the de dose by
~2×. Telemetry (context, MEASURED): late median
`anchor_vel_weighted_ratio` 0.0144 (PROP10) vs 0.0106 (PROP25R) — same λ,
higher realised ratio on the smaller pool.

## B2. DE retention (primary) + pool-shrinkage cost 25%→10%

| contrast | PROP10 pooled/mean-utt | baseline pooled/mean-utt | paired Δ 95% CI (own) | STIT CI | caps PROP10/base |
|---|---|---|---|---|---|
| vs parent DEACQ-S11 | 0.0919 / 0.0943 | 0.0790 / 0.0835 | **+0.0107 [+0.0009, +0.0206]** | +0.0107 [+0.0012, +0.0208] | 6 / 3 |
| vs PROP25R (629 eff. rows) | 0.0919 / 0.0943 | 0.0824 / 0.0851 | **+0.0092 [+0.0006, +0.0181]** | +0.0092 [+0.0006, +0.0179] | 6 / 4 |

Units 100, coverage 1.000; W/T/B vs parent 42/9/49, vs PROP25R 38/10/52.
Reading (MEASURED):
- **Primary endpoint FAIL (thin):** point +0.0107 is inside the +0.015 point
  bound, but **CI-upper +0.0206 exceeds +0.020 by 0.0006** (STIT +0.0208, by
  0.0008 — both bootstraps agree on the failure). The CI excludes 0
  ([+0.0009, …]): a small DE degradation at parent level is measured, not
  just noise-sized.
- **Shrinkage cost is measurable:** PROP10−PROP25R = +0.0092 with the whole
  CI above 0. Cutting the effective pool 629→227 rows (de 111→26) costs
  ~0.009 DE PER on this seed/panel. Contrast trimprop B: 2583→629 cost
  +0.0021 CI ∋ 0 (below detection). The cost curve is therefore flat
  100%→25% and rising 25%→10% — the knee is between them.

## B3. ES + PV

ES: PROP10 pooled **0.0868** / mean-utt 0.0881, caps 0 — **both forms ≤0.095
PASS** (margins 0.0082 / 0.0069). Paired PROP10−PROP25R **−0.0060
[−0.0141, +0.0015]** (STIT agrees), 41/22/37: nominally better than PROP25R,
CI ∋ 0 (no superiority claim; ES acquisition is insensitive to replay-pool
size in this range, as expected — ES is the donor language, replay size
barely enters its leg).

PV vs parent: macro **+0.0159, CI-upper +0.0277 FAIL** (exceeds +0.020 by
0.0077; CI [+0.0042, +0.0277] excludes 0; STIT pooled-valid +0.0159
[+0.0044, +0.0276] agrees). Per-language valid Δ vs parent all nominally
positive: cs +0.0117, en +0.0032, it +0.0195, sw +0.0177, xh +0.0274
(12 units each). Vs PROP25R: macro +0.0090, CI-upper +0.0205 — **FAIL by
0.0005** on this contrast too (STIT +0.0210). Caps valid-only **4** (parent
1, PROP25R 0; form bound ≤3 exceeded by 1); all-lang 15 (yo 11 invalid).
Reading (MEASURED): at 227 effective rows PV PER retention measurably
breaches the bound against the parent — PV, not DE, is the binding leg at
10%, exactly the direction trimprop B flagged (PROP25R's PV margin was
already the thinnest at 0.0029).

## B4. ç recall (DE500 wavs) + Type-A caps

Same chain as §A5 (296/296 tokens read):

| arm | rule | ç judged / read | recall | x (counts only) |
|---|---|---|---|---|
| **PROP10** | real | **225/226** | **0.9956 PASS** | 6/70 |
| **PROP10** | codec | **225/226** | **0.9956 PASS** | 3/70 |

Type-A (`B/caps.csv`): PROP10 DE caps **6/6 valid Type A HIGH** (trails
6.5–10.3 s); PV valid caps 4/4 Type A (3 HIGH + 1 MEDIUM, trails
12.7–16.6 s); invalid yo caps LOW INCONCLUSIVE. The acquired ç contrast
survives the 10% pool at selected-token precision; the failure legs are
general DE/PV PER, not the contrast.

## B5. Branch verdict — minimum-replay frontier

| tasking criterion | result | bound | verdict |
|---|---|---|---|
| DE CI-upper vs parent | +0.0206 (own) / +0.0208 (STIT); point +0.0107 | ≤ +0.020 | **FAIL by 0.0006–0.0008** |
| ES PER | pooled 0.0868 / mean-utt 0.0881 | ≤ 0.095 | **PASS (both forms)** |
| PV macro CI-upper vs parent | +0.0277 (CI excludes 0) | ≤ +0.020 | **FAIL by 0.0077** |
| (PV macro vs PROP25R) | +0.0205 (STIT +0.0210) | ≤ +0.020-form | FAIL by 0.0005 |
| PV caps valid-only | 4 (PROP25R 0) | ≤3-form | FAIL by 1 |
| ç recall | 225/226 both rules | ≥0.95 (context) | PASS |

**Branch: FAIL — 10% (as built, 227 effective rows) does not still pass.**
Two of three criteria fail (DE thinly but on both bootstraps; PV clearly vs
parent), and the shrinkage cost vs PROP25R is measured positive on DE
(+0.0092, CI>0) with PV macro CI-upper also breaching.

**Recommendation: STOP shrinking the proportional pool; do not run a 5%
probe.** Diminishing-information argument, from the measured points:
draws are matched (3000) at every pool size, so shrinking the pool only
removes *unique* contexts while repeating the remainder harder. The cost
was below detection 2583→629 (+0.0021 ∋ 0) and is measured at 629→227
(+0.0092 DE CI>0; PV macro breaches). A 5% pool (~115 unique rows before
prompt-drop; de effective would fall from 26 toward ~13 by the same
singleton-speaker mechanism that already removed 46% of de rows) adds
repetition, not contexts — on the observed slope it predictably widens both
failing legs. The minimum-replay frontier for as-built proportional
selection therefore lies in **(10%, 25%]** (effective rows 227 vs 629).
If the frontier must be refined, the discriminating arm is a **prompt-aware
10%** (selection constrained so every row keeps an in-pool prompt mate,
restoring de≈48 and the full 258) — that tests pool size; a 5% probe would
test mostly the prompt-drop artefact. Single-seed caveat applies to the
exact crossing (DE leg margin is 0.0006), but the PV-vs-parent failure
(+0.0077, CI excludes 0) and the positive shrinkage CI do not hinge on it.

---

# C. SEQSTEP3TRIM-S11 — step-3 from SEQTRIM parent, trimmed replay (dgx, §54)

Arm: third cumulative step DE→ES→PT from the trimmed step-2 parent
SEQTRIM-S11 (trimprop A: PV caps valid-only 0), λ_vel=1.0 recipe, replay =
trimmed DE+ES+PV manifest, PT donor untrimmed (scoped). Contrasts: retention
vs step-2 parent SEQTRIM-S11; cumulative anti-ratchet anchors DEACQ-S11
(step-0) and SEQDEREPLAY-S11 λ1 (step-2 untrimmed lineage) per §53; PT vs
§39 floor/FS0 and vs SEQSTEP3-S11 λ1 (untrimmed step-3); PV vs SEQTRIM and
vs SEQSTEP3-S11.

## C1. Config verify (from `SEQSTEP3TRIM-S11/train/config.json`, this run)

| field | STEP3TRIM actual | expected (tasking §54) |
|---|---|---|
| parent | `SEQTRIM-S11/train/checkpoint_000500.pt`, EMA, sha **`42ca04f8…`** (config-read) | `42ca04f8…` ✓ |
| `replay_rows` / by language | **2824**: cs340 **de484** en327 **es241** hi284 it373 sw360 xh70 yo345 | de/es present ✓ (same counts as untrimmed SEQSTEP3-S11) |
| replay manifest | `staging-trim3/replay_dees_trim.jsonl` sha `b745ae4e…` (config `manifests_sha256`; file not independently re-hashed this pass, §D) | trimmed dees ✓ |
| `donor_rows` / language | **194** / pt | 194 ✓ |
| donor manifest | `pt_dose/R1.jsonl` sha `e86516cf…` | **identical sha to SEQSTEP3-S11's donor** → PT donor untrimmed ✓ |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | ✓ |
| share / seed / steps | 0.25 / 11 / 500 | ✓ |
| `dropped_prompt` | [2, 0, 1, 0] | small; identical vector to SEQSTEP3-S11 |

Only differences vs SEQSTEP3-S11 (λ1 untrimmed step-3): parent checkpoint
(SEQTRIM `42ca04f8…` vs SEQDEREPLAY λ1 `21cdf992…`) and the trimmed replay
manifest (`b745ae4e…` vs `b415a6e4…`). Donor, counts, recipe identical.
Telemetry (context, MEASURED): late median `anchor_vel_weighted_ratio`
0.00770 (STEP3TRIM) vs 0.00781 (TRIM parent) — same aggregate anchor dose.

## C2. Paired retention vs step-2 parent + cumulative anchors (§53 anti-ratchet)

| panel | contrast | STEP3TRIM mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own) | STIT CI | caps S3TRIM/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQTRIM (step-2 parent) | 0.0839 (0.0807) | 0.0857 (0.0820) | **−0.0017 [−0.0103, +0.0064]** | −0.0017 [−0.0103, +0.0063] | 6 / 5 |
| DE500 | vs DEACQ-S11 (step-0 anchor) | 0.0839 (0.0807) | 0.0835 (0.0790) | **+0.0004 [−0.0070, +0.0084]** | +0.0004 [−0.0069, +0.0082] | 6 / 3 |
| DE500 | vs SEQDEREPLAY λ1 (step-2 anchor) | 0.0839 (0.0830*) | 0.0830 (0.0784) | **+0.0009 [−0.0063, +0.0086]** | +0.0009 [−0.0063, +0.0083] | 6 / 2 |
| ES500 | vs SEQTRIM (step-2 parent) | 0.0974 (0.0953) | 0.0974 (0.0940) | **−0.0001 [−0.0092, +0.0090]** | −0.0001 [−0.0090, +0.0087] | 0 / 0 |
| ES500 | vs SEQDEREPLAY λ1 (step-2 anchor) | 0.0974 (0.0953) | 0.0937 (0.0899) | **+0.0037 [−0.0046, +0.0128]** | +0.0037 [−0.0045, +0.0124] | 0 / 0 |

*pooled values as in `C/unpaired.csv`. Units 100, coverage 1.000 throughout.
Reading (MEASURED):
- **DE retention vs step-2 parent: PASS** under the §37-family analog bound
  (point ≤ +0.015, CI-upper ≤ +0.020): point −0.0017, CI-upper +0.0064.
- **No DE ratchet:** cumulative Δ vs the step-0 anchor (+0.0004, CI-up
  +0.0084) and vs the untrimmed step-2 λ1 anchor (+0.0009, CI-up +0.0086)
  both PASS the same analog bound with wide margins. Three steps on, DE PER
  is at step-0 parity within noise on this panel/seed.
- **ES retention vs step-2 parent: PASS** (−0.0001, CI-up +0.0090); vs the
  λ1 step-2 anchor +0.0037 (CI-up +0.0128 ≤ +0.020) also PASS-analog.
  Note: ES absolute pooled 0.0953 sits 0.0003 above the 0.095 step-2
  acquisition-gate value (mean-utt 0.0974) — the step-3 readout quantities
  are retention Δs, which pass; the absolute level is stated so it is not
  misread as a step-2-form pass (same note as step3s11 §A2).

## C3. PT acquisition (vs floor/FS0, vs direct, vs untrimmed λ1 step-3)

STEP3TRIM PT500: pooled PER **0.2253**, mean-utterance **0.2267**, caps 4/100,
valid, COMPLETE. References measured here on hash-verified copied
recognitions: PTACQ-S11 direct (W2 parent) pooled 0.2255 / mean-utt 0.2268,
caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640, caps 3; real-speech
floor **0.223–0.229** from §39's statement (underlying receipt not re-derived
here — NOT verified beyond §39; PTACQ's measured 0.2255 on the same panel is
corroboration, not the floor itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps S3TRIM/ref |
|---|---|---|---|
| vs SEQSTEP3-S11 λ1 (untrimmed step-3) | **−0.0138 [−0.0272, −0.0013]** | −0.0138 [−0.0272, −0.0015] | 4 / 3 |
| vs PTACQ11 direct reference | **−0.0002 [−0.0130, +0.0119]** | −0.0002 [−0.0132, +0.0120] | 4 / 1 |
| vs PTFS0 control | **−0.1374 [−0.1557, −0.1189]** | −0.1374 [−0.1559, −0.1187] | 4 / 3 |

Reading (MEASURED):
- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  0.2267 ≤ 0.223+0.05 = 0.273 (margin 0.046). Paired vs FS0 CI entirely below
  0 (−0.1374) ✓.
- PT is acquired **to direct-acquisition parity** (−0.0002 ∋ 0) — unlike the
  untrimmed λ1 step-3, which paid +0.0136 vs PTACQ (step3s11 §A3). Vs
  SEQSTEP3-S11 the trimmed lineage is measurably better (−0.0138, CI<0);
  that contrast bundles the step-2 parent difference (SEQTRIM vs SEQDEREPLAY
  λ1) with replay trimming, so it is reported as a lineage gap, not
  attributed to trimming alone. Caps 4/100 (all Type-A, §C5) vs PTACQ's 1 —
  item-count level. §39 promotion caveats unchanged (nasal cell; PER alone
  never promotes).

## C4. PV panel vs step-2 parent and vs λ1 step-3 (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid | caps valid S3TRIM/base | caps all S3TRIM/base |
|---|---|---|---|---|
| vs SEQTRIM-S11 (step-2 parent, caps 0) | **+0.0030**, CI-up **+0.0167** [−0.0106, +0.0167] | +0.0030 [−0.0104, +0.0168] | **6 / 0** | 15 / 5 |
| vs SEQSTEP3-S11 λ1 (caps 12) | **−0.0062**, CI-up **+0.0065** [−0.0191, +0.0065] | −0.0062 [−0.0191, +0.0070] | **6 / 12** | 15 / 24 |
| vs SEQDEREPLAY λ1 (step-2 anchor) | +0.0042, CI-up +0.0191 [−0.0125, +0.0191] | +0.0042 [−0.0125, +0.0196] | 6 / 5 | 15 / 16 |

Per-language valid Δ vs SEQTRIM (12 units, straddle 0): cs −0.0009,
en +0.0039, it −0.0010, sw +0.0033, xh +0.0096. Vs SEQSTEP3-S11:
cs −0.0172, en −0.0173, it −0.0066, sw +0.0021, xh +0.0080.
Reading (MEASURED):
- **PV macro PER: PASS-analog on all three contrasts** (CI-uppers +0.0167 /
  +0.0065 / +0.0191 ≤ +0.020; the λ1-anchor margin is thin at 0.0009).
  Trimming repairs the s11 step-3 PV PER failure of the untrimmed lineage
  (SEQSTEP3-S11 macro CI-up +0.0237 FAIL, step3s11 §A4) — vs that same
  checkpoint the trimmed step-3 is nominally better on every valid language
  except sw/xh-small.
- **Caps: the cure does not carry as a ≤3 pass.** Valid caps **6 vs TRIM
  parent's 0** (FAIL-form by 3 against ≤3; +6 items) — but **halved vs the
  untrimmed λ1 step-3 (6 vs 12)**. All 6 valid caps are Type-A HIGH (§C5).
  So trimming improves step-3 caps substantially against the λ1 lineage
  while regressing against its own trimmed step-2 parent: the step-2 zero
  does not survive a third step.

## C5. ç recall on DE500 wavs + Type-A caps

Same chain as §A5 (296/296 tokens read on STEP3TRIM DE500 gens):

| arm | rule | ç judged / read | recall | x (counts only) |
|---|---|---|---|---|
| **STEP3TRIM** | real −3.8497 | **226/226** | **1.0000 PASS** | 2/70 |
| **STEP3TRIM** | codec −3.7168 | **226/226** | **1.0000 PASS** | 0/70 |
| TRIM parent (reference, trimprop A5) | real / codec | 226/226, 226/226 | 1.0000 | 2/70 |

**ç recall PASS under both rules with the full denominator** — the acquired
contrast survives three steps incl. the trimmed replay. Type-A
(`C/caps.csv`): STEP3TRIM valid caps all Type-A v2 — DE 6/6 HIGH (trails
6.9–10.3 s), PT 4/4 (3 HIGH + 1 MEDIUM), PV 6/6 HIGH (trails 9.7–16.8 s);
invalid-language PV caps LOW INCONCLUSIVE. References re-classified here:
SEQSTEP3-S11 λ1 PV valid caps 12/12 Type-A HIGH — trimming halved the count,
not the type.

## C6. Verdict — does trimming carry the caps cure to step 3?

| §49/§37-analog quantity | result | bound | verdict |
|---|---|---|---|
| DE retention vs SEQTRIM parent | −0.0017, CI-up +0.0064 | point ≤+0.015, CI-up ≤+0.020 | **PASS** |
| DE cumulative vs DEACQ / λ1 anchors | +0.0004 (up +0.0084) / +0.0009 (up +0.0086) | same analog | **PASS — no ratchet** |
| ES retention vs SEQTRIM / λ1 anchor | −0.0001 (up +0.0090) / +0.0037 (up +0.0128) | same analog | **PASS** |
| PT acquisition | 0.2267 mean-utt; within 0.05 of floor ✓; vs FS0 −0.1374 CI<0 ✓; vs PTACQ −0.0002 ∋0 | §39 gate form | **PASS** |
| PV macro vs SEQTRIM / vs SEQSTEP3-L1 | CI-up +0.0167 / +0.0065 | CI-up ≤ +0.020 | **PASS / PASS** |
| PV caps valid-only | **6** (TRIM 0; SEQSTEP3-L1 12) | ≤3 | **FAIL-form vs parent (by 3); halved vs λ1 step-3** |
| ç recall (DE500) | 226/226 both rules | ≥0.95 | **PASS** |

**Answer: PER yes, caps-cure no.** Trimming carries DE/ES retention
(cumulative, no ratchet vs either anchor), PT acquisition to direct level,
and PV PER (repairing the untrimmed s11 step-3 macro failure) through step
3 — every PER leg passes its analog bound. But the step-2 caps cure
(valid-only 0) does **not** survive step 3: 6 valid caps vs the parent's 0
exceeds the ≤3 form by 3 items, even though it halves the untrimmed λ1
step-3's 12. Evidence class: MEASURED on this single s11 chain. Scope:
(i) retention CIs straddle 0 — within-bounds, not equivalence; (ii) the
PT-vs-λ1-step3 gap bundles parent lineage with trimming (§C3); (iii) DE
caps 6/100 and PT caps 4/100 are real item-level Type-A costs inside clean
PER numbers; (iv) §39 nasal-cell block and §49 diagnostic label unchanged —
no promotion follows from this readout.

---

# D. NOT verified / limits (all readouts)

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec domain
  gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** initial label-only read at 19:28Z (§0) plus
  `recognition.complete` markers verified present for every file read.
  Entry-level PASS timestamps for PROP10 E/PV-SCORE and STEP3TRIM PT/PV-SCORE
  (the four late entries) were not re-read after the wait-check — completion
  is verified by files/markers, not by re-read queue fields. Checkpoint
  hashes beyond config parentage not re-verified (parent shas read from each
  arm's config; COV25/PROP10 pool manifests hashed in place this pass;
  STEP3TRIM replay/donor manifest shas taken from its config
  `manifests_sha256`, files not independently hashed).
- **Single s11 chains.** Every parity statement is retention *within the
  §37/§53 bounds*; CIs straddle 0 wherever parity is claimed and equivalence
  is established nowhere. §37-family s23 confirmations remain owed before
  any promotion use. A's "no advantage" is bounded by CI width (n=100 DE
  units resolves ~±0.006), stated in §A2.
- **ES legs:** family form is pooled PER; mean-utterance values are reported
  alongside everywhere (A/B pass both forms; C's absolute ES pooled 0.0953
  is a retention readout, §C2 note).
- **ç legs:** eval100 recall only (296 tokens: 226 ç read = selected in all
  three arms); x FA counts at n=70 carry no verdict by design (cxreview).
  EXP-scale FA cells were not run on these generations. The deployed
  `identity_calib.py` copy used for apply (worker `~/upb/experiments/r9/next/`)
  was not re-hashed this pass (local copy sha `4a9628a7…`; trimprop verified
  local≡worker identity earlier on 2026-12-18).
- **Caps Type-A** legs reuse triage v2 thresholds verbatim (disclosed
  operators; per-item continuous metrics in the caps CSVs);
  invalid-language caps (yo/hi/rw) are LOW-quality/INCONCLUSIVE everywhere.
- **Pool prompt-drops:** per-row drop lists are not exported by the trainer;
  per-language attribution is config effective counts minus in-place-counted
  pool-file counts (A/B). The mechanism identification is code-read
  (acquire3 `assign_independent_prompts`, as in trimprop B1).
- **PT floor** 0.223–0.229 taken from §39's statement; its underlying
  real-speech receipt was not located/re-derived here (measured PTACQ11
  pooled 0.2255 on the same panel is corroboration, not the floor).
- Worker scratch `/tmp/covprop20261218/` on dgx/dgx2 (scripts, mirror copies,
  token extracts `gen_*.jsonl`) left in place for reproducibility; nothing
  outside scratch + this dir was written. No commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/covprop20261218/` (scripts + cx chain copies from
this repo, SHA-256 verified identical to local: `analyze_covprop.py
8d3da8d1…`, `caps_typea.py 63ccd0a7…`, `make_panels.py d34fd0b2…`,
`contrast_export.py 8c029a0b…`, `calib_codec_de_cx.json ee3ab2b5…`,
`calib_de_cx.json 4c1b232e…`). Cross-worker copies (§0) hash-verified at all
three points. One wait: sleep 300 s (≤600 s bound) + single label-only
presence check at 19:41:43Z; no manual scoring. Outputs were fetched and
split per arm locally by `organize_outputs.py` (row filters only).

```
# dgx2 (A+B): run 1 (COV25 complete; PROP10 DE/ES) then final run (PROP10 PV in)
~/fable-upb-staging/cpu.sh analyze_covprop.py spec_dgx2.json nc1mirror outAB[2]
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py paired_stit_AB1.json \
  covDE_vs_parent=... covDE_vs_prop=... covES_vs_prop=... \
  p10DE_vs_parent=... p10DE_vs_prop=... p10ES_vs_prop=...
PYTHONPATH=... paired_recognition.py paired_stit_AB1_pv.json covPV_vs_prop=... covPV_vs_parent=...
PYTHONPATH=... paired_recognition.py paired_stit_AB2_pv10.json p10PV_vs_prop=... p10PV_vs_parent=...
PYTHONPATH=... caps_typea.py --worker dgx2 --spec spec_caps_dgx2.json \
  --nc1 /tmp/covprop20261218/nc1mirror --out caps_dgx2.csv
# ç DE500 for COV25 + PROP10 (make_panels gen → contrast_export → identity_calib apply ×2 rules)

# dgx (C): run 1 (DE/ES) then final run (PT/PV in)
~/fable-upb-staging/cpu.sh analyze_covprop.py spec_dgx.json nc1mirror outC[2]
PYTHONPATH=... paired_recognition.py paired_stit_C1.json \
  s3tDE_vs_trim=... s3tDE_vs_parent=... s3tDE_vs_l1=... s3tES_vs_trim=... s3tES_vs_l1=...
PYTHONPATH=... paired_recognition.py paired_stit_C2.json \
  s3tPT_vs_s3l1=... s3tPT_vs_ptacq=... s3tPT_vs_ptfs0=...
PYTHONPATH=... paired_recognition.py paired_stit_C2_pv.json \
  s3tPV_vs_trim=... s3tPV_vs_s3l1=... s3tPV_vs_l1=...
PYTHONPATH=... caps_typea.py --worker dgx --spec spec_caps_dgx.json \
  --nc1 /tmp/covprop20261218/nc1mirror --out caps_dgx.csv
# ç DE500 for STEP3TRIM (same chain)
```

Notes: A/`paired_stit_dees.json` and B/`paired_stit_dees.json` are identical
copies of the single dgx2 run-1 STIT file (it contains both arms' DE/ES
contrasts: keys `covDE_*`, `covES_*`, `p10DE_*`, `p10ES_*`). Per-arm PV STIT
files are separate (`A/paired_stit_cov25_pv.json`,
`B/paired_stit_prop10_pv.json`). Token-level extracts (`gen_*.jsonl`)
remained in worker scratch; reproducible from the commands above.
