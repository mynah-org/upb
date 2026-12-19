# SEQSTEP3TRIM17P-S23 paired readout — CPU only (2026-12-19)

Paired readout of SEQSTEP3TRIM17P-S23 (dgx): the step-3 TRIM lineage
(DE→ES→PT from SEQTRIM-S23) with the prompt-aware ~17% compressed trimmed
replay pool (effective 481 predicted in `reviews/20261218_trim17prep/`),
§55 / Neon Q4 step-3 validation of the compressed pool, seed-23
replication. Mirrors `reviews/20261218_trim17pread/REPORT.md` §A
(SEQSTEP3TRIM17P-S11) table-for-table and gate-for-gate, with the DE
gate-sensitivity companion of `reviews/20261218_trim2s23prop17/`
(deanomaly forms) and the PV caps-by-generation-seed split of
`reviews/20261218_multiseedread/`. No GPU job queued; no queue entry
created or modified; no manual scoring (every recognition file used here
was produced by a queue entry and read here — §0). All analysis Python
ran on dgx via `~/fable-upb-staging/cpu.sh` (the `$STAGE` root; the
`$STAGE` alias is unset there) after `cd ~/upb && . standalone/env.sh`.
Worker writes were scratch only (`/tmp/trim17ps23_20261219/` on dgx; left
in place for reproducibility). Scripts copied to scratch were SHA-256-
verified identical to the local copies (§Appendix). Cross-worker baseline
copies (dgx2→dgx for the PT direct/control references) were
hash-verified identical at source, locally, and at destination (§0).
Deliverables in this dir: this report; scripts `analyze_trim17pread.py`
(verbatim copy of `reviews/20261218_trim2prop10p/analyze_trim2prop10p.py`
via `reviews/20261218_trim17pread/`),
`caps_typea.py` / `make_panels.py` / `contrast_export.py` /
`calib_de_cx.json` / `calib_codec_de_cx.json` (verbatim copies),
`de_gate_sensitivity.py` (adapted from
`reviews/20261218_trim17pread/de_gate_sensitivity.py`, forms verbatim;
arms repointed to S23 plus the S11 cross-seed arm),
`pv_caps_by_seed.py` (adapted from
`reviews/20261218_trim17pread/pv_caps_by_seed.py`; arms repointed to S23
plus the S11 cross-seed arm), `organize_outputs.py` (adapted arm filter),
`spec_dgx.json`, `spec_caps_dgx.json`; full worker summary
`summary_dgx.json`, full caps file `caps_dgx_full.csv`, STIT paired JSON
`paired_stit_dgx.json` and top-level `out_*.csv` at top level; per-arm
outputs under `A/` (SEQSTEP3TRIM17P-S23): `summary.json` (copy of the
worker summary), `unpaired.csv`, `paired_de/es/pt/pv.csv`,
`telemetry_rows.csv`, `caps.csv`, STIT paired JSON copy, ç apply JSONs
and gen summary, `de_gate_trim17p23.json`, `de_gate_sensitivity.csv`,
`de_anomaly_target.csv`, `pvseed_trim17p23.json`, `pv_per_seed_arm.csv`,
`pv_per_seed_language.csv`, `pv_capped_items_by_seed.csv`,
`pv_item_caps_matrix.csv`, `pv_per_validation.csv`. Per-arm filtering is
mechanical row selection by `organize_outputs.py`, no recomputation.

**Status: PROVISIONAL.** Single-seed (train s23) screen on its
preregistered panels (§53–§55; §37-family bounds are the preregistered
gate form for this family, applied to step 3 by analogy as in the s11
step-3 readouts). Headline answer, stated up front:

- **The compressed trimmed pool does NOT hold at step 3 as a package at
  s23 either — but on different legs than at s11.** DE gated retention
  **FAIL** (vs parent +0.0120, CI-upper +0.0302 / STIT +0.0298 > +0.020;
  vs step-0 anchor +0.0092, CI-upper +0.0272), ES absolute PER **FAIL on
  both forms** (pooled 0.1009 / mean-utt 0.1056 > 0.095) although ES
  paired retention passes its analog bound. PT §39-form PASS, ç recall
  PASS both rules (225/226), PV macro PASS (CI-upper +0.0145 own /
  +0.0158 STIT ≤ +0.020), and PV caps PASS pooled (2) and per-seed
  (1@11 + 1@29). **The s11 PV-macro FAIL (+0.0239 CI-upper) does NOT
  replicate at s23**; the s11 DE thin PASS and ES absolute PASS do not
  either. Filed legs flip between the two seeds while every cross-seed
  checkpoint contrast straddles 0 — form verdicts stand per seed,
  seed-general claims are INCONCLUSIVE at n=1 seed pair (§A6).

## 0. Scoring state, wait-check, cross-copy hashes

Label-only queue reads from dgx `~/upb-runtime/queues/standalone.json`:

- **Initial read (2026-12-19 ~00:34Z):** SEQSTEP3TRIM17P-S23 (dgx)
  TRAIN/DE500-GEN+SCORE/ES500-GEN+SCORE/PT500-GEN PASS, PT500-SCORE
  RUNNING, PV500-GEN/SCORE PENDING. (Tasking said all PASS except PV
  SCORE finishing ~00:40 UTC; at the first read PT SCORE was still
  running and finished 00:34:47Z.)
- **Wait-check (the single allowed one, ≤600 s bound):** one sleep of
  600 s, then a label read at **~00:49Z**: **all 9 entries PASS** —
  TRAIN 00:16:38Z, DE500-GEN 00:19:58Z, DE500-SCORE 00:22:45Z,
  ES500-GEN 00:25:45Z, ES500-SCORE 00:28:20Z, PT500-GEN 00:31:49Z,
  PT500-SCORE 00:34:47Z, PV500-GEN 00:38:42Z, PV500-SCORE
  **00:40:59Z** (matching the tasking's ~00:40 UTC). The first attempt
  of that read used a wrong entry-id substring and matched no rows; the
  corrected read seconds later is the one recorded here — same single
  wait-check, no repeated polling. (During DE-side setup at ~00:35Z the
  PT/PV preserve dirs were listed once by `ls`/`test` — PT
  `recognition.complete` present, PV dir present; queue labels
  themselves were taken only at the two reads above.) DE/ES/PT
  recognition docs are COMPLETE; PV docs are PARTIAL in the usual
  hi/rw/yo-invalid form (all baselines likewise). Every native
  recognition file read here carries its `recognition.complete` marker
  on dgx (verified by listing this pass, including the sources of the
  copied baselines on dgx2 below); the family analyzer's `missing` list
  is empty. No manual scoring, no generation repeated.

Cross-copy hashes (SHA-256, identical at dgx2 source / local staging /
dgx scratch destination): PTACQ-S11 PT recognition
`3e1182ff4fbedb61c726d05f25e70851209a5748eb042b8fda1a5af335b1d6d7`,
PTFS0-S11 PT recognition
`dfa59ad074dd62b820cb87a991c01daf7cdb9d200d78fafc655120bdfea0f30b`
— each matching the values on record in trim17pread §0. The mirror
root (`/tmp/trim17ps23_20261219/nc1mirror/`) holds symlinks to the
deployed tree for the native dgx arms and the two verified copies
above, so the PT numbers are bit-identical to running them on dgx2.

Manifests hashed **in place** this pass (dgx): compressed trimmed pool
`staging-trim17p/replay_dees_trim17p.jsonl` (511 lines)
`12a3446de856a4b3e71418485cf479e9ec13f20ed58aa7667ec6dbf010fd4de1`,
trimmed PT donor `staging-trim4/pt_dose/R1.jsonl` (196 lines)
`42e17ef4e82f9b7573b8c7bba82e998ced912f40682ce591b6a2f3fb6eeebb18`,
full trimmed replay `staging-trim3/replay_dees_trim.jsonl`
`b745ae4ed6b7ebb653f7a4ac83975e8993350db413d28fe553b46f7e160cbd2a` —
each identical to the corresponding arm config's `manifests_sha256`
(§A1) and to the hashes recorded in trim17prep §3 / trim17pread §0.

---

# A. SEQSTEP3TRIM17P-S23 — step-3, trimmed PT donor + prompt-aware 17% compressed trimmed replay (dgx, §55)

Arm: third cumulative step DE→ES→PT from the trimmed step-2 parent
SEQTRIM-S23 (parent sha `8ed03fa4…`), λ_vel=1.0 recipe, PT donor
**trimmed** (identical manifest to SEQSTEP3TRIM2-S23), replay = the
prompt-aware compressed trimmed DE+ES+PV pool
(`staging-trim17p/replay_dees_trim17p.jsonl`). Contrasts: retention vs
step-2 parent SEQTRIM-S23; cumulative anti-ratchet anchor DEACQ-S23
(step-0) for DE per §53; PT vs §39 floor/FS0, vs PTACQ direct, vs
SEQSTEP3TRIM2-S23 (full pool, same seed) and cross-seed vs
SEQSTEP3TRIM17P-S11 (descriptive); PV vs SEQTRIM parent (primary), vs
SEQSTEP3TRIM2-S23 and vs DEACQ-S23 (descriptive), and cross-seed vs
SEQSTEP3TRIM17P-S11 (descriptive). Vs SEQSTEP3TRIM2-S23 the **only**
config difference is the replay manifest/effective counts (§A1) — a
single-variable compression contrast on this chain.

## A1. Config verify (from `SEQSTEP3TRIM17P-S23/train/config.json`, this run)

| field | TRIM17P-S23 actual | simulated / predicted (trim17prep §3) | full-pool reference (SEQSTEP3TRIM2-S23) |
|---|---|---|---|
| parent | `SEQTRIM-S23/train/checkpoint_000500.pt`, EMA, sha **`8ed03fa4…`** (full `8ed03fa4dc868d33c0ac2d51efdf52c6c1b4d475f1fa21dfc7d08f462523db85`, config-read) | `8ed03fa4…` ✓ | identical ✓ |
| `replay_rows` (trainer-effective) | **481** | **481 ✓ exact** | 2824 |
| `replay_rows_by_language` | cs58 **de82** en56 **es41** hi48 it64 sw61 xh12 yo59 | targets hit exactly, incl. **de 82 / es 41** ✓ | cs340 de484 es241 … |
| pool file | `staging-trim17p/replay_dees_trim17p.jsonl`, **511 lines**, sha **`12a3446d…`** (hashed in place) | 511 rows, same sha ✓ | `staging-trim3/replay_dees_trim.jsonl` sha `b745ae4e…` |
| `dropped_prompt` | **[2, 0, 30, 0]** | **30 ✓ exact** at index 2 (simulated split de13/es9/it8 — §C) | [2, 0, 1, 0] |
| `donor_rows` / language | **194** / pt | trimmed donor ✓ | 194 / pt (identical) |
| donor manifest | `staging-trim4/pt_dose/R1.jsonl` (196 lines), sha **`42e17ef4…`** (hashed in place) | trimmed PT donor, same sha ✓ | identical file, same sha ✓ |
| `donor_seconds` | **2820.604** | identical to STEP3TRIM2 trimmed donor ✓ | 2820.604 |
| λ_vel / null / eos / z | 1.0 / 0.0 / 0.01 / 0.0 | ✓ | identical ✓ |
| share / seed / steps | 0.25 / 23 / 500 | ✓ | identical ✓ |

So the trainer-config effective counts match the trim17prep simulation
**exactly** (481 effective; de 82, es 41; `dropped_prompt[2]` = 30 of
511 pool rows), as they did at s11: the simulation's second trainer
confirmation, now at seed 23. Vs SEQSTEP3TRIM2-S23 only the replay
manifest and its effective counts differ (481 vs 2824 rows; donor
manifest, parent, recipe, seed, steps identical) — §§A2–A5's
STEP3TRIM2 contrasts are the compression treatment effect at step 3 on
this chain. Telemetry (context, MEASURED): late (step ≥50) median
`anchor_vel_weighted_ratio` 0.01237 (TRIM17P-S23) vs 0.00896 (TRIM23
parent) — same λ, higher realised ratio on the smaller pool, the same
pattern as at s11 (0.01164 vs 0.00781) and in the PROP family.

## A2. Paired retention vs step-2 parent + cumulative anchor (§53 anti-ratchet)

| panel | contrast | TRIM17P-S23 mean PER (pooled) | baseline mean PER (pooled) | paired Δ 95% CI (own boot, 20000) | STIT CI | caps TRIM17P/base |
|---|---|---|---|---|---|---|
| DE500 | vs SEQTRIM-S23 (step-2 parent) | 0.0958 (0.0879) | 0.0838 (0.0811) | **+0.0120 [−0.0011, +0.0302]** | +0.0120 [−0.0012, +0.0298] | 5 / 4 |
| DE500 | vs DEACQ-S23 (step-0 anchor) | 0.0958 (0.0879) | 0.0866 (0.0822) | **+0.0092 [−0.0038, +0.0272]** | +0.0092 [−0.0037, +0.0265] | 5 / 3 |
| DE500 | vs SEQSTEP3TRIM2-S23 (full pool, descriptive) | 0.0958 (0.0879) | 0.0845 (0.0817) | +0.0113 [−0.0022, +0.0294] | +0.0113 [−0.0022, +0.0291] | 5 / 5 |
| DE500 | vs SEQSTEP3TRIM17P-S11 (cross-seed, descriptive) | 0.0958 (0.0879) | 0.0924 (0.0852) | +0.0034 [−0.0090, +0.0170] | +0.0034 [−0.0089, +0.0165] | 5 / 2 |
| ES500 | vs SEQTRIM-S23 (step-2 parent) | 0.1056 (0.1009) | 0.0966 (0.0948) | **+0.0090 [−0.0000, +0.0180]** | +0.0090 [+0.0001, +0.0180] | 0 / 0 |
| ES500 | vs SEQSTEP3TRIM2-S23 (full pool, descriptive) | 0.1056 (0.1009) | 0.1019 (0.0981) | +0.0037 [−0.0044, +0.0120] | +0.0037 [−0.0043, +0.0123] | 0 / 0 |

Units 100, coverage 1.000 throughout. Reading (MEASURED):

- **DE retention vs parent: FAIL on the preregistered mean-utterance
  gated form** — point +0.0120 ≤ +0.015 ✓ but **CI-upper +0.0302 (own) /
  +0.0298 (STIT) exceeds +0.020 by 0.0102 / 0.0098**; both bootstraps
  agree (sign p = 0.235 STIT; W/T/B better/tied/worse 37/14/49). The
  cumulative step-0 anchor contrast also fails on the gated form:
  +0.0092, CI-upper +0.0272 / +0.0265 (exceeds by 0.0072 / 0.0065). Both
  CIs straddle 0 — the leg fails on its bound form, not on a nonzero
  point claim; no equivalence is established in either direction
  (§A2.1 for the non-gating analogs, which pass but rescue nothing).
- **ES retention vs parent: PASS on the paired analog bound** (point
  +0.0090 ≤ +0.015, CI-upper +0.0180 ≤ +0.020; own CI-lo −0.00003, STIT
  lo +0.0001 with sign p = 0.0246 — the interval essentially touches 0).
  **But the ES absolute level fails both forms**: pooled 0.1009 (exceeds
  0.095 by 0.0059) / mean-utt 0.1056 (by 0.0106) — as at STEP3TRIM2-S23
  (trim2s23prop17 §A2), and unlike TRIM17P-S11 where both forms passed.
  The paired leg is a within-seed retention statement; the absolute leg
  is the §37 acquisition form. Both are stated in §A6 and must not be
  conflated.
- Vs the full trimmed pool, DE +0.0113 ∋ 0 and ES +0.0037 ∋ 0
  descriptively — no measurable compression cost in point terms, and no
  equivalence (DE CI reaches +0.0294). Note the gated-leg asymmetry:
  the full pool's DE vs parent was a clean PASS at s23 (+0.0007,
  CI-upper +0.0098, trim2s23prop17 §A2), the compressed pool's is a FAIL
  on the same parent/panel — a descriptive contrast straddling 0 does
  not erase an as-written gated flip. DE caps 5/100 vs TRIM 4, DEACQ 3,
  STEP3TRIM2 5 (§A5).

### A2.1 DE gate-form sensitivity (non-gating analogs) + the anomaly item

The gated mean-utterance form **stands as written** above. Per the
Neon Q3 companion (deanomaly / trim2s23prop17 §A2.1 conventions,
B=20,000, seed 20261218; `A/de_gate_sensitivity.csv`), pooled /
trimmed / winsorized / clipped forms are **labelled non-gating
analogs**, reported as sensitivity context only:

| contrast | form | point Δ | 95% CI | analog reading |
|---|---|---|---|---|
| vs SEQTRIM-S23 parent | **mean-utt (preregistered, gated)** | **+0.0120** | [−0.0012, +0.0301] | **FAIL (gated)** |
| vs SEQTRIM-S23 parent | pooled (1048 vs 966 edits / 11918) | +0.0069 | [−0.0029, +0.0167] | pass-analog |
| vs SEQTRIM-S23 parent | trimmed 5% / winsorized 5% / clip@1.0 | +0.0047 / +0.0054 / +0.0120 | CI-up +0.0122 / +0.0147 / +0.0301 | pass-analog / pass-analog / fail-analog |
| vs SEQTRIM-S23 parent | mean-utt excl. target (n=99, LOO) | +0.0128 | [−0.0002, +0.0308] | sensitivity only (still fails) |
| vs DEACQ-S23 anchor | **mean-utt (preregistered, gated)** | **+0.0092** | [−0.0039, +0.0271] | **FAIL (gated)** |
| vs DEACQ-S23 anchor | pooled | +0.0057 | [−0.0032, +0.0154] | pass-analog |
| vs DEACQ-S23 anchor | winsorized 5% / trimmed 5% | +0.0023 / +0.0007 | CI-up +0.0125 / +0.0093 | pass-analog |
| vs SEQSTEP3TRIM2-S23 (descriptive) | pooled | +0.0062 | [−0.0032, +0.0162] | ∋ 0 |
| vs SEQSTEP3TRIM17P-S11 (cross-seed, descriptive) | mean-utt / pooled | +0.0034 / +0.0027 | [−0.0090, +0.0167] / [−0.0077, +0.0127] | ∋ 0 both |

The anomaly item behind the s11 STEP3TRIM2 loop unit
`de__5283_4428_000564` (14 phones, PER 3.143 loop at s11) reads
**PER 0.1429** (2 edits, hyp 14 phones, 28 frames, not capped) in
TRIM17P-S23, vs 0.2143 in TRIM23 and DEACQ-S23, 0.0000 in
SEQSTEP3TRIM2-S23 and 0.2143 in TRIM17P-S11 (`A/de_anomaly_target.csv`,
MEASURED). Panel loop counts in the candidate are **PER>1 units 0,
hyp_len>2×ref_len units 0** — the s11 loop does not recur at s23 in
either trimmed arm. The gated failure is therefore **not** carried by
the anomaly item (excluding it leaves +0.0128, CI-up +0.0308, §A2.1
table) nor by any loop unit: the largest single-unit deterioration vs
TRIM23 is a different item, `de__5244_11039_000114` (+0.711; candidate
PER 1.000, 38 edits/38 ref, vs parent 0.289 — 0.0071 of the +0.0120
mean Δ; it is also the candidate's one AMBIG/LOW DE cap, §A5). The
5%-trimmed/winsorized analogs pass because they down-weight that tail;
the 1%-trimmed analog still fails its CI-up (+0.0246), and
per-clip@1.0 is identical to the gated form here (no PER>1 unit to
clip). The gated-form CIs from this sensitivity script agree with the
family analyzer's to ≤0.0002 (bootstrap seed/method only). **No analog
form is promoted over the gated form**: the DE leg fails as written,
and the analogs are context showing the failure is tail-sensitive
rather than broad-based sign-consistent degradation (sign p = 0.235;
49 worse / 37 better units).

## A3. PT acquisition (vs floor/FS0, vs direct, vs full trimmed pool, cross-seed)

TRIM17P-S23 PT500: pooled PER **0.2389**, mean-utterance **0.2408**, caps
**1/100**, valid, COMPLETE. References measured here on native /
hash-verified copy files: SEQSTEP3TRIM2-S23 (full pool) pooled 0.2491 /
mean-utt 0.2488, caps 0; PTACQ-S11 direct pooled 0.2255 / mean-utt
0.2268, caps 1; PTFS0-S11 control pooled 0.3654 / mean-utt 0.3640, caps
3; SEQSTEP3TRIM17P-S11 pooled 0.2332 / mean-utt 0.2320, caps 0;
real-speech floor **0.223–0.229** from §39's statement (underlying
receipt not re-derived here — NOT verified beyond §39; PTACQ's measured
0.2255 on the same panel is corroboration, not the floor itself).

| contrast (paired, 100/100, coverage 1.000) | Δ mean PER 95% CI (own) | STIT CI | caps TRIM17P-S23/ref |
|---|---|---|---|
| vs SEQSTEP3TRIM2-S23 (full pool, single-variable compression) | **−0.0081 [−0.0213, +0.0049]** | −0.0081 [−0.0215, +0.0051] | 1 / 0 |
| vs PTACQ11 direct reference | **+0.0139 [+0.0003, +0.0274]** | +0.0139 [−0.0003, +0.0272], sign p = 0.0073 | 1 / 1 |
| vs PTFS0 control | **−0.1233 [−0.1418, −0.1048]** | −0.1233 [−0.1421, −0.1045] | 1 / 3 |
| vs SEQSTEP3TRIM17P-S11 (cross-seed, descriptive) | +0.0088 [−0.0028, +0.0199] | +0.0088 [−0.0028, +0.0198] | 1 / 0 |

Reading (MEASURED):

- **§39 acquisition gate form: PASS.** PT PER within 0.05 of floor:
  mean-utt 0.2408 ≤ 0.223+0.05 = 0.273 (margin 0.0322; pooled margin
  0.0341). Paired vs FS0 CI entirely below 0 (−0.1233) ✓. (Caps 1/100
  here vs 0/100 at s11 and in the full pool at both seeds — item-count
  context, §A5; the §39 form as applied in this family is the PER/floor
  + FS0 form.)
- **Compression costs no measurable PT PER at s23 either:** the
  single-variable contrast vs the full trimmed pool is −0.0081 with
  CI ∋ 0 (benefit/harm of compression bounded by [−0.0213, +0.0049] —
  a small-difference statement, not equivalence). Vs PTACQ direct the
  own CI just excludes 0 (+0.0139 [+0.0003, +0.0274]) while the STIT CI
  just includes it ([−0.0003, +0.0272], sign p = 0.0073) — mean/sign
  tension at n=100, no superiority claim either form. Cross-seed vs
  TRIM17P-S11 is +0.0088 ∋ 0. PT acquisition to near-direct level is
  retained in point terms on the 481-row pool; the "to direct level"
  point statement is, as at STEP3TRIM2-S23, nominally above direct.

## A4. PV panel vs parent, vs full pool, vs anchor, cross-seed (macro + caps)

| contrast | macro Δ (own stratified) | STIT pooled-valid | caps valid TRIM17P-S23/base | caps all TRIM17P-S23/base |
|---|---|---|---|---|
| vs SEQTRIM-S23 (step-2 parent, valid 2) | **+0.0041**, CI-up **+0.0145** [−0.0065, +0.0145] | +0.0041 [−0.0075, +0.0158] | **2 / 2** | 13 / 13 |
| vs SEQSTEP3TRIM2-S23 (full pool, valid 4, descriptive) | +0.0054, CI-up +0.0183 [−0.0072, +0.0183] | +0.0054 [−0.0072, +0.0186] | 2 / 4 | 13 / 14 |
| vs DEACQ-S23 (step-0, valid 0, descriptive) | −0.0002, CI-up +0.0161 [−0.0169, +0.0161] | −0.0002 [−0.0170, +0.0166] | 2 / 0 | 13 / 12 |
| vs SEQSTEP3TRIM17P-S11 (cross-seed, valid 1, descriptive) | −0.0011, CI-up +0.0116 [−0.0140, +0.0116] | −0.0011 [−0.0142, +0.0121] | 2 / 1 | 13 / 3 |

Per-language valid Δ vs TRIM23 (12 units each, own boot): cs −0.0233
[own CI excludes 0; STIT t-interval includes 0], en +0.0144, it −0.0017,
sw −0.0070, xh **+0.0380 [CI excludes 0]**; STIT xh +0.0380
[+0.0081, +0.0679], sign p = 0.0215 — again the only per-language
interval excluding 0 on both methods, and the largest single
contributor to the macro point (+0.0076 of the +0.0041 macro Δ, partly
offset by cs −0.0047). Reading (MEASURED):

- **PV macro PER vs parent: PASS on the bound form.** CI-upper +0.0145
  (own stratified) / +0.0158 (STIT pooled-valid) ≤ +0.020 (margins
  0.0055 / 0.0042), both bootstraps agreeing; point +0.0041 well inside,
  CI ∋ 0 — within bounds, not equivalence. **This is the leg that
  failed at s11** (trim17pread §A4: +0.0107, CI-upper +0.0239 / +0.0246);
  descriptively the same pass-form holds vs the full pool (CI-up
  +0.0183 / +0.0186, CI ∋ 0) and vs the step-0 anchor. No
  superiority/cost-magnitude claim is made from the descriptive
  contrasts (all CIs ∋ 0); the gating statement is the vs-parent pass.
- **Caps: PASS on every form** (§A4.1 for the per-seed split). Pooled
  over the preserve's two generation seeds, valid caps **2** (it 1,
  sw 1 /24 items each) vs TRIM23 parent 2, STEP3TRIM2-S23 4, DEACQ-S23
  0 — at/under the ≤3 form with margin 1, and below the full pool's
  count on this chain (the full pool fails ≤3 pooled at s23, as in
  trim2s23prop17 §A4).

### A4.1 PV caps by generation seed (preserve seeds 11+29)

Preserve PV500 items carry generation seeds 11 and 29 (94 items/seed:
60 valid + 34 invalid; item sets and ordered lists identical across
seeds within every arm — MEASURED, `A/pvseed_trim17p23.json`; valid
languages = {cs,en,it,sw,xh} in all five sources; condition
`upb_true_cfg2` throughout). Per-seed valid caps, following
multiseedread's canonical split (MEASURED; `A/pv_per_seed_arm.csv`):

| arm | seed 11 valid caps | seed 29 valid caps | pooled (11+29) | seed-11 caps by lang | seed-29 caps by lang |
|---|---|---|---|---|---|
| **SEQSTEP3TRIM17P-S23 (candidate)** | **1/60** | **1/60** | **2/120** | it 1 | sw 1 |
| SEQTRIM-S23 (parent) | 1/60 | 1/60 | 2/120 | it 1 | xh 1 |
| SEQSTEP3TRIM2-S23 (full pool) | 0/60 | **4/60** | 4/120 | — | en 2, sw 1, xh 1 |
| DEACQ-S23 (anchor) | 0/60 | 0/60 | 0/120 | — | — |
| SEQSTEP3TRIM17P-S11 (cross-seed ref) | 1/60 | 0/60 | 1/120 | it 1 | — |

Candidate detail: the two valid caps are distinct items, one per seed —
`it__6380_5411_000045` at generation **seed 11** (PER 0.129, 240 frames)
and `sw__common_voice_sw_29791174` at generation **seed 29** (PER
0.083, 240 frames); both v2 Type-A `A_silent` HIGH (§A5); no valid item
caps at both seeds. Exact McNemar seed11-vs-29 on valid caps
(candidate): 1 vs 1 discordant, p = 1.0 — no seed effect resolvable at
these counts (`A/pvseed_trim17p23.json`). Pooled valid rate 2/120 =
1.67%, Wilson 95% CI [0.46%, 5.87%] (precision summary only; items×seeds
are not independent draws, per multiseedread's caveat). Per-seed PER
macros were validated exactly against each file's
`by_condition_language` pooled-seed PER (max abs diff **0.0** over all
arm×language cells, `A/pv_per_validation.csv`); per-seed macros
(descriptive; candidate 0.2361@11 / 0.2466@29 vs TRIM23 0.2374@11 /
0.2406@29) are not gated here — no per-seed paired PER test was tasked
or run.

**Caps verdict, both forms:** the historical pooled form (≤3 valid
caps over the preserve) passes at 2, and the per-seed form the tasking
invokes ("≤3 seed29-form"; cf. multiseedread form A, max ≤3 per seed)
also passes — seed 29 = **1** (margin 2 under the bound) and seed 11 =
1. Contrast STEP3TRIM2-S23's 0@11 + 4@29: fails the per-seed form at
seed 29 and the pooled form at 4. On this arm the caps leg is not the
binding constraint at step 3 under either counting convention; the
binding legs are DE retention (gated) and ES absolute level.

## A5. ç recall on DE500 wavs + Type-A caps

Same chain as trim17pread §A5 (`make_panels.py gen` join 100/100 →
`contrast_export.py --pairs "ç:x"` (coverage 296/296: 226 ç + 70 x) →
`identity_calib.py apply --one-vs-rest`, both calibrations). Recall
only is gated at n=226 ç (x FA at n=70 reported as counts, no verdict,
per cxreview):

| arm (DE500 gens) | rule | ç judged / read | recall | x judged (counts only) |
|---|---|---|---|---|
| **TRIM17P-S23** | real −3.8497 | **225/226** | **0.9956 PASS** | 4/70 |
| **TRIM17P-S23** | codec −3.7168 | **225/226** | **0.9956 PASS** | 2/70 |
| SEQSTEP3TRIM2-S23 (reference, trim2s23prop17 §A5) | real / codec | 224/226, 224/226 | 0.9912 | 2/70, 2/70 |
| SEQSTEP3TRIM17P-S11 (reference, trim17pread §A5) | real / codec | 224/226, 224/226 | 0.9912 | 2/70, 1/70 |

**ç recall PASS (≥0.95) under both rules**, one token under the full
denominator — the acquired ich-Laut survives three steps on the
compressed trimmed pool at seed 23. (The §A2.1 anomaly item reads PER
0.1429 in this arm with no loop units panel-wide, so the recall leg is
not carried by that unit either way; it is a selected-token
measurement.)

Type-A (`A/caps.csv`, v2 rule): TRIM17P-S23 DE caps **5**: 4 v2 Type-A
`A_silent` HIGH (trails 7.1–10.8 s, PERs 0.070–0.117) + 1 v2 AMBIG
`complete_short_trail_0.25_1.0s` LOW (`de__5244_11039_000114`, PER
1.000, trail 0.86 s — the §A2.1 top-deterioration item; counted in the
5, not in HIGH Type-A evidence); PT 1 cap v2 Type-A `A_silent` HIGH
(pt PER 0.197, trail 8.2 s); PV valid caps **2/2** v2 Type-A
`A_silent` HIGH (it PER 0.129 trail 8.5 s; sw PER 0.083 trail 14.7 s —
both HIGH, unlike the s11 candidate's single MEDIUM valid cap);
invalid-language PV caps (hi 1 v2 B `incomplete_scattered` LOW, yo 10
LOW). References re-classified here: SEQSTEP3TRIM2-S23 PV valid caps
4/4 v2 Type-A (3 HIGH + 1 MEDIUM xh PER 0.475), TRIM23 PV valid caps
2/2 v2 Type-A HIGH, TRIM23 DE caps 4/4 v2 Type-A HIGH,
SEQSTEP3TRIM2-S23 DE caps 5/5 v2 Type-A HIGH — compression/seed change
the cap *count*, not the cap *type* (silent-after-completion
EOS-margin failures throughout; the one AMBIG DE cap is the PER-1.0
item above).

## A6. Verdict — does the compressed trimmed pool hold at step 3 (s23), and vs s11 / vs the full pool?

| §49/§37-analog quantity | s23 result (this readout) | s11 result (trim17pread §A6) | bound | verdict s23 |
|---|---|---|---|---|
| DE retention vs parent (gated mean-utt form) | +0.0120, CI-up +0.0302 (STIT +0.0298) | +0.0067, CI-up +0.0187 | point ≤+0.015, CI-up ≤+0.020 | **FAIL by 0.0102 (own) — does not replicate s11 PASS** |
| DE cumulative vs step-0 anchor (gated form) | +0.0092, CI-up +0.0272 (STIT +0.0265) | +0.0089, CI-up +0.0194 | same analog | **FAIL by 0.0072 — does not replicate** |
| DE pooled/winsorized analogs (non-gating) | pooled +0.0069 CI-up +0.0167; wins5 +0.0054 CI-up +0.0147 | pooled +0.0033 CI-up +0.0119 | analog form | pass-analog (context only) |
| ES retention vs parent | +0.0090, CI-up +0.0180 | −0.0041, CI-up +0.0040 | same analog | **PASS-analog (replicates as a pass)** |
| ES absolute PER | pooled 0.1009 / mean 0.1056 | pooled 0.0914 / mean 0.0933 | ≤0.095 both forms | **FAIL both forms — does not replicate s11 PASS** |
| PT acquisition | 0.2408 mean-utt; within 0.05 of floor ✓; vs FS0 −0.1233 CI<0 ✓; vs full pool −0.0081 ∋0; vs PTACQ +0.0139 (own CI>0 / STIT ∋0) | 0.2320; vs full pool −0.0035 ∋0; vs PTACQ +0.0052 ∋0 | §39 gate form | **PASS** (caps 1) |
| PV macro vs parent | +0.0041, CI-up +0.0145 (STIT +0.0158) | +0.0107, CI-up +0.0239 (STIT +0.0246) | CI-up ≤ +0.020 | **PASS — s11 FAIL does not replicate** |
| PV caps valid-only, pooled (seeds 11+29) | **2** (TRIM23 2; full pool 4; anchor 0) | 1 (TRIM 0; full pool 3; anchor 1) | ≤3 | **PASS (replicates)** |
| PV caps valid-only, per generation seed | **1@11 + 1@29** (full pool 0@11 + 4@29) | 1@11 + 0@29 | ≤3 per seed (seed29-form) | **PASS both seeds (replicates)** |
| ç recall (DE500) | 225/226 both rules | 224/226 both rules | ≥0.95 | **PASS (replicates)** |

**Answer: no — not as a package at s23 either, and not on the same
legs.** The PT donor is trimmed and the replay pool is compressed to
481 effective rows (exactly as simulated, §A1); on this single-variable
chain the 481-row pool (vs the full trimmed pool's 2824) acquires PT to
near-direct level at no measurable PER cost vs the full pool
(−0.0081 ∋ 0), keeps ç at 225/226 under both rules, passes PV macro
and PV caps on every form (2 pooled; 1@11 + 1@29 — vs the full pool's
4 pooled / 4@29 FAIL), and passes ES paired retention — but **fails
the DE gated retention leg** (CI-up +0.0302 vs parent, +0.0272 vs
anchor; the failure is not the anomaly item, which reads PER 0.1429
with zero panel loop units, and not a loop artifact) **and the ES
absolute level on both forms**. Evidence class: MEASURED paired
contrasts on this single s23 chain (own bootstrap 20,000; STIT
cross-check 10,000 agreeing to ≤0.0013 on every gated CI-up).

**Cross-seed reading vs s11 TRIM17P (the tasked question).** The s11
package failed only the PV macro leg (+0.0107, CI-up +0.0239) and
passed DE thinly (+0.0187) and ES absolute. At s23 the PV macro leg
**passes** (+0.0041, CI-up +0.0145) — the s11 failure does **not**
replicate — while DE gated retention and ES absolute flip from PASS
(s11) to FAIL (s23). Direct cross-seed checkpoint contrasts are all
∋ 0: DE candidate23−candidate11 +0.0034 [−0.0090, +0.0170], PT +0.0088
∋ 0, PV macro −0.0011 [−0.0140, +0.0116]. So in form-verdict terms the
failures are seed-specific (each seed fails a different leg), but the
checkpoint-level cross-seed differences are indistinguishable at
n=100/60-unit resolution and the vs-parent legs also move with the
different parents (TRIM11 vs TRIM23): whether "the compressed pool
fails PV macro" or "fails DE retention" is a seed-23/seed-11 property
is **INCONCLUSIVE at n=1 seed pair** — what is MEASURED is that neither
seed passes the full package, and the binding leg is not stable across
seeds.

**Vs STEP3TRIM2-S23 (full pool: caps 4 FAIL, DE clean).** The
single-variable compression contrasts at s23 are all ∋ 0 in point
terms (DE +0.0113 [−0.0022, +0.0294]; ES +0.0037 ∋ 0; PT −0.0081
[−0.0213, +0.0049]; PV macro +0.0054 [−0.0072, +0.0183]) — no
measurable PER cost of compression on any panel, bounded at
≤ +0.0294 (DE) / +0.0183 (PV macro), not equivalence. But the gated
legs still flip against the compressed arm where the full pool
passes: full-pool DE vs parent PASS clean (+0.0007, CI-up +0.0098) vs
compressed FAIL (+0.0302), while PV caps go the other way (full pool
4 FAIL pooled and at seed29; compressed 2 PASS both forms). Compression
is therefore neither vindicated nor condemned by the descriptive
contrasts; as written, **each arm fails a different leg at s23**.

Scope: (i) every parity statement is within-bounds retention (CIs
straddle 0), equivalence established nowhere; (ii) margins — DE
CI-up breach 0.0102, ES absolute breach 0.0059/0.0106, PV macro margin
0.0055 — are single-chain, single-panel quantities; (iii) the PV
pass at s23 is xh-led in the opposite offsetting sense (xh +0.0380 the
only per-language CI excluding 0 on both methods; cs −0.0233 offsets);
(iv) §39 nasal-cell block and §49 diagnostic label unchanged — no
promotion follows from this readout, and on the DE gated and ES
absolute legs the form gates fail in any case.

---

# C. NOT verified / limits

- **No listening anywhere**; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec
  domain gap for the codec rule remains unmeasured (cxreview F5).
- **Queue states:** initial and wait-check label reads (§0; the
  wait-check's first read attempt matched no rows due to an entry-id
  substring slip and was corrected seconds later in the same check —
  recorded here for completeness); `recognition.complete` markers
  verified present this pass for every native file read and for the
  dgx2 sources of the copied PT baselines. Checkpoint hashes beyond
  config parentage not re-verified (parent shas read from each arm's
  config: TRIM17P-S23/TRIM23-parent `8ed03fa4…`, TRIM23's own parent
  `657efc17…`). PV recognition docs' PARTIAL status is the usual
  hi/rw/yo-invalid form, identical in all arms read.
- **Single s23 chain; n=1 seed pair for every cross-seed statement.**
  Cross-seed paired contrasts (DE +0.0034, PT +0.0088, PV macro
  −0.0011, all ∋ 0) compare two checkpoints on the same units and are
  descriptive, not gates. Form-verdict flips between seeds (PV macro
  FAIL→PASS; DE gated PASS→FAIL; ES absolute PASS→FAIL) are MEASURED
  per seed; any seed-property mechanism claim is INCONCLUSIVE/
  HYPOTHESIS. Every parity statement is retention *within the
  §37/§53 bounds*; CIs straddle 0 wherever parity is claimed and
  equivalence is established nowhere.
- **DE gated leg stands as written.** The mean-utterance form fails
  (point inside, CI-upper outside) on both bootstraps; pooled/
  winsorized/trimmed analogs and the leave-one-out row are labelled
  non-gating sensitivity context per the Neon Q3 companion and rescue
  nothing. The anomaly item and panel loop counts are MEASURED (item
  PER 0.1429, zero loop units); the largest single deterioration is a
  different item (`de__5244_11039_000114`, +0.711) — no attribution of
  any DE degradation to a recipe element is made from this readout.
- **ES legs are different forms, reported separately.** Paired
  retention PASS-analog (CI-up +0.0180; STIT sign p = 0.0246, interval
  touching 0) vs absolute FAIL on both pooled and mean-utt forms —
  the same split as STEP3TRIM2-S23 (§A2/§A6).
- **PV caps counting conventions are stated, not conflated.** The
  historical form in this readout family counts pooled preserve items
  (both generation seeds): candidate 2. The per-seed form (§A4.1)
  counts within each seed of 60 valid items: candidate 1@11 + 1@29.
  The candidate passes both (≤3); adopting either convention
  retroactively for other checkpoints is not done here. Pooled
  Wilson intervals treat items×seeds as independent and are precision
  summaries only.
- **ç legs:** eval100 recall only (296 tokens: 226 ç read = selected;
  recall 225/226 under both calibrations); x FA counts at n=70 carry
  no verdict by design (cxreview). EXP-scale FA cells were not run on
  these generations. The deployed `identity_calib.py` copy used for
  apply (worker `~/upb/experiments/r9/next/`, sha `4a9628a7…`,
  verified this pass) matches the local copy used in prior readouts.
- **Caps Type-A** legs reuse triage v2 thresholds verbatim (disclosed
  operators; per-item continuous metrics in the caps CSVs);
  invalid-language caps (rw/yo/hi) are LOW-quality/INCONCLUSIVE
  everywhere. The candidate's PV valid caps are both HIGH quality;
  its one AMBIG DE cap (PER 1.000) is LOW and counted in the DE
  item count, not in HIGH Type-A evidence. Per-seed PV macro PERs in
  §A4.1 are descriptive (no per-seed paired PER inference was tasked
  or run); the pooled-seed PER recomputation validates exactly (max
  diff 0.0).
- **Pool prompt-drops:** per-row drop lists are not exported by the
  trainer. The total `dropped_prompt[2]` = 30 and the per-language
  effective counts match the trim17prep simulation exactly; the
  per-language drop split (de13/es9/it8) is the simulation's, carried
  by the pool file's hash identity with the prep pool (§0), not a
  trainer-exported per-row record this pass.
- **PT floor** 0.223–0.229 taken from §39's statement; its underlying
  real-speech receipt was not located/re-derived here (measured
  PTACQ11 pooled 0.2255 on the same panel is corroboration, not the
  floor).
- **Bootstraps:** family analyzer own-boot 20,000 reps, seed 20261217
  (sequential over pairs, as in every prior readout of this family;
  the two cross-seed descriptive pairs are last in the pair lists);
  STIT cross-check 10,000 reps (paired_recognition default); DE
  gate-sensitivity 20,000 reps, seed 20261218 (deanomaly conventions).
  Gated DE/PV forms agree to ≤0.0013 between the two bootstraps.
- `pv_caps_by_seed.py` and `de_gate_sensitivity.py` (adapted) are new
  this pass and have no independent second-model review — status
  PROVISIONAL like the rest of this readout. Worker scratch
  `/tmp/trim17ps23_20261219/` on dgx (scripts, mirror, token extracts
  `gen_*.jsonl` / `genpanel_*.jsonl`) left in place for
  reproducibility; nothing outside scratch + this dir was written. No
  commits. No GPU queueing.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh`
# after `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx `/tmp/trim17ps23_20261219/` (scripts + cx chain copies from
this repo, SHA-256 verified identical to local: `analyze_trim17pread.py
8d3da8d1…` (verbatim trim2prop10p/trim17pread copy), `caps_typea.py
63ccd0a7…`, `make_panels.py d34fd0b2…`, `contrast_export.py 8c029a0b…`,
`calib_codec_de_cx.json ee3ab2b5…`, `calib_de_cx.json 4c1b232e…`,
`spec_dgx.json eb8980c7…`, `spec_caps_dgx.json 91bb402a…`,
`de_gate_sensitivity.py 554288b5…` (adapted this pass),
`pv_caps_by_seed.py 7cc8b3a9…` (adapted this pass; first dgx run hit a
docstring syntax slip in the adapted copy, fixed locally, re-copied and
hash-verified before the recorded run); deployed `identity_calib.py
4a9628a7…` and `paired_recognition.py d34bebee…` verified on dgx this
pass). Cross-worker copies (§0) hash-verified at all three points
(dgx2 source / local staging / dgx scratch). Manifests hashed in
place (§0). Queue labels: initial read ~00:34Z, single 600 s wait,
wait-check read ~00:49Z (§0); no manual scoring. Outputs were fetched
and split per arm locally by `organize_outputs.py` (row filters only;
`A/summary.json` is a mechanical copy of the worker summary).

```
# dgx (single arm): paired readout + DE gate sensitivity + PV caps by seed
#   + STIT cross-check + caps Type-A + ç DE500
~/fable-upb-staging/cpu.sh de_gate_sensitivity.py nc1mirror out/de_gate_trim17p23
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/exp/s1/de_dose/eval_manifest.jsonl \
  ~/upb-runtime/exp/nc1/SEQSTEP3TRIM17P-S23DE-EMA/gen_de500/wav genpanel_de500_trim17p23.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_de500_trim17p23.jsonl gen_de500_trim17p23.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name de_gen_trim17p_s23 \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out out/gen_de500_trim17p23.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  out/apply_de500_trim17p23_{real,codec}.json calib_{,codec_}de_cx.json "ç,x" \
  trim17p_s23=/tmp/trim17ps23_20261219/gen_de500_trim17p23.jsonl --one-vs-rest
sleep 600   # single wait-check (≤600 s bound), then label read ~00:49Z (§0)
~/fable-upb-staging/cpu.sh analyze_trim17pread.py spec_dgx.json nc1mirror out
~/fable-upb-staging/cpu.sh pv_caps_by_seed.py nc1mirror out/pvseed_trim17p23
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py out/paired_stit_dgx.json \
  t17p23DE_vs_trim=... t17p23DE_vs_deacq=... t17p23DE_vs_s3trim2=... t17p23DE_vs_s11=... \
  t17p23ES_vs_trim=... t17p23ES_vs_s3trim2=... \
  t17p23PT_vs_s3trim2=... t17p23PT_vs_ptacq=... t17p23PT_vs_ptfs0=... t17p23PT_vs_s11=... \
  t17p23PV_vs_trim=... t17p23PV_vs_s3trim2=... t17p23PV_vs_deacq=... t17p23PV_vs_s11=...
PYTHONPATH=... ~/fable-upb-staging/cpu.sh \
  caps_typea.py --worker dgx --spec spec_caps_dgx.json --nc1 nc1mirror --out caps_dgx_full.csv
```

Token-level extracts (`gen_*.jsonl`, `genpanel_*.jsonl`) remained in
worker scratch; reproducible from the commands above.
