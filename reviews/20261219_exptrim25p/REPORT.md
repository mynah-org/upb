# EXP274 ç|x contrast for the TRIM25P lineage (dgx2) + PV47 caps joint-gate baseline — CPU only (2026-12-19)

Two CPU-only readouts in one pass. No GPU job queued; no queue entry created or
modified; no manual scoring (every recognition file read here was produced by a
PASS queue entry — §0). Analysis Python ran on the workers via
`~/fable-upb-staging/cpu.sh` after `cd ~/upb && . standalone/env.sh`
(the `$STAGE` alias is unset there; `~/fable-upb-staging` is the deployed
staging root). Worker writes were scratch only
(`/tmp/exptrim25p20261219/` on dgx (B) and dgx2 (A+B copies), left in place for
reproducibility). Scripts copied to scratch were SHA-256-verified identical to
the local copies (§Appendix). Deliverables in this dir: this report;
`exptrim_sanity.py` (adapted from `reviews/20261218_trimprop/exp23_sanity.py`),
`pv47_joint.py` (new, adapted from `reviews/20261218_multiseedread/analysis.py`),
verbatim copies `sens_cx.py` / `contrast_export.py` / `make_panels.py` /
`calib_de_cx.json` / `calib_codec_de_cx.json`;
A/ (`exptrim_sanity.json`, `paired_stit_exp.json`, `gen_exp_*.summary.json`,
`apply_exp_{parent,arm}_{codec,real}.json`, `cx_sensitivity.csv`);
B/ (`per_seed_arm.csv`, `per_seed_language_valid.csv`, `pooled_caps.csv`,
`joint_gate.csv`, `itemset_checks.csv`, `item_seed_caps_valid.csv`,
`capped_items_any.csv`, `seed_effect_tests.csv`,
`replication_seed11_summary.csv`, `replication_seed11_items.csv`,
`per_validation.csv`, `summary.json`).

**Status: PROVISIONAL.** Both readout scripts are new adaptations by this
pass (no independent second-model review of the new code — §C). A is a single
train-seed (s23) EXP-scale cell on the TRIM lineage, using the ç|x chain as
independently reviewed in `reviews/20261218_cxreview/REPORT.md` §6 (recall
QUOTABLE; absolute FA quotable only under a preregistered locked rule on an
adequately sized panel — the EXP form locked in §49/step3readout §B) and
mirroring `reviews/20261218_step3readout/REPORT.md` §B /
`reviews/20261218_trimprop/REPORT.md` §C (EXP23). B measures the Neon-#12-Q3
joint caps form (`pooled ≤5/180 AND each-seed ≤3/60`,
`reviews/20261219_neon12/NEON_RAW12_20261219.txt` Q3) as a baseline on the
TRIM25P checkpoints, by the `reviews/20261218_multiseedread/REPORT.md` method;
it does not retroactively change any historical caps verdict.

Headline answers, stated up front:

- **A: YES — TRIM25P-S23 retains ç|x at EXP scale vs its step-2 parent
  SEQTRIM-S23.** Under the locked primary codec rule (−3.7168) both arms PASS
  the absolute EXP cell (parent ç 607/615, x 5/210; arm ç 606/615, x 5/210),
  both also pass under the real-rule sensitivity (parent x 10/210 at the
  bound; arm x 8/210), paired ΔFA = 0 tokens and Δrecall = −1 token
  (McNemar p = 1.0 both legs; all cluster-CI bounds well inside the cxreview
  §6.2 *proposed* paired bounds), and both absolute flips sit **below** the
  cxreview codec speaker-bootstrap interval, so the §6.3 proposed
  INCONCLUSIVE trigger is absent for both arms. The debit on this panel is
  cap-side (arm 13/274 vs parent 6/274 caps; paired PER Δ +0.0016 ns).
- **B: BOTH TRIM25P arms PASS the joint 3-seed caps gate, S11 at the pooled
  bound.** Valid caps over gen seeds {11,29,47}: S11 {2,1,2} = 5/180
  (2.78%, Wilson [1.19%, 6.34%]) — clause 1 passes with margin 0, clause 2
  worst-seed 2 (margin 1); S23 {1,1,1} = 3/180 (1.67%, [0.57%, 4.78%]) —
  margins 2 and 2. No valid item caps at ≥2 seeds in either arm (Jaccard 0
  for every seed pair — unlike STEP3TRIM2 in multiseedread). Seed-11
  replication of the G47 files against the baseline preserve is item-perfect
  (94/94 hyp/edits/frames, both arms).

## 0. Scoring state, provenance, cross-copy hashes

Label-only queue reads from dgx2 `~/upb-runtime/queues/standalone.json` and
dgx `~/upb-runtime/queues/standalone.json` (read 2026-12-19 ~06:48–06:55 UTC;
both workers' `date -u` agree):

- **A (dgx2): all four R entries PASS** — EXPTRIM23R GEN
  2026-12-19T06:31:37Z / SCORE 06:39:04Z; EXPTRIM25P23R GEN 06:47:50Z /
  SCORE PASS **06:55:29Z**. The arm SCORE was RUNNING at first check
  (06:48Z, only `recognition_input.json` present); the single allowed
  wait-check (label-only loop, 20 s cadence, ≤600 s bound, started
  06:49:29Z) found `recognition.json` (997,245 B) +
  `recognition.complete` at **06:55:29Z** — no manual scoring, no generation
  repeated (the earlier non-R EXPTRIM23/EXPTRIM25P23 GEN attempts FAILED with
  SCORE BLOCKED and were not used). Generation wavs 274/274 in both arms.
- **B: T25PV47 gens PASS on both workers** — dgx `SA-E1-DGX-T25PV47-S11`
  GEN 05:57:43Z / SCORE 05:59:53Z; dgx2 `SA-E1-DGX-T25PV47-S23` GEN
  05:57:55Z / SCORE 06:00:01Z. Baseline preserve PV500 entries PASS as
  recorded in trim25pread §0 (S11 SCORE 01:43:27Z dgx; S23 SCORE 01:51:03Z
  dgx2). No manual scoring.

Checkpoint identity (from each generation's `results.json` contract,
re-read this pass; weight-file bytes not re-hashed — §C):

| gens | checkpoint (EMA) | sha256 |
|---|---|---|
| EXPTRIM-S23R (A parent) | `SEQTRIM-S23/train/checkpoint_000500.pt` | `8ed03fa4dc868d33c0ac2d51efdf52c6c1b4d475f1fa21dfc7d08f462523db85` |
| EXPTRIM25P-S23R (A arm) | `SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt` | `e22565b791f9884b3e698b1d610108e6baab798fdbf0f50057c35ed00d374430` |
| SEQSTEP3TRIM25P-S11 PV500 + T25PV47-S11 (B) | `SEQSTEP3TRIM25P-S11/train/checkpoint_000500.pt` | `229dc6ab974f32d90da658977ef2baa0c5a2708af2ed8c4b83a1a8fa44b5934a` |
| SEQSTEP3TRIM25P-S23 PV500 + T25PV47-S23 (B) | `SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt` | `e22565b791f9884b3e698b1d610108e6baab798fdbf0f50057c35ed00d374430` |

So each B arm's three gen-seeds come from the one TRIM25P checkpoint
(verified per source), and the A arm checkpoint is the B S23 checkpoint.
The A parent sha is the SEQTRIM-S23 parent recorded in trim25pread §B1
(`8ed03fa4…` ✓). EXP panel `staging-exp/exp_de274.jsonl` on dgx2 sha256
`1880f62cc07ac55d317c72f19e9d8e542fc5746b0c901e7213515ac13b055bbd`;
all four EXP queue commands use it with eval preset `expde274`, EMA.

Cross-copy hashes (SHA-256): B S23 recognition files were copied
dgx2 → local transit (deleted after verification) → dgx scratch, hash-verified
identical at all three points: baseline PV500
`1e8689f67b2d799a477bd4dd599dfba652f188a3de5007122258981b83b03447`
(identical to the trim25pread §0 record ✓), T25PV47
`f27d2b314476f0ff136c8fe72e6bf47fb9853a1295bc53a71ff01cfc30146485`.
Native dgx B sources (from `B/summary.json`): S11 baseline
`577dddcaa6b5703f5d71bc59f7a8ae814c742674eebe1e9c1dd41e606a4f8ef2`,
S11 T25PV47 `5e9ec29978990a12464ad1aa5c5ede6d430bfabd1ac01e5d5ca2c31e177da095`.
A recognition files (dgx2): parent
`10f558769035ffefcccfe02cb8ea4e119ac74aefc3dd3005479d8d9c4611bb35`,
arm `ef03982281bff86e03adf73fb5bbcf9374c2c6fc6005517384545e0a6acbb90f`.
Every B number below was computed on dgx from native S11 files + the
hash-verified S23 copies, so it is bit-identical to computing natively.

---

# A. EXP ç|x contrast — TRIM25P lineage, seed-23 train (dgx2)

Arms/generations: parent **EXPTRIM-S23R-EMA** (SEQTRIM-S23 checkpoint, §0)
and arm **EXPTRIM25P-S23R-EMA** (SEQSTEP3TRIM25P-S23 checkpoint), both EMA,
on the locked EXP274 panel (274 files, cxreview §5/§6; panel sha §0).
Primary rule (locked prereg §49, as in step3readout §B / trimprop §C):
codec calibration `calib_codec_de_cx.json`, threshold **−3.7168**; real rule
−3.8497 as sensitivity. Absolute cell on EXP: recall ≥0.95 (≥585/615 ç) AND
FA ≤0.05 (≤10/210 x), judged on **selected** denominators (cxreview §6.4) —
read = selected on both arms here (§A2), so selected- and read-denominator
shares coincide numerically; both are reported in `cx_sensitivity.csv`.

## A1. Recognition sanity (both arms, 274 files)

Both arms COMPLETE, `de` valid, 274/274 items, coverage 1.000 vs each other,
0 only-one-side items (`A/exptrim_sanity.json`, `A/paired_stit_exp.json`).
Recognition items carry gen seed 11 in both arms (the `expde274` preset's
eval seed; train seed is 23 — the item `seed` field is the generation seed):

| arm | pooled PER | mean-utt PER | caps |
|---|---|---|---|
| EXPTRIM parent (SEQTRIM-S23 gens) | 0.0864 | 0.0900 | 6/274 |
| EXPTRIM25P arm (TRIM25P-S23 gens) | 0.0866 | 0.0916 | 13/274 |

Paired PER (arm − parent, 274 units): **+0.0016 [−0.0033, +0.0063]** (own
bootstrap 20000, seed 20261217; STIT tool +0.0016 [−0.0033, +0.0064], sign
p = 0.0711; units better/tied/worse 106/33/135). No measurable PER
difference (CI straddles 0 in both directions — parity within noise, not
proven equivalence). Caps: 13 vs 6 (both-cap 3, arm-only 10, base-only 3;
STIT cap sign p = 0.0923, ns at n=274) — a real cap-side debit on this
panel, reported as such; there is no EXP-panel caps gate in the §49 form.

## A2. Contrast export + coverage contract

Identical chain to step3readout §B / trimprop §C / cxreview:
`make_panels.py gen` joins 274/274 wavs per arm to `exp_de274.jsonl`
(0 wav-without-row, 0 row-without-wav); `contrast_export.py --pairs "ç:x"`
(pinned xlsr-53 snapshot `2c733782…`, STIT pin `8b9631f`, neutral ç→x timing
token) reads **825/825 selected tokens (coverage 1.000)** in both arms —
ç 615/615, x 210/210, exactly the cxreview §5 text-side counts; 255/274
files ok, 19 no-token files, 0 abstentions (`A/gen_exp_*.summary.json`).
`identity_calib.py apply` and the independent `sens_cx.py` feature port agree
on every judged count below (parent codec 607/5, real 607/10; arm codec
606/5, real 607/8 — MEASURED cross-implementation agreement).

Coverage contract (cxreview §6.4; `A/cx_sensitivity.csv` `diag` rows) —
primary shares on **selected** denominators throughout (read = selected
here, so selected- and read-denominator shares are numerically identical):

| arm | seg | selected | read | unread | NO_EVIDENCE | files | speakers | tokens in cap files |
|---|---|---|---|---|---|---|---|---|
| EXPTRIM parent | ç | 615 | 615 | 0 | 3 | 238 | 16 | 23 (6 files) |
| EXPTRIM parent | x | 210 | 210 | 0 | 4 | 133 | 15 | 8 (4 files) |
| EXPTRIM25P arm | ç | 615 | 615 | 0 | 5 | 238 | 16 | 39 (13 files) |
| EXPTRIM25P arm | x | 210 | 210 | 0 | 3 | 133 | 15 | 16 (8 files) |

All rows `status=ok` (0 other). NO_EVIDENCE tokens (p(ç) below the 0.001
floor in-window) stay in the selected denominator and are never judged.
Worst-case bounds collapse to the point shares (unread = 0). Cap-file tokens
judged at the real threshold: parent ç 22/23, x 0/8; arm ç 39/39, x 1/16.
Cap-exclusion therefore changes no verdict at the real rule (parent x
excl. cap files 10/202 PASS at bound; arm 7/194 PASS; ç excl. ≥0.986 both
arms) — and at the primary rule the verdicts are invariant by arithmetic
bounds alone (arm x excl. ∈ [0/194, 5/194]; parent x excl. ∈ [0/202, 5/202];
ç recall excl. ≥567/576 arm, ≥584/592 parent — all PASS regardless of how
the codec-rule cap tokens fall). x concentration is text-fixed, identical
both arms: 133 files, max 4 x tokens/file, 15 speakers, top speaker
27/210 = 12.9%.

## A3. Absolute + paired dual reporting (cxreview §6)

Absolute cell on EXP (selected denominators; recall ≥0.95 ⇔ ≥585/615,
FA ≤0.05 ⇔ ≤10/210):

| arm | rule | ç recall | x FA | absolute cell |
|---|---|---|---|---|
| **EXPTRIM25P arm** | **codec −3.7168 (PRIMARY)** | **606/615 = 0.9854 PASS** (21 tok over min) | **5/210 = 0.0238 PASS** (5 tok under max) | **PASS both legs** |
| EXPTRIM25P arm | real −3.8497 (sensitivity) | 607/615 = 0.9870 PASS | 8/210 = 0.0381 PASS | PASS both legs |
| EXPTRIM parent | codec −3.7168 (PRIMARY) | 607/615 = 0.9870 PASS (22 tok over) | 5/210 = 0.0238 PASS (5 tok under) | PASS both legs |
| EXPTRIM parent | real −3.8497 (sensitivity) | 607/615 = 0.9870 PASS | 10/210 = 0.0476 PASS **at bound** (0 tok under) | PASS both legs |

Paired vs parent (EXPTRIM25P − EXPTRIM, common-read tokens = all 615 ç /
210 x; McNemar exact; file/speaker cluster bootstrap 20000 reps, seed
20261218 in `sens_cx.py`; `A/cx_sensitivity.csv` `paired` rows):

| seg | rule | Δ share (discord. arm-only/parent-only) | McNemar p | file-cluster 95% CI | speaker-cluster 95% CI |
|---|---|---|---|---|---|
| ç recall | **codec (primary)** | **−0.0016** (−1 tok; 5/6) | 1.0 | [−0.0122, +0.0087] | [−0.0120, +0.0105] |
| ç recall | real | 0.0000 (0 tok; 5/5) | 1.0 | [−0.0099, +0.0101] | [−0.0104, +0.0118] |
| x FA | **codec (primary)** | **0.0000** (0 tok; 4/4) | 1.0 | [−0.0263, +0.0267] | [−0.0254, +0.0225] |
| x FA | real | −0.0095 (−2 tok; 5/7) | 0.7744 | [−0.0421, +0.0237] | [−0.0402, +0.0152] |

Reading (MEASURED counts/deltas):

- **Absolute (primary codec rule): both arms PASS both legs on EXP** — and,
  unusually for this chain's history, both also pass at the real-rule
  sensitivity point (the parent exactly at the FA bound, 10/210; cf.
  step3readout §B where the s11 parent failed real-rule FA 12/210, and
  trimprop §C where the s23 DEACQ parent failed it 14/210 — here the parent
  is the step-2 SEQTRIM-S23 checkpoint, not DEACQ-S23, so the cells are not
  the same checkpoint under test).
- **Paired retention (primary): no measurable change on either leg.** ΔFA is
  exactly 0 tokens (5 vs 5, discordant 4/4, p = 1.0) with both cluster-CI
  uppers ≤ +0.0267; Δrecall is −1 token (p = 1.0) with CI lowers ≥ −0.0122.
  Against the cxreview §6.2 *proposed* paired bounds (ΔFA point ≤ +0.01 and
  both CI-uppers ≤ +0.05; recall Δ point ≥ −0.02 and CI-lowers ≥ −0.05) the
  arm satisfies every clause under the primary rule — and also under the
  real sensitivity (ΔFA uppers +0.0237/+0.0152). Those §6.2 bounds were a
  proposal in the review (§49 locked the absolute thresholds and the
  dual-reporting form, not the §6.2 numbers), so this is reported as
  "satisfies the proposed form", not as a locked-gate PASS.
- Concordance: arm EXP PER is at parent parity within noise (§A1,
  +0.0016 CI ∋ 0), so the contrast retention is not bought with general DE
  quality; the arm's higher EXP cap count (13 vs 6) is the visible debit
  and is not hidden by the contrast cell (cap-file tokens are in the
  denominators, §A2).

## A4. Threshold sensitivity ±0.3 (flip points only, no branching)

Grid: ±0.30 around each fitted threshold (step 0.05) + swapped-half points,
cell = recall ≥0.95 AND FA ≤0.05 on selected denominators
(`A/cx_sensitivity.csv` `sweep` rows). Recall never binds: ç judged stays
606–610/615 (parent, real window) and 606–607/615 (arm) across the fitted
windows, and 599–603/615 at the swapped-half points — always ≥585. All
movement is the FA leg. First passing grid threshold and window pass counts:

| arm | primary (codec) window | real-rule window |
|---|---|---|
| EXPTRIM parent | first pass **−3.8668** (codec−0.15); FAIL at codec−0.30…−0.20 (16/13/13 x); passes 10/13 pts | first pass at **t itself −3.8497** (10 x, at bound); FAIL below; passes 7/13 pts |
| EXPTRIM25P arm | first pass **−3.9668** (codec−0.25); FAIL only at codec−0.30 (11 x); passes 12/13 pts | first pass −3.9497 (real−0.10); FAIL at real−0.30…−0.15; passes 9/13 pts |

Swapped-half points (−2.6355 real-fit1, −2.1868 codec-fit1): both arms pass
with x judged 0/210, ç 602–603/615 (parent) and 599–601/615 (arm).

Flip-point facts (reported, not branched on): the true flip thresholds are
bracketed by the grid — parent t\* ∈ (−3.9168, −3.8668], arm t\* ∈
(−4.0168, −3.9668] — and **both brackets lie entirely below** the cxreview
codec speaker-bootstrap interval ([−3.8610, −2.9358], cxreview §3.2, same
calib files; not re-estimated here). Under cxreview §6.3's proposed form
("if the absolute verdict flips inside the primary rule's speaker-bootstrap
interval, the cell verdict is INCONCLUSIVE by rule"), neither EXP absolute
cell would be INCONCLUSIVE on flip grounds — the arm's PASS and the parent's
PASS both stand under the proposed form as well (contrast trimprop §C4,
where both EXP23 flips sat inside the interval). The parent's bracket sits
just 0.006 below the interval's lower end at its top edge, so this is a
near-boundary reading of a *proposed* rule, stated for the coordinator, not
applied here as a locked gate. The real-rule sensitivity is thinner: the
parent passes only at/above its fitted point (10/210 at t, FAIL below), so
the parent's real-rule PASS is a bound-touching verdict.

## A5. Verdict — does TRIM25P-S23 retain ç|x at EXP scale vs its step-2 parent?

**YES, on the locked EXP form.** The step-3 TRIM25P-S23 checkpoint
retains the acquired ç|x contrast of its step-2 parent SEQTRIM-S23 at
EXP scale (n=210 x): both arms pass the absolute cell under the locked
primary codec rule (arm FA 5/210, recall 606/615) and under the real-rule
sensitivity; the paired deltas are 0 tokens (FA) and −1 token (recall)
with McNemar p = 1.0 and cluster CIs satisfying the cxreview §6.2 proposed
paired bounds under both rules; and neither absolute verdict flips inside
the §6.3 proposed bootstrap-interval trigger. Evidence class: MEASURED
counts/deltas on this single s23-train chain, EXP274 panel, recogniser-
mediated window posteriors (no listening). Scope limits (binding): (i) the
parent here is SEQTRIM-S23 (step 2), so this closes the step-2→step-3
retention question for the TRIM lineage at train-seed 23 — it is not a
second seed and not a comparison against DEACQ-S23; (ii) equivalence is
not established anywhere (all paired CIs straddle 0 on the retention side;
the claim is "no measurable degradation at EXP resolution, absolute cell
passes under the locked rule"); (iii) the arm carries more EXP caps
(13 vs 6, ns) — a separate EOS-margin debit not gated by this cell;
(iv) speaker-cluster CIs rest on 15–16 speakers (coarse).

---

# B. PV47 caps joint-gate baseline — TRIM25P-S11/S23, gen seeds {11,29,47}

Method mirrors `reviews/20261218_multiseedread/REPORT.md`: cap = item
`hit_max_frames`; valid languages from each source's own `valid_languages`
(asserted = {cs,en,it,sw,xh} true / {hi,rw,yo} false in **all 4 sources** —
MEASURED; all sources status PARTIAL in the usual hi/rw/yo-invalid form).
Condition is `upb_true_cfg2` for every item in every cell — MEASURED.
Duplicate (filename, seed) pairs: 0 in all 4 sources — MEASURED.

**One canonical source per (arm, gen-seed)**, to avoid double-counting a seed
draw (the dedupe the tasking requires): seed 11 = baseline preserve PV500
(`SEQSTEP3TRIM25P-S{11,23}PV500-EMA`, 188 items = seeds 11+29) filtered to
`seed==11`; seed 29 = same baseline filtered to `seed==29`; seed 47 =
`T25PV47-S{11,23}-EMA` preserve (188 items = seeds 11+47) filtered to
`seed==47`. The G47 files' seed-11 rows are used **only** as the replication
check of §B5, never pooled. Checkpoint identity per arm across baseline and
G47 gens is bound in §0 (same ckpt sha within each arm).

PER macro (valid) = mean over the 5 valid languages of corpus PER
(Σedits/Σref_len per language), recomputed from items. **Validation
(MEASURED):** recomputed pooled per-language PER matches each source's own
`by_condition_language` `per` with max abs diff **0.0** over all 32
source×language cells (`B/per_validation.csv`). Per-seed macros at seeds
11/29 reproduce trim25pread §A4.1/§B4.1 exactly (S11 0.2269@11/0.2414@29;
S23 0.2408@11/0.2496@29). Filename sets **and ordered lists are identical**
across seeds 11/29/47 within each arm (94/94 all-lang, 60/60 valid —
MEASURED, `B/itemset_checks.csv`).

## B1. Per seed × arm (canonical cells)

| arm | seed (source) | valid caps | valid rate | all-lang caps | invalid caps | PER macro valid |
|---|---|---|---|---|---|---|
| S11 | 11 (baseline) | 2/60 | 3.33% | 2/94 | 0/34 | 0.2269 |
| S11 | 29 (baseline) | 1/60 | 1.67% | 6/94 | 5/34 | 0.2414 |
| S11 | 47 (G47) | **2/60** | 3.33% | 3/94 | 1/34 | 0.2396 |
| S23 | 11 (baseline) | 1/60 | 1.67% | 1/94 | 0/34 | 0.2408 |
| S23 | 29 (baseline) | 1/60 | 1.67% | 11/94 | 10/34 | 0.2496 |
| S23 | 47 (G47) | **1/60** | 1.67% | 2/94 | 1/34 | 0.2429 |

MEASURED (`B/per_seed_arm.csv`, `B/per_seed_language_valid.csv`). Per-language
valid caps @47: S11 sw1+xh1; S23 xh1 (cs=0 at every seed/arm). PER macro
ranges across seeds: S11 0.0146, S23 0.0088 — descriptive only; no paired
per-seed PER test was tasked or run. All-lang caps are dominated by invalid
`yo` at seed 29 (S11 5/34 invalid, S23 10/34 invalid vs 1/34 each @47) —
secondary only, never pooled into the valid rate.

## B2. Pooled rates + joint gate evaluation

Pooled over canonical seeds {11,29,47}, valid only (Wilson 95% CI;
MEASURED counts, interval arithmetic in `B/pooled_caps.csv`):

| scope | k/n | rate | Wilson 95% CI |
|---|---|---|---|
| S11 seeds 11+29+47 | 5/180 | 2.78% | [1.19%, 6.34%] |
| S23 seeds 11+29+47 | 3/180 | 1.67% | [0.57%, 4.78%] |
| both arms, seed 11 | 3/120 | 2.50% | [0.85%, 7.09%] |
| both arms, seed 29 | 2/120 | 1.67% | [0.46%, 5.87%] |
| both arms, seed 47 | 3/120 | 2.50% | [0.85%, 7.09%] |
| both arms pooled | 8/360 | 2.22% | [1.13%, 4.32%] |

Caveat carried from multiseedread: pooled Wilson treats items×seeds as
independent and does not model seed/item clustering — precision summary
only; the per-seed counts above are the primary seed-variance evidence.

Joint gate (Neon #12 Q3 form: clause 1 pooled ≤5/180 AND clause 2
each-seed ≤3/60; `B/joint_gate.csv`):

| arm | caps {11,29,47} | clause 1 (≤5/180) | clause 2 (each ≤3/60) | **joint** | hist. {11,29} ≤3/120 (descriptive) |
|---|---|---|---|---|---|
| TRIM25P-S11 | {2,1,2} = 5 | **PASS at bound** (margin 0) | PASS (worst 2, margin 1) | **PASS** | 3 PASS at bound |
| TRIM25P-S23 | {1,1,1} = 3 | PASS (margin 2) | PASS (worst 1, margin 2) | **PASS** | 2 PASS |

Reading (MEASURED counts; gate arithmetic exact): **both arms pass the
joint form**, S23 with 2-token margins on both clauses, S11 with zero
margin on the pooled clause — one additional valid cap at any seed would
flip S11 clause 1 (and the joint verdict) while clause 2 would still pass.
Both arms also satisfy the historical {11,29} ≤3/120 subtotal (3 and 2,
matching trim25pread), so this baseline is consistent with the historical
form on these checkpoints; the joint form is evaluated here as the
preregistered-for-future baseline per tasking/Neon-Q3, not as a retroactive
re-verdict (under the historical form both arms already passed, §B1).

Contrast with STEP3TRIM2 (multiseedread §1: S11 {0,3,3}=6 FAIL joint
clause 1, S23 {0,4,4}=8 FAIL both clauses): TRIM25P's seed-47 draws add
2 (S11) and 1 (S23) caps, and its seed-11 draws are nonzero (2 and 1) —
the "seed 11 = 0" pattern of STEP3TRIM2 does not hold on this lineage
(Neon #12 Q5 already flagged this from trim25pread).

## B3. Capped-item overlap across seeds (valid items)

MEASURED (`B/item_seed_caps_valid.csv`, `B/capped_items_any.csv`,
`B/summary.json`):

| arm | item | lang | cap@11 | cap@29 | cap@47 |
|---|---|---|---|---|---|
| S11 | it__6379_5411_000051 | it | ✓ | – | – |
| S11 | it__6380_5411_000045 | it | ✓ | – | – |
| S11 | en__18190151322333920420 | en | – | ✓ | – |
| S11 | sw__common_voice_sw_29924575 | sw | – | – | ✓ |
| S11 | xh__59976144483832243 | xh | – | – | ✓ |
| S23 | it__6379_5411_000051 | it | ✓ | – | – |
| S23 | sw__common_voice_sw_29791174 | sw | – | ✓ | – |
| S23 | xh__59976144483832243 | xh | – | – | ✓ |

Distribution over the 60 valid items: S11 never/once/twice/3× = 55/5/0/0;
S23 = 57/3/0/0. **No valid item caps at ≥2 seeds in either arm; Jaccard =
0.0 for every seed pair** (empty intersection, nonempty sets) — measured
item-level disjointness of the cap sets, the opposite pattern from
STEP3TRIM2 in multiseedread (2 items/arm recurring at 29+47, Jaccard
0.50/0.33 there). Cross-arm: `it__6379_5411_000051` caps in **both** arms
at seed 11, and `xh__59976144483832243` caps in **both** arms at seed 47 —
the only cross-arm recurring valid items (the xh item also capped at
29+47 in the STEP3TRIM2 arms per multiseedread §1 — a recurrently fragile
item across lineages, descriptive only). The seed-unique-vs-recurring
split's causal reading (fragile items vs trajectory lottery) is
INCONCLUSIVE at these counts (3–5 caps/arm total).

## B4. Seed-effect tests (secondary)

Paired tests on the verified-identical item sets (`B/seed_effect_tests.csv`;
valid items primary — Cochran's Q over 3 seeds + exact McNemar pairwise):

| family | test | result |
|---|---|---|
| S11 valid (n=60) | Cochran Q (cols 2;1;2) | Q=0.40, p=0.819 |
| S11 valid | McNemar 11v29 / 11v47 / 29v47 | 2v1 / 2v2 / 1v2, p=1.0 each |
| S23 valid (n=60) | Cochran Q (cols 1;1;1) | Q=0.0, p=1.0 |
| S23 valid | McNemar pairwise | 1v1 each, p=1.0 |
| both arms valid (120 strata) | Cochran Q (cols 3;2;3) | Q=0.25, p=0.882 |
| both arms valid | McNemar pairwise | p=1.0 each |

Reading (evidence-classed): **no seed effect is measurably resolvable** on
TRIM25P valid caps (counts are flat {2,1,2} / {1,1,1}; 2–6 discordant
pairs cannot resolve an effect, and non-significance is not equivalence).
This is the measured contrast with STEP3TRIM2, where the pooled-across-arms
test gave p=0.0074 (seed-11-zero pattern) — that pattern is absent here.
Secondary (all-lang): S23 Cochran p=0.0009 driven by invalid `yo` at seed
29; not the gate quantity.

## B5. Replication check (G47 seed-11 vs baseline seed-11)

**Perfect agreement at the recognition-item level in both arms**
(`B/replication_seed11_summary.csv`, per-item
`B/replication_seed11_items.csv`): hyp token lists identical 94/94 all-lang
and 60/60 valid in each arm (188 arm×item comparisons, 0 diffs); `edits`,
`frames`, `ref` also identical 94/94 everywhere; caps agree 94/94 (incl.
the seed-11 valid caps 2/1); PER macro (valid) difference = **0.0000** in
both arms. MEASURED. This validates the canonical-cell choice end-to-end
(seed-11 numbers are source-independent across the preserve and direct
`run_generate` routes — the same determinism multiseedread §3 found for
STEP3TRIM2, now replicated on TRIM25P). **Not** measured: wav bit-identity
(items-only scope — §C).

## B6. Verdict — joint-gate baseline for TRIM25P

**Both TRIM25P checkpoints pass the Neon-Q3 joint gate as a baseline
measurement**: S11 {2,1,2}=5/180 PASS (pooled clause at its bound — zero
margin, so the S11 joint pass is a 1-token-fragile form verdict), S23
{1,1,1}=3/180 PASS (2-token margins both clauses). Evidence class:
MEASURED per-seed counts (method validated exact, §B0/§B5) on 3 fixed gen
seeds × 60 valid items per arm. Scope: (i) 3 fixed seeds are not a seed
population — no seed-general caps rate follows; pooled Wilson is a
precision summary only; (ii) S11's pooled margin is 0 — preregistering
this form for future screens (coordinator/owner decision, Neon #12 Q3)
would have S11-class checkpoints at the edge; (iii) no fragile-item
recurrence is measurable here (disjoint cap sets, §B3) — unlike
STEP3TRIM2, where recurring items were measured; (iv) this baseline does
not change the historical {11,29} verdicts (both PASS there too).

---

# C. NOT verified / limits (both readouts)

- **No listening** in either readout; all quantities are recogniser-mediated
  (PER/caps) or window-posterior constructs (ç|x). Generated-vs-codec domain
  gap for the codec rule remains unmeasured (cxreview F5).
- A: single train-seed (s23) chain; EXP recognition items carry gen seed 11
  (eval preset), train seed 23. Parent is SEQTRIM-S23 (step 2) — this is
  step-2→step-3 retention on the TRIM lineage, not a DEACQ comparison and
  not a second seed. Speaker-cluster CIs rest on 15–16 speakers (coarse
  percentile bootstrap — cxreview §8); McNemar assumes token independence
  given discordance, cluster CIs are the companion. The §6.2 paired bounds
  and §6.3 flip rule are cxreview proposals, not §49-locked gates; §49
  locked the primary rule (codec −3.7168) and the absolute EXP thresholds.
  Threshold bootstrap interval quoted from cxreview §3.2 (same calib files);
  not re-estimated on EXP tokens here. Checkpoint sha256s are read from the
  generation `results.json` contracts, not re-hashed from weight bytes this
  pass. The arm's EXP caps (13 vs 6) have no gate in this form and are
  reported as a debit only. Token-level extracts (`gen_exp_*.jsonl`) stayed
  in dgx2 scratch; reproducible from the Appendix commands.
- B: items-only analysis. Wav bit-identity vs baseline was **not** checked
  (hyp/edits/frames/ref equality is measured; a wav differ would not change
  item-level numbers but is unreported, not absent). Generation
  `results.json` contracts read for checkpoint identity/status (§0);
  queue PASS statuses read from the worker queue files this pass (§0).
  PER is recomputed from items, not re-scored; recogniser validity inherited
  from the scoring pipeline. Per-seed PER differences are descriptive (no
  paired per-seed PER inference tasked/run). The joint gate is the Neon-Q3
  proposed form evaluated as a baseline per tasking; adopting it for future
  screens is a coordinator/owner preregistration decision — nothing here
  retroactively changes historical verdicts. S23 files were read on dgx from
  hash-verified copies (§0); no symmetric-deployment claim beyond the
  hash-verified file identity actually checked.
- Both: readout scripts (`exptrim_sanity.py`, `pv47_joint.py`) are new
  adaptations written this pass and executed once; no independent
  second-model code review — hence PROVISIONAL. Cross-validations performed
  instead: PER recomputation exact vs `by_condition_language` (B, 32 cells,
  max diff 0.0); seed-11/29 B macros reproduce trim25pread exactly;
  `identity_calib apply` ≡ independent `sens_cx` port on every A judged
  count; S23 baseline hash matches the trim25pread record.
- Worker scratch `/tmp/exptrim25p20261219/` on dgx (B script/spec/outB +
  hash-verified S23 copies) and dgx2 (A scripts/extracts/outA) left in place
  for reproducibility; no deployed tree touched. Local transit copies of the
  two S23 recognition files were deleted after hash verification. Nothing
  outside the scratch dirs and this deliverable dir was written. No commits.

---

# Appendix — commands executed (workers via `~/fable-upb-staging/cpu.sh` after
# `cd ~/upb && . standalone/env.sh`; STIT pin `~/upb-runtime/stit/8b9631f/src`)

Scratch: dgx/dgx2 `/tmp/exptrim25p20261219/` (scripts + calib copies from
this repo, SHA-256 verified identical to local: `exptrim_sanity.py
d7ad419c…`, `pv47_joint.py ec510a32…` (dgx only), `contrast_export.py
8c029a0b…`, `make_panels.py d34fd0b2…`, `sens_cx.py 7bcf8c48…`,
`calib_codec_de_cx.json ee3ab2b5…`, `calib_de_cx.json 4c1b232e…`; deployed
`identity_calib.py 4a9628a7…` and `paired_recognition.py d34bebee…`
identical local≡dgx2). The single EXP wait-check: label-only existence loop
(20 s cadence, ≤600 s bound) on
`EXPTRIM25P-S23R-EMA_preserve/recognition.complete`, started 06:49:29Z,
found 06:55:29Z; no manual scoring.

```
# dgx (B): hash-verified S23 copies in scratch; spec points S11 at native dgx
# files and S23 at the verified copies; one cpu.sh run computes §B0–B6
~/fable-upb-staging/cpu.sh pv47_joint.py spec_b.json outB

# dgx2 (A): sanity + STIT cross-check
~/fable-upb-staging/cpu.sh exptrim_sanity.py ~/upb-runtime/exp/nc1 outA
PYTHONPATH=~/upb-runtime/stit/8b9631f/src ~/fable-upb-staging/cpu.sh \
  ~/upb/experiments/nc1/paired_recognition.py outA/paired_stit_exp.json \
  exptrim25p_arm_vs_parent=~/upb-runtime/exp/nc1/EXPTRIM25P-S23R-EMA/EXPTRIM25P-S23R-EMA_preserve/recognition.json:~/upb-runtime/exp/nc1/EXPTRIM-S23R-EMA/EXPTRIM-S23R-EMA_preserve/recognition.json

# dgx2 (A): panels + posteriors (pinned xlsr-53 2c733782…, STIT 8b9631f)
~/fable-upb-staging/cpu.sh make_panels.py gen ~/upb-runtime/staging-exp/exp_de274.jsonl \
  ~/upb-runtime/exp/nc1/<EXP_ARM>-EMA/gen_expde274/wav genpanel_exp_<arm>.jsonl
~/fable-upb-staging/cpu.sh contrast_export.py genpanel_exp_<arm>.jsonl gen_exp_<arm>.jsonl \
  --pairs "ç:x" --condition generated --role generated --model-name exp_de_<arm>_s23trim[25p] \
  --stit-src ~/upb-runtime/stit/8b9631f/src --summary-out gen_exp_<arm>.summary.json
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  apply_exp_<arm>_codec.json calib_codec_de_cx.json "ç,x" <name>=gen_exp_<arm>.jsonl --one-vs-rest
~/fable-upb-staging/cpu.sh ~/upb/experiments/r9/next/identity_calib.py apply \
  apply_exp_<arm>_real.json calib_de_cx.json "ç,x" <name>=gen_exp_<arm>.jsonl --one-vs-rest
~/fable-upb-staging/cpu.sh sens_cx.py sweep --out cx_sensitivity.csv \
  --arm exptrim_parent=gen_exp_parent.jsonl:<parent recognition.json> \
  --arm exptrim25p_arm=gen_exp_arm.jsonl:<arm recognition.json>
~/fable-upb-staging/cpu.sh sens_cx.py paired --boot 20000 --out cx_sensitivity.csv \
  --pair exptrim25p_vs_parent=gen_exp_arm.jsonl@gen_exp_parent.jsonl
```

No cross-worker JSON copy was needed for A (entirely on dgx2); B's S23
recognition copies dgx2→dgx are hash-verified at source/transit/destination
(§0). Token-level extracts (`gen_exp_*.jsonl`) remained in worker scratch;
only aggregate outputs were copied into `A/`. No audio was written on the
development machine.
