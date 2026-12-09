# PREREG R-ZH — P-DOSE replication 1: `pharyngealized` dose on z, Kabyle, U3-ho system — 2026-12-04

Written before any R-ZH generation. Plan: `PLAN_PDOSE_REPLICATION.md` (replication 1). P-DOSE met its gate
(`regression/night/PDOSE.txt`: R1 dose-response .19 [.14, .25], R2 selectivity .225, F2 lowering), so the plan may be
queued. Outputs so far: CPU pipeline smokes only (`pdose/rzh_smoke/`: carrier count, plus 3 items at MAX_FRAMES = 40
through generation → scorer → acoustic → readout). Their audio is truncated and was not read for any value.

## Design
Identical to `PREREG_PDOSE.md` (with Amendment A1): ladder, controls, priority order, pairing, two-stage cluster
bootstrap, shape / context / acoustic readout and rules R1–R7. Only these change:

| | P-DOSE | R-ZH |
|---|---|---|
| base / marked symbol | ð / ðˤ | z / zˤ (env PDOSE_BASE=z) |
| probe pair, judged | ðˤ\|ð score > 0 | zˤ\|z score > 0 (Kabyle L12 neutral probe, unchanged instrument) |
| validated target / neighbour positions | medial, final | medial, initial (`kab_calibration_summary.json`; env PDOSE_TARGET_POS=medial,initial) |
| R3 off-target cells | q hit, k FA, zˤ hit, z FA, other ð-family | q hit, k FA, ðˤ hit, ð FA, other z-family tokens |
| context contrast | medial − final | medial − initial |
| carriers | KR4 eval roles | KR4 eval roles + the rest of the held-out cv17-test pool (`run/kab1b/kab_eval.jsonl`, role `cv17_test`; env PDOSE_POOL=kab_eval_all). No row of the pool is a training row of K1 or of the U3-ho realignment (checked: 0 overlap) |

- **System.** As V0 / P-DOSE: Mixed23 + K1 delta step 4000 (in memory) + the U3-ho encoder (KR2 recipe without any ðˤ
  row). zˤ was seen in that training, so this is a within-encoder replication (seen feature × base), not a held-out
  one.
- **Same settings.** Same-speaker prompts (`assign_prompts` seed 20261201), null language, seeds 11 (and 12 for
  d0 / d1), same sampling settings.
- **Edit.** The `pharyngealized` column at ONE target z: the first plain z in a medial / initial position. The neighbour
  is the nearest other plain z, preferring medial / initial.
- **Irrelevant feature.** Norm-matched exactly as in P-DOSE (the smoke selected `devoiced`, value 1.014).
- **Literal condition.** zˤ written at the target. In the carrier count, the feature packs were equal for 26 / 26 items.

## Carriers (CPU count, before generation)
- 26 items with ≥ 2 plain z and a target in a validated position, from 26 speakers:
  - by role: eval_twin 16, cv17_test 5, eval_seen_word 3, eval_novel_word 2;
  - target medial 23 / initial 3;
  - neighbour medial 20 / initial 4 / final 2, so 24 neighbours in a validated position.
- ≥ 2 plain z is rare in Kabyle: 38 of 1,352 held-out rows by string count; the segmenter keeps 26.
- **Power caveat, stated now.** At P-DOSE's effect size (dose-1 gain ≈ .19), n = 26 gives a 95 % half-width of about
  ±.15. R1 can therefore pass only if the effect is at least P-DOSE-sized.
- The rules' minimum of 20 located items (R1) and 20 items per R3 cell apply unchanged. Below them the reading is
  INCONCLUSIVE, never a failure.
- The medial − initial context contrast has only 3 initial targets. It is printed descriptively and will most likely be
  unresolved.

## Decision
- **Per-replication reading.** P-DOSE's rules, verbatim:
  - R1 + R2 + R3 = SELECTIVE GRADED COMPOSITION (probe level);
  - R1 without R2 = DOSE-RESPONSIVE, NOT SHOWN LOCAL;
  - no R1 = NO DOSE-RESPONSE SHOWN;
  - INCONCLUSIVE below the minimum counts.
- **Plan-level rule (unchanged).** The response is called a general property of the feature columns only if ≥ 2 of 3
  replications show R1 + R2 with R3 not SPILLOVER.
- A low-power INCONCLUSIVE counts as neither a success nor a failure.

## Job
- **Queue.** Worker A lane 2, id `PDOSE-RZH`.
- **Command.** `PDOSE_TAG=PDOSE_RZH PDOSE_PREREG=<this file> PDOSE_BASE=z PDOSE_TARGET_POS=medial,initial
  PDOSE_POOL=kab_eval_all GEN_BUDGET_S=1800 bash pdose_job.sh {run_dir}`.
- **Outputs.** `regression/night/PDOSE_RZH{.txt,.json,_probes.json,_tokens.jsonl,_acoustic.json,_acoustic.txt}`. The job
  refuses to start if any of them exists. There is no V0 table for this tag.
- **Code.**
  - P-DOSE's scripts with env hooks whose defaults are byte-for-byte the P-DOSE behaviour: `v0_gen.py`,
    `pdose_design.py`, `pdose_an.py`, `pdose_acoustic.py`, `pdose_job.sh`.
  - Pre-change copies: `.bak_pre_replication_20261204/`.
- **Budget.** ≈ 370 generations, ≈ .15 GPU-h, then ≈ 15 min CPU scoring.

## Limits
- Probe response only: no listening, no native judgement. The acoustic part gives estimates only.
- One backbone, one encoder, 26 carriers.


## Amendment A1 (2026-12-04, after the independent audit; written while generation ran, before any readout)
Wording only; no rule, threshold or condition changes.
- The shape class formerly printed "MONOTONIC (saturating early or late)" is now printed "MONOTONIC, NOT GRADED (g(.5)
  outside [.25 G, .75 G]; no plateau tested)". The classification rule is unchanged. The ladder does not test a plateau,
  and d1.25 stays extrapolative and descriptive.
- The sham, irrelevant-feature, far, vowel and other controls all stay.
- Acoustic summaries (R7) are UNCALIBRATED ESTIMATES. The sham is printed next to the dose-1 values for target F2,
  target centroid and adjacent-vowel F2. Acoustic identity is not claimed.
