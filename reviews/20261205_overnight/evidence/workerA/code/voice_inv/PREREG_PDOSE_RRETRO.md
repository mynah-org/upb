# PREREG R-RETRO — P-DOSE replication 2: retroflexion dose on d, Tamil, ta2 + released UPB-23 encoder — 2026-12-04

Written before any R-RETRO generation. Plan: `PLAN_PDOSE_REPLICATION.md`, replication 2. The outputs so far are CPU
smokes only (`pdose/rretro_smoke/`): the carrier count, and 3 items at MAX_FRAMES = 40 through generation → Tamil
scorer with token export → token adapter → readout. Their audio is truncated and was not read for any value.

## Plan preflight (the plan says: a FAIL here = do not queue)
- **Tamil probe scorer token export.**
  - Worker A's `regression/ssl_probe_score.py` had no export.
  - It was replaced by worker B's version (sha 091b7283…, the C-MERGE-frozen scorer). That version only adds the
    env-gated `PROBE_TOKENS_OUT` / `FILTER_FILES`; default outputs are unchanged (diff checked).
  - Worker A's previous copy is kept as `ssl_probe_score.py.bak_pre_tokens_20261204`.
  - PASS.
- **Carriers.** Tamil held-out rows (`run/ta2/ta_eval.jsonl`: plan eval roles + the remaining held-out rows) with ≥ 2
  plain d and a target in medial / final position:
  - 124 items: eval_seen_word 41, eval_twin 41, held-out 31, novel 11;
  - **11 speakers** only;
  - target medial 118 / final 6; neighbour medial 114 / final 6 / initial 4.
  - PASS on items. The speaker count is low (see Limits).

## System
- Mixed23 + ta2 lora delta step 4000 (`checkpoints/ta2_deltas/lora/delta_004000.safetensors`, in memory), text side the
  **released UPB-23 seed1 encoder** (the atlas gives released-encoder access ≈ table access for ɖ).
- Null language tag (`ta` is not an encoder language). Same-speaker prompts (`assign_prompts` seed 20261201), seeds 11
  (and 12 for d0 / d1), serving sampling settings.
- Env: `PDOSE_SYSTEM=ta PDOSE_BASE=d PDOSE_MARKED=ɖ PDOSE_LANG=ta PDOSE_EDIT="move:place_alveolar|place_dental>place_retroflex"
  PDOSE_TARGET_POS=medial,final PDOSE_POOL=eval_all`.

## Edit (two-column place move)
- At ONE target d (the first plain d in medial / final position): the FROM column that is 1 at the target goes 1 → 1 − s,
  and `place_retroflex` goes 0 → s. All 124 targets have `place_alveolar` as the FROM column.
- s runs on the P-DOSE ladder (0, .25, .5, .75, 1, 1.25 extrapolative), in the same priority order and with the same
  seed-12 replicate.
- **Literal check.** ɖ written at the target gives a feature pack equal to the dose-1 move for 124 / 124 items, so
  literal must be waveform-identical to dose 1 (R5).
- **Site controls** (other d, adjacent vowel, farthest consonant, matched-position sham). Each gets the dose-1 move at the
  site: `place_retroflex` = 1, and any FROM column set there goes to 0.
- **Irrelevant feature.** Norm-matched to the move. The candidate column whose first-layer norm is closest to
  ‖W[:, retroflex] − W[:, alveolar]‖ is chosen (smoke: `palatalized`, value 1.10). Its value is rescaled per item to
  that item's move norm.

## Readout
`pdose_an.py`, P-DOSE rules R1–R6 and shape / context verbatim, with:
- **Instrument.** Tamil SSL L12 probe ɖ|d (`ta_acq/ssl_probe_v2`, held-out AUC .999). Judged retroflex = p > .5 (frozen
  Tamil rule); the continuous score is logit(p).
  - Tokens come from the scorer's export through `pdose_ta_tokens.py`:
    - phone index = the scorer's `phone_string` index;
    - word position from the IPA words;
    - phones inside tied affricates dropped, because the encoder segments them as one non-probed segment.
  - Pairing is by the ordinal of the d-family phone, as in P-DOSE. Count mismatches are excluded and counted.
- **Validated positions** (plan / atlas):
  - ɖ|d pooled, so every neighbour position counts;
  - ʈ|t medial;
  - ɻ|r pooled;
  - ɭ|l final.
- **R3 off-target cells.** ʈ hit / t FA (medial), ɻ hit / r FA, ɭ hit / l FA (final), and the other d-family tokens of
  the carrier. Same ±.15 band; < 20 items = INCONCLUSIVE cell.
- **Context.** medial − final (only 6 final targets; descriptive). Adjacent-vowel class as in P-DOSE.
- **R7 acoustic: NOT MEASURED (deviation from the plan, stated before generation).**
  - The plan names F3 / centroid lowering.
  - The Tamil scorer exports no label-independent phone spans, and no F3 estimator exists in pdose_acoustic.py.
  - The acoustic part is descriptive in P-DOSE and enters no decision rule, so R1–R3 are unaffected.
- **Decision.** As in PREREG_PDOSE_RZH.md: P-DOSE's per-replication reading. The plan-level "≥ 2 of 3 replications with
  R1 + R2 + R3-not-SPILLOVER" rule is unchanged.

## Job
- **Queue.** Worker A lane 2, id `PDOSE-RRETRO`, after `PDOSE-RZH`.
- **Outputs.** `regression/night/PDOSE_RRETRO{.txt,.json,_probes.json,_tokens_raw.jsonl,_tokens.jsonl}`. The job refuses
  to start if any of them exists.
- **Budget.** ≈ 1,640 generations, ≈ .5–.7 GPU-h (generation budget 3,000 s from job start; a cut drops whole
  later-priority conditions, listed in `not_generated`), then ≈ 1 h CPU scoring.

## Limits
- **11 speakers.** The two-stage cluster bootstrap resamples speakers, so intervals are wide and driven by few clusters.
  This is reported next to every interval.
- The probe is validated on Tamil speech, not on generated speech. Probe response only: no listening, no acoustic
  measure.
- One backbone, one encoder. The ta2 adapter acquired ɭ, not ɖ; ɖ is native Tamil handled by the base + released
  encoder.

## Audit notes (2026-12-04, before generation)
- The shape class formerly "MONOTONIC (saturating early or late)" is printed "MONOTONIC, NOT GRADED (...; no plateau
  tested)". The rule is unchanged.
- The sham, irrelevant, far, vowel and other controls are kept.
- There is no acoustic measure here (see R7). Any later acoustic estimate is uncalibrated and is read against the sham.
- **Smoke.** 3 items, CPU, 40 frames: generation → Tamil scorer token export (30 files, 470 tokens, 0 affricate drops,
  0 position-map failures) → adapter → readout completed. Literal == dose-1 waveforms 3 / 3.
