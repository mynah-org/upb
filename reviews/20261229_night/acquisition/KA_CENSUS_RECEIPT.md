# KA-VEL2 supply censuses — executed 2026-12-28 night (dgx1 CPU)

Question (PLAN §13.43/§13.44): does unused Georgian supply reach ≥150
paired primary-context kʼ tokens in ≥100 sentence clusters (prep2 target)?
Answer: **NO — staged FLEURS supply is exhausted; KA-VEL2 BLOCKED-supply.**

Method: `ka_census.py` (donor jsonl) + `ka_census_parquet.py` (fresh
parquet), PRIMARY rule copied from `ka_readout.py` (initial/intervocalic,
VOW={ɑ,ɛ,i,ɔ,u}), letter route/exclusions from `ka_donor_prep.py`.
Counter validated: reproduces prep2 v2 anchor exactly (99 rows / 177 k_any /
30 primary / 18 rows). JSONs: `ka_census_dev.json`, `ka_census_parquet.json`
(this dir); full run logs on worker `~/upb-runtime/staging-night28/`.

## Measured supply

| pool | rows | kept after exclusions | k_any | primary tokens | after used-subtraction |
|---|---|---|---|---|---|
| ka_donor.jsonl (FLEURS train subset) | 461 | 461 | 219 rows / 374 tok | 64 tok / 37 rows | **0 rows (219/219 used: KAVEL v1 120 + v2 99)** |
| ka_dev.jsonl (dev+test build) | 389 | 389 | 219 rows / 355 tok | 72 tok / 50 rows | **0 rows (389/389 = KA dose panel)** |
| FLEURS parquet test (979 raw) | 979 | 287 | 271 tok | 48 tok | **0 (287/287 texts used)** |
| FLEURS parquet validation (409 raw) | 409 | 102 | 84 tok | 24 tok | **0 (102/102 texts used)** |

Parquet sha256 recorded in `ka_census_parquet.json`. The dev build and the
fresh parquet agree (72 primary tokens before subtraction in both).
Exclusions dominated by qʼ rows (526+260) and unmapped (164+46).

## Verdict

- VE1 (FLEURS remainder): **NO-SUPPLY** — every kept row is already in a
  used panel (dose/KAVEL) by filename (train/dev jsonl) and by text
  (parquet). KA-VEL2 panel cannot be built from FLEURS ka_ge as staged or
  downloadable (same corpus).
- VE2 (Common Voice ka test slice, prep2-preferred): not present on dgx1;
  HF probe tonight found `mozilla-foundation/common_voice_17_0` metadata
  only (data gated). **BLOCKED-license/download** until owner-side CV
  access + Data Collective terms pin (prep2 §VE2) — no download attempted
  beyond listing.
- Amharic (for contrast, same receipt family): census PASSES counts
  (CH 3,187 tokens o1+o6, S74-20) but A1 freeze keeps AM-EJ1 DESIGN-ONLY.

No KA training queued tonight (correctly: nothing to train or measure
beyond the existing underpowered n=34 velar readout).
