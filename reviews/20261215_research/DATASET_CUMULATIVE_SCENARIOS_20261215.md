# Cumulative phonetic coverage scenarios — 2026-12-15

Coordinator runs of the shipped tools on worker manifests (CPU via
`cpu.sh`, receipts on dgx `readout-input-r0r5/profile_*.json`,
`coverage_greedy.json`, `sel30_report.json`, `weight_delta_fx_smoke.json`).
These are **annotated-coverage potentials of pools**, not acquired
capabilities: G1+FR and G1+FR+KAB are the layers B1/B2 actually trained
on; the Tamil stage is a scenario, not a trained capability (B11 is a
LoRA diagnostic, §24 Tamil note).

## Cumulative scenario (tool order: G1 → FR donor → Kabyle donor → Tamil ta2_realign)

| stage | rows used (cum.) | new segments vs G1 | incremental | new combos/hosts vs G1 | incremental |
|---|---:|---:|---:|---:|---:|
| G1 base (r9pool7s) | 11,412 | — | — | — | — |
| + FR (R3, 722 rows) | 12,134 | 2 (y, ø) | +2 | 3 | +3 |
| + Kabyle (kab_train) | 21,927 | 7 | +5 (ç ħ ʕ ʝ β) | 23 | +20 |
| + Tamil (ta2_realign) | 26,025 | 16 | +9 | 46 | +23 |

473 duplicate-filename rows dropped at the Tamil merge (ta2_realign carries
replay rows duplicating G1 filenames — dedup by filename, first wins).
Final pool is 26,025 rows; the Tamil manifest itself is mixed-language
(ta 2,271 of its 4,571 rows, rest replay languages), which the stage table
above accounts for as-is.

## G1 base profile (tool conventions documented in the receipts)

- 70 base segments, 70 (base,modifier) combos, 12 modifier names;
  **pharyngealized: 0 hosts / 0 tokens**; single-host traits:
  centralized (a, 13,380 tok), devoiced (r), raised (r).
- Speakers: 10,256 ids, effective ≈5,157 by tokens (mostly per-utterance ids).
- FR donor: 72 speakers (effective 71), +y/ø front-rounded segments.
- Kabyle donor: 144 speakers (effective 135).
- Expected exposure (tool's uniform-sampling estimate, caveated in tool
  output): FR at 500 steps × batch 32 × share 0.5 — see profile JSONs.

## Selection strategies at equal budget (G1 pool, 30 charged minutes)

`dataset_selection.py` compare-all (dgx run, 8m47s wall — mpi_lite is the
expensive strategy at full-pool scale):

| strategy | minutes | rows | combos | note |
|---|---:|---:|---:|---|
| coverage_greedy | 3.43 | 49 | 70/70 | saturates symbol combos, stops at zero gain |
| host_balanced | 3.39 | 44 | 70/70 | same saturation, fewest rows |
| mpi_lite | 30.0 | 341 | 70/70 | keeps buying orthogonal-host/context depth past combo saturation |
| contrast_dense | 30.0 | 683 | 44 | spends budget on common-phone rows |
| random_matched | 30.0 | 274 | 47 | baseline |

Reading: at G1-pool scale the *symbolic* combo space (70) saturates in
~3.4 minutes of well-chosen audio; everything beyond that is host/context/
speaker/prosody depth, which is exactly where mpi_lite's logdet term keeps
paying and random/contrast strategies waste budget. Budget-matched
comparisons must therefore be made at the small-budget end (≤5 min) or on
depth metrics (hosts ≥3 count, context coverage), not combo counts alone.

## Weight-delta smoke (tool validation, not a finding)

`weight_delta.py` on real checkpoints (dgx, ema): task-vector cosine
FX4000−W2 vs FX500−W2 = 0.549 overall (model 0.580, cpe 0.526);
‖Δ4000‖ = 20.13 vs ‖Δ500‖ = 5.24 (×3.8 growth 500→4k). Loader overlay
spot-checks passed via the CLI run (314 tensors compared, no shape
mismatches). This is the instrument for the Neon Q3 layer-wise audit;
no architectural conclusion is drawn from the smoke alone.
