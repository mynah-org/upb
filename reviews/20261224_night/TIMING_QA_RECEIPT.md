# Anchor-pool words[] recovery QA (2026-12-24, dgx1 CPU)

Pool: `~/upb-runtime/staging-step4/replay_pvdeespt_trim.jsonl`
(3,021 rows, 10 langs; pool file itself carries NO words[] — builders
dropped upstream timings, as recorded in the Mac windows).

Join (v2, `anchor_words_join2.py` worker-side, deterministic):
candidate stems {audio stem, split.source_audio stem, filename with
`<lang>__` prefixes stripped} → upstream `*_aligned.jsonl` words[]
(recipe_eu + recipe_africa roots). Output:
`exp/nc1/TFPROBE-M1/anchor_words_recovered_v2.jsonl` (pool untouched).

## Identity coverage (MEASURED)

| lang | rows | covered | monotonic |
|---|---|---|---|
| cs | 340 | 340 (100%) | 340 |
| de | 484 | 484 (100%) | 484 |
| en | 327 | 327 (100%) | 327 |
| es | 241 | 241 (100%) | 241 |
| hi | 284 | 284 (100%) | 284 |
| it | 374 | 374 (100%) | 374 |
| pt | 196 | 196 (100%) | 196 |
| sw | 360 | 0 | — |
| xh | 70 | 0 | — |
| yo | 345 | 0 | — |

sw/xh/yo aligned maps absent under recipe_africa/data/<lang>.cv
(audio only) — recovery for those three needs their aligned sources
(not located tonight; does not block the seven covered languages).

## Offset QA (pass 1, MEASURED)

Shift by `split.target_start_s` (0 for string-split rows), clip to pool
duration (`anchor_words_offset.py` → `anchor_words_shifted.jsonl`):
cs 338/340 valid under strict ±0.35s edge criteria; hi 197/284;
it 202/374; en 119/327. Diagnosis per language (median over covered):
- de/es/pt (offset 0 correct): last-word-end − pool_duration median
  −0.24s (trim trailing pad), first word start median ~0.55s (leading
  silence in MLS segments) — alignments are consistent; the strict
  ±0.35s criterion, not the data, rejects most rows. Usable with
  tolerances enddiff ∈ [−1.0, +0.35]s, first-start ≤ 1.0s.
- en (offset-positive rows): first-start median −2.67s after shifting —
  systematic anomaly: either offset semantics differ for r9pool-derived
  rows or the stem join matched a different aligned entry. NOT shipped
  as valid; needs per-source offset verification before any
  nucleus-weighted target for en.
- cs/hi/it offset rows: majority valid under strict criteria; residual
  invalids concentrated in edge tolerances above.

## Limit (recorded, not solved tonight)

Recovered words[] live on the SOURCE recording timeline; pool audio
is a trimmed slice (`staging-trim3`). Temporal offset recovery must
join the trim manifests (`staging-trim3/build_trim_manifests.py`
outputs) before nucleus-weighted targets can be built. Word durations
and inter-word gaps are translation-invariant and usable now; absolute
boundaries vs pool audio are NOT yet valid. No timings invented.

## fps accounting on anchor subset

Pending offset recovery (boundary quantization vs pool-audio frames
requires offsets). Mac-window accounting on local subsets stands:
phoneme-CTC infeasible 6.22% overall (36–39% worst subsets), nuclei
raw-feasible 100%, single-token nucleus CTC infeasible 1.39%
(corrected computation, neon_ind/RECONCILIATION.md).
