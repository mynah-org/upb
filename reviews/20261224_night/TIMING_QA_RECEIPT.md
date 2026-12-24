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
