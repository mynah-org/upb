# Permanent EOS battery — frozen-parent baselines (Stage 0, 2026-12-28 night)

Panel: `panel_test8.jsonl` (preserve step, 12/language, seeds 11+29 both in
traces; 94 items × 2 seeds = 188 generations/arm), bundle rev `e58f996`,
entries `SA-N28-BATT-D3A3K` (raw weights) and `SA-N28-BATT-D3BAR-EMA`
(EMA), clone_guard VERIFIED before queueing. Readout:
`analyze_battery.py` over raw wavs with STIT `speech_bounds.measure_file`
(pinned worker tree `8b9631f3`, sha in `battery_v1.json`); full per-row
data in `battery_v1.json`.

## Measured (executed)

| arm | cap_rate | trail p50 | p90 | p95 | max | >1s | >2s | >5s | >10s |
|---|---|---|---|---|---|---|---|---|---|
| D3A3000 raw | 14/188 = 7.45% | 0.90 s | 7.48 | 15.02 | 16.92 | 45.7% | 27.1% | 14.4% | 7.45% |
| D3b@3000-R1 EMA | 9/188 = 4.79% | 0.84 s | 6.48 | 13.32 | 17.12 | 41.5% | 20.7% | 11.7% | 5.32% |

- Evaluator summary agrees (cap_rate identical; empty_rate 0 both arms;
  short_rate 0.53% both; long_rate 16.0% raw / 12.2% EMA).
- Per language (trail p50 / >2s rate): yo is catastrophic on both arms
  (p50 6.9/6.1 s, >2s 79%/71%, cap 41.7%/33.3%, median duration ratio
  1.95/1.79×); it is clean on both (p50 0.20 s, >2s 0%). cs/hi/rw/xh/en/sw
  intermediate (full table in `battery_v1.json`).
- Seed sensitivity (matched 94 filenames): cap-discordant pairs 12/94 raw,
  8/94 EMA — caps are seed-lottery items, not item-deterministic defects.
- `D3A3000-EMA` canonical baseline (`SA-N28-BATT-D3A3K-EMA`) PASSed later
  the same night: cap 5.85% (11/188), trail p50 0.88 s / p90 6.08 s /
  >2 s 20.7% / >5 s 11.2% / >10 s 5.85%; seed-discordant caps 9/94.
  Updated 3-arm readout (raw + both EMA) in `battery_v2.json`. EMA is
  better than raw on the same parent (cap 5.85% vs 7.45%, p90 6.08 vs
  7.48 s) — weights choice is an EOS-relevant variable, recorded, not
  tuned here.

## Limits (declared)

Single panel family (preserve/test8), self-prompt rows only, no
pause/quiet-coda adversarial slices yet — Neon XHigh Q3 correctly notes
the registered permanent battery still needs those slices before M-arm
promotion gates can use it. Terminal silence here is STIT energy-based
(speech_bounds trail), not recogniser-verified speech completion;
premature/omission truth needs the content leg (recogniser alignment),
owed. Duration-ratio cells are proxies. Zero empty generations observed
is a finite-panel observation, not a zero-rate proof.
