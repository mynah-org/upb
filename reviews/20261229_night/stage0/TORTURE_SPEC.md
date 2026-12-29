# Permanent EOS torture battery — spec v1 (2026-12-29)

Extends the permanent preserve battery (94 items x seeds 11/29) rather than
replacing it. Panel built on dgx1 by `/tmp/build_torture.py` (recorded logic
in this directory's receipts; panel at
`upb-runtime/staging-night28/panel_torture.jsonl`, build receipt
`torture_build.json`).

## Composition (308 held-out items, deduped by filename)

| source | n | notes |
|--------|---|-------|
| preserve panel_test8 | 202 | held-out base (all rows of the file; the 94-item battery subset is inside) |
| mls23clean test.jsonl fresh (not in preserve) | 74 | yo 30, pt 16, de/es/it/cs/hi/sw/xh/rw remainder disjoint by filename |
| ar powered panel | 32 | held-out Arabic (existing panel) |

By language: cs 23, en 30, hi 30, it 28, rw 10, sw 21, xh 30, yo 30, pt 16,
es 30, de 28, ar 32. Slices (tags measured on references):
`long10` 103 (ref duration >= 10 s), `coda_voiceless` 33 (IPA-final
voiceless obstruent/fricative), `pause12` 6 (internal silence run >= 1.2 s
in the reference by RMS activity), `repeat_word` 6. All sources are
held-out splits (mls23clean clean test split / preserve held-out /
Arabic powered held-out) — no training-pool rows.

Known limits of v1: rw/pt small; `pause12` slice tiny (generated-internal
pauses are the controller-cut risk, measured during evaluation, not only
from references); long slice caps at ~12 s (test clips are segmented);
no cross-speaker prompt variants yet (self-prompt only, as in preserve).

## Evaluation protocol (when run)

Generations: seeds 11 + 29 (308 items x 2 = 616 gens/arm), cfg=2,
thr=-1.0, countdown 1 — paired OFF (native) vs ON (controller) on identical
items/prompts/seeds. Metrics reported RAW (native generation) and SERVED
(controller output) separately:
- terminal silence (STIT speech_bounds on wav): p50/p90/p95/p99/max,
  rates >1/2/5 s — overall, per language, worst-language;
- frame-cap rate, explicit FAILED_BOUNDED / FAILED_NUMERICAL counts;
- premature cuts: offline activity (hysteresis RMS) after the served stop,
  per item, with the cut items listed (no silent aggregation);
- content: phone recall/PER floor where calibrated (XLSR evaluable subset),
  reported as UNMEASURED where the recogniser cannot represent the phones.

## Gates (pre-registered shape; thresholds finalized before candidate runs)

Per Helium Q4 reconciliation: ZERO is claimed only for code-enforced
invariants (unbounded generation, silent success on numerical failure,
unreported termination reason). Statistical objectives at item level with
clustered CIs by item (seeds are not independent items):
- served trail>2s rate: target 0 observed; at n=308 items the rule-of-three
  95% upper bound is ~1.0% item-level (per-language bounds much wider:
  yo n=30 → ~10% — no per-language zero claim at v1 sizes);
- trail p95 < ~0.8 s served (raw reported alongside, never hidden);
- no material premature-cut increase vs the OFF arm (paired, CI reported);
- phonetic retention battery unchanged (existing probe cells).

Zero observed failures is never reported as zero population probability.

## Status

Panel READY (built, dedupe checked). Evaluations DESIGN-ONLY until the
Track-A controller validation readout (CTRL94) decides adoption; the panel
itself is controller-agnostic and reusable for any candidate.
