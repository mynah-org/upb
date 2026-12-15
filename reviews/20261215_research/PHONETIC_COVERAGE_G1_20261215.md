# Phonetic coverage of the G1 pool and donor marginal gains — 2026-12-15

Tool: `experiments/prosody/phonetic_coverage.py` (pure CPU, 19 tests green),
run on dgx over the worker manifests (receipts: `coverage_g1.json`,
`coverage_greedy.json` under `readout-input-r0r5/` on dgx). Segmentation:
`phonetics_v2` feature_version=2, stress-stripped inventory (tool docstring
records every convention). This is a *symbolic* coverage measure over
broad IPA labels — orthogonal-rank (Neon D-optimality) is not yet computed
and click/emphatic token counts are recogniser-blind in both directions.

## G1 pool (11,412 rows, all usable, 0 skipped)

70 base segments, 70 (base, modifier) combos by the tool's proxy, 12
modifier names. Hosts per modifier (pooled):

| modifier | hosts | tokens |
|---|---:|---:|
| long | 23 | 41,058 |
| aspirated | 18 | 3,752 |
| nasalized | 7 (vowels) | 6,992 |
| syllabic | 5 | 558 |
| breathy | 4 (b + 3 clicks) | 102 |
| click_nasal | 3 (clicks) | 109 |
| voiced_diacritic | 3 (clicks) | 22 |
| ejective | 2 (t͡s, t͡ʃ) | 73 |
| dental_diacritic | 2 (d, t) | 7 |
| centralized | 1 (a) | 13,380 |
| devoiced | 1 (r) | 631 |
| raised | 1 (r) | 1,078 |
| **pharyngealized** | **0 — absent from the pool** | **0** |

Reading: the anchor's phonetic hull has literally zero pharyngealized
tokens; several modifiers sit on one host with thousands of tokens
(centralized on `a`). Host *count* and token *mass* are decoupled — the
≥3-host criterion fails for 6 of 13 modifiers, and collinearity (Neon's
critique) is not yet measured by this tool.

## Greedy marginal gain over the G1 base (tool's criterion order)

- **Kabyle donor** (`kab_train.jsonl`, CV17): +5 base segments
  (ç, ħ, ʕ, ʝ, β), +20 (base,modifier) combos — pharyngealized gains on
  r/s/t/z/ð and long on 15 hosts including q.
- **French donor** (`fr_dose/R3.jsonl`, 722 rows): +2 base segments,
  +3 combos.

Kabyle is selected first by the greedy rule; French adds little symbolic
coverage over G1 (consistent with its ≤500-step in-hull acquisition),
Kabyle adds a new modifier axis entirely (consistent with slower
out-of-hull consolidation). `q` itself is already a G1 base segment
(Yoruba loanwords) — its *pharyngealized/uvular host support* is what the
donor adds, which is exactly the confounding the anchor thesis predicts.

## Offline EOS ROC (Stage-0, existing cfg=1 traces, 0 GPU-h)

`experiments/prosody/eos_offline_roc.py` (12 tests green) on cfg=1
evaluator traces vs cfg=2 stop frames as reference (100 items):
crossing triggers detect 0–1% within ±3 frames at every threshold
(−1…−6; miss rate 54% at −1.0 falling to 8% at −6.0 with timing error
≈50 frames on triggered items); running-median delta triggers are
premature-dominated (delta=1: 100% premature) or miss at larger deltas;
energy gate is inactive on jsonl traces (no step norms logged — tomography
will log them). Conclusion: no offline R=1 trigger recovers stopping from
cond-only traces of the drifted cfg=1 trajectories; the reference itself
moves with the trajectory. This strengthens the case that the tomography
2×2 (flow×EOS decoupling) is the discriminating next step, not threshold
tuning on existing traces.
