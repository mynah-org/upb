# Track C A3 readout receipt — verdict INCONCLUSIVE (2026-12-22)

Status: readout EXECUTED on dgx2 (2026-12-22T08:19–08:27+01:00, under
`cpu.sh`). Raw: `a3_readout.json` (this dir). Decision module:
`experiments/prosody/a3_decide.py` (embedded in the readout and
recomputed identically on the dev Mac from the same dict — only
last-ulp float differences in three cell means, numpy worker vs
CPython summation order; verdict and every decision field equal).

## Blocker resolved (previous window's open item)

`pt_hidden_export.py`/`feat_candidates.py`/`probe_fit.py` were
reported not found after searches of the worker home trees. They
exist in this repo (`reviews/20261218_ptnasal/`, plus
`pt_nasal_export.py` in `reviews/20261217_ptnasal/`) and on dgx2 at
`/tmp/ptpatch_read/` + `/tmp/ptnasal18/` (R1 pools:
`r1_hidden` prefix, 3856 tokens, 2026-12-18). SHA-256 on dgx2,
dgx (deployed symmetric 2026-12-22) and this checkout agree:
exporter `73a3e6b0…`, feat `1db156b2…`, probe `6fe1c27d…`,
pt_nasal_export `c4d5bf1b…`. Deployed `readout_a3.py`
(`63959ba3…`) to `~/upb/reviews/20261222_a3impl/` on both workers
(`a3_decide.py` `b3f5edce…` already identical on dgx2; deployed
to dgx this window). Environment fingerprint both workers:
python 3.12.3, torch 2.10.0+cu130, numpy 2.5.4, transformers
4.56.0; STIT pin `8b9631f` src used explicitly.

Inputs: PAIRS `staging-ptpatch/pt_nasal_pairs.jsonl` (30 rows),
CAPTURE_DIR `PTPREFILL-CAPTURE-GATE0B`, SWEEP_ROOT
`exp/nc1` (12 `A3-C*` dirs), R1_PREFIX `/tmp/ptnasal18/r1_hidden`,
R1_EXTRACT `/tmp/ptnasal18/r1_hidden.jsonl`, EXPORTER_DIR
`/tmp/ptpatch_read`, STIT_SRC `upb-runtime/stit/8b9631f/src`.
Frozen thresholds reproduce Gate-0a exactly: probe_frozen
-4.857163, probe_primary -6.958065, posterior_f5 -2.093172.
Integrity: 15 pairs, 180 cell items (12 parity skipped by design),
0 skipped cell dirs, applied 15/15 in every cell, C9 (alpha=0)
delta exactly 0.0 (max abs 0.0, n=14 usable after cap exclusion),
machinery_failed=false, qualifying n=15.

## Verdict (locked DESIGN sec.8 / sec.65 rules): INCONCLUSIVE

Reason code: `c1_median_below_25pct_of_clean_gap`.

Primary leg (probe_frozen, per-pair token-mean deltas vs own clean):

| quantity | value |
|---|---|
| clean gap median (15 pairs) | +3.43 (mean +3.46) — replicates Gate-0b +3.43 |
| C1 tgt-delta L12 a1.0 median | +0.212 (mean +1.028; pooled-token median -0.147, desc.) |
| 25% of clean gap (magnitude floor) | 0.857 — C1 median isbelow it |
| C1 median bootstrap CI95 | [-1.28, +2.34] (contains 0) |
| C2 a0.5 median | -0.166 (dose monotone C2<C1 holds trivially) |
| C3 wrong-delta median | +1.252 |
| S = median[d(C1)-d(C3)] | +0.247, CI95 [-1.21, +0.79] (contains 0) |
| C5 zero-shot delta median | -0.022 (no corroboration) |
| C7 distant median | +0.176 (within 0.25xgap null band) |
| C10 L0 median | -0.137 (within band) |
| C6 median / additivity | +0.430 / dominance (A=+0.210) |
| C11 (mod, -delta) median | +0.242 vs clean_mod (descriptive) |
| C12 (k=2 tgt) median | +1.345 (mean +2.264; descriptive, not gated) |

Reading (evidence classes): the locked rule fires INCONCLUSIVE, not
NEGATIVE — C1 and S medians are positive but C1 is far below the
25%-of-gap magnitude floor, C5 does not corroborate, and both CIs
contain zero. The k=1 LOPO steering direction does not reproduce
the Gate-0b A1 creation effect (+1.15 pooled) on this readout: the
pooled-token descriptive for C1 is -0.15. Descriptively (hypothesis
only, not gated): the wrong-modifier delta (C3 +1.25) and the k=2
span (C12 +1.34) shift the frozen leg more than the k=1 tgt delta,
which is the opposite specificity pattern from Gate-0b's falsifiers;
whether that reflects span width, delta estimation noise at n=14
estimators, or direction non-specificity is not resolved by this
readout. Per sec.65, a clean negative would route to the Neon #18
pivot; this is not a clean negative, and no larger-N steering is
licensed by this result alone. Any follow-up (k=2 primary, pooled
estimand, different layer) needs a new preregistration decision.

Limitations carried: F6 local integrity gates absent (sec.65
decision 6); single checkpoint (TRIM25P-S23@500), 15-pair pool;
per-pair token-mean estimand (pooled descriptive reported beside,
Gate-0b continuity); cap-frame exclusions 1/cell in C2-C6/C8-C10.

## NOT verified

- Scientific claim above PROVISIONAL-mechanism scope: one
  checkpoint/one panel; independent review of the readout path was
  the a3review PASS WITH FINDINGS (fix receipt) — this execution
  adds worker evidence (C9 exact identity, thresholds reproducing
  Gate-0a, embedded/recomputed decision agreement) but no new
  checkpoint replication.
- C12/C11 descriptive cells (not part of the gated verdict).
- Why C3/C12 descriptives exceed C1 (hypotheses above untested).
