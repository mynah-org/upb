# Track C A3 readout + decision module — implementation receipt (2026-12-22)

Status: IMPLEMENTED + pure-tested on the development Mac. NOT committed, no
ssh, no GPU. Any A3 result read through this code stays PROVISIONAL until
independent review + worker smoke complete (`docs/REVIEW_POLICY.md`,
DESIGN_A3 sec.5/10.9); F6 local gates are absent (sec.65 decision 6) and
that limitation rides on every claim.

## Files (only the four owned files created)

- `experiments/prosody/a3_decide.py` — NEW pure-stdlib decision module
  (no numpy, no torch, no worker imports).
- `reviews/20261222_a3impl/readout_a3.py` — NEW worker-side readout,
  adapted from `reviews/20261221_gate0a/readout_gate0a.py`.
- `tests/test_a3_decide.py` — NEW pure tests (21).
- `reviews/20261222_a3impl/READOUT_RECEIPT.md` — this receipt.

## What readout_a3.py does

Same CLI as readout_gate0a.py (`PAIRS CAPTURE_DIR SWEEP_ROOT R1_PREFIX
R1_EXTRACT EXPORTER_DIR STIT_SRC OUT.json`), same exporter subprocess,
same frozen legs (win/L10 rel1.0 + span/L12 rel0.1, posterior f5 R1
threshold), same per-pair results structure
(`clean_host`/`clean_mod` token calls + per-cell `tokens`/`summary` +
patch integrity fields). Deltas from gate0a:

1. **Cell discovery/mapping (fail-closed).** Glob
   `A3-C*/**/patch_run.json` under SWEEP_ROOT; `pr.parent.name` is parsed
   as `A3-{cell}-L{layer}-a{alpha}` and accepted only if it matches the
   locked table transcribed from `build_a3.py` CELLS
   (`build_a3.py:36-49`, naming `:88`): C1 L12/1.0, C2 L12/0.5, C3 L12/1.0,
   C4 L12/0.5, C5 L12/1.0, C6 L12/1.0, C7 L12/1.0, C8 L12/1.0, C9 L12/0.0,
   C10 L0/1.0, C11 L12/1.0, C12 L12/1.0. Unknown names, unknown cells
   (incl. blocked C13), layer/alpha mismatches, and duplicate roots for
   an already-kept cell are recorded in `results["skipped_cell_dirs"]`
   with a reason and printed — never guessed, never silent. Non-`patched`
   patch_run items are counted in `results["skipped_nonpatched_items"]`.
   Results cells are keyed by canonical id `"C1".."C12"`; the raw root
   name is kept per cell as `cell_dir`.
2. **Embedded decision.** After assembling results, `a3_decide.decide`
   runs on the dict and is stored at `results["a3_decision"]`. If that
   import/call fails on a worker, the readout still writes its results
   with a fail-closed `INCONCLUSIVE` decision recording the exception
   (the decision is recomputable on the Mac from the same dict).
3. **Import discipline.** Unlike readout_gate0a.py (executes at import),
   this script uses a `main()` + `__main__` guard (chosen for parity of
   behaviour with testability): top level is stdlib-only, numpy /
   `feat_candidates` / `probe_fit` import inside `main()`, so the pure
   tag-mapping helpers import on the dev machine with no side effects.

## a3_decide.decide — conventions (stated, pinned by tests)

- **Primary leg:** `probe_frozen_score` everywhere.
- **Token collapsing:** per pair, a condition score is the mean of
  `probe_frozen_score` over tokens with finite score and status
  `"ok"` (absent status accepted; present non-`"ok"` excluded),
  applied **symmetrically** to clean and cell tokens.
  `d(cell) = cell_mean − own_clean_mean` (clean_host for C1–C10/C12,
  clean_mod for C11); cell medians/means are over pairs (DESIGN sec.6
  estimand, lines 287–293). A pooled-token median per cell (per-token
  deltas matched on `j`) is reported as `pooled_token_median_descriptive`
  only, never used by the verdict.
  *Why:* Gate-0b's headline medians reproduce exactly only under pooling
  (L12 a1.0: pooled median +1.15/mean +1.14 at n=22 tokens, DIST-L12
  +0.04, WRONGMOD-L12 −0.36; per-pair token-mean gives +1.05, +0.26,
  −0.32 at n=15), while its clean gap (+3.43, 14/15) reproduces under
  per-pair token-means. DESIGN sec.6 defines the estimand per item with
  median over qualifying pairs, so the decision uses per-pair
  token-averaged deltas consistently for cells and gap; the pooled
  field keeps Gate-0b continuity visible. **Open for coordinator/Neon
  confirmation** —_borderline verdicts could differ under pooling.
- **Cap frames:** cell entries with `frames >= 240` are excluded from
  that cell's deltas (and pooled tokens), counted per cell; they still
  count as applied when `patch_status` says so (sec.2.7/6).
- **Applied integrity:** `patch_status` accepted as applied =
  `{"applied", "patched"}` (real runner values per
  `activation_patching.py:2538`; `"patched"` is the item mode, accepted
  so a mode-as-status readout still reads), plus `"null_alpha0"` for C9.
  Denominator is `panel_n` = pairs present in the readout dict, so the
  rule is the sec.6 "15/15" when the panel is the full 15, and stays
  coherent if upstream sec.2 exclusions shrink the readout to a
  qualifying 12–14. Required cells (C1,C2,C3,C5,C7,C9,C10) with
  applied < panel_n, or usable-delta n < 12, or absent, set
  `machinery_failed`/structural fail → INCONCLUSIVE.
- **Bootstrap CI:** percentile bootstrap of the median over resampled
  pairs (items), `random.Random(seed)` (param, default 20261222),
  2000 resamples (param), 2.5/97.5 percentiles by linear interpolation.
  C1's CI resamples C1 deltas; S's CI resamples pairs jointly and
  recomputes the paired median (same index stream, C1 first). A CI
  containing 0 (lo <= 0 <= hi) on the positive path → INCONCLUSIVE.
- **Fail closed:** missing/malformed pairs, cells, tokens, clean scores
  yield `None` statistics, reasons, and INCONCLUSIVE — never a crash
  (tested on `{}`/empty/None-entry shapes). Raw dir-name cell keys
  (`A3-C1-L12-a1.0`) are normalised; two keys mapping to one cell for a
  pair are ambiguous → dropped for that pair with a reason.

## Verdict rule traceability (DESIGN_A3 sec.8, lines 348–376)

Rule order in code (`decide`): **(0)** integrity/N-floor/C9 →
INCONCLUSIVE; **(1)** NEGATIVE if C1 ≤ 0 or S ≤ 0 with C7/C10 nulls
intact vs the clean gap and machinery verified; **(2)** dose
non-monotone → INCONCLUSIVE; **(3)** (a) magnitude → INCONCLUSIVE if
below; **(4)** (d)/(e) null bands vs C1 → INCONCLUSIVE; **(5)** C5 →
INCONCLUSIVE downgrade; **(6)** CIs → INCONCLUSIVE; else SUPPORTED.

| DESIGN sec.8 clause | Implementation |
|---|---|
| (a) L348–350 C1 median > 0 and ≥ 25% of median clean gap | `thresholds.c1_min_fraction_of_median_clean_gap=0.25`; clean gap median (per-pair token-mean) must be > 0; shortfall on positive path → INCONCLUSIVE `c1_median_below_25pct_of_clean_gap` (not NEGATIVE: a small positive specific effect is not a clean negative) |
| (b) L350–351 S = median[d(C1)−d(C3)] > 0 paired | `specificity.S_median` over pairs with both deltas; S ≤ 0 routes to NEGATIVE/INCONCLUSIVE branch |
| (c) L351–352 monotone C2 < C1 medians | `dose.monotone_c2_lt_c1`; failure → INCONCLUSIVE `dose_non_monotone` (also sec.7.7 L335–338) |
| (d) L352 C7 null band \|median\| ≤ 0.25×C1 | `null_bands.C7.vs_c1`; failure → INCONCLUSIVE |
| (e) L353 C10 same band | `null_bands.C10.vs_c1`; failure → INCONCLUSIVE |
| (f) L353–354 C9 exactly 0 + integrity in C1/C3/C7 | `c9_identity` exact `== 0.0` on every usable pair (max\|d\| reported); applied==panel_n enforced for all required cells (superset of C1/C3/C7) |
| C5 L354–356 corroborates / ≈0 downgrades | `c5_corroboration`: median > 0 required, else INCONCLUSIVE `c5_not_corroborating_plus2_shift_reopened` (strict >0 operationalisation of "≈0") |
| Composition L357–361 additive/interference/dominance | `additivity`: A = median[d(C6)−d(C1)−d(C3)]; interference iff A < −0.25×C1_med; additive iff \|A\| ≤ 0.25×C1_med **and** paired median d(C6)−d(C1) > 0; dominance otherwise. Not classifiable (no C6/C1≤0) → `null` + reason; C6 does not gate the primary verdict (not in (a)–(f)) |
| NEGATIVE L362–366 C1≤0 or S≤0, nulls intact, machinery verified | Branch (1). **Interpretation flagged:** "C3/C7 nulls intact" is read as C7/C10 span/layer nulls intact vs clean gap (0.25×gap); C3's magnitude is the S evidence itself — a literal C3-null gate would make S≤0 unreachable when C1>0. Needs coordinator/Neon confirmation |
| INCONCLUSIVE L367–370 falsifier/integrity/dose/CI/N<12 | Branches (0),(2),(6) + `qualifying_n_below_12` (panel_n < 12) and per-required-cell n < 12; bounds are the reported per-pair deltas/counts on the full panel in the dict |
| L371–372 C11/C12/C13 never rescue primary | C11/C12 computed descriptively (C11 vs clean_mod), absent from required gates; C13 refused by the dir mapping (blocked) and by input normalisation |
| sec.65 lock (SUPERVISED_TRACK L2891–2894) | All numeric thresholds above are the locked sec.8 values; sec.65 (5) list matches |

## Tests run (dev Mac, this session)

- `python3 -m py_compile experiments/prosody/a3_decide.py
  reviews/20261222_a3impl/readout_a3.py tests/test_a3_decide.py` — OK.
- `python3 -m pytest -q tests/test_a3_decide.py
  tests/test_a3_steering.py` — **68 passed** (21 new decide/readout
  tests: SUPPORTED happy path, both NEGATIVE branches, dose reversal,
  C7/C10 null-band failures, C5 downgrade, CI-contains-0,
  below-25%-gap, C9 machinery-failed, applied-below-panel, missing
  cell, N<12, cap-frame accounting, malformed-input fail-closed,
  additive/interference/dominance, token-averaging pin, raw-key
  normalisation, tag-mapping fail-closed, purity).
- `python3 -m pytest -q tests/test_a3_build_deltas.py` — 6 passed
  (no-regression spot check).
- Import check: `readout_a3` imports with no side effects and no torch;
  `decide({})` returns INCONCLUSIVE.

## NOT verified

- **Worker exporter run:** `pt_hidden_export.py`, `feat_candidates`,
  `probe_fit`, R1 pools, and the scratch export on a DGX were not run
  (no ssh/GPU in this task); readout_a3.py is py_compile-checked only,
  like the gate0a pattern. Worker deps import only inside `main()`.
- **Real patch_run schema drift:** field names actually written by the
  A3 runner on the worker (`mode`, `patch_status`, `frames`,
  `filename`), the on-disk dir naming (float formatting `a1.0` vs
  `a1`), whether `patch_run.json` sits directly in the cell root
  (`pr.parent.name` parsing), and duplicate/extra roots under
  `A3-C*/` — all assumed from `build_a3.py` + `activation_patching.py`
  as read here; mismatches fail closed into `skipped_cell_dirs`, but
  that path is unexercised on real data.
- **Real A3 results:** `decide()` has never seen a genuine A3 readout
  (no entries run); verdict behaviour on real distributions (incl.
  distant-span refusals reducing C7 n, k=2/C12 stratum, C11 items
  keyed by mod filenames) is untested.
- **Deployment layout:** the embedded-decision import derives the repo
  root from `__file__` (`parents[2]`); whether the worker copy of this
  script lives at that relative location is unverified (failure there
  is recorded, not silent — see above).
- **Interpretation choices needing lock confirmation:** primary
  per-pair token-averaging vs Gate-0b pooled tokens; NEGATIVE-branch
  C3-null reading; C5 strict >0; C6 not gating SUPPORTED; applied
  denominator = readout panel_n vs literal 15.
- **Independent review + smoke:** owed before any result is
  authoritative (REVIEW_POLICY); C9 α=0 bit-equality on the worker
  smoke gates the batch (sec.65).
