# Independent review V2 — §58/§59 readout code (2026-12-20)

Scope read in full: `reviews/20261219_step5read/corrected_readout.py` (v2,
sha256 `c4cb7d420c2e25a167981d9b9784fcdefecd8a90533dc35919063a7fe794bebd`,
matches the sha quoted in `REPORT.md`),
`reviews/20261219_step5read/probe_delta_cluster.py` (byte-identical copy in
`reviews/20261220_neon14/`, sha256 `0fa3e9bb…`), `REPORT.md`,
`RECONCILIATION.md`, the F1–F11 findings in
`reviews/20261219_step5read/REVIEW.md`, the precedent
`reviews/20261218_trim25pread/analyze_trim17pread.py`, and the gate texts in
Neon #11 Q3 (`reviews/20261218_neon11/NEON_RAW11_20261218.txt`) and
`docs/SUPERVISED_TRACK.md` §58/§59. Method: line-by-line reading plus
synthetic pure-Python probes on this Mac (scratch under
`/tmp/reviewv2.ERziBT/`, repo untouched except this file). No torch, GPU,
SSH or worker access attempted. `corrected_readout.py` was not run
end-to-end (its recognition inputs live only on the workers); its recorded
outputs were checked for internal consistency against `REPORT.md`, and
`probe_delta_cluster.py` was re-run bit-for-bit on the repo token files.

## Bottom line

- **No HIGH-severity residual defect. Recorded §58 verdicts and §59 B1/B2
  verdicts stand.** One MEDIUM item (V2-A) leaves exactly one recorded claim
  unverified: B3's PT PASS is computed vs parent only, while the §59
  declaration requires the conjunctive vs-parent-AND-anchor form including
  ANCHOR_PT, which the code never loads.
- F1, F2, F3, F6 are truly closed in v2 (synthetic evidence below). F5 is
  closed in substance. F4, F8, F11 are not addressed by the v2 files at all
  (no caps/manifest/staging code in them) — their numbers remain
  UNVERIFIED by this review. F7 is half-closed (B=20000 now; RNG-reset
  correlation persists).

## F1–F11 closure check

- **F1 (winsor form) — CLOSED.** Diffs winsorized two-sided at Type-7
  5th/95th percentiles recomputed inside each resample
  (`corrected_readout.py:77-81,106-115`). REVIEW F1 synthetic (diffs
  `[1.9, 0×19]`, old code Δ=0.0 CI[0,0] PASS): v2 gives
  `pt=0.0048 CI=[0.0, 0.285] gate=False` — the manufactured degenerate CI is
  gone. The v1→v2 Type-7 pin flipped no recorded gate (step-4 PT winsor
  CI-up +0.0165→+0.0169 PASS both; A2 PT FAIL both).
- **F2 (PV valid-only scope) — CLOSED.** Valid-only in every PV leg
  (`unit_diffs:162-172`, `unit_rows:189-196`, macro from the valid common
  set `:203-205`). Synthetic with a divergent invalid language: valid-only
  pooled delta `0.0` (hi excluded).
- **F3 (PV unit bootstrap) — CLOSED.** Pooled resamples units with one
  index set applied to both arms (`:122,137-140`); PV winsor runs on
  seed-averaged unit diffs (`:200-201`).
- **F4 (caps gate fail-open) — NOT ADDRESSED in v2.** `corrected_readout.py`
  contains no caps code at all (grep `hit_max_frames|caps`: 0 hits). The
  B1/B2/B3 caps verdicts in `REPORT.md` come from scored-summary/staging
  artifacts outside the reviewed files. Caps numbers are UNVERIFIED here.
- **F5 (AR criterion) — CLOSED in substance.** Computed in code
  (`:258-268`): `pooled ≤ 0.315`, `mean_utt ≤ 0.322`, pooled-CI-up `< 0`,
  matching §59 "≤ floor+0.05 both estimators AND paired CI<0"
  (`SUPERVISED_TRACK.md:2524-2525`). Every recorded arm also passes the
  winsor-CI `< 0` reading (thinnest: step-4 winsor CI-up −0.0044), so the
  pooled-CI choice is immaterial on record. Residues: V2-F, V2-J. Floor
  subset identity remains explicitly unverified (`:252-254` comment says so).
- **F6 (probe cluster CI / occurrence pairing) — CLOSED.** Speaker-cluster
  paired bootstrap (`probe_delta_cluster.py:64-80`) and fail-closed
  full-sequence parity (`:27-40,57-69`). Synthetic evidence under "Checked".
- **F7 (RNG reuse / degenerate edge / B) — PARTIALLY closed.** B=20000 in
  both files now. The per-(arm,pair) `Random(SEED)` reset persists
  (`probe_delta_cluster.py:74`, V2-H); single-speaker degenerate CIs are
  inherent to cluster bootstrap.
- **F8 (manifest builders) — NOT in v2 scope, NOT verified.** The B-arm
  builders in `reviews/20261220_neon14/` were outside the assigned files.
- **F9 (literal §58 forms) — CLOSED as reporting.** §59 prospectively
  redefined the q/ʕ forms (`SUPERVISED_TRACK.md:2525-2529`);
  `REPORT.md` reads them honestly (B1 ʕ Δ=−0.0308 FAIL by 0.0008 against
  ≥−0.03; B3 ʕ recall 0.938 also meets the old literal ≥0.90). The
  FA cluster-CI-up legs for B2/B3 are disclosed as not computed; no verdict
  depends on them (see NOT verified).
- **F10 (robustness) — MOSTLY closed.** Duplicates raise
  (`index_items:100-101`, synthetic verified); empty common set fails
  closed (`pooled_form:120-124`, synthetic verified); Type-7 replaces
  nearest-rank. Residues V2-D/E/F/I. `auc.py` is not part of v2.
- **F11 (staging hashes) — NOT in v2 scope, NOT verified.**
  `stage_b_readout.sh` was not read. Partial mitigation inside v2:
  `arms_sha256` recorded (`:237`) and the quoted code sha matches the file.

## New / residual findings

### V2-A — MEDIUM: ANCHOR_PT conjunctive leg absent from code

`corrected_readout.py:34-48` (no ANCHOR_PT entry) and `:238-244` (singles
list has DE/ES anchors but no PT anchor). §59 declares retention
"vs parent AND frozen anchors incl. ANCHOR_PT, conjunctive"
(`SUPERVISED_TRACK.md:2518-2521`). No `PT_vs_ANCHOR` contrast exists in any
`b*_corrected2.json`. `RECONCILIATION.md:43` asserts the parent file is the
same baseline doc as the anchor, but the code never loads or hash-asserts an
anchor PT file, so that identity is an unverified external assertion.
Retrospective impact: B1/B2 PT FAIL stands (parent leg fails alone;
conjunctive FAIL regardless). **B3's "PT PASS both legs" is verified only
vs parent** — as a §59-conjunctive PASS it REQUIRES RE-EVALUATION (one hash
assert `parent_pt == anchor_pt`, or one extra contrast). B3 is the input to
the §60 replication design, so the caveat propagates there.

### V2-B — LOW: PV pooled estimand silently switched vs precedent; "points unchanged" note inaccurate for PV

v2 PV pooled = ratio of sums of unit E/R means (`:189-199`, via
`pooled_form`). Precedent `pooled_valid` is the mean of unit PER diffs
(`analyze_trim17pread.py:62-64,84`). Synthetic with unequal ref_len
(10 vs 100): precedent `0.12` vs v2 `0.0545`; with equal ref_len both give
`0.075`. The v2 estimand is defensible (it equals valid-only row-pooled PER
under constant seed counts and matches the singles pooled form; Q4(iv)
declared "unit E/R means"), but the switch vs the precedent gated form is
documented nowhere, and the output note "Pooled points unchanged vs
step4_readout" (`:272-274`) is false for PV against the original v0
all-language leg (it holds only v1→v2). Retrospective impact: none on
verdicts — every recorded PV pooled-valid CI-up ≤ +0.0121 (bound +0.020)
and the precedent-consistent winsor leg also passes everywhere. PV PASSes
remain VALID; the definition should be stated before precedent comparisons
are cited.

### V2-C — LOW: bootstrap CI percentile is floor-truncated, not Type-7

`boot_sorted` (`corrected_readout.py:84-87`) and the probe CI
(`probe_delta_cluster.py:85-86`) use `int(p*(B-1))` (indices 499 / 19499 at
B=20000) instead of Type-7 interpolation (499.975 / 19499.025). The pinned
Type-7 convention applies only to the winsor percentiles (`pct:64-74`),
despite the docstring's broader phrasing. Measured deviation on a synthetic
B=20000 bootstrap array: lower bound differs by 1.7e-5, upper by 1.2e-6
(tail order-stat gaps 2e-5 / 2e-6). The thinnest recorded gate margin is
4e-4 (step-4 PT pooled CI-up +0.0196 vs +0.020), >20× the deviation, and
the convention matches the precedent (`analyze_trim17pread.py:54`). No
recorded verdict can flip from this. LOW/info.

### V2-D — LOW: residual traceback (crash-open) paths; no FAILED record written

Fail-closed in effect (non-zero exit, no JSON emitted) but via traceback,
contradicting RECONCILIATION's "FAILED record, not a traceback":

1. `probe_delta_cluster.py:80` — a PAIRS pair with zero marked cv17 tokens
   in both files passes parity (`[] == []`) then dies with
   `ZeroDivisionError` in the bootstrap loop (synthetic verified). It also
   loses all previously computed arms (`:91` writes only at the end).
2. `corrected_readout.py:223-229` — `agg_ar` on an empty/per-None-only AR
   doc dies with `ZeroDivisionError` (synthetic verified), before any
   output is written.
3. Latent, unreachable via `main` today: `winsor_q3([])` →
   `TypeError` via `boot_sorted([])` → `IndexError` (`:84-87,106-115`);
   macro `fmean([])` (`:205`).
4. `pooled_form`'s `SystemExit("FAILED: …")` (`:121-124`) likewise writes
   no record file — stderr only.

Retrospective impact: none (all recorded panels non-empty; smallest probe
pair n=11). No wrong verdict can be emitted on these paths.

### V2-E — LOW: no minimum-n guard; degenerate panels can pass gates

Synthetic: `winsor_q3([0.01]) → (0.01, [0.01, 0.01], True)`;
`pooled_form` with m=1 and the probe with one speaker behave the same way
(point-mass CI, gate decided by the point alone). Recorded panels are
n=100 items / 60 PV units / 60 AR / 54–65 tokens from 24–26 speakers, so no
recorded impact. A future small-panel run would fail open.

### V2-F — LOW: AR bound legs and paired leg can silently use different panels

`agg_ar` (`:223-229`) counts all per-not-None rows with no duplicate or
common-set filtering; the §58 bound legs read `agg_ar`, the paired leg
reads the common set, and the `n == 60` assert (`:255`) checks only the agg
counts. Synthetic: a duplicate-containing doc is silently pooled over both
rows (`agg_ar` pooled 0.5 on the dup fixture). In `main` order
`contrast_single` (which raises on duplicates) runs before `agg_ar`
(`:249-251`), so duplicates currently explode loudly; but a
duplicate-plus-missing swap preserving agg n=60 with common=59 would pass
the assert with bound legs over 60 rows (one duplicated) and paired leg
over 59. Recorded arms all show `n_common = agg n = 60` — no impact.

### V2-G — LOW: PV panel silently shrinks on ref_len=0/missing items

`index_items` drops per-None items (`:96-98`) before the strict PV
seed-set comparison (`:183-188`), so an item with `ref_len=0` in both docs
exits the panel with no FAILED. Synthetic: 3-item valid panel with one
ref_len=0 item in both docs → `n_units_common=2`, no exit. Recorded arms
all report 60 units — no impact; the reported `n_units_common` is the only
mitigation.

### V2-H — LOW: probe RNG reset per (arm, pair) persists (F7 residue)

`probe_delta_cluster.py:74` re-seeds `Random(SEED)` for every pair (and
arm), so all CIs draw correlated index streams — marginally valid,
jointly correlated, undocumented. `corrected_readout.py` instead uses one
sequential stream (`:233`), which is deterministic but couples every CI to
contrast order/count. No recorded impact: all probe outputs reproduce
exactly, and no recorded margin is within bootstrap Monte Carlo noise
(B=20000; B1 ʕ Δ=−2/65 is an exact count ratio, not MC-dependent).

### V2-I — LOW: import side-effects and token-loader brittleness

`corrected_readout.py:30-32` reads `sys.argv[1:3]` at import time (the
synthetic harness had to fake argv before importing; under a test runner
this raises or misparses). `probe_delta_cluster.py:22-24` double-parses
each line and crashes with `JSONDecodeError` on a blank line (synthetic
verified); file handles are never closed. No recorded impact.

### V2-J — LOW: legacy retention-gate fields still exported on the AR contrast

`contrast_single` exports `pooled_gate`/`winsorQ3_gate` (`:153-157`); for AR
only `dual_gate_Q3` is popped (`:257`), leaving `pooled_gate=true` in every
recorded AR contrast next to `ar_criterion`. A future reader can cite the
wrong gate for AR. All recorded AR arms pass both readings — no impact.

## Checked, no defect found (and how)

- **Type-7 percentile (`pct:64-74`)** vs the independent oracle
  `statistics.quantiles(method='inclusive')`: max diff 2.2e-15 over
  n ∈ {1,2,3,4,5,10,60,100,188,300} × 30 trials (tie-heavy values) ×
  p ∈ {0.05, 0.95}. n=1 returns the value; empty returns NaN; all-tie
  inputs return the tie value; at n=100 the bounds are 4.95/94.05 with
  exactly 5 items clamped per tail — the Neon #14 asymmetric clamp
  (4 low / 5 high) is gone.
- **Winsor bootstrap** resamples diffs then re-winsorizes inside each
  resample (`:111-113`, point uses the same function `:108,77-81`); F1
  synthetic flips PASS→FAIL as required (above). `lo ≤ hi` always (sorted
  percentiles), so no inverted-clamp path.
- **`gate()` boundaries** (`:90-91`): `(0.015, [·, 0.020]) → True`;
  +1e-7 on either leg → `False`; NaN point, `None` point, `[]`, and
  `[None, None]` CIs all → `False` (fail-closed under NaN propagation;
  NaN winsor point verified). Matches Neon #11 Q3 "point ≤ +0.015, CI-up
  ≤ +0.020" verbatim, inclusive at both bounds as preregistered.
- **Pooled pairing**: one index set per replicate applied to both arms
  (`:138-140`); point is the ratio-of-sums over common units.
- **`pooled_form` replicate weighting**: the helper alone weights units by
  seed-replicate count (synthetic 0.0417 row-weighted vs 0.05 unit-mean),
  but both call sites block unequal counts — singles set unit = full
  (lang, filename, seed) key (one row per unit per arm by construction),
  and PV enforces strict seed-set + valid_languages equality fail-closed
  (`:179-188`; synthetics: valid-mismatch and extra-seed both →
  `SystemExit FAILED`). The F3-adjacent risk is closed at the call sites.
- **Macro-valid stratified bootstrap** (`:203-211`) reproduces the
  precedent `macro_paired` exactly on a synthetic two-language/two-seed
  fixture given a fresh identical RNG stream (point 0.075, CI
  [−0.05, 0.20] both): within-language resampling, fmean of language means,
  seed-averaged unit PERs. (In `main` the stream is continued, not fresh —
  immaterial.)
- **Probe cluster bootstrap resamples speakers, correctly**
  (`probe_delta_cluster.py:76-80`): speakers drawn with replacement, all
  tokens of each drawn speaker included with multiplicity, statistic =
  token-pooled mean matching the point estimand. Independent
  reimplementation from that spec reproduced the script CI exactly on a
  synthetic (2 speakers, diffs concentrated in one: cluster CI [−1, 1]
  vs token-iid [−0.2, 1]).
- **Probe pairing/occurrence**: full file-order sequence parity including
  speaker (`:27-29,57-59`) makes the per-token speaker check (`:67-69`)
  redundant but harmless; occurrence indexing mirrors the precedent.
  Synthetics: reversed-order arm → `FAILED … file-order mismatch`
  (exit 1); speaker-mismatch arm → FAILED; duplicate-key occurrence swap
  → delta 0.0 (diffs +1/−1 correctly paired by occurrence). Marked-only
  scope and the `source=="cv17"` filter are consistent between parity and
  pairing.
- **Recorded probe outputs reproduce bit-for-bit**: re-running both
  `probe_delta_cluster.py` copies on the repo token files reproduces
  `probe_delta_cluster.json` (A1/A2) and all three
  `b*_probe_delta_cluster.json` exactly; the two `arfs0_tokens.jsonl`
  copies are hash-identical (`ae22fd29…`).
- **REPORT ↔ JSON consistency**: every retention and probe number cited
  for B1/B2/B3 in `REPORT.md` matches `b*_corrected2.json` /
  `b*_probe_delta_cluster.json` at the reported rounding (e.g. B1 PT
  pooled +0.0096 [−0.0024, +0.0218], winsor +0.0080 [−0.0046, +0.0212];
  B3 PT pooled −0.0094 [−0.0184, 0.0]; B3 q Δ +0.315 CI [+0.154, +0.490]).
  No `NaN`/`Infinity` tokens in any recorded corrected2/probe JSON (grep).
  §59 form readings in REPORT are arithmetically correct (B3 q: Δ point
  passes, recall and CI-lo legs fail → OR-branch fails; B1 ʕ Δ −0.0308
  fails ≥−0.03).

## Retrospective impact summary

- §58 A2 DIAGNOSTIC_FAIL: **VALID** (PT pooled leg fails alone; unchanged
  by every defect above).
- §58/§59 winsor and PV PASSes (step-4, A1, A2, B1–B3): **VALID as
  recorded** under the registered forms — v2 implements F1–F3 correctly
  and the recorded margins exceed the residual V2-C deviation by >20×.
  The underlying PER numbers are taken as recorded (inputs off-repo).
  Step-4 PT pooled CI-up +0.0196 (margin 4e-4) is the thinnest recorded
  margin; it is seed-fixed reproducible but within ~3 Monte Carlo SEs of
  the ideal bootstrap quantile — noted, not a code defect.
- §59 B1/B2 DIAGNOSTIC_FAIL: **VALID** (independent of caps, which this
  review did not verify).
- §59 B3: retention PASS **vs parent VALID as recorded; conjunctive
  vs-anchor PASS UNVERIFIED (V2-A)**. q FAIL VALID (CI-lo margin 0.046).
  ʕ retained PASS VALID on Δ/CI-lo/recall legs (margins ≥0.025); its FA
  CI-up leg is inferred (0 FA events ⇒ any resample CI-up is 0) but the FA
  token set itself was not verified here.
- §60 "not licensed" outcome: unaffected (it already requires more than
  B3 shows); the V2-A caveat applies to any future citation of B3's PT
  PASS as a §59-conjunctive pass.

## NOT verified

- Item-level recognition inputs on the workers (DE/ES/PT/PV/AR docs):
  `corrected_readout.py` was not executed end-to-end; every PER point/CI
  is taken as recorded, checked only for REPORT↔JSON consistency and
  code-form correctness.
- Caps and EOS numbers (B1 6/180, B2 1/180, B3 4/180, 8-seed rates,
  late-stop rates): produced by scripts outside the reviewed files
  (F4/F8/F11 remain open there).
- FA and AUC legs of the §59 q/ʕ forms (computed by probe_recompute/auc
  lineage, not by `probe_delta_cluster.py`); B2/B3 FA cluster CI-ups
  remain uncomputed per REPORT's own disclosure.
- ANCHOR_PT file identity vs `parent_pt.json` (V2-A), and all anchor
  files' contents.
- AR floor provenance/subset identity (arflr 0.265/0.272 on the same
  60-row panel) — flagged in the code itself (`:252-254`).
- PT Ins/Del/Sub decompositions and Stage-0 token/exposure audits
  (separate scripts; only their headline numbers were cross-read).
- Whether the V2-B pooled estimand (vs precedent `pooled_valid`) matches
  owner intent beyond the Q4(iv) text — a definition question for the
  coordinator, not decidable from code.
- No listening performed (PER/probe quantities only, as in REPORT).
