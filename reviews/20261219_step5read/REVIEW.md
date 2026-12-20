# Independent review — §58 step-5 readout/probe code (2026-12-20)

Scope read in full: `reviews/20261219_step4read/step4_readout.py`,
`probe_recompute.py`, `stage_step5_readout.sh`; `reviews/20261219_step5read/
build_a1_manifest.py`, `build_a2_manifest.py`, `auc.py`, `REPORT.md`,
`a2_readout.json`, `a1/a2_probe_recompute.json`, `a1/a2_tokens.jsonl`;
gate forms in `docs/SUPERVISED_TRACK.md` §56/§58, Neon #11 Q3
(`reviews/20261218_neon11/NEON_RAW11_20261218.txt:89-97`) and #12
reconciliation; precedent `reviews/20261218_trim25pread/analyze_trim17pread.py`
and step-4 `REPORT.md`. Method: line-by-line reading plus synthetic
pure-Python probes on this Mac (script retained at
`/tmp/step5_review_synth.py`, output quoted below). No torch, GPU, SSH or
worker access attempted. This review does not approve by agreement; every
finding below was reproduced or derived from a stated synthetic case.

## Bottom line

- **Step-5 A2 overall verdict (DIAGNOSTIC fail: PT retention + q) stands
  under every defect found.** PT fails the pooled leg alone (dual-bulk
  requires both forms); q fails recall, Δrecall and AUC forms
  independently; caps PASS was measured on full denominators.
- **All winsorized-leg PASSes (step-4 and step-5 A2) and both PV retention
  PASSes REQUIRE RE-EVALUATION** under the registered forms (F1–F3).
  Point estimates suggest they likely still pass; the required CIs cannot
  be recomputed from repo artifacts (item-level recognition files live
  only on the workers), so this is unverified, not assumed.
- **Probe token rates and AUCs are independently verified exact** from the
  repo token files (see "Checked, no defect").

## Findings

### F1 — HIGH: winsorized form implemented ≠ preregistered Q3 form

`step4_readout.py:71-73` (`pct95`, upper tail only), `:135-137` (each arm's
per-item PER capped at that arm's own 95th percentile over the common set,
caps computed once), `:152` (bootstrap of pre-winsorized diffs, caps fixed).
Registered form (Neon #11 Q3, adopted §56 and reused "unchanged" in §58):
"5%-Winsorized paired mean-utt ΔPER (winsorize paired item diffs d_i at the
5th/95th percentiles *inside* each bootstrap resample…)". Three deviations:
levels not diffs; one-sided not two-sided; caps fixed not recomputed per
resample.

Failing synthetic (n=20, A PERs [2.0, 0.1×19], B PERs [0.1×20], ref_len 10):
code winsor Δ = 0.0, CI [0.0, 0.0], `winsor_gate=True`, while raw
mean-utt/pooled Δ = +0.095. The Q3 form on the same data gives CI ≈
[0.000, +0.285] → gate FAIL. The level form can manufacture a degenerate
[0,0] CI by capping the single outlying arm at the other's bulk, which the
registered form cannot.

Retrospective impact: every winsor gate in `reviews/20261219_step4read/step4_readout.json`
and `a2_readout.json` (DE/ES/PT/PV vs parent and anchors) was computed
under the non-registered form → **REQUIRES RE-EVALUATION**. Step-4 REPORT
§5 disclosed the substitution ("stated form here; precedent … winsorized
deltas"), but step-5 REPORT §58 header claims "§56 forms reused unchanged",
which is inaccurate for this leg. Thinnest margins at risk: step-4 PT
winsor CI-up +0.0171 (margin 0.0029 to +0.020), step-5 A2 ES winsor CI-up
+0.0109 (margin 0.0091). A2 PT FAIL is unaffected (pooled leg fails alone).

### F2 — HIGH: PV PER leg pools invalid languages; `macro_valid_langs` is mislabelled

`step4_readout.py:112-122` (`aggregates` applies no valid-language filter;
"macro" at `:122` is the fmean over **all** languages), `:130-141`
(`paired` likewise). Synthetic: doc with cs (valid, PER 0.1) and hi
(invalid, PER 0.9) → `macro_valid_langs = 0.5`, the all-language mean.

Family precedent `analyze_trim17pread.py:56-61,91-95,212-218` computes
`pooled_valid` (valid_only=True) and stratified `macro_valid`, and those
were the gated PV forms (trim REPORT "PV macro PASS (CI-upper … ≤ +0.020)";
`SUPERVISED_TRACK.md:2293` "macro CI-upper ≤+0.020"). §56/§58 text does not
specify the PV PER scope, while the caps leg in the same reports is
explicitly valid-only. As implemented, the gated PV leg includes hi/rw/yo
(invalid, PER ≈ 0.26–0.53) in both arms.

Retrospective impact: step-5 A2 PV pooled Δ −0.0071 / winsor −0.0083 and
step-4 PV Δ −0.0038 / +0.0014 are all-language (188 rows, 8 langs).
From the published per-language pooled values, true-valid macro Δ is
−0.0114 for A2 (per-lang: cs 0.0000, en −0.0196, it −0.0087, sw +0.0160,
xh −0.0449) — point-wise pass under either scope, but the valid-only
pooled/winsor CIs are not derivable without item-level ref_len/edits.
**PV retention PASS (both steps) REQUIRES RE-EVALUATION** under one
declared scope (valid-only per precedent, or all-language if §56 intended
that — the text must say so). Overall arm verdicts unchanged (A2 fails PT;
step-4 fails caps).

### F3 — MEDIUM: PV bootstrap resamples item×seed rows, not units

`step4_readout.py:144-147` resamples the 188 (item, seed) rows of PV500
independently. Q3 specifies a "paired unit-level bootstrap"; the precedent
(`analyze_trim17pread.py:62-64`) resamples (language, filename) units with
seed replicates averaged. Treating seed-11/29 replicates of the same item
as independent understates the PV CI width. Margins: step-4 PV CI-ups
+0.0042 (pooled) / +0.0109 (winsor); A2 +0.0016 / +0.0019. A unit-level
widening (≈×1.4 worst case if replicates perfectly correlated) likely
still passes for A2 and probably for step-4, but this is inference, not
verification. DE/ES/PT/AR are single-seed in these readouts (items =
units) and are unaffected. **Re-evaluate jointly with F1/F2 on the worker
files.**

### F4 — MEDIUM: joint caps gate fails open; replicate identity never gated

`step4_readout.py:182-196`: `seed_caps` returns `valid_n` but the gates
(`:195-196`) test only counts — `valid_caps=0, valid_n=0` passes both
clauses (verified synthetically). The seed-11 replicate match
(`:198-203`) is computed and printed by nobody: no assert, no gate field
consumed by REPORT. Retrospective impact: **none on recorded verdicts** —
A2 valid_n is 60/60/60, pooled 180, replicate 94/94 in `a2_readout.json`,
and step-4's caps FAIL (7/180) was measured on full denominators.
Latent risk lands exactly on the pending A1 readout (REPORT §2), which
will run this same code path when its PV47 file is staged.

### F5 — MEDIUM: AR leg gate in code is not the §58 AR criterion; floor never computed

`step4_readout.py:155,180`: the AR contrast reuses the retention gate
(point ≤ +0.015 AND CI-up ≤ +0.020) and exports it as `dual_bulk_gate=true`.
§58 AR form is "≤ floor+0.05 AND paired < parent zero-shot". The code gate
would PASS an arm worse than ARFS0 by up to +0.015/+0.020. The floor
(pooled 0.265 / mean-utt 0.272) appears only as a hard-coded note
(`:208`); no floor comparison is computed and no check asserts the floor
row-set equals the 60-row panel. Retrospective impact: **recorded AR
PASSes stand on the manual reading**, which satisfies the stricter form —
A2 Δ −0.0398 [−0.0641, −0.0137], step-4 Δ −0.0277 CI entirely < 0, and
0.265 + 0.05 = 0.315 arithmetic is correct. But the JSON gate field is
misleading for any future reader, and floor subset identity is NOT
verified here (arflr provenance lives outside the reviewed files).

### F6 — MEDIUM: probe paired-Δ CI is item-level and order-dependent

`probe_recompute.py:69-92`: Δrecall CI resamples tokens i.i.d. (item
bootstrap), while the recall/FA CIs in the same output are speaker-cluster
(`:33-48`). With 54 q-marked tokens from 24 speakers, the item bootstrap
understates width for exactly the CI-lo ≥ +0.20 test §58 applies to it.
Pairing key (`:74-83`) assigns occurrence indices by file encounter order:
synthetic same-multiset arms in reversed order yield diffs [+1, −1] instead
of [0, 0]. This is load-bearing: 14 of 54 q-marked tokens share an
(item, phone, position) key with another token.

Retrospective impact: q FAIL verdicts are **unaffected** (Δ +0.185 with
lo +0.056/+0.074 is far below +0.20 under any wider CI; recall 0.241 <
0.40 and AUC < 0.75 fail independently). The REPORT's supporting reading
"Δrecall CI excluding 0 — a real partial-acquisition signal" **REQUIRES
RE-EVALUATION** with a speaker-cluster paired bootstrap. A1↔A2 token order
is identical (verified); ARFS0 token order could not be checked (file not
in repo) — occurrence parity between arm and ARFS0 is NOT verified.

### F7 — LOW: cluster-bootstrap RNG reuse and degenerate edge

`probe_recompute.py:59` resets `Random(12345)` for every (arm, pair), so
all marginal CIs draw from the same underlying stream (valid marginally,
correlated jointly, undocumented). Single-speaker members collapse to a
point CI (synthetic: 5/5 one speaker → [1.0, 1.0]). B=2000 percentile
bounds additionally carry Monte Carlo error of roughly ±0.005–0.01 at
n=54. No recorded impact: speaker counts are 18–26 per leg, and A1 ʕ FA
CI [0,0] correctly reflects 0/28.

### F8 — LOW: step-5 manifest builders are weaker than the step-4 fail-closed builder

`build_a1_manifest.py:5-6,11` / `build_a2_manifest.py:7-8,13`: checks are
`assert` (stripped under `python -O`, demonstrated), filename-order
equality and wav `exists()` only. No duplicate-filename check, no
panel↔manifest IPA/speaker/source equality, no panel hash assert (REPORT
§5 claims panel sha `aa618dc7…` "asserted equal" — that assertion is not
in this code), no wav arm-identity check. The step-4 precedent
(`build_probe_manifests.py:16-31`) exits 2 on duplicates, missing rows
and IPA mismatch. Retrospective impact: no evidence `-O` was used and the
builders as run would have fired; A1/A2 token files differ, excluding an
A1↔A2 swap. A swap with step-4 AR500 wavs cannot be excluded from repo
artifacts. Wav-dir contents on dgx NOT verified.

### F9 — LOW (reporting): two literal §58 forms are not what REPORT emphasises

(a) §58 ʕ|ħ retained form is recall ≥ 0.90; A1/A2 post 0.892 (58/65, one
token short). REPORT's "retained at parent level" (Δ 0.000 vs ARFS0) is
accurate and does not claim the 0.90 form PASS — but by the literal form
the leg FAILs. (b) q FA ≤ 0.15: A1 passes at point level (0.091) but its
cluster CI-upper is 0.167; §58 does not state point vs CI form. Neither
changes any arm verdict (q fails on recall/Δ/AUC regardless).

### F10 — LOW: robustness edges (crash or silent behaviour instead of fail-closed JSON)

`step4_readout.py:132-133` duplicate (language, filename, seed) keys
silently last-win in `paired` while `aggregates` counts duplicates
(synthetic: delta 0.8 from the second row; first row would give 0.0) —
no impact on recorded data (`n_common = n_a = n_b` = 100/188 in both
JSONs). Empty common set crashes with `ZeroDivisionError` (`:150`)
instead of a fail-closed record (synthetic verified). `auc.py:7`
divides by `len(pos)*len(neg)` unguarded (synthetic crash on empty).
`pct95` nearest-rank itself is correct for n = 20/60/100/188 (verified).

### F11 — LOW: staging script asserts no hashes; documented procedure ≠ script

`stage_step5_readout.sh:16-18,34` (in `reviews/20261219_step4read/`): no
`pipefail`, hashes printed but never asserted; the `arfs0` A1MAP entry
(`:14`) is overwritten by `:32-33`. The script stages A1 by direct
dgx2→dgx scp, which REPORT §4.3 states fails — the actual relay-via-Mac
procedure with per-hop SHA-256 is not captured in the script.
Retrospective impact: hashes are recorded in `a2_readout.json:arms_sha256`;
custody was manual. Worker-side state NOT verified here.

## Checked, no defect found (and how)

- **Bootstrap pairing (retention):** pooled resample draws one index set
  applied to both arms (`step4_readout.py:145-147`); winsor/mean-utt CIs
  resample paired diffs (`:137-138,152-154`). Pairing is correct by
  construction; the defects are the winsor *form* (F1) and PV unit
  handling (F3), not the pairing.
- **AUC:** Mann–Whitney with 0.5 tie credit (`auc.py:2-7`) verified on
  synthetics ([1,2] vs [1,3] → 0.375; all-tied → 0.5). `source=="cv17"`
  filtering present in both `auc.py:10` and `probe_recompute.py:22`;
  both repo token files are 583/583 cv17 rows, so filtering is a no-op
  here but correctly coded.
- **Probe rates/AUC recomputed from repo tokens — exact match to REPORT:**
  A1 q|k recall 0.241 (13/54), FA 0.091 (5/55), AUC 0.663; A2 q|k 0.241,
  FA 0.164 (9/55), AUC 0.696; ʕ|ħ both recall 0.892 (58/65), FA 0.000 /
  0.036, AUC 0.993 / 0.976. Token schema carries every field the code
  indexes directly (`pair, member, speaker, item, phone, position,
  score, judged_marked, source`).
- **Caps counting on recorded data:** valid sets identical across all
  docs in `a2_readout.json` (cs/en/it/sw/xh); invalid-language caps
  correctly excluded (e.g. A2 PV500 seed-29 all_caps 8 vs valid_caps 0);
  pooled 2/180 and per-seed 0/0/2 match REPORT. Seed-11 replicate
  compares (edits, frames) over 94 items (`step4_readout.py:198-203`) —
  adequate as run (hyp_len/hit fields not compared; see F4 for the
  missing gate, not the comparison).
- **AR aggregates:** A2 AR pooled 0.2798 vs ARFS0 0.3196 in JSON matches
  REPORT Δ −0.0398; loop (Q3) predicate at `step4_readout.py:92` matches
  the registered definition verbatim.

## NOT verified

- Item-level recognition contents and every PER CI on the workers —
  F1/F2/F3 recomputation requires the dgx files; repo JSONs carry only
  aggregates. All PER numbers above are taken as recorded.
- ARFS0 token file: paired-Δ points/CIs, ARFS0 cluster CIs, and
  occurrence-order parity with A1/A2 (F6).
- Scorer execution (`ar_probe_score.py`), wav dirs, manifests and
  checkpoint hashes on dgx/dgx2; the Mac relay chain (F8, F11).
- AR floor (arflr pooled 0.265 / mean-utt 0.272) provenance and subset
  identity with the 60-row panel (F5).
- A1 retention/caps readout (REPORT §2 pending) — F4 applies when run.
- Monte Carlo error of the B=2000 probe CIs beyond the F7 estimate;
  no listening performed (PER/probe only, as REPORT §6 states).
- Whether §56 intended the PV PER scope as all-language or valid-only
  (F2) — the §58 text does not decide it; needs an explicit owner/Neon
  ruling before re-evaluation, not a silent code choice either way.

## Required before any of these numbers are cited as gated

1. Recompute DE/ES/PT/PV legs under the registered Q3 winsor form (F1)
   on the staged worker files; declare the PV scope (F2) and unit
   bootstrap (F3) in the preregistration text first.
2. Add denominator asserts to the caps gate and gate the seed-11
   replicate (F4) before running the A1 readout through the same path.
3. Recompute probe Δrecall with a speaker-cluster paired bootstrap (F6);
   archive the ARFS0 token file in-repo so pairing is auditable.
4. Correct the `dual_bulk_gate` label for the AR contrast or compute the
   actual §58 AR criterion (floor + paired < 0) in code (F5).

Overall §58 step-5 A2 verdict VALID as recorded (fail); PV-retention and
winsor-leg PASSes (step-4 and step-5) REQUIRES RE-EVALUATION; probe
recall/FA/AUC point values VALID; "CI excludes 0" supporting claim
REQUIRES RE-EVALUATION.
