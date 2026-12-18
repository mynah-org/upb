Independent read-only review — tracing every PASS path against B1-B7 and the pooled-aggregation hypothesis.

Found the pooled-exclusion asymmetry (FAIL/SKIPPED regimes dropped from pooled_raw) — now mapping each B-item to its governing condition and discriminating test.

# Independent review: `eos_repair.py` B1–B7 surgical fixes

**Overall verdict: FIX-FIRST.** The core gate precedence, cluster aggregation, export bindings, pathology-kind alignment, monotone CP ceiling, and bias-safety code are present and mostly correct. Two genuine-tool silent-PASS / exportable-candidate constructions remain (SKIPPED-regime recorded harm → PASS; uncovered premature-point → inconclusive-candidate), plus a raw-seed diagnose floor. Any one blocks per your fail-closed criterion.

Scope notes (facts): 77 test functions counted in `tests/test_eos_repair.py`. `experiments/r9/next/{eos_replay,eos_fit_adapter,derive_eos_ckpt}.py` are **absent from this workspace**, so `screen`/`choose_shift`/`classify`/`table` internals are UNVERIFIABLE here; claims about them below are labelled hypothesis. No tests were executed (read-only review); counterexamples are traced through the pure code in this file.

## PASS / exportable paths enumerated

| # | Path | Governing condition |
|---|---|---|
| A | `evaluate_validate` → `PASS` | `eos_repair.py:1323-1335`: `not any_fail and not any_inconclusive and not bias_use` |
| B | `run_validate` → PASS | A plus head-orig proof: missing → INCONCLUSIVE, failed → INTEGRITY_FAILED (`:2422-2429`) |
| C | Export normal stage | `val_pass is True` → `CANDIDATE_PENDING_FREE_RUNNING_CONFIRM` (`:2550-2569`) |
| D | Export inconclusive candidate | verdict INCONCLUSIVE + PROVEN + no hard/recorded → `CANDIDATE_FROM_INCONCLUSIVE…` (`:2558-2562`) |
| E | Export override / diagnose HEALTHY | explicit `--override-validate-fail` (stamped, `:2563`); diagnose HEALTHY → pipeline skip (`:2891-2896`) |

## B1 — uncovered-regime precedence + candidate hiding proven harm — **PARTIAL**

Fixed, with evidence:
- Coverage before hard gates, except proven harm: `proven_harm` = CP-lower catastrophe (`:1129-1130`), McNemar harm `p_harm <= 0.05` (`:1131-1132`), screen parity (`:1178-1179`); status ladder `:1184-1196` (`if proven_harm: FAIL elif not coverage_ok: INCONCLUSIVE/SKIPPED elif hard_fail…`).
- Hard reasons recorded for uncovered regimes and exposed separately: `"hard_fail_reasons": hard_fail if status=="FAIL" else []`, `"recorded_hard_reasons_uncovered": hard_fail if status!="FAIL"` (`:1225-1227`).
- Covered-only improvement: `if pathological and coverage_ok and gain_ok_ …: any_path_improvement=True` (`:1171-1172`).
- Candidate blocked by recorded reasons at export: `_recorded` from `proven_harm_reasons`+`recorded_hard_reasons_uncovered`, eligibility requires `not _hard and not _recorded` (`:2552-2561`).

Residents (constructions, traced):
1. **SKIPPED recorded harm → PASS (blocking).** BIG regime n=90 caps PASS + SMALL healthy regime n=10, refit `never`×2/`good`×8 vs served `good`×10, `allow_unjudged_regime=True`. SMALL: CP-lower(prem0)=0, McNemar harm p=1.0 → `proven_harm=[]`; hard list gets never-rate 0.20>0.01 and Δgood −0.20<−0.10, but status=`SKIPPED_ALLOW_UNJUDGED` (`:1190`), `hard_fail_reasons=[]` (`:1225`). `any_inconclusive` (`:1324-1326`) does not fire for a mixed PASS+SKIPPED set → verdict PASS; export PASS branch (`:2564-2569`) never inspects `_recorded`. Proven harm in plain terms (20% nevers introduced) exports at the normal stage.
2. **Premature-point hole → candidate (blocking).** `premature_point_le_0.05` is computed (`:1180`) but its reason is appended to `hard_fail` only in the covered-FAIL branch (`:1191-1194`). Single regime n=10, served `late`×10, refit `early`×1+`good`×9 (caps): CP-lower(1,10)≈0.005≤0.02, paired net 1≤limit 1, Δgood +0.9 → `hard_fail=[]`, `recorded=[]`, status INCONCLUSIVE. Export candidate eligibility (`:2558-2561`) checks neither this point failure nor `pooled.inconclusive_reasons` (pooled point 10%>0.03, CP-upper≈0.39) → eligible despite a 10% premature point, twice the hard ceiling.

Tests: discriminating — `test_validate_b1_unjudged_regime_is_inconclusive_not_fail` (tests:1090), `test_validate_proven_harm_fails_below_coverage` (tests:1492, CP + parity arms), `test_validate_skipped_regime_never_grants_pass` (tests:1506, gain arm only), `test_export_candidate_blocked_by_recorded_hard_reasons` (tests:1581). No test for constructions 1–2; McNemar-proven arm not isolated.

## B2 — dedup keys / cluster aggregation — **PARTIAL**

Fixed: validate gates aggregate by `(language, filename)` with worst-seed safety (`_SAFETY_RANK`, `any` premature/never) and mean good (`:843-884`); `filename=None` keyed by item id, never position (`:856-857`); pooled union via `aggregate_clusters(pooled_raw)` (`:1233`); pooled fit-bias input sorted by `(language, filename, id)` before first-wins dedupe (`:2217-2219`).

Residuals:
- Diagnose gates still consume **raw seed tables**: `replay.table(screen_items)` with no dedupe before the gate (`:1838-1847`); pooled diagnose dedupe (`:1870`) is descriptive only and first-wins in regime order — a poisoned second seed is hidden in `unique_by_filename` (per-regime gate may still catch it).
- Cluster key carries no regime/speaker/text/condition (by design): distinct trials reusing `(language, filename)` across regimes merge; worst-seed flags make this mostly conservative for premature/never rates, but good-frac averaging dilutes per-regime Δgood at pooled level (per-regime gates still apply).
- Unknown class strings rank 0 (`_SAFETY_RANK.get(c,0)`, `:878`) — treated as good-rank for safety (hypothesis; genuine `classify` vocabulary is external/absent).

Tests: `test_aggregate_clusters_none_filename_keyed_by_id` (tests:1562) discriminates id-vs-position; `test_evaluate_validate_dedupes_repeat_seeds_in_pooled` (tests:458). No discriminating test for the language component of the key (`test_dedupe_and_percentile`, tests:352, uses items with no language), shuffled-order worst-seed invariance, sorted bias dedupe, or poisoned-seed diagnose pooling.

## B3 — coverage false scope + held-out guardrail — **PARTIAL**

Fixed: covered/raw share floors with low-share-language quarantine (`:2265-2286`, gate `:1104-1112`); `coverage_contract` covered criteria judged≥15, share≥0.50, CP-lower≤0.02 ∧ (point≤0.05 ∨ count≤1), Δgood≥−0.05, Δprem≤+0.05, never≤0.01 (`:1431-1436`); held-out-failed scope dominates passed (`:1467-1472`); export refuses HELD_OUT_GUARDRAIL_FAILED without closed scope (`:2628-2631`), closed scope must be ⊆ covered and disjoint from failed (`:2622-2627`); `held_out_failures` → pooled hard FAIL (`:1263-1264`) when fit languages are supplied (`:2406-2417`).

Residuals:
- Covered thresholds are looser than validate gates: prem count ≤1 escape admits 1/15=6.7% (“covered”); Δgood −0.04 / Δprem +0.04 language is covered. Held-out languages judged 15–29 can be covered yet never `held_checked` (needs ≥30, `:1462`).
- Standalone `validate` without `--fit-labelled-language`: held-out guardrail NOT_EVALUATED (`:2401-2404`) and PASS is attainable — export re-derives it from the fit receipt and blocks by default, but with closed scope the export stage reverts to normal PASS (`:2652-2653`, `:2569`), and `covered_languages` can still list a held-failed language meeting the looser covered criteria.
- Export succeeds with `covered_languages=[]` (only non-empty `coverage.languages` is required, `:2616-2618`): e.g. one regime of 90 clusters split over 10 languages ×9 judged each — regime PASS, every language <15.
- Regime-level PASS dilutes per-language harm (small language at 100% premature inside a passing regime); export narrows `covered_languages`, validate verdict does not.

Tests: discriminating — `test_validate_labelled_share_covered_and_raw_floors` (tests:1103), `test_coverage_contract_pure` (tests:1010), `test_coverage_contract_failure_branches` (tests:1151), export held-out/closed-scope in `test_export_binding_mismatches` (tests:1246-1256). No test for `evaluate_validate(held_out_failures=…)`→FAIL, prem_n=1@15 covered escape, or covered-empty export.

## B4 — export bindings — **PARTIAL**

Fixed (strong): fit+validate receipts required (`:2516-2527`); head sha vs fit and validate (`:2537-2545`); fit status COMPLETE, checkpoint/weights/cfg (`:2574-2588`); validate checkpoint/weights/cfg/threshold/countdown vs fit/source (`:2589-2601`); supplied diagnose must be EOS_PATHOLOGY and match checkpoint/weights/cfg/threshold/countdown (`:2532-2536`, `:2602-2615`); source==out and overwrite refusals.

Residuals:
- **PASS branch ignores `_hard`, `_recorded`, `prove_status`, and verdict/pass consistency** (`:2550-2569`): only the candidate branch consults them. Genuine-tool consequence is B1 construction 1; forged/stale PASS receipts (pass=True, prove FAILED) also sail through.
- Diagnose receipt is optional standalone (pipeline always supplies, `:2949`); head-original is never cross-bound fit↔validate.
- Closed scope does not narrow stamped `covered_languages` (`:2643` vs `:2654`).

Tests: discriminating — `test_export_fail_closed_bindings` (tests:946), `test_export_binding_mismatches` (tests:1197). Code checks diagnose weights/cfg/threshold/countdown but only checkpoint mismatch is tested (tests:1243); no PASS+recorded / prove-forgery / omitted-diagnose test.

## B5 — typo'd regime names + pipeline pathology kinds (caps_eq) — **FIXED**

- Typo'd names: CLI exit 2 (`:3005-3010`) and `run_validate` ValueError (`:2157-2162`); test `test_validate_unknown_regime_name_exit2` (tests:1393).
- Kind alignment: diagnose `is_caps = never_rate > 0.01` only, caps_eq reported not gated (`:956-958`, gates string `:1017`); served-derived validate kind identical (`:2300-2302`, caps_eq only in basis text).
- Pipeline maps per-regime kinds from diagnose receipt into both caps and premature maps (`:2903-2908`), consumed by validate (`:2288-2294`).

Minor: stale docstring at `:939-940` still says caps includes caps_eq>10%; served-derived branch and premature-only pipeline e2e have no direct test (components covered by `test_diagnose_kind_aligned_with_healthy` tests:1573, `test_pipeline_pathology_to_export_e2e` tests:1451 caps arm, `test_validate_premature_pathological_requires_significance` tests:1539).

## B6 — bias-only safety, choose_shift alignment, monotone CP, deduped pooled fit, precedence — **PARTIAL**

Fixed in code: pooled safety (point≤0.03, CP-upper≤ceiling, never≤0.01) **and** per-regime safety (point≤0.05, CP-lower≤0.02, never≤0.01) must both pass (`:1281-1305`); grid extended to +4 (`:212-213`); selection on sorted deduped pooled items with `min_judged=60, max_unjudged_share=0.65` (`:2211-2223`); single ceiling 0.08 (`pooled_cp_ceiling` `:232-239`; enforced `:1244-1258`); precedence FAIL>INCONCLUSIVE>USE_BIAS_ONLY>PASS (`:1323-1335`); Δgood gates use unrounded delta (`:1085-1089`).

Residuals:
- `pooled_cp_ceiling()` is **never called** by `evaluate_validate` (only definition + test; `:1244` uses the constant directly with a comment). Monotonicity holds for the constant, but the scan test (tests:1517) does not exercise the evaluate integration at n=79→80.
- Bias comparison runs only on the common subset `bn` (`:1275-1277`) and uses rounded Δgood (`:1317-1320`): true Δ=+0.01996 rounds to 0.02 → PASS stands. Per-cluster good-fracs are rounded before averaging (`:882`), so “unrounded” delta (comment `:1086`) is exact only for single-seed clusters.
- If no shift qualifies (e.g. pooled fit judged <60), bias challenge is skipped entirely and PASS is unattainable to block via bias — documented (`min_judged=60`) but worth noting test `test_validate_pass_cli` (fit=30) passes unchallenged.
- External `choose_shift` tie-breaking (multiple perfect shifts on the grid) is UNVERIFIABLE in this workspace.

Tests: discriminating — `test_validate_choose_shift_share_path_cli` (tests:1614, share 0.467), `test_validate_bias_extended_grid_cli` (tests:1402), `test_validate_precedence_inconclusive_over_use_bias_only` (tests:1127), `test_validate_delta_good_unrounded_floor` (tests:1528), `test_pooled_cp_ceiling_monotone_scan` (tests:1517, function only). **Non-discriminating:** `test_validate_bias_extended_grid_and_per_regime_safety` (tests:1135) — regime B bias premature 10/45 gives pooled 10/90=11%>3%, so pooled safety alone fails; it would pass pre-fix without the per-regime component. No test for sorted-dedup determinism under regime-order reversal, FAIL>INCONCLUSIVE precedence (mixed regimes), or bias common-subset shrinkage.

## B7 — diagnose floor + pathology kinds — **PARTIAL**

Fixed in `evaluate_diagnose`: judged≥20 and share≥0.35 floors (`:961-966`), PATHOLOGY>INCONCLUSIVE>HEALTHY precedence (`:1001-1007`), premature=early+empty (`:950`), kind from never/premature only (`:956-958`). Discriminating tests: `test_diagnose_minimum_floor_blocks_healthy` (tests:1179), `test_evaluate_diagnose_premature_includes_empty` (tests:305), `test_diagnose_kind_aligned_with_healthy` (tests:1573).

Residuals:
- `run_diagnose` feeds **raw seed counts** to that floor (`:1840-1847`): 7 unique filenames ×3 seeds = judged 21 passes ≥20 in this file's construction (external `replay.table` dedupe unverifiable here). Pipeline inherits this → HEALTHY/SKIP-REPAIR exit 0 (`:2891-2896`).
- Headless diagnose: with `--head` omitted, `failures` stays empty (`:1826`) and HEALTHY can emit with `prove_status=not_proven_no_head` (`:1857-1858`, `:1880-1881`). Pipeline always supplies/extracts a head (`:2843-2861`), so this is standalone-only.
- Per-language pathology explicitly not gated (gates scope `:1018-1019`; test tests:315 asserts HEALTHY with a 2/2-early language) — documented scope, but a silent-healthy path for small languages.

## Pooled-aggregation anomaly (Neon #10 hypothesis) — mechanism FACT, PASS consequence only via B1 residuals

Verified in code: (a) pooled includes only PASS/INCONCLUSIVE regimes — `if status in ("PASS","INCONCLUSIVE"): pooled_raw.extend(raw_items)` (`:1197-1198`) — FAIL and SKIPPED regimes are excluded; (b) pooled clusters are the `(language,filename)` union (`:1233`), so overlapping panels collapse (29+29 → 29, or 26 with within-regime collisions); (c) at `pn<60` pooled point/CP failures go to `inconclusive_reasons`, leaving `pooled.hard_fail_reasons=[]` (`:1248-1253`).

So “pooled n=26 vs per-regime sum 58, pooled hard empty despite per-regime harm” is exactly producible. But by itself it does **not** yield PASS: a FAIL regime sets `any_fail` (`:1323`) and an INCONCLUSIVE regime sets `any_inconclusive` (`:1324`). It becomes silent only when exclusion coincides with the two B1 holes — SKIPPED (allow-unjudged) harm drops out of pooled *and* verdict, and inconclusive-candidate export ignores pooled inconclusive reasons. Receipt consumers reading only `pooled.*` will be misled even in the safe default path; pooled should be computed over all regimes (or excluded-regime counts/reasons stamped into `pooled`).

## Determinism / dedup (Task 3)

- Keys: `(str(language), filename)` everywhere (`:831`, `:856`); `filename=None` never deduped in `dedupe_by_filename` (`:828-830`), singleton-by-id in clusters (`:857`). Language **is** in the key; seed/regime/speaker/text/condition are not.
- Cluster output order follows first-seen order (`:851-863`); gate counts (sums, `any`, McNemar) are order-invariant, float mean-good summation order is not (negligible, boundary-only).
- Bias-selection dedupe is deterministic in this file: sort by `(language, filename, id)` (`:2217-2218`) fixes first-wins regardless of regime order. Tie-breaking *inside* external `choose_shift` when several grid shifts score equally: UNVERIFIABLE (module absent); no shuffle/reversal test exists.
- CP bounds: fixed 80-iteration bisection (`:784-790`, `:801-807`), deterministic. Monotone ceiling: constant 0.08 for all n≥60 (`:239`, `:1244`); CP-upper(k,n) is non-increasing in n for fixed k, and the scan test covers k=0..8, n=60..120 — but against the uncalled helper, not `evaluate_validate`.

## Test-adequacy gaps (no discriminating test)

Sorted/rededuped pooled-fit selection determinism; language component of dedup key; isolated per-regime bias safety; monotone-ceiling integration in `evaluate_validate`; `held_out_failures`→FAIL in evaluate; McNemar-proven-harm arm below coverage; FAIL>INCONCLUSIVE mixed precedence; diagnose cluster floor via `run_diagnose`; headless diagnose; served-derived caps_eq kind; premature-only pipeline e2e; export PASS+recorded/prove-status; candidate premature-point hole; SKIPPED-recorded PASS; covered prem_n=1@15 and covered-empty export; diagnose weights/cfg/threshold/countdown export mismatches (code present, untested).

## Minimal blocking list (FIX-FIRST)

1. **SKIPPED recorded harm must not PASS.** In `evaluate_validate`, a SKIPPED regime with non-empty `recorded_hard_reasons_uncovered` (or proven harm, already FAIL) must make the verdict INCONCLUSIVE; equivalently/and defensively, export PASS branch must require `not _recorded and not _hard and prove_status=="PROVEN" and verdict=="PASS"`.
2. **Record premature-point failures uncovered.** Append the regime premature-point (>0.05) reason to `hard_fail` before the coverage branch (as every other hard check at `:1114-1160` already does), record pooled premature point >0.03 in a pooled recorded list, and make candidate eligibility (`:2558-2561`) consult pooled recorded/inconclusive premature reasons — not only regime lists.
3. **Pooled honesty.** Compute/report pooled over the all-regime union (or stamp excluded-regime counts and their hard reasons into `pooled`), so `pooled.n_unique_judged`/`hard_fail_reasons` cannot silently shrink when a regime FAILs or is SKIPPED.
4. **Diagnose floor on clusters.** Gate `run_diagnose` on cluster-unique judged (and ideally require head proof for HEALTHY standalone; pipeline already supplies head). Until then, HEALTHY/SKIP-REPAIR can be earned by seed repetition.

Non-blocking residuals: B3 looser covered thresholds and covered-empty export; standalone-validate held-out PASS (export blocks by default); bias common-subset/rounding boundaries; unknown-class rank-0; per-language diagnose scope (documented); external `choose_shift` tie-break unverifiable in this workspace.

**Per-item verdicts:** B1 PARTIAL · B2 PARTIAL · B3 PARTIAL · B4 PARTIAL · B5 FIXED · B6 PARTIAL · B7 PARTIAL. **Overall: FIX-FIRST** — items 1–4 above are the minimal blocking set; the tool must not be approved for experimental use while constructions 1–2 (and the diagnose seed-floor) can emit PASS/candidate/HEALTHY despite measured harm.