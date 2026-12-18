Independent read-only review of fix pass #2 — tracing each blocking item through the current code and hunting for counter-constructions.

Fixes 1–3 trace cleanly so far; now probing diagnose clustering, the unknown-class rank, and sibling residuals (bias common-subset, covered thresholds).

# Verdict: **APPROVE-FOR-EXPERIMENTAL-USE**

No blocking silent-PASS or unsafe-candidate path was found in the *generated* validate/export paths. Each of the four previous blockers is fixed in current code. Residual items remain non-blocking under the experimental-use contract (candidate pending free-running confirmation, never a training parent, local trusted receipts). Several hardening follow-ups are listed at the end; none requires blocking experimental use.

Scope: static, read-only trace of `experiments/prosody/eos_repair.py` and `tests/test_eos_repair.py` (82 `test_` functions counted). No files edited. External `eos_replay`/`eos_fit_adapter` modules are not staged in this workspace; where behaviour depends on them I mark it as inference from contracts mirrored in this file/tests.

---

## 1. SKIPPED recorded harm → PASS — **FIXED**

**Code facts**

- Hard checks are recorded unconditionally before the coverage branch, e.g. never-rate (`eos_repair.py:1120-1126`), caps/premature/healthy delta (`1133-1160`), screen parity (`1175-1179`), premature point (`1180-1185`).
- Status assignment (`1189-1199`): proven harm → `FAIL`; else uncovered → `SKIPPED_ALLOW_UNJUDGED`/`INCONCLUSIVE`; else hard fail → `FAIL`; else `PASS`.
- Recording (`1231-1233`):
  ```python
  "hard_fail_reasons": hard_fail if status == "FAIL" else [],
  "proven_harm_reasons": proven_harm,
  "recorded_hard_reasons_uncovered": hard_fail if status != "FAIL" else [],
  ```
- Verdict (`1338-1344`): `any_inconclusive` now includes
  ```python
  any(r["status"] == "SKIPPED_ALLOW_UNJUDGED"
      and (r["recorded_hard_reasons_uncovered"] or r["proven_harm_reasons"])
      for r in regimes.values())
  ```
- Export PASS branch (`2623-2626`):
  ```python
  pass_ok = bool(val_pass and validate_receipt.get("verdict") == "PASS"
                 and validate_receipt.get("prove_status") == "PROVEN"
                 and (_vgates.get("verdict") in (None, "PASS"))
                 and not _hard and not _recorded)
  ```
  with `_hard` from regime/pooled `hard_fail_reasons` (`2605-2606`) and `_recorded` from per-regime proven/recorded plus pooled recorded (`2607-2619`). Candidate eligibility (`2627-2630`) likewise requires `not _hard and not _recorded` and `PROVEN`.

**Break attempts traced**

- BIG covered pathological PASS (n=90, late→good) + SMALL SKIPPED (n=10, refit 2 never): SMALL never-rate 0.20 > 0.01 and caps Δgood −0.2 are recorded, not proven harm (CP-lower/McNemar pass), so SMALL stays `SKIPPED_ALLOW_UNJUDGED` but verdict becomes `INCONCLUSIVE` via `1342-1344`. Cannot reach `PASS`. ✔ pinned by `tests/test_eos_repair.py:1645-1659`.
- Forged receipt: top-level `pass=True/verdict=PASS/PROVEN` with gates from that INCONCLUSIVE run injected (`tests:1661-1670`): blocked three ways — gates verdict ≠ PASS, `_recorded` non-empty, and top verdict in forged body is PASS so candidate branch (`2628`) cannot rescue it; only `--override-validate-fail` (stamped override stage, `2747-2753`) remains. ✔
- Clean small SKIPPED regime still PASSes legitimately: n=5 all-flip regime has every hard check passing (recorded empty), and existing test `tests:447-455` asserts PASS with BIG. No over-block there.

**Edge (non-blocking over-block):** a literally empty regime (n=0) produces vacuous-false checks (`cp_lo is None` at `1114`, `_rate(...) is None` at `1120-1123`, premature point `prem_r is None` at `1180`) → recorded reasons → PASS/candidate blocked even with `--allow-unjudged-regime`. Fail-closed direction; workaround is to omit the empty regime. Recommend skipping the None-check hard reasons when `n == 0` in a follow-up.

## 2. Premature-point hole → candidate — **FIXED**

**Code facts**

- Regime point (`1180-1185`, before coverage branch): `prem_r > VAL_REGIME_MAX_PREMATURE_POINT (0.05)` appends to `hard_fail`, hence lands in `recorded_hard_reasons_uncovered` for uncovered regimes (`1233`).
- Pooled recorded list (`1257-1261`) is built regardless of pooled coverage when point > 0.03 or CP-upper > 0.08; placed at `pooled.recorded_hard_reasons` (`1389`). Covered pooled failures also go to `pooled_hard_fail` (`1268-1272`); underpowered ones to `pooled_inconclusive` (`1262-1267`).
- Export consults both: regime recorded (`2610`) and pooled recorded/inconclusive premature strings (`2615-2619`); `inconclusive_eligible` requires `not _recorded` (`2630`).

**Break attempts traced**

- Single uncovered regime n=10, k=1 premature (10%): regime point recorded; pooled pn=10 point 10% > 0.03 and CP-upper > 0.08 recorded. No proven harm (paired net 1 ≤ limit 1, McNemar p=0.5), so verdict `INCONCLUSIVE`, candidate export blocked. ✔ `tests:1673-1695`.
- Dilution construction: BIG90 clean + SMALL uncovered n=10 k=1 premature. Pooled union point = 1/100 = 1% (pooled clean), but regime recorded reason blocks PASS (`1342-1344`) and blocks candidate (`2610`/`2630`). Dilution does not rescue it. ✔
- Covered regime point > 0.05 → `FAIL` (`1196-1197`), export `_hard` blocks. ✔

Exact thresholds are on the 4-dprounded `_rate` (`1041-1042`); at panel-scale n the 1/n granularity makes a rounding flip across 0.05/0.03 unreachable in practice.

## 3. Pooled honesty — **FIXED** (Neon #10 mechanism removed)

**Code facts**

- `pooled_raw.extend(raw_items)` is unconditional for every regime, after status is computed (`1200-1204`). Pooled clusters are aggregated over that union (`1239`), with `n_unique_judged`, `n_seed_items`, `n_deduped_repeat_seeds = len(pooled_raw) - pn`, and `included_regimes = list(regimes.keys())` stamped (`1380-1390`).
- Per-regime gates (`1070-1236`) are computed before pooling and are unchanged; pooled inclusion of a FAIL/SKIPPED regime cannot flip its status — verdict aggregation is `FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS` (`1337-1353`).

**Break attempts traced**

- PASS90 clean + FAIL40 with 10 premature: pooled pn = 130, point 7.7% → pooled hard fail *and* recorded; verdict FAIL via the regime anyway. ✔ `tests:1698-1710`.
- Cross-regime filename collisions still shrink pn below Σ per-regime n (aggregate key is `(language, filename)`, `856-857`), but this is the documented unique-panel semantics: `n_deduped_repeat_seeds` reports the drop and per-regime `n_unique_judged` is preserved (`1211`). Existing test `tests:458-465` (50+50 same filenames → pooled 50 < 60 → INCONCLUSIVE) still holds under the union.
- Skipped-regime gain cannot grant PASS: `any_path_improvement` requires `coverage_ok` (`1171`), pinned by `tests:1506-1514` under the union.

**Hypothesis (not code fact):** the Neon #10 “pooled n=26” anomaly is consistent with the old exclusion mechanism — pooled denominators silently shrank to whatever PASS/covered regimes contributed. The exact arithmetic of n=26 cannot be reconstructed from the staged files (no receipt/history present), but the mechanism is removed: no regime is excluded from `pooled_raw` any more, and `included_regimes`/`n_deduped_repeat_seeds` make any remaining shrink explicit.

## 4. Diagnose floor on clusters + headless HEALTHY — **FIXED**

**Code facts**

- `run_diagnose` groups fit+replay screen items per regime by `(language, filename)`, `filename=None` keyed by item id (`1863-1872`), picks the worst-seed *judged* representative (unjudged seeds skipped at `1878`, rank via `_SAFETY_RANK` at `1881`), and builds the gated table on `cluster_items` only (`1885-1894`). `evaluate_diagnose` floors on that table's judged (`961-966`, healthy requires `judged >= 20` at `975-976`).
- Receipt stamps `n_cluster_unique_items` and `n_seed_items_evaluated` (`1902-1903`).
- Headless guard (`1929-1932`): gates HEALTHY with `head_w is None` → top verdict `EOS_INCONCLUSIVE`, exit 4. Integrity failures take precedence over everything (`1927-1928`). Pipeline always supplies/extracts a head (`2914-2932`, call at `2955`) and stops on any diagnose code ≠ 0/3 (`2962-2969`).

**Break attempts traced**

- 7 filenames × 3 seeds all good: judged = 7 clusters < 20 → `EOS_INCONCLUSIVE` exit 4, despite 21 raw items. ✔ `tests:1713-1743`.
- Headless CLI with 24 unique good items: judged = 24 (floor met) but verdict `EOS_INCONCLUSIVE`, exit 4, `prove_status = not_proven_no_head`. ✔ `tests:1746-1758`. Note the nested `gates.verdict` still reads `EOS_HEALTHY` (pure gate has no head knowledge); canonical consumers (pipeline exit code, export binding at `2586`) read the top-level verdict first — flagging as a cosmetic honesty follow-up.
- Unique-panel HEALTHY path unchanged: 24 unique filenames → cluster judged 24 → HEALTHY with head (`tests:540-560`). No over-block for legitimate panels.
- All-unjudged cluster: representative stays an unjudged item, contributes 0 judged — fail-closed. ✔
- Headless PATHOLOGY is still emittted (`1935-1936`) — as specified; it is derived from dumped logits and cannot export anything by itself.

---

## Do the 5 new tests discriminate?

Yes — each would fail on the pre-fix logic as described in the prompt context:

| Test | Pre-fix failure it pins |
|---|---|
| `test_validate_skipped_recorded_never_harm_not_pass_and_export_blocked` (`1645`) | No `recorded_hard_reasons_uncovered` field; verdict `PASS`; forged PASS receipt exports at normal stage. |
| `test_validate_premature_point_uncovered_blocks_candidate` (`1673`) | Premature-point reason only recorded on covered FAIL; candidate eligibility consults neither regime nor pooled recorded reasons → candidate exports. |
| `test_validate_pooled_union_includes_fail_regime` (`1698`) | Pooled excludes FAIL regime → pn=90 (asserts 130), no pooled premature reasons. |
| `test_diagnose_cluster_floor_blocks_seed_repetition` (`1713`) | Raw table judged=21 ≥ 20, share=1.0 → `EOS_HEALTHY` exit 0 (asserts exit 4, judged=7). |
| `test_diagnose_headless_never_healthy` (`1746`) | No head → `EOS_HEALTHY` exit 0 (asserts exit 4, INCONCLUSIVE). |

Minor limitation: test 1’s export leg is blocked by both the gates-verdict check and `_recorded`, so it does not isolate `_recorded` alone in the PASS branch; the evaluate-level assertions do isolate it.

## Regression scan

- Legitimate PASS paths intact: single-regime PASS (`tests:379-384`), validate CLI PASS with 85 replay (`703-719`), full pipeline pathology→export (`1451-1487`), clean SKIPPED small regime (`447-455`).
- Pooled-union does not break per-regime semantics: regime status/coverage/gain computed pre-pool (`1070-1236`, `1171` covered-only improvement); union only feeds pooled point/CP (`1239-1272`) and verdict aggregation still keys off regime statuses (`1337-1344`).
- Over-blocks found are all fail-closed (n=0 SKIPPED edge above; pooled CP recorded at pn<60 blocks candidate). No healthy regime was found wrongly downgraded in generated paths.

---

## Residuals from previous review

**B2 — diagnose raw-table descriptive pooling: non-blocking.** Pooled diagnose numbers are descriptive only: `pooled.raw` over all seeds and `pooled.unique_by_filename` first-wins dedup (`1919-1926`, `dedupe_by_filename:819-837`). Verdict comes from per-regime cluster gates (`1913`, `1927-1938`); export's diagnose binding checks verdict + `valid_for` only (`2585-2589`, `2673-2686`). Caveat: the first-wins unique table is order-dependent and can disagree with the worst-seed gated table in the same receipt — consumers should read `gates`, not pooled descriptives.

**B3 — looser covered thresholds / covered-empty export: non-blocking, with a concrete trace.** Coverage thresholds (`248-256`: 15 judged, share 0.5, point ≤0.05 *or* count ≤1 at `1451-1453`, never ≤0.01, Δgood ≥ −0.05) are genuinely looser than validate gates. Covered-empty export is reachable: e.g. one regime, 5 languages × 14 clusters, all clean late→good → validate PASS (regime n=70, pooled 70, point 0), but every language has judged 14 < 15 → `covered_languages=[]`, and export has no non-empty-covered guard (only requires `coverage.languages` non-empty at `2687-2689` and stamps the empty list at `2714`). This is transparent in `valid_for` and the export stage remains `CANDIDATE_PENDING_FREE_RUNNING_CONFIRM` (`257`, `2730`), so under the experimental contract it is non-blocking; recommend requiring covered non-empty for the normal PASS stage before any promotion beyond experimental.

**B6 — bias rounding / common-subset: non-blocking.** Bias comparison runs on the common subset (`1289`), safety on that subset (`1295-1319`), and Δgood is rounded to 4dp before the `< 0.02` comparison (`1331-1334`), unlike per-regime Δgood which was fixed to unrounded (`1085-1089`). Effect is bounded: bias can only downgrade PASS→USE_BIAS_ONLY (precedence `1346-1353`) or miss a preference; it cannot manufacture a PASS for a refit that fails refit gates. In `run_validate`, bias items are built for every paired item (`2317`), so the common subset is normally full. (Pure-API caveat: `filename=None` items without `id` get positional keys in `aggregate_clusters:856-857`, which can misalign the bias join; generated path always carries `id` at `2311`.)

**Unknown-class rank-0: non-blocking under the closed classify vocabulary.** `_SAFETY_RANK` (`840`) has no entry for unknown/ambiguous classes; `.get(c, 0)` at `878`/`1881` treats them as good-rank, and `_cluster_counts` counts them in the denominator but in neither premature nor never (`879-882`, `887-900`). In this file's universe the paired classes are good/late/never/early/empty (`215`, `1027-1038`, test `_row` judged-sum at `tests:24`), and `_paired_class` only returns a class after replay status `ok` (`2184-2188`); ambiguous in `empty_table_row:397` appears to be a non-ok table bucket (inference — `eos_replay` not staged). If `classify` can in fact return `ambiguous` to `_paired_class`, denominator dilution becomes real and this should escalate; recommend an explicit fail-closed mapping (unknown → excluded cluster or raise) as hardening.

## New non-blocking observations (not in the original four)

1. **Diagnose representative masking:** the single worst-seed representative (`1873-1884`) counts only one class per cluster, with premature (rank 3) outranking never (rank 2). A cluster with both a never seed and an early seed counts as premature only, so never incidence up to the 2% premature gate can be hidden (e.g. 50 clusters, 1 such cluster → prem 2% pass, never 0% pass, HEALTHY, while true never-seed incidence is 2% > 1% gate). Effect is confined to the HEALTHY/skip-repair path (`2962-2967` writes no export); recommend per-cluster any-never/any-premature incidence (as `aggregate_clusters` already does at `879-880`) before removing the Experimental label.
2. **Diagnose labelled_share is seed-weighted:** gate share is `_lab / len(eval_pairs)` over raw pairs (`1891-1894`), unlike validate's cluster-deduped shares (`2318-2338`). Asymmetric seed repetition (labelled clusters repeated many times, rejected clusters once) can inflate share above 0.35 while unique-cluster coverage is far lower. Same confined effect as above (skip-repair only; pooled raw table remains in the receipt for audit).
3. **Gate-less/stale receipts are trusted:** export defaults missing gates fields to empty (`2605-2626`), and the test fixture intentionally models gate-less validate receipts (`tests:852-866`). Current-tool generated receipts always carry gates/recorded fields, and head/checkpoint/cfg/coverage bindings still hold (`2590-2598`, `2687-2689`), so this is a local-trust assumption, not a generated-path hole. If receipts ever cross a trust boundary or pre-fix archived receipts are reused at the normal stage, require gates/recorded fields present — that would escalate this item.

---

## Bottom line

All four blocking items are fixed with discriminating tests, clean legitimate PASS/HEALTHY paths survive, and the residuals (B2, B3, B6, unknown-class) plus the three new edges above are bounded and fail-safe under experimental use. **APPROVE-FOR-EXPERIMENTAL-USE** — with the follow-ups (cluster incidence + cluster labelled-share in diagnose, n=0 SKIPPED handling, covered-non-empty guard for normal-stage export, explicit unknown-class handling, gates-presence requirement if receipts leave the local trust boundary) tracked before the Experimental label is removed.