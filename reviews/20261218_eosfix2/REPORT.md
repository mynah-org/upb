# EOS repair fix pass #2 — REPORT (PROVISIONAL)

Surgical fix pass on `experiments/prosody/eos_repair.py` addressing the four
blocking items of the independent confirm review
(`reviews/20261218_neon6c/REVIEW_6CCONFIRM_20261218.md`, FIX-FIRST list 1–4).
Direction: fail-closed only; no gate loosened. This fix is PROVISIONAL until
independent re-review (coordinator runs it after this report).

Files changed (owned files only; no commit; no worker writes):
`experiments/prosody/eos_repair.py`, `tests/test_eos_repair.py` (+ this report).

## Per-item changes

### 1. SKIPPED recorded harm must not PASS (+ defensive export PASS branch)

- `eos_repair.py:1338-1344` (`evaluate_validate`): `any_inconclusive` now also
  fires when any `SKIPPED_ALLOW_UNJUDGED` regime has non-empty
  `recorded_hard_reasons_uncovered` or `proven_harm_reasons`. Verdict becomes
  INCONCLUSIVE (precedence FAIL > INCONCLUSIVE > USE_BIAS_ONLY > PASS kept).
- `eos_repair.py:2623-2627,2631-2640` (`run_export`): new `pass_ok` requires
  `pass is True` AND top-level `verdict == "PASS"` AND
  `prove_status == "PROVEN"` AND (gates verdict absent or `"PASS"`) AND
  `not _hard` AND `not _recorded`. Normal (PASS) export stage is taken only
  on `pass_ok`; candidate/override eligibility is now relative to `pass_ok`
  (override remains the explicit stamped diagnostic escape, never the
  normal stage). Refusal message: "validate receipt pass is not a clean PASS
  …" (`eos_repair.py:2634`). `validate_binding.pass` stamps `pass_ok`
  (`eos_repair.py:2734`).
- Note on the gates-verdict clause: receipts with no `gates.verdict` (legacy
  fixtures) are not rejected on that clause alone; every other condition
  (pass/verdict/prove/no-hard/no-recorded) is still required.

### 2. Premature-point failures recorded uncovered (+ pooled recorded list)

- `eos_repair.py:1180-1185`: regime premature-point (>0.05) reason is appended
  to `hard_fail` BEFORE the coverage branch, like every other hard check.
  The covered-FAIL branch (`eos_repair.py:1196-1197`) no longer appends it
  (reason already present; status logic unchanged). Uncovered regimes now
  expose it in `recorded_hard_reasons_uncovered`.
- `eos_repair.py:1254-1261` + `:1389`: new pooled `recorded_hard_reasons`
  list records pooled premature point >0.03 and pooled CP-upper >ceiling
  regardless of pooled coverage (hard FAIL when covered, inconclusive
  reasons when underpowered — both pre-existing lists unchanged).
- `eos_repair.py:2614-2620` (`run_export`): candidate eligibility (and the
  PASS defence) now consult pooled `recorded_hard_reasons` /
  `recorded_premature_reasons`, plus legacy receipts' pooled
  `inconclusive_reasons` filtered to premature point / CP-upper failures.

### 3. Pooled honesty (all-regime union)

- `eos_repair.py:1200-1204`: `pooled_raw.extend(raw_items)` is now
  unconditional — pooled clusters are the union over ALL regimes
  (PASS/INCONCLUSIVE/FAIL/SKIPPED). Per-regime gates unchanged.
  `pooled.n_unique_judged` / `n_seed_items` / `n_deduped_repeat_seeds`
  therefore cannot silently shrink when a regime FAILs or is SKIPPED.
- `eos_repair.py:1390`: pooled also stamps `included_regimes` (all regime
  names) so the union scope is auditable in the receipt.

### 4. Diagnose floor on clusters + headless never HEALTHY

- `eos_repair.py:1858-1888` (`run_diagnose`): per-regime gated table now runs
  on the worst-seed representative of each `(language, filename)` cluster
  (`filename=None` keyed by item id, mirroring `aggregate_clusters`);
  unjudged/rejected seeds are never the representative when a judged seed
  exists. `evaluate_diagnose` therefore floors on cluster-unique judged.
  Raw seed counts remain provenance (`pooled.raw` unchanged); per-regime
  receipt now stamps `n_seed_items_evaluated` and `n_cluster_unique_items`
  (`eos_repair.py:1902-1903`).
- `eos_repair.py:1929-1932`: standalone diagnose with no head
  (`head_w is None`) maps a HEALTHY gate verdict to
  `EOS_INCONCLUSIVE`/`NO_DECISION`/exit 4 instead of
  `EOS_HEALTHY`/`SKIP-REPAIR`/0. The pipeline path always supplies/extracts
  a head (`run_pipeline` refuses before diagnose when it cannot), so
  pipeline HEALTHY is unchanged (covered by the existing pipeline tests).
- Doc sync: stale `evaluate_diagnose` docstring (`eos_repair.py:939-940`)
  now reads "caps (never>1% only; caps-equivalent is reported, not gated)".

## Tests added (tests/test_eos_repair.py)

| Test | Line | Covers |
|---|---|---|
| `test_validate_skipped_recorded_never_harm_not_pass_and_export_blocked` | 1645 | Fix 1, B1 construction 1 (90-clean PASS + 10-item SKIPPED with 20% nevers → INCONCLUSIVE; forged clean-PASS receipt carrying those gates refused at export) |
| `test_validate_premature_point_uncovered_blocks_candidate` | 1673 | Fix 2, B1 construction 2 (single n=10 regime, premature point 10% → regime + pooled recorded reasons; `--allow-inconclusive-candidate` export refused) |
| `test_validate_pooled_union_includes_fail_regime` | 1698 | Fix 3 (PASS 90 + FAIL 40 → pooled `n_unique_judged == 130`, pooled hard premature reason present) |
| `test_diagnose_cluster_floor_blocks_seed_repetition` | 1713 | Fix 4 (7 filenames × 3 seeds, with head → EOS_INCONCLUSIVE, judged 7, exit 4) |
| `test_diagnose_headless_never_healthy` | 1746 | Fix 4 (24 unique clean items, no `--head` → EOS_INCONCLUSIVE, exit 4) |

## Verification

- Baseline (pre-fix master): `python3 -m pytest -q tests/test_eos_repair.py`
  → **77 passed**.
- Post-fix full suite (same command): **82 passed** (77 existing + 5 new).
- Pre-fix failure evidence (stash-check): with only
  `experiments/prosody/eos_repair.py` stashed (new tests kept), the 5-test
  subset → **5 failed, 77 deselected**. Observed failure modes:
  - skipped-recorded construction: verdict assertion (pre-fix PASS, traced
    in the confirm review §B1.1);
  - premature-point construction: recorded-reason assertions (pre-fix
    `recorded_hard_reasons_uncovered` empty, no pooled recorded list) and
    the candidate export succeeding;
  - pooled union: `n_unique_judged` 90 ≠ 130 and pooled hard reasons empty;
  - cluster floor: CLI exit 0 with `judged: 21`, verdict `EOS_HEALTHY`
    (verbatim in the failure output);
  - headless: CLI exit 0 with `judged: 24`, verdict `EOS_HEALTHY`
    (verbatim in the failure output).
  Stash was popped and the working tree re-verified (subset re-run green)
  after each check.

## NOT verified / limits

- PROVISIONAL: no independent re-review has run yet (coordinator's step);
  this report is the implementer's claim, not verification.
- Diagnose cluster representative is a single worst-seed item per cluster
  (table classes are disjoint per item): a cluster containing both a `never`
  and a premature seed counts as premature only. Pathology still trips on
  the premature rate when prevalent; the caps/premature kind label for such
  mixed clusters is the one place this differs from `aggregate_clusters`
  (which counts overlapping flags). The judged floor — the FIX-FIRST item —
  is exact.
- Export `pass_ok` gates-verdict clause tolerates receipts lacking
  `gates.verdict` (legacy fixtures); a forged receipt omitting gates fields
  entirely is still bound by pass/verdict/prove/head-sha/coverage checks.
- Pooled-union side effect (by design, fail-closed direction): pooled
  coverage/point/CP are now computed including FAIL/SKIPPED clusters, so a
  previously PASS-verdict panel can become FAIL/INCONCLUSIVE when a harmed
  regime's clusters push pooled rates over the gates; bias-comparison
  common subsets likewise include those regimes' clusters (verdict
  precedence makes this descriptive only when a regime already FAILs).
- No worker/GPU execution, no pipeline run against real dumps, no commit.
  Local module `experiments/r9/next/eos_replay.py` was read for
  `replay`/`classify`/`table` signatures; its behaviour on the workers is
  NOT verified here.
