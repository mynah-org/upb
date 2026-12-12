### 1. Per-Fix Audit (Closure, New Defects, Regression Test Strength)

---

#### A. Launcher guards & cycle runner (`standalone/guards.sh`, `standalone/run_train.sh`, `experiments/nc1/run.sh`, `experiments/nc1/fetch.sh`, `tests/test_standalone_guards.py`)

##### A1. Smoke step cap & integer parsing (`standalone/guards.sh:17-21`)
- **(1) Not closed — CRITICAL bypass (64-bit shell arithmetic overflow).**
  - **Location:** `standalone/guards.sh:20-21`
  - **Failing input:** `--steps 9223372036854775808` (or `18446744073709551616`), optionally paired with `--stop-at 1000 --save-every 1000`.
  - **Why:** `9223372036854775808` matches `^[1-9][0-9]*$`, then `(( 10#$steps <= UPB_SMOKE_CAP ))` wraps 64-bit signed bash arithmetic to `-9223372036854775808 <= 10` (`true`), returning exit `0` ("bounded smoke of 9223372036854775808 steps: no ledger gate required") and skipping the entire ledger gate. Python `int()` parses the full positive integer for `acquire3.py`. (Empirically confirmed in `bash`.)
  - **Minimal fix:** Check digit length before shell arithmetic, and bound the regex:
    ```bash
    if ! [[ "$steps" =~ ^[1-9][0-9]{0,8}$ ]]; then echo "refused: ..." >&2; return 4; fi
    if (( ${#steps} <= ${#UPB_SMOKE_CAP} && 10#$steps <= UPB_SMOKE_CAP )); then ...
    ```
- **(2) New defect:** None beyond leaving the overflow open.
- **(3) Test (`test_case_step_counts_that_bash_and_the_trainer_read_differently_are_refused`):** Fails on original code, but does not test `9223372036854775808` (passes on the current buggy code) and never invokes `run_train.sh` to test its `--steps` loop (`run_train.sh:13-16`).

##### A2. Stage binding (`standalone/guards.sh:19,22,39-40`, `experiments/nc1/run.sh:37`)
- **(1) Partially closed — HIGH bypass under adversarial caller env.**
  - **Location:** `standalone/run_train.sh:17`, `standalone/guards.sh:19`, `experiments/nc1/run.sh:35-37`
  - **Failing input:** `UPB_GATE_STAGE=R6P UPB_GATE_RESULT=/path/to/R6P_gate.json bash standalone/run_train.sh RUN PARENT ...` (or `UPB_GATE_STAGE=R6P bash experiments/nc1/run.sh ...`).
  - **Why:** `run_train.sh:17` calls `upb_guard_gate "$RUN/guards" "$STEPS"` without a 3rd argument, so `want` comes straight from caller-supplied `UPB_GATE_STAGE`. An adversary replaying a passing gate from another stage on the same trainer revision just sets `UPB_GATE_STAGE` to match that gate's `"stage"`. Likewise, `experiments/nc1/run.sh:35` defaults `STAGE=${UPB_GATE_STAGE:-NC1}`, letting env override the NC1 stage.
  - **Minimal fix:** Hardcode `STAGE=NC1` in `experiments/nc1/run.sh` (or allowlist valid stages for that runner). In `run_train.sh`, treat `UPB_GATE_STAGE` as self-declared unless bound to a signed/pinned queue entry or verified against the stage's recipe/donor/parent.
- **(2) New defect:** None.
- **(3) Test (`test_case_a_gate_of_another_stage_is_refused_even_with_the_same_trainer`):** Fails on original code; tests `upb_guard_gate` only, so mutating `experiments/nc1/run.sh:37` to omit `UPB_GATE_STAGE="$STAGE"` still passes.

##### A3. Extra trainer files check (`standalone/guards.sh:50-53`)
- **(1) Partially closed — MEDIUM bypass (non-recursive glob).**
  - **Location:** `standalone/guards.sh:51`
  - **Failing input:** Any unlisted file in a subpackage under `upbn/`, e.g. `upbn/sub/__init__.py` or `upbn/extra/loss.py` (or a compiled `.so` in `upbn/`). `glob.glob(os.path.join(repo, "upbn", "*.py"))` only inspects top-level `upbn/*.py`.
  - **Minimal fix:** Walk `os.path.join(repo, "upbn")` recursively (`os.walk`, skipping `__pycache__`) and collect relative POSIX paths for all `.py` (and `.so`/`.pyd`) files.
- **(2) New defect:** None.
- **(3) Test (`test_case_a_trainer_file_unknown_to_the_pinned_list_is_refused`):** Fails on original code; only adds top-level `upbn/extra_objective.py`, so the non-recursive `glob` passes it.

##### A4. Launcher option override guard (`standalone/guards.sh:86-96`, `standalone/run_train.sh:12`)
- **(1) Closed for long options & prefixes; MEDIUM residual gaps.**
  - Long flags in `forbidden`, `--steps` abbreviations, and `--` (blocked because `"--parent" == "--"*`) are all caught.
  - **Residual gaps:**
    - `guards.sh:89` (`[[ "$a" == --* ]] || continue`) ignores single-dash short options (relies on `acquire3.py` defining no short aliases like `-o`/`-s` and no `fromfile_prefix_chars`).
    - `run_train.sh:17-25` runs `upb_guard_gate` and `upb_guard_budget` **before** checking `results.json` on line 25, so a refused re-run (exit 6) on a finished directory still **overwrites `$RUN/guards/gate.txt`** and appends a budget guard JSON into the finished run. Similarly, a `--resume` run overwrites `guards/gate.txt` and `guards/donor_receipt.txt` (only `source_hashes.sha256` and `standalone_provenance.txt` get `.resume_<ts>`).
  - **Minimal fix:** Move the `results.json` check (lines 23–25) above `upb_guard_gate`/`upb_guard_budget`, and timestamp `gate.txt`/`donor_receipt.txt` on resume just like `source_hashes.sha256`.
- **(2) New defect:** None.
- **(3) Test (`test_case_options_the_launcher_sets_cannot_be_overridden_or_abbreviated`):** Fails on original code, **but** calls `upb_guard_args` directly and never runs `run_train.sh`.
  - **Surviving mutations:** (a) deleting `upb_guard_args "$@" || exit 4` from `run_train.sh:12`; (b) deleting `--donor-dev-manifest`, `--replay-dev-manifest`, or `--pocket-root` from `forbidden` in `guards.sh:87`.

##### A5. Partial `UPB_DONOR_*` check & provenance preservation (`standalone/run_train.sh:30-33,40-42`)
- **(1) Partially closed — HIGH bypass on `UPB_DONOR_DEV_MANIFEST` / `UPB_DONOR_LANGUAGE`.**
  - **Location:** `standalone/run_train.sh:30-33,42`
  - **Failing input:** Pair a valid existing `(UPB_DONOR_MANIFEST, UPB_DONOR_RECEIPT)` with an arbitrary/unlicensed `UPB_DONOR_DEV_MANIFEST=/path/to/unlicensed.jsonl` and arbitrary `UPB_DONOR_LANGUAGE=xx`. `upb_guard_donor` only hashes `$DONOR`, never `$DONOR_DEV` and never checks `$DONOR_LANG` against the receipt. Also, when no `UPB_DONOR_*` vars are set, the default Kabyle manifest is never verified against `DONOR_RECEIPT.json`. On `--resume` with a different donor, line 42 (`[[ -e "$RUN/DONOR_RECEIPT.json" ]] || cp ...`) leaves the old receipt in `$RUN/DONOR_RECEIPT.json`.
  - **Minimal fix:** Include `dev_manifest_sha256` and `language` checks in `upb_guard_donor` (and verify the default Kabyle receipt too), and version `DONOR_RECEIPT.resume_<ts>.json` if the receipt differs on resume.
- **(2) New defect:** None.
- **(3) Test:** **No regression tests exist** for either `run_train.sh:30-33` or `run_train.sh:40-41`. Reverting both hunks passes the full suite.

##### A6. `experiments/nc1/fetch.sh` & `experiments/nc1/run.sh:46-48`
- **(1) & (2) `fetch.sh` is NOT closed — multiple HIGH/MEDIUM defects in the new file:**
  - **HIGH — Path traversal & remote `tar` option injection (`experiments/nc1/fetch.sh:10,17`):**
    - **Failing input:** `upb_fetch .. etc` or `upb_fetch A --checkpoint-action=exec=id` (`.` , `..`, and leading `-` all match `^[A-Za-z0-9._-]+$`, and `$name` is passed unquoted to `tar cf - $name`).
    - **Minimal fix:** Use `^[A-Za-z0-9][A-Za-z0-9._-]*$` and `tar cf - -- "$name"`.
  - **HIGH — `set -e` aborts on "peer does not have it yet" (`experiments/nc1/fetch.sh:13`):**
    - **Failing input:** Any caller with `set -e` calling `upb_fetch arm gen; rc=$?` when remote `results.json` does not exist yet: `ssh ... "test -s ..."` returns `1` and aborts the shell before `rc=$?`.
    - **Minimal fix:** `rc=0; ssh -o BatchMode=yes -o ConnectTimeout=15 ... || rc=$?`.
  - **MEDIUM — Truncated files pass file-count check; missing `ConnectTimeout` and `pipefail` (`experiments/nc1/fetch.sh:17-22`):**
    - Lines 17 and 18 omit `-o ConnectTimeout=15`. `find -type f | wc -l` only checks file count (a truncated 0-byte audio file matches), and any digits printed by a remote SSH banner/warning corrupt `n_remote` via `tr -dc 0-9`. If the caller lacks `set -o pipefail`, remote `ssh` errors in line 17 are ignored when `tar xf` exits 0. Also `tmp="$X/$arm/.fetch_$name.$$"` reuses the same dir if an earlier call in the same PID was killed, and `mv "$dst" ...` on line 21 can fail silently/collide in the same second, causing `mv "$tmp/$name" "$dst"` to nest `$name` inside `$dst`.
    - **Minimal fix:** Use `mktemp -d`, add `-o ConnectTimeout=15` to all `ssh` calls, verify a remote manifest of `(size, relpath)` or `sha256sum`, check `PIPESTATUS[0] == 0`, and guard `[[ ! -e "$dst" ]]` before `mv "$tmp/$name" "$dst"`.
- **`experiments/nc1/run.sh:46-48` (`retain` loop):** Closes both `.failed_*` handling and `set -e` loop status. Minor gap: also skip `*.partial_*` (created by `fetch.sh:21`).
- **(3) Test:** **No tests** for `fetch.sh` or `run.sh`.

---

#### B. Verdict tool (`experiments/nc1/verdicts.py`, `tests/test_nc1_verdicts.py`)

##### B1. `counts()` and `margin()` (`experiments/nc1/verdicts.py:33-54`)
- **(1) Mostly closed — MEDIUM bypass (`NaN`/`inf`/`bool`) and over-broad negative check.**
  - **Location:** `experiments/nc1/verdicts.py:37-47`
  - **Failing inputs:**
    1. `{"marked": float("nan")}` (or `marked_and_identity: float("nan")`): `v < 0` is `False` and `row[a] > row[b]` is `False`, so `NaN` silently passes `counts()` and flows into `judge()` as `PARTIAL` / `PRESENT_WITHOUT_ITS_ROWS`.
    2. `{"margin": -0.05, ...}` (any legitimately negative float summary field stored in a table row): `for k, v in row.items()` rejects it with `ValueError: negative count margin = -0.05`.
  - **Minimal fix:** Validate explicitly over the known count keys (`target_read`, `target_scored`, `marked`, `decoded_identity`, `marked_and_identity`, `twin_read`, `twin_scored`, `twin_marked`), rejecting `bool`, non-finite floats (`not math.isfinite(v)`), and `< 0`.
- **(2) New defect:** The overly broad `for k, v in row.items()` check above (will false-fail if rows ever carry negative summary stats).
- **(3) Test (`test_more_impossible_counts_are_refused_and_a_margin_without_counts_is_none`):** Fails on original code.
  - **Surviving mutations:** (a) deleting `above("twin_scored", "twin_read", ...)` (`verdicts.py:46`); (b) deleting `or row.get("marked") is None` from `margin()` (`verdicts.py:53`), since only `twin_marked=None` is tested; (c) allowing `NaN`.

##### B2. `evaluator_status()`, `value()`, and `judge()` (`experiments/nc1/verdicts.py:61-122`)
- **(1) Closed for all reported cases; LOW config-validation gap.**
  - One-sided `v <= absent + cap["spread"]`, control-arm `v + cap["spread"] >= cap["acquired_min"]`, `target_read`/`target_scored` empty check, and strict `kind in ("joint", "margin")` all close their findings.
  - **Minor gap:** Negative `cap["spread"]` is not rejected (`v=120, spread=-30, acquired_min=100` passes `v + spread < acquired_min` as `SUPPORTED` even though `v >= acquired_min`); similarly `cap["absent_max"] >= cap["acquired_min"]` for `margin` is not rejected.
- **(2) New defect:** None.
- **(3) Regression tests — three surviving mutations:**
  - `test_case_a_count_below_the_never_trained_arm_is_absent_not_partial`: fails on original code, **but** never tests a `has` arm (`NOT_ACQUIRED`, line 120) — mutating line 120 back to `abs(v - absent) <= cap["spread"]` still passes!
  - `test_case_a_joint_measure_whose_control_arm_reads_present_is_unsupported`: fails on original code, **but** tests `95 + 15 = 110 > 100`, not the exact boundary `85 + 15 == 100` — mutating `>=` to `>` on line 79 still passes!
  - `test_nothing_read_is_no_measurement_and_unknown_kinds_are_refused`: fails on original code, **but** `row(n=0, ...)` sets both `target_read=0` and `target_scored=0` — deleting `or not row.get("target_scored")` from `value()` (line 90) still passes!

---

#### C. Identity rule (`src/stit/identity.py`, `tests/test_identity.py`)

##### C1. `_symbols()`, `deleted()`, `evidence()` (`src/stit/identity.py:56-98`)
- **(1) Mostly closed — MEDIUM residual discrepancy between `account()` and `deleted()`.**
  - **Location:** `src/stit/identity.py:47` vs `src/stit/identity.py:65`
  - **Failing input:** `{"target": "q", "op": "sub", "posterior": {"q": 0.9}, "floor": 0.001}` (the `"decoded"` key is omitted).
  - **Why:** `account()` uses `t.get("decoded") is None` (`True` -> counted as deleted), whereas `deleted()` uses `"decoded" in token and token["decoded"] is None` (`False` -> `evidence()` returns positive log-odds and `judge()` returns `True`), contradicting the comment on lines 47 and 71 that both use the same set of tokens.
  - **Minimal fix:** Either have `account()` call `deleted(t)` (if omitting `"decoded"` means "no decoder output attached, not deleted"), or have `deleted()` match `account()` (if `"decoded"` is always present on non-deleted rows).
  - **Minor gaps:** `floor=float("inf")` passes `not floor > 0` (use `not (math.isfinite(floor) and floor > 0)`); negative posteriors (`{"q": 0.8, "k": -0.5}`) are not rejected; a `None` value inside `posterior` raises raw `TypeError`.
- **(2) New defect:** None.
- **(3) Test (`test_evidence_refuses_malformed_inputs`):** Fails on original code.
  - **Surviving mutations:** (a) removing `_symbols` on `negative` in `PAIR` mode (line 92); (b) checking `floor == 0` instead of `not floor > 0` (only `floor=0.0` is tested, not `-0.1` or `nan`); (c) checking `isfinite` only on `pos` keys rather than all `vals.values()` (only `{"q": nan}` is tested, not `{"q": 0.8, "k": nan}` or `inf`).

##### C2. `_is_pos()`, `auc()`, `_threshold()`, `calibrate()`, `judge()` (`src/stit/identity.py:106-271`)
- **(1) Mostly closed — two MEDIUM gaps:**
  - **MEDIUM — `threshold: inf` in serialized cells (`src/stit/identity.py:127,243`):**
    - **Failing input:** `fit["pos"] = [0.0] + [None]*19`, `fit["neg"] = [1.0]*20` -> `_threshold` returns `math.inf`, putting non-JSON-standard `Infinity` in `out["threshold"]` (breaks strict JSON / `allow_nan=False`).
    - **Minimal fix:** When `best[1] == math.inf`, return `None` from `_threshold()` (triggering the existing `thr is None` `REJECTED` branch) or use a finite sentinel strictly above `max(finite)`.
  - **MEDIUM — `judge()` and `joint()` still accept legacy v1 `PAIR` cells with `status == "validated"` (`src/stit/identity.py:267,303`):**
    - **Failing input:** A saved v1 cell `{"status": "validated", "mode": "pair", ...}` passed to `judge()` or `joint()`.
    - **Minimal fix:** Require `cell.get("mode") == ONE_VS_REST` (reject `PAIR`) in `judge()` and `joint()` as well as `calibrate()`.
- **(2) New defect:** None beyond `math.inf` in `out["threshold"]`.
- **(3) Regression tests — two HIGH-value surviving mutations:**
  - `test_case_a_rule_without_negative_controls_is_not_validated`: the old assertion testing `control_targets=["p"]` with zero `"p"` tokens was deleted from `test_negative_controls_from_other_classes_can_reject_a_rule` and not replaced. **Mutating `identity.py:254` from `if not any("judged_positive" in c for c in controls.values()):` to `if not ctg:` passes every test in `test_identity.py`!**
  - `test_case_missing_evidence_counts_as_a_miss_in_the_fit_the_rates_and_the_decision`: because finite `q` and `k` tokens in `worse` are cleanly separated, **mutating `identity.py:216` back to dropping `None` positives in `_threshold` (`_threshold([v for v in fit["pos"] if v is not None], fit["neg"])`, keeping only the all-`None` guard) yields the exact same threshold and passes every test!** Testing an overlapping fit set where `len(all_pos)` vs `len(finite_pos)` flips the optimal threshold is required.

##### C3. `joint()` (`src/stit/identity.py:274-325`)
- **(1) Closed for target validation / empty targets / `identity_on_probed`.**
- **(2) NEW DEFECT INTRODUCED — MEDIUM-HIGH (`is True` vs `bool(...)` mismatch):**
  - **Location:** `src/stit/identity.py:320` vs `src/stit/identity.py:297`
  - **Failing input:** Tokens where `marked` is `1` or `numpy.bool_(True)` (common from JSON/pandas/numpy pipelines).
  - **Why:** `marked` and `twin_false_alarm` (line 297) use `bool(t.get("marked"))`, counting `1` / `np.bool_(True)` as `True`, whereas line 320 uses `t.get("marked") is True`, which evaluates to `False` for both `1` and `np.bool_(True)` — silently reporting `marked = 10, identity_on_probed = 10, marked_and_identity = 0`.
  - **Minimal fix:** Use `bool(t.get("marked"))` on line 320 (or explicitly validate that `marked` is `None` or `bool`, failing closed on non-bools).
- **(3) Test (`test_case_pair_probe_marking_is_not_identity`, `test_joint_refuses_wrong_cells_and_empty_targets`):** Strong 2×2 separation for `joint()` (defeats `min(marked, identity)`), fails on original code; does not test `marked=1`/`np.bool_(True)`.

---

#### D. Selector (`src/stit/select.py`, `tests/test_select.py`)

##### D1. Tie-break requeue & termination guard (`src/stit/select.py:211-231`)
- **(1) & (2) TWO NEW DEFECTS INTRODUCED by the tie-break correction:**
  - **HIGH — Valid lazy-greedy runs crash with `RuntimeError` (`src/stit/select.py:211-215`):**
    - **Location:** `src/stit/select.py:211-215`
    - **Failing input:** `N = 200` rows with `ipa="a"`, `duration=1.0`, `speaker="s0"`, `budget_s=150.0`, `utility="log"` (or any dense pool of a few hundred rows sharing common phones where `budget_s` selects >50 rows).
    - **Why:** In lazy greedy with `utility="log"`, each selection lowers the gain of every remaining row sharing those phones, so total pops are `O(len(chosen) * len(pool))`, not `O(len(pool))`. On the 200-row input above, it crashes at selection **66** (`pops=11001 > limit=11000`). (Empirically verified.)
    - **Minimal fix:** Guard *requeues without progress* (resetting a counter whenever a row is chosen or budget-dropped, e.g. `if stale_pops > 2 * len(heap) + 1`), or stamp each row with `len(chosen)` so each row is recomputed at most once per selection round.
  - **MEDIUM — 3-way near-tie within `1e-12` still selects the wrong ID (`src/stit/select.py:228-230`):**
    - **Location:** `src/stit/select.py:228-230`
    - **Failing input:** Three rows tying within rounding noise: `id="c"` (`gain = 1.0 + 2e-15`), `id="b"` (`gain = 1.0 + 1e-15`), `id="a"` (`gain = 1.0`).
    - **Why:** Pop `"c"` -> requeued at `max(fresh_c, g_b) = -1.0 - 1e-15`, making heap `[(-1-1e-15, "b"), (-1-1e-15, "c"), (-1.0, "a")]`. Next pop `"b"` -> `heap[0]` is now `"c"`, not `"a"`, so `"b" > "c"` is `False` and **`"b"` is chosen instead of `"a"`** (requeuing `"c"` at `g_b` created a barrier hiding `"a"`).
    - **Minimal fix:** When a popped row's `fresh` is within `1e-12` of `heap[0][0]`, drain all top entries whose stored bound is `<= fresh + 1e-12`, recompute their fresh gains, pick the minimum `id` among those within `1e-12` of the best fresh gain, and push the rest back with their true `fresh` values.
- **(3) Tests (`test_ties_go_to_the_smaller_id_even_after_a_requeue`, `test_case_ties_within_rounding_noise_terminate`):** Both fail on their respective defective versions, but miss both the 3-way near-tie wrong winner and the `pops > limit` crash on valid runs.

##### D2. Profile validation & `PROFILES["retention"]` (`src/stit/select.py:83-87,165-183`)
- **(1) & (2) NEW REGRESSION — MEDIUM:**
  - **Location:** `src/stit/select.py:85,166,181`
  - **Failing input:** `S.greedy(rows, 60.0, profile={**S.PROFILES["retention"]})` (a dict copy of `PROFILES["retention"]` without `"protect"`).
  - **Why:** Deleting `"other_weight": 0.05` from `PROFILES["retention"]` means `{**PROFILES["retention"]}` is neither the string `"retention"` nor contains `"other_weight"`, so both checks on lines 166 and 181 pass and it silently runs as a non-retention profile!
  - **Additional gaps:** `protect="zˤ"` (bare string) splits into characters; `residual=float("nan")` / `speaker_bonus=float("nan")` bypass `< 0`; negative `other_weight`, `context_weight`, or `quality` (and `quality=nan`) are unchecked and violate submodularity.
  - **Minimal fix:** Keep `"other_weight": 0.05` inside `PROFILES["retention"]` (so both `profile="retention"` and `{**PROFILES["retention"]}` without `protect` fail closed), reject bare strings for `protect`, and require finite non-negative values for `residual`, `speaker_bonus`, `other_weight`, `context_weight`, and `quality`.

##### D3. Repeat counting, `step()` submodularity, `admissible()`, `describe()`, `curves()` (`src/stit/select.py:106-110,183,194-206,334-339,401-402`)
- **(1) Closed** for repeat inflation, `quality=None`, `step()` submodularity, `admissible()` text normalization & key check, 2-row median, `sum(dur)==0`, and empty-budget `curves()`.
  - **Minor gap in `admissible()` (`select.py:109-110`):** Passing a bare string in `exclude` (e.g. `{"speakers": "s1"}` or `{"texts": "hello world"}`) still splits it into characters and silently excludes nothing; `{"ids": None}` raises `TypeError`.
- **(2) New defect:** None.
- **(3) Regression tests — three surviving mutations:**
  - **HIGH — `select.py:196` (`min(1.0 / t, ...)`) is UNTESTED:** `test_select.py:285` (`assert S.greedy(rows, 60.0, profile={"utility": "target", "target": 100, "residual": 0.02})["coverage"]["rows"] > 0`) **passes on the original defective code** and passes if `min(1.0 / t, ...)` is completely deleted! Needs a case comparing a unit at count `t` against a unit at count `t - 1` when `residual * log(2) > 1/t`.
  - **MEDIUM — `test_case_repeats_inside_a_row_are_counted_as_repeats`:** Mutating `gain()` to ignore repeats completely (`n = 1`, pure deduplication instead of `sum(step(u, cnt[u] + k) for k in range(n))`) still passes both assertions! Needs a case where `"p p"` beats `"p"` under `log` or `target >= 2`.
  - **LOW — `describe()` line 339:** Deleting `and sum(dur) > 0` still passes all tests.

---

### 2. Remaining Fail-Open Paths in Launcher Guards (Adversarial `run_train.sh` Audit)

Assuming an adversary can pass **any CLI options and environment** to `standalone/run_train.sh` without editing files:

1. **CRITICAL — Complete ledger-gate bypass via 64-bit integer overflow (`guards.sh:20-21`):**
   - `run_train.sh RUN PARENT --steps 9223372036854775808 --stop-at 1000 --save-every 1000`
   - Passes `^[1-9][0-9]*$`, wraps to `-9223372036854775808 <= 10` in bash, skips `upb_guard_gate` entirely as a "bounded smoke", and trains 1,000 steps in Python.
2. **HIGH — Cross-stage gate replay via caller-supplied `UPB_GATE_STAGE` (`run_train.sh:17`, `guards.sh:19`):**
   - `UPB_GATE_STAGE=<other_passing_stage> UPB_GATE_RESULT=<existing_gate_of_that_stage> run_train.sh ...`
   - Because `run_train.sh` does not pin `want` and reads `UPB_GATE_STAGE` from the caller's environment, any passing gate (<24h old) from any stage on the same trainer revision is accepted.
3. **HIGH — Unverified `UPB_DONOR_DEV_MANIFEST` and `UPB_DONOR_LANGUAGE` (`run_train.sh:30-33`, `guards.sh:63-81`):**
   - Pairing any valid `(UPB_DONOR_MANIFEST, UPB_DONOR_RECEIPT)` with an unlicensed `UPB_DONOR_DEV_MANIFEST` and arbitrary `UPB_DONOR_LANGUAGE` passes `upb_guard_donor`. Default Kabyle donor skips `upb_guard_donor` entirely.
4. **HIGH — Self-declared `UPB_STAGE_ESTIMATE_H` (`guards.sh:11-13`):**
   - Caller supplies `UPB_STAGE_ESTIMATE_H` in the environment (e.g. `UPB_STAGE_ESTIMATE_H=0.0001` or `0`), under-reporting GPU-hours to `budget.py` (exact impact depends on whether `budget.py` enforces a minimum floor, not shown here).
5. **HIGH (if `env.sh` uses `${VAR:-default}`) — Core path overrides via environment (`run_train.sh:7,26,35,38,43`):**
   - If `env.sh` preserves caller-set `UPB_STAGE`, `UPB_LEDGER`, `UPB_REPO`, `UPB_PY`, `UPB_FOUNDATION`, or `UPB_POCKET_ROOT`, an adversary can redirect `POOL_ADMISSION.json`, `REPLAY`, `UPB_LEDGER`, or `UPB_PY` (e.g., pointing to another checkout or stage dir). `env.sh` should assign these unconditionally (or reject overrides in `run_train.sh`).
6. **MEDIUM — Provenance tampering on refused re-run & `--resume` (`run_train.sh:17-25,42`):**
   - Calling `run_train.sh` on a finished `$RUN` without `--resume` overwrites `$RUN/guards/gate.txt` before exiting 6 on line 25. Passing `--resume` (or `--resume=<other_ckpt>`) bypasses the line 25 protection on a finished `$RUN/train/results.json` and overwrites `guards/gate.txt` / `guards/donor_receipt.txt` while leaving `$RUN/DONOR_RECEIPT.json` stale.
7. **Shell/OS environment trust boundary (if caller controls arbitrary non-`UPB_*` env):**
   - `BASH_ENV` executes arbitrary shell code before line 1 of `#!/usr/bin/env bash`; `PATH`, `PYTHONPATH`, and exported bash functions (`BASH_FUNC_test%%`, `BASH_FUNC_sha256sum%%`) can shadow builtins and commands inside `run_train.sh`. If `run_train.sh` is ever invoked across a trust boundary, the invoker must sanitize the environment (`env -i` + explicit allowlist of `UPB_*` variables).

---

### 3. Summary

#### Fixes considered CLOSED
- `standalone/guards.sh`: blocking caller-supplied `UPB_SMOKE_MAX_STEPS` env var; blocking long-option overrides and abbreviations via `upb_guard_args` (modulo testing `run_train.sh` end-to-end and short-option precondition).
- `experiments/nc1/run.sh`: `retain` skipping `.failed_*` and unfinished generation directories without breaking `set -e` (minor: also skip `*.partial_*`).
- `experiments/nc1/verdicts.py`: one-sided `joint` threshold (`v <= absent + spread`), control-arm `UNSUPPORTED` check, empty `target_read`/`target_scored` returning `None`, unknown `kind` refusal, and `margin()` `None`-count handling (test gaps remain).
- `src/stit/identity.py`: rejecting bare strings in `_symbols()`, `floor <= 0` / `floor=None` / `NaN` posteriors, rejecting `PAIR` mode during `calibrate()`, requiring negative controls for `VALIDATED`, overlapping target checks, and speaker-split consistency (residual gaps and test mutations remain).
- `src/stit/select.py`: intra-row repeat counting, `quality=None`, `step()` submodularity cap, `admissible()` text normalization and key validation, `describe()` 2-row median and `sum(dur)==0`, and `curves()` empty-budget handling (test gaps remain).

#### Fixes STILL OPEN
1. **`standalone/guards.sh` `upb_guard_gate` step parsing** — 64-bit bash arithmetic overflow (`--steps 9223372036854775808`) completely bypasses the ledger gate (**CRITICAL**).
2. **`standalone/run_train.sh` + `guards.sh` stage binding & donor checks** — `UPB_GATE_STAGE` is caller-controlled in `run_train.sh` (and overridable in `nc1/run.sh`), `UPB_DONOR_DEV_MANIFEST`/`UPB_DONOR_LANGUAGE` are unverified by `upb_guard_donor`, `upbn/` check is non-recursive, `guards/gate.txt` is overwritten before the finished-run check, and `run_train.sh` fixes have no tests (**HIGH**).
3. **`experiments/nc1/fetch.sh`** — `.`/`..`/`-` path traversal & `tar` option injection, `set -e` abort on `rc == 1`, file-count-only integrity check, missing `ConnectTimeout` and tests (**HIGH**).
4. **`src/stit/select.py` tie-break & `retention` profile** — new `pops > 50 * len(pool) + 1000` crashes valid lazy-greedy runs (**HIGH**); 3-way near-ties still pick the wrong ID (**MEDIUM**); removing `other_weight` from `PROFILES["retention"]` regressed dict-copy validation (**MEDIUM**); `step()` submodularity fix has no discriminating test.
5. **`src/stit/identity.py` `joint()`, `deleted()`, `calibrate()`** — new `marked is True` vs `bool(marked)` mismatch silently zeroes `marked_and_identity` for `1`/`np.bool_(True)` (**MEDIUM-HIGH**); `account()` vs `deleted()` still disagree when `"decoded"` is omitted (**MEDIUM**); `_threshold()` can emit `math.inf` into JSON cells; `judge()`/`joint()` accept legacy v1 `PAIR` cells; two key calibration mutations survive `test_identity.py`.
6. **`experiments/nc1/verdicts.py` `counts()`** — `NaN` counts bypass validation, and `row.items()` negative check rejects any legitimate negative float summary field (**MEDIUM**).

#### Single Most Important Remaining Risk
**The 64-bit integer overflow in `standalone/guards.sh:21` (`(( 10#$steps <= UPB_SMOKE_CAP ))`)**: passing `--steps 9223372036854775808` (with optional `--stop-at 1000 --save-every 1000`) completely bypasses `upb_guard_gate` — skipping ledger verification, stage checking, and trainer-revision pinning — while executing an arbitrary-length training run in Python with zero file modifications. Close behind it is the **new `RuntimeError` crash in `src/stit/select.py:211-215`**, which will break legitimate production `log`-utility selections on real corpora.
